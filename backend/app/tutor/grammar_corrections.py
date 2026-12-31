"""Literal grammar edits: complete reorder context, then lossless span reduction.

These checks establish that an edit is well formed and preserves the model's
full-context replacement. They are not a general grammatical correctness oracle.
"""

import re
from collections import Counter

from app.tutor.alignment import anchor
from app.tutor.schemas import CandidateFinding, DiagnosisTask, Finding

ELLIPSIS = re.compile(r"\.{3,}|…+")
WORDS = re.compile(r"\w+", re.UNICODE)
TOKENS = re.compile(r"\S+\s*", re.UNICODE)


def is_expression_advice(finding: Finding | dict) -> bool:
    """Keep explicitly idiomatic preposition suggestions separate from grammar errors."""
    kind: str | None
    issue_type: str | None
    if isinstance(finding, Finding):
        kind, issue_type, explanation = finding.kind, finding.issue_type, finding.explanation
    else:
        kind, issue_type = finding.get("kind"), finding.get("issue_type")
        explanation = finding.get("explanation") or ""
    return (
        kind == "grammar"
        and issue_type == "preposition"
        and any(phrase in explanation.casefold() for phrase in ("more idiomatic", "more natural"))
    )


def is_reordering(candidate: CandidateFinding) -> bool:
    if candidate.issue_type == "word_order":
        return True
    if len(candidate.quotes) != 1 or candidate.correction is None:
        return False
    before = WORDS.findall(candidate.quotes[0].casefold())
    after = WORDS.findall(candidate.correction.casefold())
    # Do not let a generic issue code bypass the complete-context requirement
    # for a pure token reordering. Spelling/case/punctuation edits are unaffected.
    return len(before) > 1 and before != after and Counter(before) == Counter(after)


def correction_errors(task: DiagnosisTask, candidate: CandidateFinding) -> list[str]:
    if candidate.correction is None:
        return ["missing_literal_replacement"]
    if len(candidate.quotes) != 1:
        return ["replacement_requires_single_quote"]
    quote, replacement = candidate.quotes[0], candidate.correction
    errors = []
    if not quote:
        errors.append("empty_replacement_span")
    located = anchor(
        task.draft,
        quote,
        candidate.block_ids or task.analyzed_block_ids,
        sentence_ids=task.analyzed_sentence_ids or None,
    )
    if located is None:
        errors.append("replacement_quote_not_uniquely_in_scope")
    if quote == replacement:
        errors.append("replacement_changes_nothing")
    # A literal ellipsis present in the learner's text may be retained or fixed;
    # newly introduced ellipses must not stand in for omitted words.
    if len(ELLIPSIS.findall(replacement)) > len(ELLIPSIS.findall(quote)):
        errors.append("replacement_contains_ellipsis_placeholder")
    if is_reordering(candidate):
        if located is None:
            return errors + ["reordering_requires_full_sentence"]
        selected = set(task.analyzed_sentence_ids)
        contexts = [
            sentence
            for sentence in task.draft.sentences
            if sentence.block_id in task.analyzed_block_ids
            and (not selected or sentence.id in selected)
            and located is not None
            and sentence.start <= located.start
            and located.end <= sentence.end
        ]
        # Routing deliberately preserves conservative units such as "A.B.C."
        # without spaces. A complete punctuation-bounded sentence inside such
        # a unit supplies full edit context too; routing/coverage is unchanged.
        if not any(
            (
                located.start == sentence.start
                or sentence.text[: located.start - sentence.start]
                .rstrip()
                .endswith((".", "!", "?"))
            )
            and (located.end == sentence.end or quote.rstrip().endswith((".", "!", "?")))
            for sentence in contexts
        ):
            errors.append("reordering_requires_full_sentence")
    return errors


def compact_replacement(before: str, after: str) -> tuple[str, str]:
    """Trim identical complete tokens while preserving the exact replacement.

    Keep insertion-only edits in their original nonempty context because an
    EvidenceAnchor cannot represent a zero-width insertion.
    """
    old = list(TOKENS.finditer(before))
    new = list(TOKENS.finditer(after))
    prefix = 0
    while prefix < min(len(old), len(new)) and old[prefix].group() == new[prefix].group():
        prefix += 1
    suffix = 0
    while (
        suffix < min(len(old), len(new)) - prefix
        and old[-1 - suffix].group() == new[-1 - suffix].group()
    ):
        suffix += 1
    if prefix == len(old) - suffix or prefix == len(new) - suffix:
        return before, after
    start = old[prefix].start()
    end = old[len(old) - suffix - 1].end()
    new_start = new[prefix].start()
    new_end = new[len(new) - suffix - 1].end()
    quote, replacement = before[start:end], after[new_start:new_end]
    while quote and replacement and quote[-1].isspace() and quote[-1] == replacement[-1]:
        quote, replacement, end = quote[:-1], replacement[:-1], end - 1
    if not quote or before[:start] + replacement + before[end:] != after:
        return before, after
    return quote, replacement


def prepare_correction(task: DiagnosisTask, candidate: CandidateFinding) -> CandidateFinding:
    """Suppress unsafe suggestions; compact a complete reorder without rewriting it."""
    if correction_errors(task, candidate):
        return candidate.model_copy(update={"uncertain": True, "correction": None})
    if not is_reordering(candidate):
        return candidate
    assert candidate.correction is not None
    quote, replacement = compact_replacement(candidate.quotes[0], candidate.correction)
    # Reduction must not turn a unique sentence into an ambiguous short quote.
    if (
        anchor(
            task.draft,
            quote,
            candidate.block_ids or task.analyzed_block_ids,
            sentence_ids=task.analyzed_sentence_ids or None,
        )
        is None
    ):
        return candidate
    return candidate.model_copy(update={"quotes": [quote], "correction": replacement})


def unique_grammar_edits(
    findings: list[Finding], text: str, *, across_types: bool = False
) -> list[Finding]:
    """Coalesce verified edits to the same occurrence with identical effects.

    A rule may quote a word while a model quotes its entire sentence. Compare the
    actual change in source coordinates. Keep conflicting or uncertain proposals.
    """
    seen = set()
    unique = []
    for f in findings:
        fix = f.expected_correction
        if f.verification_status == "verified" and len(f.anchors) == 1 and fix is not None:
            a = f.anchors[0]
            original = text[a.start : a.end]
            if original == a.exact:
                if only_changes_negation(original, fix):
                    unique.append(
                        f.model_copy(
                            update={
                                "verification_status": "pending_review",
                                "expected_correction": None,
                                "explanation": "This proposed grammar edit changes the negation. "
                                "Confirm the writer's intended meaning before giving a correction.",
                            }
                        )
                    )
                    continue
                start = 0
                while start < min(len(original), len(fix)) and original[start] == fix[start]:
                    start += 1
                end, end_fix = len(original), len(fix)
                while end > start and end_fix > start and original[end - 1] == fix[end_fix - 1]:
                    end -= 1
                    end_fix -= 1
                key = (
                    None if across_types else f.issue_type,
                    a.start + start,
                    a.start + end,
                    fix[start:end_fix],
                )
                if key in seen:
                    continue
                seen.add(key)
        unique.append(f)
    return unique


def only_changes_negation(before: str, after: str) -> bool:
    """An otherwise identical phrase with a lone 'not' added or removed changes the claim."""
    if "not" not in (before + " " + after).casefold():
        return False
    first, second = (re.findall(r"\w+|[^\w\s]", s.casefold()) for s in (before, after))
    longer, shorter = sorted((first, second), key=len, reverse=True)
    return len(longer) == len(shorter) + 1 and any(
        word == "not" and longer[:i] + longer[i + 1 :] == shorter for i, word in enumerate(longer)
    )
