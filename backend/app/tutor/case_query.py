"""Build a feedback-case query from the verified issue chosen for this turn."""

import re
from os.path import commonprefix
from typing import TypedDict

from app.tutor.schemas import DiagnosticKind, Finding


class FeedbackCaseQuery(TypedDict):
    kind: str
    subtype: str
    description: str
    evidence: str
    genre: str | None


def changed_words(original: str, correction: str) -> tuple[list[str], list[str]]:
    """Remove unchanged context, including when the diagnosis quotes a whole sentence."""
    before, after = (re.findall(r"[a-z]+", s.casefold()) for s in (original, correction))
    start = 0
    while start < min(len(before), len(after)) and before[start] == after[start]:
        start += 1
    before, after = before[start:], after[start:]
    while before and after and before[-1] == after[-1]:
        before.pop()
        after.pop()
    return before, after


def _punctuation_method(original: str, correction: str) -> str:
    if (
        re.sub(r"\s*([,.;:?!])\s*", r"\1", original)
        == re.sub(r"\s*([,.;:?!])\s*", r"\1", correction)
        and original != correction
    ):
        return "punctuation_spacing"
    # A discourse marker is often the entire anchored edit, e.g. "Moreover" -> "Moreover,".
    marker = re.match(r"^(however|moreover|furthermore|nevertheless|therefore)\b", original, re.I)
    if marker and correction == original[: marker.end()] + "," + original[marker.end() :]:
        return "introductory_comma"
    return "punctuation"


def _letter_edit(before: str, after: str) -> bool:
    if len(before) > len(after):
        return _letter_edit(after, before)
    if len(before) < len(after):
        return len(after) == len(before) + 1 and any(
            after[:i] + after[i + 1 :] == before for i in range(len(after))
        )
    differences = [i for i in range(len(before)) if before[i] != after[i]]
    if len(differences) == 2 and differences[1] == differences[0] + 1:
        i, j = differences
        return before[i] == after[j] and before[j] == after[i]
    return len(differences) == 1


def _regular_past_to_present(before: list[str], after: list[str]) -> bool:
    if len(before) != 1 or len(after) != 1 or not before[0].endswith("ed"):
        return False
    past, present = before[0], after[0]
    stems = {past[:-2], past[:-1]}
    if past.endswith("ied"):
        stems.add(past[:-3] + "y")
    if len(past) > 4 and past[-3] == past[-4]:
        stems.add(past[:-3])
    return any(
        present in {stem, stem + "s", stem + "es"}
        or (stem.endswith("y") and present == stem[:-1] + "ies")
        for stem in stems
    )


def grammar_case_subtype(target: Finding, subtype: str) -> str:
    # Some diagnostic labels cover several teaching methods. Refine the search
    # only when a verified repair and its explanation support a narrower method.
    if not target.expected_correction or len(target.anchors) != 1:
        return subtype
    original = target.anchors[0].exact
    reason = target.explanation.casefold()
    if subtype == "punctuation":
        return _punctuation_method(original, target.expected_correction)
    before, after = changed_words(original, target.expected_correction)
    if subtype == "subject_verb_agreement" and len(before) == len(after) == 1:
        # Adding plural -s to a subject before an unchanged modal cannot fix
        # agreement with that modal. Avoid teaching verb inflection for this edit.
        if after[0] in {before[0] + "s", before[0] + "es"} and re.search(
            rf"\b{re.escape(before[0])}\s+(?:can|could|may|might|must|shall|should|will|would)\b",
            target.context_text or original,
            re.I,
        ):
            return "modal_subject_review"
    if subtype == "past_tense" and any(
        term in reason
        for term in ("general truth", "general statement", "habitual", "current state", "ongoing")
    ):
        if set(after) & {"am", "is", "are", "do", "does", "have", "has"} or (
            _regular_past_to_present(before, after)
        ):
            return "present_general"
    if subtype in {"run_on", "other_grammar", "pronoun_reference"} and re.search(
        r"missing (?:a |the )?relative pronoun|relative pronoun .* (?:missing|required)", reason
    ):
        if set(after) & {"that", "which", "who", "whom", "whose"}:
            return "relative_pronoun"
    if subtype == "run_on":
        if not re.search(
            r"comma splice|independent clauses?|main clauses?|complete sentences", reason
        ):
            return "clause_boundary"
        # An edit entirely before an unchanged trailing comma cannot repair that
        # clause boundary, e.g. a coordinator added to the last item of a list.
        if re.fullmatch(r"[\w'-]+,", original.strip()) and re.search(
            r"(?:^|\s)" + re.escape(original.strip()) + r"$",
            target.expected_correction.strip(),
            re.I,
        ):
            return "clause_boundary"
    if not before and not after:
        return subtype
    if subtype in {"preposition", "other_grammar", "word_order"} and len(before) == 1 and not after:
        if before[0] in {"for", "in", "on", "to", "with", "about", "at", "of", "from"} and any(
            term in reason
            for term in ("direct object", "transitive verb", "directly takes an object")
        ):
            return "verb_complement_preposition"
    if subtype in {"spelling", "other_grammar", "word_order"}:
        if len(before) == len(after) == 1 and len(commonprefix([before[0], after[0]])) >= 3:
            if re.search(
                r"word form|part of speech|(?:noun|verb|adjective|adverb) (?:form|is required)",
                reason,
            ):
                return "word_form"
        if "collocation error" in reason or "incorrect collocation" in reason:
            return "collocation"
        if subtype == "word_order" and "idiomatic expression" in reason:
            if not before or not after or sorted(before) != sorted(after):
                return "collocation"
        if subtype in {"spelling", "other_grammar"} and any(
            term in reason
            for term in ("word choice", "wrong word", "does not fit the context", "wrong meaning")
        ):
            return "word_choice"
    if subtype == "spelling" and len(before) == len(after) == 1:
        if re.search(
            r"(?:miss(?:es|ing)|omit(?:ted|s)?|extra|doubl(?:e|ed)|transposed|swapped)"
            r" (?:an? |the )?(?:letters?\b|['\"][a-z]['\"])",
            reason,
        ):
            if _letter_edit(before[0], after[0]):
                return "letter_spelling"
    return subtype


def feedback_case_query(target: Finding) -> FeedbackCaseQuery:
    subtype = target.subtype or target.issue_type
    if target.kind == DiagnosticKind.GRAMMAR:
        subtype = grammar_case_subtype(target, subtype)
    return {
        "kind": target.kind.value,
        "subtype": subtype,
        "description": target.explanation,
        "evidence": target.context_text or " ".join(anchor.exact for anchor in target.anchors),
        "genre": None,
    }
