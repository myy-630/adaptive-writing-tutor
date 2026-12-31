"""Conservative, unreviewed LEAF evidence-to-feedback proposals.

Literal overlap is only a review lead; it cannot establish semantic alignment,
the issue type, or the quality of a teaching strategy.
"""

import re

QUOTED_SPAN = re.compile(r'["“]([^"”\n]{3,600})["”]')
VOCABULARY_CORRECTION = re.compile(
    r"\b(?:don't|do not) call it (?:an? )?(?P<term>[A-Za-z][A-Za-z-]*)\s*,\s*"
    r"the proper term is\s+(?P<replacement>[A-Za-z][A-Za-z-]*)\b[^.!?\n]*[.!?]?",
    re.IGNORECASE,
)
PROMPT_PREFIX = re.compile(r"^\s*(?:topic|prompt|question|task)\s*:", re.IGNORECASE)
DIAGNOSTIC_CUES = re.compile(
    r"\b(?:error|wrong|incorrect|mistake|misleading|misplaced|confusing|"
    r"should|instead|replace|revise|change|correct|rather|unclear|avoid|"
    r"do not|don't|does not|doesn't|cannot|can't)\b",
    re.IGNORECASE,
)


def _unique_exact_span(text: str, term: str) -> str | None:
    """Return the literal source span only if it occurs exactly once, case ignored."""
    matches = list(re.finditer(rf"(?<!\w){re.escape(term)}(?!\w)", text, flags=re.IGNORECASE))
    if len(matches) != 1:
        return None
    return text[matches[0].start() : matches[0].end()]


def _feedback_context(feedback: str, start: int, end: int) -> str | None:
    left = max(feedback.rfind(c, 0, start) for c in ".!?\n") + 1
    boundaries = [p for c in ".!?\n" if (p := feedback.find(c, end)) >= 0]
    right = min(boundaries) + 1 if boundaries else len(feedback)
    result = feedback[left:right].strip()
    return result if 0 < len(result) <= 1800 else None


def extract_leaf_candidates(essay: str, feedback: str) -> list[dict]:
    """Find direct textual links, retaining uncertainty and the original excerpts.

    Essays beginning with a prompt header are withheld because this data source
    does not reliably distinguish the prompt from the learner's response.
    No issue label or feedback strategy is asserted without human review.
    """
    if not essay.strip() or not feedback.strip() or PROMPT_PREFIX.match(essay):
        return []
    candidates: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def append(evidence: str, excerpt: str, basis: str, problem: str | None = None) -> None:
        key = (evidence.casefold(), excerpt)
        if key in seen:
            return
        seen.add(key)
        candidates.append(
            {
                "issue_type": None,
                "issue_subtype": None,
                "problem_description": problem,
                "evidence_excerpt": evidence,
                "feedback_excerpt": excerpt,
                "feedback_strategy": None,
                "link_basis": basis,
                "semantic_alignment": "pending_human_review",
            }
        )

    for match in VOCABULARY_CORRECTION.finditer(feedback):
        evidence = _unique_exact_span(essay, match.group("term"))
        if evidence:
            problem = (
                f"The feedback flags the word '{evidence}' and suggests "
                f"'{match.group('replacement')}'."
            )
            append(evidence, match.group().strip(), "explicit_vocabulary_correction", problem)

    for match in QUOTED_SPAN.finditer(feedback):
        quote = match.group(1)
        if len(re.findall(r"\b\w+\b", quote)) < 2:
            continue
        # Direct quotations must match the original essay exactly, not just by case.
        if essay.count(quote) != 1:
            continue
        context = _feedback_context(feedback, match.start(), match.end())
        # A cue inside the learner's quotation is not feedback about the quotation.
        feedback_outside_quote = context.replace(match.group(0), " ", 1) if context else ""
        if context and DIAGNOSTIC_CUES.search(feedback_outside_quote):
            append(quote, context, "feedback_quote_with_diagnostic_cue")
    return candidates
