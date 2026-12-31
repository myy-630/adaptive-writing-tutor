from uuid import uuid4

import pytest
from app.tutor.case_query import feedback_case_query
from app.tutor.schemas import EvidenceAnchor, Finding


@pytest.mark.parametrize(
    ("diagnosis", "original", "correction", "reason", "method"),
    [
        (
            "punctuation",
            "next , please",
            "next, please",
            "Space before a comma.",
            "punctuation_spacing",
        ),
        (
            "punctuation",
            "However we disagree.",
            "However, we disagree.",
            "Introductory comma.",
            "introductory_comma",
        ),
        (
            "punctuation",
            "A flight, we ran.",
            "A flight. We ran.",
            "Independent sentences.",
            "punctuation",
        ),
        (
            "past_tense",
            "Trees were plants.",
            "Trees are plants.",
            "This is a general truth.",
            "present_general",
        ),
        (
            "past_tense",
            "It is quiet.",
            "It was quiet.",
            "Use past tense for a past event.",
            "past_tense",
        ),
        (
            "past_tense",
            "The process involved daily decisions.",
            "The process involves daily decisions.",
            "It describes an ongoing situation.",
            "present_general",
        ),
        (
            "past_tense",
            "The event happened.",
            "The event ended.",
            "Keep this distinct from an ongoing situation.",
            "past_tense",
        ),
        (
            "spelling",
            "discussed",
            "disgusted",
            "This word does not fit the context.",
            "word_choice",
        ),
        ("spelling", "boring", "bored", "This is a collocation error.", "collocation"),
        ("spelling", "planed", "planned", "Missing the letter n.", "letter_spelling"),
        ("spelling", "wet", "dry", "This is a word with a missing letter.", "spelling"),
        ("spelling", "well", "wall", "A different phrase may be clearer.", "spelling"),
        (
            "run_on",
            "Stories people write comics are popular.",
            "Stories that people write comics about are popular.",
            "Missing relative pronoun and preposition.",
            "relative_pronoun",
        ),
        (
            "run_on",
            "volcanoes,",
            "and volcanoes,",
            "A comma connects two independent clauses.",
            "clause_boundary",
        ),
        (
            "run_on",
            "volcanoes,",
            "volcanoes;",
            "A comma connects two independent clauses.",
            "run_on",
        ),
        (
            "preposition",
            "discuss about the idea",
            "discuss the idea",
            "A transitive verb takes a direct object.",
            "verb_complement_preposition",
        ),
        (
            "other_grammar",
            "The quick of the response",
            "The quickness of the response",
            "This position requires the noun form.",
            "word_form",
        ),
        (
            "other_grammar",
            "A number is noisy.",
            "A number seems noisy.",
            "The author is uncertain.",
            "other_grammar",
        ),
        (
            "subject_verb_agreement",
            "In practice, model might work.",
            "In practice, models might work.",
            "Use plural agreement with might.",
            "modal_subject_review",
        ),
        (
            "subject_verb_agreement",
            "The model work.",
            "The model works.",
            "Check the verb ending.",
            "subject_verb_agreement",
        ),
        (
            "word_order",
            "black small",
            "small black",
            "Consider the idiomatic expression.",
            "word_order",
        ),
    ],
)
def test_query_method_uses_both_explanation_and_literal_edit(
    diagnosis, original, correction, reason, method
):
    anchor = EvidenceAnchor(
        draft_id=uuid4(), draft_version=1, block_id="b0", exact=original, start=0, end=len(original)
    )
    finding = Finding(
        kind="grammar",
        issue_type=diagnosis,
        scope="expression",
        anchors=[anchor],
        dependencies=["b0"],
        explanation=reason,
        verification_status="verified",
        expected_correction=correction,
        context_text=f"Context: {original}",
    )
    query = feedback_case_query(finding)
    assert query["subtype"] == method
    assert query["evidence"] == finding.context_text
    assert finding.issue_type == diagnosis
