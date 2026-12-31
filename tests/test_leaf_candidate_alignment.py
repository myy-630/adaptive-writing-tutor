"""Regression tests for conservative feedback/evidence extraction and grammar rules."""

import pytest
from app.services.grammar.analyzer import GrammarAnalyzer
from app.tutor.leaf_candidates import extract_leaf_candidates


@pytest.mark.parametrize(
    "sentence",
    [
        "There is a safe trail we can follow to make it go downhill.",
        "Not only does it make noise but it also shakes the table.",
        "Yesterday, did she go to school?",
        "Can he go home?",
        "They let it go away.",
    ],
)
def test_bare_verb_contexts_are_not_sva_or_tense_errors(sentence):
    assert GrammarAnalyzer._verb_candidates(sentence) == []


@pytest.mark.parametrize(
    ("sentence", "replacement"),
    [
        ("It make sure readers understand.", "makes"),
        ("She go to school.", "goes"),
        ("I make tea. She go home.", "goes"),
        ("Yesterday, she go home.", "went"),
    ],
)
def test_real_agreement_and_tense_candidates_remain(sentence, replacement):
    assert replacement in [c.replacement for c in GrammarAnalyzer._verb_candidates(sentence)]


def test_explicit_vocabulary_feedback_is_a_review_lead_not_an_approved_case():
    essay = "The team put the specimen on a telescope."
    feedback = (
        "Good summary. Do not call it a telescope, the proper term is slide. "
        "They have different meanings."
    )
    result = extract_leaf_candidates(essay, feedback)
    assert len(result) == 1
    candidate = result[0]
    assert candidate["evidence_excerpt"] == "telescope"
    assert candidate["feedback_excerpt"] in feedback
    assert candidate["link_basis"] == "explicit_vocabulary_correction"
    assert candidate["issue_type"] is None
    assert "telescope" in candidate["problem_description"]
    assert "slide" in candidate["problem_description"]
    assert candidate["feedback_strategy"] is None
    assert candidate["semantic_alignment"] == "pending_human_review"


def test_quote_proposal_requires_unique_original_and_diagnostic_context():
    feedback = 'The phrase "It make sense" is incorrect; revise it.'
    candidate = extract_leaf_candidates("It make sense to students.", feedback)[0]
    assert candidate["evidence_excerpt"] == "It make sense"
    assert candidate["feedback_excerpt"] in feedback
    assert candidate["semantic_alignment"] == "pending_human_review"
    assert not extract_leaf_candidates("It make sense. It make sense.", feedback)
    assert not extract_leaf_candidates("It make sense.", 'I liked "It make sense" very much.')
    assert not extract_leaf_candidates("You should go home.", 'I liked "You should go home".')


def test_unknown_alignment_and_prompt_are_not_invented():
    assert not extract_leaf_candidates("The student has a claim.", "The structure is unclear.")
    assert not extract_leaf_candidates(
        'Topic: "It make sense". The student writes an answer.',
        'The phrase "It make sense" is incorrect.',
    )
    assert not extract_leaf_candidates(
        "A telescope and a telescope.", "Do not call it a telescope, the proper term is slide."
    )
