"""Regressions for literal replacements and truncated grammar reorder spans."""

from uuid import uuid4

import pytest
from app.tutor.alignment import snapshot, validate_anchor
from app.tutor.diagnostics import candidate_finding
from app.tutor.grammar_corrections import compact_replacement, correction_errors
from app.tutor.schemas import CandidateFinding, DiagnosisTask, TaskSpec

TEXT = "She asks why is reading that long book useful today."
CORRECT = "She asks why reading that long book is useful today."


def task_for(text=TEXT):
    draft, _ = snapshot(draft_id=uuid4(), student_id=uuid4(), task_id=uuid4(), version=1, text=text)
    return DiagnosisTask(
        job_id="correction-quality",
        request_id=uuid4(),
        kind="grammar",
        draft=draft,
        task=TaskSpec(id=draft.task_id, prompt="Check grammar.", genre="email", grade=9),
        analyzed_block_ids=[b.id for b in draft.blocks],
        analyzed_sentence_ids=[s.id for s in draft.sentences],
        full_review=True,
    )


def proposal(task, quote, correction, issue_type="word_order"):
    return CandidateFinding(
        issue_type=issue_type,
        scope="sentence",
        quotes=[quote],
        block_ids=task.analyzed_block_ids,
        explanation="Use statement word order.",
        correction=correction,
    )


@pytest.mark.parametrize(
    "quote,fix,code,reason",
    [
        (
            "why is reading",
            "why reading ... is",
            "word_order",
            "replacement_contains_ellipsis_placeholder",
        ),
        (
            "why is reading",
            "why reading … is",
            "word_order",
            "replacement_contains_ellipsis_placeholder",
        ),
        ("why is reading", "why reading is", "word_order", "reordering_requires_full_sentence"),
        ("why is reading", "why reading is", "other_grammar", "reordering_requires_full_sentence"),
    ],
)
def test_unsafe_model_replacements_are_not_published_as_verified(quote, fix, code, reason):
    task = task_for()
    value = proposal(task, quote, fix, code)
    assert reason in correction_errors(task, value)
    finding = candidate_finding(task, value)
    assert finding.verification_status == "pending_review"
    assert finding.expected_correction is None
    assert finding.anchors and validate_anchor(task.draft, finding.anchors[0])
    assert value.correction == fix  # Raw proposal is retained unchanged for auditing.


def test_full_reorder_becomes_a_shorter_patch_with_identical_context_result():
    task = task_for()
    finding = candidate_finding(task, proposal(task, TEXT, CORRECT))
    assert finding.verification_status == "verified"
    value = finding.anchors[0]
    assert value.exact == "is reading that long book"
    assert finding.expected_correction == "reading that long book is"
    assert validate_anchor(task.draft, value)
    assert (
        task.draft.text[: value.start] + finding.expected_correction + task.draft.text[value.end :]
        == CORRECT
    )


def test_known_issue_type_links_skill_only_when_not_explicitly_conflicting():
    task = task_for("I had a unusual day.")
    value = proposal(task, "a unusual", "an unusual", "a_an_choice")
    finding = candidate_finding(task, value)
    assert finding.verification_status == "verified"
    assert finding.knowledge_node_id == "article_usage"
    conflicting = candidate_finding(task, value.model_copy(update={"skill_id": "simple_past"}))
    assert conflicting.knowledge_node_id is None


def test_span_reduction_does_not_introduce_an_ambiguous_evidence_quote():
    text = "They ask why is reading fun and why is reading fun today."
    corrected = "They ask why reading is fun and why is reading fun today."
    task = task_for(text)
    finding = candidate_finding(task, proposal(task, text, corrected))
    assert finding.verification_status == "verified"
    assert finding.anchors[0].exact == text
    assert finding.expected_correction == corrected


def test_complete_sentence_inside_a_conservative_no_space_unit_is_safe_context():
    text = "They arrived." + TEXT + "She waited."
    task = task_for(text)
    assert len(task.draft.sentences) == 1
    finding = candidate_finding(task, proposal(task, TEXT, CORRECT))
    assert finding.verification_status == "verified"
    value = finding.anchors[0]
    assert text[: value.start] + finding.expected_correction + text[value.end :] == text.replace(
        TEXT, CORRECT
    )


def test_truncated_left_context_is_rejected_even_if_the_quote_ends_at_a_period():
    task = task_for()
    value = proposal(
        task, "is reading that long book useful today.", "reading that long book is useful today."
    )
    finding = candidate_finding(task, value)
    assert finding.verification_status == "pending_review" and finding.expected_correction is None


@pytest.mark.parametrize(
    "text,quote,fix",
    [
        ("As your requested", "As you requested", "as you requested"),
        ("She likes tea and tea.", "tea", "coffee"),
    ],
)
def test_nonexistent_or_ambiguous_quotes_do_not_expose_a_replacement(text, quote, fix):
    task = task_for(text)
    value = proposal(task, quote, fix, "other_grammar")
    assert "replacement_quote_not_uniquely_in_scope" in correction_errors(task, value)
    finding = candidate_finding(task, value)
    assert finding.verification_status == "pending_review"
    assert finding.expected_correction is None and not finding.anchors


@pytest.mark.parametrize(
    "text,quote,fix,code",
    [
        ("She is studing.", "studing", "studying", "spelling"),
        ("After finishing from school", "from ", "", "preposition"),
        ("Wait...", "Wait...", "Wait…", "punctuation"),
    ],
)
def test_literal_word_deletion_and_existing_ellipsis_edits_remain_usable(text, quote, fix, code):
    task = task_for(text)
    finding = candidate_finding(task, proposal(task, quote, fix, code))
    assert finding.verification_status == "verified" and finding.expected_correction == fix


@pytest.mark.parametrize(
    "quotes,fix", [(["reading"], None), (["reading"], "reading"), (["She", "reading"], "They read")]
)
def test_missing_noop_and_multi_quote_replacements_need_review(quotes, fix):
    task = task_for()
    value = proposal(task, TEXT, fix, "other_grammar").model_copy(update={"quotes": quotes})
    finding = candidate_finding(task, value)
    assert finding.verification_status == "pending_review" and finding.expected_correction is None


def test_insertion_only_compaction_keeps_nonzero_evidence_span():
    assert compact_replacement("They need help.", "They need more help.") == (
        "They need help.",
        "They need more help.",
    )


def test_non_grammar_evidence_does_not_require_a_literal_replacement():
    task = task_for().model_copy(update={"kind": "structure"})
    value = proposal(task, TEXT, None, "paragraph_mixed_focus")
    assert candidate_finding(task, value).verification_status == "verified"


def test_equivalent_rule_and_model_edits_collapse_but_disagreements_survive():
    from app.tutor.grammar_corrections import unique_grammar_edits

    task = task_for("She bought an book.")

    def edit(quote, fix):
        return candidate_finding(task, proposal(task, quote, fix, "a_an_choice"))

    short = edit("an", "a")
    long = edit("an book", "a book")
    different = edit("an book", "the book")
    pending = long.model_copy(update={"verification_status": "pending_review"})
    assert unique_grammar_edits([short, long, different, pending], task.draft.text) == [
        short,
        different,
        pending,
    ]


def test_aliased_paragraphs_still_require_real_coverage_and_matching_quotes():
    from app.tutor.diagnostics import payload, restore_block_ids
    from app.tutor.schemas import WorkerJudgement

    task = task_for("A view.\n\nAnother view.").model_copy(update={"kind": "structure"})
    blocks = payload(task, [])["blocks"]
    assert blocks == [{"id": "p0", "text": "A view."}, {"id": "p1", "text": "Another view."}]
    finding = proposal(task, "A view.", None, "paragraph_mixed_focus")
    output = WorkerJudgement(
        complete=True,
        checked_block_ids=["p0", "fake"],
        findings=[finding.model_copy(update={"block_ids": ["p1"]})],
    )
    restored = restore_block_ids(task, output)
    assert set(restored.checked_block_ids) != set(task.analyzed_block_ids)
    assert candidate_finding(task, restored.findings[0]).verification_status == "pending_review"


def test_prepositional_because_of_does_not_trigger_standalone_dependent_clause_rule():
    from app.services.grammar.analyzer import GrammarAnalyzer

    errors = GrammarAnalyzer._structure_candidates("Because of the rain we stayed inside.")
    assert not any(e.subtype == "dependent_fragment" for e in errors)
    errors = GrammarAnalyzer._structure_candidates("Because it rained.")
    assert any(e.subtype == "dependent_fragment" for e in errors)


def test_have_book_followed_by_an_object_is_not_a_missing_article():
    from app.services.grammar.analyzer import GrammarAnalyzer

    assert not GrammarAnalyzer._article_candidates("They have book a boat for us.")
    assert GrammarAnalyzer._article_candidates("I have book.")[0].replacement == "a book"


def test_a_literal_edit_cannot_silently_reverse_the_negative_claim():
    from app.tutor.grammar_corrections import only_changes_negation, unique_grammar_edits

    task = task_for("These choices not affect the weather.")
    edit = candidate_finding(task, proposal(task, "not affect", "affect", "incorrect_verb_form"))
    reviewed = unique_grammar_edits([edit], task.draft.text)[0]
    assert reviewed.verification_status == "pending_review"
    assert reviewed.expected_correction is None
    assert only_changes_negation("affect", "not affect")
    assert not only_changes_negation("not affect", "do not affect")
    assert not only_changes_negation("not uncommon", "common")


def test_single_letter_grammar_quotes_need_unique_standalone_occurrences():
    task = task_for("Did i visit him?")
    finding = candidate_finding(task, proposal(task, "i", "I", "spelling"))
    assert finding.verification_status == "verified"
    assert finding.anchors[0].start == 4
    ambiguous = task_for("Did i visit him or did i call?")
    assert (
        candidate_finding(ambiguous, proposal(ambiguous, "i", "I", "spelling")).verification_status
        == "pending_review"
    )


@pytest.mark.parametrize(
    "quote,fix,keep",
    [
        ("desease", "disease", True),
        ("desease", "injury", False),
        ("old", "new", False),
    ],
)
def test_requoted_spelling_requires_the_same_fix_to_an_exact_source_token(quote, fix, keep):
    import asyncio

    from app.tutor.grammar_review import EditReview, ReviewedEdit, review_unplaced

    task = task_for("They studied an old desease.")
    original = proposal(task, "dease", "disease", "spelling")
    assert candidate_finding(task, original).verification_status == "pending_review"

    class Gateway:
        async def call(self, **kwargs):
            return EditReview(
                edits=[
                    ReviewedEdit(
                        issue="i0",
                        sentence="s0",
                        quote=quote,
                        replacement=fix,
                        reason="Correct the misspelled noun.",
                    )
                ]
            )

    found = asyncio.run(
        review_unplaced(
            task, Gateway(), [(0, original, set(task.analyzed_sentence_ids))], candidate_finding
        )
    )
    assert bool(found) == keep


def test_review_does_not_accept_a_label_or_sentence_text_as_its_reference():
    from app.tutor.grammar_review import ReviewedEdit
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ReviewedEdit(
            issue="spelling",
            sentence="Here is my sentence.",
            quote="wrte",
            replacement="write",
            reason="Fix the spelling.",
        )


def test_sentence_alias_disambiguates_only_the_referenced_occurrence():
    import json

    from app.core.errors import DomainError
    from app.tutor.grammar_inputs import grammar_batches, restore_grammar_references
    from app.tutor.schemas import GrammarJudgement

    task = task_for("I object with this. We object with that. I agree.")
    batch = grammar_batches(task)[0][0]
    issue = {
        "t": "preposition",
        "q": ["object with"],
        "b": ["b0"],
        "why": "The verb takes to.",
        "fix": "object to",
    }

    def judge(ref):
        wire = {
            "blocks": ["b0"],
            "checked": ["s0", "s1", "s2"],
            "done": True,
            "issues": [dict(issue, **ref)],
        }
        reply = GrammarJudgement.model_validate_json(json.dumps(wire))
        return candidate_finding(task, restore_grammar_references(reply, batch).findings[0])

    for number in (0, 1):
        finding = judge({"sid": f"s{number}"})
        assert finding.verification_status == "verified"
        assert finding.sentence_ids == [task.draft.sentences[number].id]
    assert judge({}).verification_status == "pending_review"
    assert judge({"sid": "s2"}).verification_status == "pending_review"
    with pytest.raises(DomainError):
        judge({"sid": "s8"})


def test_medium_length_full_draft_splits_without_dropping_sentences():
    from app.tutor.grammar_inputs import grammar_batches

    task = task_for(" ".join(f"Sentence {i} " + "word " * 15 + "ends." for i in range(16)))
    batches, oversized = grammar_batches(task)
    assert not oversized and len(batches) == 2
    assert [s["sentence_id"] for batch in batches for s in batch] == task.analyzed_sentence_ids
    assert len(grammar_batches(task.model_copy(update={"full_review": False}))[0]) == 1


def test_over_budget_content_retries_with_all_paragraphs_and_the_same_evidence_checks():
    import asyncio

    from app.core.errors import DomainError
    from app.tutor.diagnostics import content_worker
    from app.tutor.schemas import ContentStep

    task = task_for("First viewpoint.\n\nOpposite viewpoint.").model_copy(
        update={"kind": "content"}
    )

    class Gateway:
        calls = 0
        max_calls = 3

        async def call(self, *, payload, **kwargs):
            if isinstance(payload["blocks"], list):
                raise DomainError("context_over_budget", "Too long", 422)
            assert payload["blocks"] == {"p0": "First viewpoint.", "p1": "Opposite viewpoint."}
            self.calls += 1
            return ContentStep(
                action="finish",
                complete=True,
                checked_block_ids=["p0", "p1"],
                findings=[
                    CandidateFinding(
                        issue_type="contradictory_claims",
                        scope="whole_draft",
                        quotes=["First viewpoint.", "Missing quote."],
                        block_ids=["p0", "p1"],
                        explanation="Claims disagree.",
                    )
                ],
            )

    gateway = Gateway()
    result = asyncio.run(content_worker(task, gateway, []))
    assert gateway.calls == 1 and result.status == "complete"
    assert result.findings[0].verification_status == "pending_review"


@pytest.mark.parametrize("fix,expected", [("a large dog", True), ("the other dog", False)])
def test_targeted_review_requires_literal_source_and_same_edit_effect(fix, expected):
    import asyncio

    from app.tutor.grammar_review import EditReview, ReviewedEdit, review_unplaced

    task = task_for("She has an  large dog. A dog followed.")
    initial = proposal(task, "an large", "a large", "a_an_choice")
    assert candidate_finding(task, initial).verification_status == "pending_review"

    class Gateway:
        async def call(self, **kwargs):
            return EditReview(
                edits=[
                    ReviewedEdit(
                        issue="i0",
                        sentence="s0",
                        quote="an  large dog",
                        replacement=fix,
                        reason="Use a before large.",
                    )
                ]
            )

    found = asyncio.run(
        review_unplaced(
            task, Gateway(), [(0, initial, set(task.analyzed_sentence_ids))], candidate_finding
        )
    )
    assert bool(found) == expected
    if expected:
        assert found[0].anchors[0].exact == "an  large dog"
