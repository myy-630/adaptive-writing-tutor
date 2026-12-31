"""Long first drafts use source coordinates and reuse only fully reviewed sentences."""

import asyncio
from uuid import uuid4

import pytest
from app.core.errors import DomainError
from app.tutor.alignment import snapshot, validate_anchor
from app.tutor.grammar_corrections import unique_grammar_edits
from app.tutor.grammar_proofread import (
    Decisions,
    Diagnosis,
    LocalEdit,
    Revision,
    compatible_type,
    meaningful_edit,
    placed_finding,
    proofread_findings,
    proofreading_edits,
)
from app.tutor.schemas import DiagnosisTask, TaskSpec


def make_task(text):
    draft, _ = snapshot(draft_id=uuid4(), student_id=uuid4(), task_id=uuid4(), version=1, text=text)
    return DiagnosisTask(
        job_id="proofread",
        request_id=uuid4(),
        kind="grammar",
        draft=draft,
        task=TaskSpec(id=draft.task_id, prompt="Discuss the proposal.", grade=9, genre="essay"),
        analyzed_block_ids=[b.id for b in draft.blocks],
        analyzed_sentence_ids=[s.id for s in draft.sentences],
        full_review=True,
    )


class Gateway:
    def __init__(self, *responses, max_calls=2):
        self.max_calls = max_calls
        self.calls = 0
        self.responses = iter(responses)
        self.payloads = []

    async def call(self, **args):
        self.calls += 1
        self.payloads.append(args["payload"])
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return args["response_type"].model_validate(response)


@pytest.mark.parametrize(
    "before,after,allowed",
    [
        ("After school we walked.", "After school, we walked.", False),
        ("After we left it rained.", "After we left, it rained.", True),
        ("In case it rains bring boots.", "In case it rains, bring boots.", True),
        ("Today we worked.", "Today, we worked.", False),
        ("We kept 12 boxes.", "We kept 13 boxes.", False),
        ("She did not agree.", "She did agree.", False),
        ("She writes letters.", "She writes the letters.", True),
    ],
)
def test_locally_screened_edits(before, after, allowed):
    sent = make_task(before).draft.sentences[0]
    (edit,) = proofreading_edits(before, after)
    assert meaningful_edit(sent, edit) is allowed


@pytest.mark.parametrize(
    "before,after",
    [
        ("They take bus.", "They take a bus."),
        ("She was very very happy.", "She was very happy."),
        ("It rains", "It rains."),
        ("She asks why is reading the book useful.", "She asks why reading the book is useful."),
    ],
)
def test_single_replacement_reconstructs_the_intended_edit(before, after):
    task = make_task(before)
    (sent,) = task.draft.sentences
    (raw,) = proofreading_edits(before, after)
    edit = LocalEdit(sent, raw["start"], raw["end"], raw["replacement"])
    assert meaningful_edit(sent, raw)
    finding = placed_finding(task, edit, Diagnosis(type="other_grammar", why="Use this form."), {})
    (a,) = finding.anchors
    assert validate_anchor(task.draft, a)
    assert before[: a.start] + finding.expected_correction + before[a.end :] == after
    same = finding.model_copy(update={"issue_type": "word_order"})
    assert unique_grammar_edits([finding, same], before, across_types=True) == [finding]


def test_missing_pronoun_is_not_an_article_or_spelling_error():
    (sent,) = make_task("Do we need?").draft.sentences
    edit = LocalEdit(sent, 10, 10, " it")
    for kind in ("missing_article", "punctuation", "spelling"):
        assert not compatible_type(edit, Diagnosis(type=kind, why="Add it."))


def test_failed_verdict_does_not_count_toward_next_draft_coverage():
    task = make_task("It rain. We eat.")
    gateway = Gateway(
        {"sentences": {"s0": "It rains.", "s1": "We eat."}},
        DomainError("model_budget_exhausted", "No calls left", 503),
    )
    found, checked, error = asyncio.run(proofread_findings(task, gateway, task.draft.sentences, {}))
    assert not found and checked == {task.draft.sentences[1].id}
    assert error == "model_budget_exhausted"


def test_review_retry_only_requests_the_missing_decision():
    task = make_task("It rain. We is late.")
    verdict = {"type": "subject_verb_agreement", "why": "Match the verb to the subject."}
    gateway = Gateway(
        Revision(sentences={"s0": "It rains.", "s1": "We are late."}).model_dump(),
        Decisions(decisions={"e0": Diagnosis(**verdict)}).model_dump(),
        {"decisions": {"e0": verdict}},
    )
    found, checked, error = asyncio.run(proofread_findings(task, gateway, task.draft.sentences, {}))
    assert error is None and checked == set(task.analyzed_sentence_ids)
    assert len(found) == 2 and gateway.payloads[-1]["sentences"] == {"s0": "We is late."}


def test_unknown_sentence_does_not_gain_coverage():
    task = make_task("It rains.")
    gateway = Gateway({"sentences": {"invented": "It rains."}})
    found, checked, error = asyncio.run(proofread_findings(task, gateway, task.draft.sentences, {}))
    assert not found and not checked and error == "grammar_coverage_incomplete"


def test_adjacent_verb_and_article_errors_can_be_fixed_independently():
    source = "The recording were an useful reminder."
    edits = list(proofreading_edits(source, "The recording was a useful reminder."))
    assert [source[: e["start"]] + e["replacement"] + source[e["end"] :] for e in edits] == [
        "The recording was an useful reminder.",
        "The recording were a useful reminder.",
    ]
    (combined,) = proofreading_edits("It was an old hat.", "It was a new hat.")
    assert combined["source"] == "an old"


def test_long_first_draft_uses_proofreading_from_the_normal_worker():
    from types import SimpleNamespace

    from app.tutor.diagnostics import grammar_worker

    paragraph = (
        "The class keeps a journal about the birds living in the nearby fields. "
        "Every week the students add another page about their recent observations. "
    )
    task = make_task(paragraph * 9)
    sentences = task.draft.sentences
    assert len(task.draft.text.split()) >= 200
    gateway = Gateway({"sentences": {f"s{i}": s.text for i, s in enumerate(sentences)}})
    gateway.provider = SimpleNamespace(api_mode="qwen_completions")
    analyzer = SimpleNamespace(analyze=lambda _: SimpleNamespace(errors=[]))
    result = asyncio.run(grammar_worker(task, gateway, [], analyzer))
    assert result.status == "complete" and result.model_calls == 1 and not result.findings
    assert set(result.checked_sentence_ids) == set(task.analyzed_sentence_ids)
    assert "sentence_proofreading_and_edit_review" in result.routing_reasons


def test_partial_verdict_retains_completed_sentences_without_reusing_the_rest():
    task = make_task("It rain. We is late.")
    verdict = {"type": "subject_verb_agreement", "why": "Match the verb to the subject."}
    gateway = Gateway(
        {"sentences": {"s0": "It rains.", "s1": "We are late."}},
        {"decisions": {"e0": verdict}},
        {"decisions": {"e0": {"type": "invented", "why": "Unknown."}}},
    )
    found, covered, error = asyncio.run(proofread_findings(task, gateway, task.draft.sentences, {}))
    assert error == "grammar_verdict_incomplete"
    assert len(found) == 1 and covered == {task.draft.sentences[0].id}


def test_oversized_batch_splits_before_review_and_preserves_original_anchors():
    task = make_task("It rain. We eat.")
    verdict = {"type": "subject_verb_agreement", "why": "Match the verb to the subject."}
    gateway = Gateway(
        DomainError("context_over_budget", "Too much input", 422),
        {"sentences": {"s0": "It rains."}},
        {"sentences": {"s0": "We eat."}},
        {"decisions": {"e0": verdict}},
    )
    found, covered, error = asyncio.run(proofread_findings(task, gateway, task.draft.sentences, {}))
    assert error is None and covered == set(task.analyzed_sentence_ids)
    assert len(found) == 1 and validate_anchor(task.draft, found[0].anchors[0])


@pytest.mark.parametrize("code", ["model_output_incomplete", "model_output_invalid"])
def test_unusable_verdict_retries_complete_group_within_call_budget(code):
    task = make_task("It rain.")
    verdict = {"type": "subject_verb_agreement", "why": "Match the singular subject."}
    gateway = Gateway(
        {"sentences": {"s0": "It rains."}},
        DomainError(code, "Unusable JSON", 502),
        {"decisions": {"e0": verdict}},
        max_calls=3,
    )
    findings, checked, error = asyncio.run(
        proofread_findings(task, gateway, task.draft.sentences, {})
    )
    assert error is None and gateway.calls == 3 and len(findings) == 1
    assert gateway.payloads[1] == gateway.payloads[2] and checked == set(task.analyzed_sentence_ids)


def test_truncated_verdict_without_spare_call_stays_partial():
    task = make_task("It rain.")
    gateway = Gateway(
        {"sentences": {"s0": "It rains."}},
        DomainError("model_output_incomplete", "Output cut off", 502),
        max_calls=2,
    )
    findings, checked, error = asyncio.run(
        proofread_findings(task, gateway, task.draft.sentences, {})
    )
    assert (
        not findings and not checked and error == "model_output_incomplete" and gateway.calls == 2
    )


def test_supplement_respects_occupied_anchor_and_shows_isolated_result():
    from app.tutor.grammar_supplements import review_supplements, select_supplements

    task = make_task("It rain. She sing.")
    first, second = task.draft.sentences
    verdict = Diagnosis(type="subject_verb_agreement", why="Use a singular verb.")
    base = placed_finding(task, LocalEdit(first, 3, 7, "rains"), verdict, {})
    a = second.start + 4
    candidates = [(3, 7, "rain", "rains", 0.9), (a, a + 4, "sing", "sings", 0.8)]
    items = select_supplements(task.draft.sentences, [base], candidates)
    assert len(items) == 1 and items[0].original == "sing"
    gateway = Gateway({"decisions": {"e0": verdict.model_dump()}})
    result = asyncio.run(review_supplements(task, gateway, items, {}))
    assert len(result) == 1 and validate_anchor(task.draft, result[0].anchors[0])
    assert gateway.payloads[0]["edits"]["e0"]["after"] == "She sings."


def test_optional_specialist_failure_keeps_reviewed_findings(monkeypatch):
    from app.tutor import grammar_supplements

    async def failed(*args):
        raise TimeoutError

    monkeypatch.setattr(grammar_supplements, "specialist_output", failed)
    task = make_task("It rain.")
    edit = LocalEdit(task.draft.sentences[0], 3, 7, "rains")
    base = [placed_finding(task, edit, Diagnosis(type="subject_verb_agreement", why="Agree."), {})]
    result = asyncio.run(
        grammar_supplements.reviewed_with_specialist(
            task, Gateway(), task.draft.sentences, base, {}, "optional-model.json"
        )
    )
    assert result == base
