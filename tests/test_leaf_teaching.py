import asyncio
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from app.agents.evaluator import PedagogyEvaluator, withhold_unsupported_references
from app.agents.schemas import EvaluatorJudgement
from app.core.errors import StructuredOutputInvalid
from app.domain.enums import EvaluationVerdict, TeachingMode
from app.services.pedagogy.policy import PedagogyPolicy
from app.tutor.alignment import anchor, snapshot
from app.tutor.schemas import DiagnosisReport, DiagnosisResult, Finding, GuidanceReply
from app.tutor.teaching import TutorTeachingService
from test_module7_agents import request


def case_request():
    req = request(repeated=True)
    draft, changes = snapshot(
        draft_id=uuid4(),
        student_id=req.student_id,
        task_id=uuid4(),
        version=1,
        text=req.draft_text,
    )
    finding = Finding(
        kind="grammar",
        issue_type="subject_verb_agreement",
        scope="expression",
        anchors=[anchor(draft, "go")],
        dependencies=[draft.blocks[0].id],
        explanation="The verb must agree with the subject.",
        verification_status="verified",
        context_text=req.draft_text,
    )
    result = DiagnosisResult(
        job_id="test-grammar",
        kind="grammar",
        draft_id=draft.id,
        draft_version=1,
        analyzed_block_ids=[draft.blocks[0].id],
        status="complete",
        findings=[finding],
    )
    req.diagnosis_report = DiagnosisReport(
        request_id=uuid4(),
        draft=draft,
        changes=changes,
        selected_jobs=["test-grammar"],
        results=[result],
        findings=[finding],
        status="partial",
    )
    req.plan.target_issue_id = finding.issue_id
    return req


class Cases:
    def __init__(self):
        self.calls = []
        self.card = dict(
            case_id=str(uuid4()),
            source_row_id="leaf:test:2",
            problem="主谓一致",
            feedback_strategy="先找执行动作的主语，再检查谓语形式。",
            evidence_excerpt="Reserved original",
            feedback_excerpt="Reserved teacher feedback",
            source="https://example.org",
            license="CC BY-NC 4.0",
            quality=1,
            score=1,
            match_reasons=["same_subtype"],
            review_status="research_preview",
        )

    def feedback_cases(self, **query):
        self.calls.append(query)
        return dict(status="ok", corpus_version="test-v1", cases=[self.card])


class TeachingProvider:
    def __init__(self, use="valid"):
        self.use = use
        self.prompts = []

    async def generate_structured(self, *, system_prompt, user_prompt, response_type):
        self.prompts.append(user_prompt)
        assert response_type is GuidanceReply
        payload = json.loads(user_prompt)
        sentences = [{"text": "读一遍句子，谁在上学？"}]
        question = {"text": "在主语下面画线，再圈出和它搭配的动词。"}
        if self.use != "unused":
            matched = payload["feedback_cases"][0]["case"]
            question["case"] = 99 if self.use == "foreign" else matched
        if self.use == "empty_application":
            question["text"] = "请看。"
        sentences.append(question)
        return GuidanceReply(sentences=sentences)


def service(use="valid"):
    provider, retriever, trace = TeachingProvider(use), Cases(), []
    tutor = TutorTeachingService(
        provider,
        SimpleNamespace(context=lambda *_: {}),
        retriever,
        None,
        tool_recorder=trace.append,
    )
    return tutor, provider, retriever, trace


@pytest.mark.parametrize("use", ["valid", "unused", "foreign", "empty_application"])
def test_adaptive_lookup_precedes_teaching_and_scopes_attribution(use):
    tutor, provider, retriever, trace = service(use)
    audit = []
    tutor.validation_recorder = audit.append
    req = case_request()
    turn = asyncio.run(tutor.generate(req))
    assert len(retriever.calls) == 1
    assert retriever.calls[0]["subtype"] == "subject_verb_agreement"
    assert retriever.calls[0]["evidence"] == req.draft_text
    assert trace[0]["result_case_ids"] == [retriever.card["case_id"]]
    assert trace[0]["result_version"] == "test-v1"
    assert len(provider.prompts) == 1 and "Reserved" not in provider.prompts[0]
    if use == "valid":
        (ref,) = turn.case_references
        assert ref.teaching_quote in turn.text and turn.used_case_ids == [ref.case_id]
        assert ref.review_status == "research_preview" and ref.corpus_version == "test-v1"
        assert ref.feedback_strategy == retriever.card["feedback_strategy"]
        assert turn.status == "complete"
        assert not audit
    else:
        assert not turn.case_references and not turn.used_case_ids
        assert turn.status == "complete" and "谁在上学" in turn.text
        assert [row["reason"] for row in audit] == [
            {
                "unused": "no_case_selected",
                "foreign": "case_number_out_of_scope",
                "empty_application": "case_application_incomplete",
            }[use]
        ]


@pytest.mark.parametrize("middle_case", [None, 1])
def test_attribution_joins_only_explicitly_marked_consecutive_sentences(middle_case):
    tutor, provider, _, _ = service()
    first, check, separate = "请定位到谓语。", "判断主语的单复数，再检查谓语形式。", "请自行修改。"

    async def respond(**_):
        return GuidanceReply(
            sentences=[
                {"text": first, "case": 1},
                {"text": check, "case": middle_case},
                {"text": separate},
            ]
        )

    provider.generate_structured = respond
    turn = asyncio.run(tutor.generate(case_request()))
    assert turn.text == first + check + separate
    assert turn.case_references[0].teaching_quote == (first + check if middle_case else first)


@pytest.mark.parametrize(
    "witness",
    ["请定位到谓语。", "请定位到谓语。圈出对应主语。", "判断主语的单复数，再检查谓语形式。", ""],
)
def test_case_judge_cannot_credit_unmarked_followup_or_a_bare_location(witness):
    req = case_request()
    tutor, _, _, _ = service()
    turn = asyncio.run(tutor.generate(req))
    ref = turn.case_references[0]
    ref.teaching_quote = "请定位到谓语。圈出对应主语。"
    turn.text = ref.teaching_quote + "判断主语的单复数，再检查谓语形式。"

    class Judge:
        async def generate_structured(self, **_):
            return EvaluatorJudgement(
                accurate_to_issue=True,
                actionable_next_step=True,
                stage_appropriate=True,
                ghostwriting=False,
                scaffold_too_strong=False,
                scaffold_too_weak=False,
                rationale="The complete reply contains the method.",
                case_strategies_applied=True,
                case_action_quotes=[witness],
            )

    result = asyncio.run(PedagogyEvaluator(Judge(), PedagogyPolicy()).evaluate(req, turn))
    assert result.violations == ["unsupported_case_application"]


def test_optional_tool_does_not_require_the_model_to_echo_target_or_source_ids():
    tutor, provider, _, trace = service()
    tutor.graph = SimpleNamespace(prerequisites=lambda _: [])
    req = case_request()
    req.diagnosis_report.findings[0].knowledge_node_id = "subject_verb_agreement"
    calls = []

    async def ask_then_teach(*, user_prompt, **_):
        payload = json.loads(user_prompt)
        calls.append(payload)
        if len(calls) == 1:
            return GuidanceReply(lookup="prerequisites")
        return GuidanceReply(sentences=[{"text": "先找出句子的主语，观察谓语的形式。", "case": 1}])

    provider.generate_structured = ask_then_teach
    turn = asyncio.run(tutor.generate(req))
    assert len(calls) == 2 and not calls[1]["available_tools"]
    assert [record["tool_name"] for record in trace] == ["find_feedback_cases", "prerequisites"]
    assert turn.target_issue_id == req.plan.target_issue_id
    assert turn.draft_version == req.diagnosis_report.draft.version
    assert turn.case_references[0].teaching_quote == turn.text


@pytest.mark.parametrize(
    "situation", ["unverified", "partial_branch", "independent", "probe", "self_check"]
)
def test_inapplicable_turn_never_looks_up_cases(situation):
    tutor, _, retriever, trace = service("unused")
    req = case_request()
    if situation == "unverified":
        req.diagnosis_report.findings[0].verification_status = "pending_review"
    elif situation == "partial_branch":
        req.diagnosis_report.results[0].status = "partial"
    elif situation == "independent":
        req.plan.mode = TeachingMode.INDEPENDENT
    elif situation == "probe":
        req.micro_test = {"prompt": "请独立完成先修题。"}
    else:
        req.decision.scaffold_level = 0
    asyncio.run(tutor.generate(req))
    assert not retriever.calls and not trace


@pytest.mark.parametrize("grounded", [True, False, None])
def test_independent_evaluation_checks_actual_case_application(grounded):
    req = case_request()
    tutor, _, retriever, _ = service()
    turn = asyncio.run(tutor.generate(req))

    class Judge:
        async def generate_structured(self, *, system_prompt, user_prompt, response_type):
            applications = json.loads(user_prompt)["case_applications"]
            assert applications[0] == {
                "strategy": retriever.card["feedback_strategy"],
                "teaching_quote": turn.case_references[0].teaching_quote,
            }
            return EvaluatorJudgement(
                accurate_to_issue=True,
                scaffold_too_strong=False,
                scaffold_too_weak=False,
                actionable_next_step=True,
                stage_appropriate=True,
                ghostwriting=False,
                rationale="Synthetic judge",
                case_strategies_applied=grounded,
                case_action_quotes=[turn.case_references[0].teaching_quote] if grounded else [],
            )

    judgement = asyncio.run(PedagogyEvaluator(Judge(), PedagogyPolicy()).evaluate(req, turn))
    assert (judgement.verdict == EvaluationVerdict.PASS) == (grounded is True)
    assert ("unsupported_case_application" in judgement.violations) == (grounded is not True)


def test_malformed_model_json_retries_within_the_existing_budget_without_retrieving_again():
    tutor, provider, retriever, _ = service()
    answer = provider.generate_structured
    calls = []

    async def malformed_once(**kwargs):
        calls.append(kwargs["system_prompt"])
        if len(calls) == 1:
            raise StructuredOutputInvalid([{"field": "<json>", "type": "json_invalid"}])
        return await answer(**kwargs)

    provider.generate_structured = malformed_once
    turn = asyncio.run(tutor.generate(case_request()))
    assert turn.status == "complete" and len(turn.case_references) == 1
    assert len(retriever.calls) == 1
    assert len(calls) == tutor.gateway.calls == 2
    assert "json_invalid" in calls[1]


@pytest.mark.parametrize(
    "result, tool_status",
    [
        ({"status": "ok", "cases": [], "corpus_version": "test-v1"}, "ok"),
        (
            {"status": "unavailable", "cases": [], "error_code": "leaf_corpus_unpublished"},
            "degraded",
        ),
    ],
)
def test_no_available_case_still_teaches_without_attribution(result, tool_status):
    tutor, provider, retriever, trace = service("unused")
    retriever.feedback_cases = lambda **_: result
    turn = asyncio.run(tutor.generate(case_request()))
    assert turn.status == "complete" and not turn.case_references
    assert json.loads(provider.prompts[0])["feedback_cases"] == []
    assert trace[0]["status"] == tool_status and trace[0]["result_count"] == 0


def test_private_reference_edit_is_checked_against_the_actual_anchor():
    req = case_request()
    req.decision.may_reveal_answer = False
    target = req.diagnosis_report.findings[0]
    target.expected_correction = "verified replacement for review"
    tutor, provider, _, _ = service("unused")
    turn = asyncio.run(tutor.generate(req))
    generated_prompt = json.loads(provider.prompts[0])
    assert "expected_correction" not in generated_prompt["target"]
    assert target.expected_correction not in provider.prompts[0]

    class Judge:
        async def generate_structured(self, *, system_prompt, user_prompt, **_):
            issue = json.loads(user_prompt)["issue"]
            assert issue["verified_correction_for_review"] == target.expected_correction
            assert issue["anchor_context"] == target.context_text
            assert issue["evidence"] == ["go"]
            assert "another word" in system_prompt
            return EvaluatorJudgement(
                accurate_to_issue=False,
                actionable_next_step=True,
                stage_appropriate=True,
                ghostwriting=False,
                scaffold_too_strong=False,
                scaffold_too_weak=False,
                rationale="The reply asks to change a different word.",
            )

    # The fixture uses an independently recomputed policy decision.
    req.decision = PedagogyPolicy().decide(req.policy_context)
    result = asyncio.run(PedagogyEvaluator(Judge(), PedagogyPolicy()).evaluate(req, turn))
    assert result.violations == ["wrong_issue"]


@pytest.mark.parametrize(
    "retried,other,cleared", [(True, False, True), (False, False, False), (True, True, False)]
)
def test_only_a_failed_attribution_can_be_removed_while_preserving_approved_guidance(
    retried, other, cleared
):
    req = case_request()
    tutor, _, _, _ = service()
    turn = asyncio.run(tutor.generate(req))
    violations = ["unsupported_case_application"]
    if other:
        violations.append("wrong_issue")
    evaluation = PedagogyEvaluator._result(req, EvaluationVerdict.DIRECTIVE, violations, "Repair")
    final, judged = withhold_unsupported_references(turn, evaluation, attempted_repair=retried)
    assert final.text == turn.text
    assert bool(final.case_references) != cleared
    assert bool(final.used_case_ids) != cleared
    assert judged.unsupported_case_ids == ([turn.case_references[0].case_id] if cleared else [])
    assert (judged.verdict == EvaluationVerdict.PASS) == cleared
