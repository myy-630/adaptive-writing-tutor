import asyncio
import json
from types import SimpleNamespace

import pytest
from app.agents.evaluator import PedagogyEvaluator
from app.domain.enums import TeachingMode
from app.services.pedagogy.policy import PedagogyPolicy
from app.tutor.schemas import GuidanceReply
from app.tutor.teaching import SAFE_PROMPT, TutorTeachingService
from test_leaf_teaching import Cases, case_request


def guided(reply):
    prompts, validations = [], []
    cases = Cases()

    async def respond(*, user_prompt, **_):
        payload = json.loads(user_prompt)
        prompts.append(payload)
        return GuidanceReply(sentences=[{"text": reply}])

    service = TutorTeachingService(
        SimpleNamespace(generate_structured=respond),
        SimpleNamespace(context=lambda *_: {}),
        cases,
        None,
        validation_recorder=validations.append,
        teaching_mode="evidence_guided",
    )
    return service, cases, prompts, validations


def test_guided_binds_action_to_current_draft_and_excludes_cases():
    tutor, cases, prompts, _ = guided("先找到主语，再检查动词的单复数形式。")
    req = case_request()
    turn = asyncio.run(tutor.generate(req))
    assert turn.status == "complete" and "「go」" in turn.text
    assert not cases.calls and not turn.case_references and not turn.used_case_ids
    (payload,) = prompts
    assert "主语" in payload["revision_action"] and "go" in payload["nearby_draft_text"]
    assert "feedback_cases" not in payload and "expected_correction" not in payload["target"]


@pytest.mark.parametrize("kind", ["old_version", "replaced_text", "unverified", "independent"])
def test_old_and_unverified_diagnoses_cannot_generate_new_guidance(kind):
    tutor, cases, prompts, _ = guided("请检查主语和动词。")
    req = case_request()
    target = req.diagnosis_report.findings[0]
    if kind == "old_version":
        req.diagnosis_report.draft.version += 1
    elif kind == "replaced_text":
        target.anchors[0].exact = "goes"
    elif kind == "unverified":
        target.verification_status = "pending_review"
    else:
        req.plan.mode = TeachingMode.INDEPENDENT
    turn = asyncio.run(tutor.generate(req))
    assert turn.status in {"pending_review", "independent"}
    assert not prompts and not cases.calls


def test_guided_replaces_unsupported_quotation_with_current_target_action():
    tutor, _, _, audit = guided("请看原文中的「the young boy is riding a train」。")
    turn = asyncio.run(tutor.generate(case_request()))
    assert turn.status == "degraded" and "riding" not in turn.text
    assert "「go」" in turn.text and "主语" in turn.text
    assert [row["reason"] for row in audit] == ["unsupported_teaching_quote"]


def test_scaffold_zero_never_injects_repair_or_location_in_fallback():
    tutor, cases, prompts, _ = guided("你写的「made-up quote」需要调整。")
    req = case_request()
    req.decision.scaffold_level = 0
    turn = asyncio.run(tutor.generate(req))
    assert "revision_action" not in prompts[0]
    assert turn.text == SAFE_PROMPT and not cases.calls


def test_article_keyword_is_blocked_in_the_online_evaluator():
    tutor, _, _, _ = guided("请检查这个词前是否需要加定冠词 the。")
    req = case_request()
    target = req.diagnosis_report.findings[0]
    target.issue_type = "missing_article"
    target.expected_correction = "the go"
    req.decision.may_reveal_answer = False
    turn = asyncio.run(tutor.generate(req))
    violations = PedagogyEvaluator(None, PedagogyPolicy())._hard_violations(req, turn)
    assert "answer_exposed" in violations
