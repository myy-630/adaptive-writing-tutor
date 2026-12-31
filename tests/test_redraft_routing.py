import asyncio
import json
from uuid import UUID, uuid4

import pytest
from app.domain.enums import TeachingStage
from app.models import TeachingSessionRecord
from app.tutor.diagnosis_graph import DiagnosisWorkflow
from app.tutor.jobs import JobQueue, execute_claim
from app.tutor.schemas import (
    CandidateFinding,
    DiagnosisReport,
    DiagnosisResult,
    Finding,
    WorkerJudgement,
)
from app.workflows.redraft_review import review_destination
from test_v038 import Provider, client, workspace  # noqa: F401


def finding(kind, issue_type, **kwargs):
    return Finding(
        kind=kind,
        issue_type=issue_type,
        scope="sentence",
        dependencies=[],
        verification_status="verified",
        explanation="Check this part of the draft.",
        **kwargs,
    )


def review(findings, *, language="complete", grammar="complete", content="complete"):
    draft_id = uuid4()
    branches = [
        DiagnosisResult(
            job_id=kind,
            kind=kind,
            draft_id=draft_id,
            draft_version=2,
            analyzed_block_ids=["p1"],
            status=status,
            language_status=language if kind == "structure" else None,
        )
        for kind, status in (("grammar", grammar), ("structure", "complete"), ("content", content))
    ]
    return review_destination(DiagnosisReport.model_construct(results=branches, findings=findings))


@pytest.mark.parametrize(
    ("item", "target"),
    [
        (finding("grammar", "subject_verb_agreement"), "grammar_revision"),
        (finding("structure", "transition_break"), "structure_revision"),
        (finding("content", "unsupported_claim"), "content_expansion"),
        (finding("structure", "language_clarity"), "language_refinement"),
    ],
)
def test_only_the_verified_dimension_is_reopened(item, target):
    assert review([item])[0] == target


def test_confirmed_edits_are_actionable_during_a_partial_redraft_review():
    from types import SimpleNamespace

    from app.api.workflow import _grammar_highlights
    from app.tutor.alignment import anchor, snapshot

    draft, changes = snapshot(
        draft_id=uuid4(), student_id=uuid4(), task_id=uuid4(), version=2, text="We were happily."
    )
    edit = finding(
        "grammar", "other_grammar", anchors=[anchor(draft, "happily")], expected_correction="happy"
    )
    report = DiagnosisReport(
        request_id=uuid4(),
        draft=draft,
        changes=changes,
        selected_jobs=[],
        results=[],
        findings=[edit],
        status="partial",
    )
    assert review_destination(report)[0] == TeachingStage.GRAMMAR_REVISION
    event = SimpleNamespace(
        result={"stage": "grammar_revision", "draft_version": 2, "hint_level": 0},
        context_snapshot={"redraft_review": True},
    )
    record = SimpleNamespace(payload=report.model_dump(mode="json"))
    assert [item.original_expression for item in _grammar_highlights(record, event)] == ["happily"]
    edit.anchors[0].draft_id = uuid4()
    assert review_destination(report)[0] is None
    record.payload = report.model_dump(mode="json")
    assert _grammar_highlights(record, event) == []


@pytest.mark.parametrize("lost", ["pending", "resolved"])
def test_restore_edits_from_a_damaged_legacy_check_of_the_same_draft(client, lost):  # noqa: F811
    from app.models import WorkflowEventRecord
    from app.tutor.diagnosis_store import DiagnosisStore
    from app.tutor.models import DiagnosisReportRecord
    from sqlalchemy import select

    student, session, headers = workspace(client)
    sessions = client.app.state.sessions
    with sessions.begin() as db:
        db.get(TeachingSessionRecord, UUID(session)).stage = TeachingStage.FIRST_DRAFT
    response = client.post(
        f"/sessions/{session}/turn",
        headers=headers,
        json={
            "student_id": student,
            "submission": {
                "kind": "response",
                "based_on_version": 0,
                "text": "She go to school every day. At lunch we read a book together and talk "
                "about the friends who help the main character.",
            },
        },
    )
    assert response.status_code == 200, response.text
    draft_id = UUID(response.json()["draft_id"])
    event_id = uuid4()
    with sessions.begin() as db:
        first = db.scalar(
            select(DiagnosisReportRecord).where(DiagnosisReportRecord.draft_id == draft_id)
        )
        original = DiagnosisReport.model_validate(first.payload)
        edit = next(
            f for f in original.findings if f.kind == "grammar" and f.anchors[0].exact == "go"
        )
        legacy = original.model_copy(deep=True, update={"id": uuid4(), "request_id": event_id})
        legacy.findings = []
        branch = next(r for r in legacy.results if r.kind == "grammar")
        branch.findings = []
        if lost == "resolved":
            branch.resolved_issue_ids = [edit.issue_id]
        else:
            legacy.findings = [
                edit.model_copy(
                    update={
                        "verification_status": "pending_review",
                        "origin_finding_id": edit.id,
                        "anchors": [],
                        "expected_correction": None,
                    }
                )
            ]
        db.add(
            WorkflowEventRecord(
                id=event_id,
                session_id=UUID(session),
                student_id=UUID(student),
                stage_before="second_draft",
                payload={"kind": "response"},
            )
        )
        db.flush()
        db.add(
            DiagnosisReportRecord(
                id=legacy.id,
                request_id=event_id,
                draft_id=draft_id,
                student_id=UUID(student),
                task_id=original.draft.task_id,
                draft_version=original.draft.version,
                status="partial",
                payload=legacy.model_dump(mode="json"),
            )
        )
    store = DiagnosisStore(sessions)
    _, _, _, prior = store.prepare(draft_id, UUID(student), final_review=True)
    recovered = next(f for f in prior.findings if f.issue_id == edit.issue_id)
    assert recovered == edit and recovered.expected_correction == "goes"
    assert store.report_for_request(event_id).findings == legacy.findings


def test_redraft_distinguishes_missing_coverage_pending_observations_and_optional_polish():
    syntax = finding("grammar", "subject_verb_agreement")
    content = finding("content", "unsupported_claim")
    note = finding("grammar", "preposition").model_copy(
        update={"explanation": "Another preposition sounds more natural."}
    )
    assert review([syntax, content])[0] == TeachingStage.GRAMMAR_REVISION
    assert review([syntax, content], grammar="failed")[0] == TeachingStage.CONTENT_EXPANSION
    for incomplete in [{"language": None}, {"content": "failed"}, {"grammar": "partial"}]:
        stage, reason = review([note], **incomplete)
        assert stage is None and "尚未完成" in reason
    pending = syntax.model_copy(
        update={"verification_status": "pending_review", "origin_finding_id": uuid4()}
    )
    stage, reason = review([note, pending])
    assert stage is None and "1 处语法疑点待核实" in reason and "重新诊断" in reason
    assert review([pending, content])[0] == TeachingStage.CONTENT_EXPANSION
    advisory = note.model_copy(update={"verification_status": "pending_review"})
    assert review([advisory])[0] == TeachingStage.FINAL_EVALUATION
    assert review_destination(None)[0] is None


@pytest.mark.parametrize("mode", ["guided", "independent"])
def test_queued_redraft_with_only_grammar_problem_returns_to_grammar_then_final(client, mode):  # noqa: F811
    student_id, session_id, headers = workspace(client, mode=mode)
    sessions = client.app.state.sessions
    queue = JobQueue(sessions, client.app.state.settings)
    base = f"/sessions/{session_id}"
    owner = {"student_id": student_id}

    def submit(text, version):
        response = client.post(
            f"{base}/submissions",
            headers=headers,
            json={
                **owner,
                "submission": {"kind": "response", "text": text, "based_on_version": version},
            },
        )
        assert response.status_code == 202, response.text
        claim = queue.claim()
        assert claim and str(claim[0]) == response.json()["job_id"]
        asyncio.run(execute_claim(client.app, claim))
        job = client.get(f"/analysis-jobs/{claim[0]}", headers=headers, params=owner).json()
        assert job["status"] in {"complete", "partial"}, job
        return job["result"]

    with sessions.begin() as db:
        db.get(TeachingSessionRecord, UUID(session_id)).stage = TeachingStage.FIRST_DRAFT
    initial = submit(
        "I shared my book with a new student during the lunch break. "
        "We spent a quiet afternoon talking about the characters together.",
        0,
    )
    with sessions.begin() as db:
        db.get(TeachingSessionRecord, UUID(session_id)).stage = TeachingStage.SECOND_DRAFT
    rewrite = (
        "She go to school every morning. Yesterday I gave her a library book at lunch. "
        "She smiled and invited me to read the next chapter together."
    )
    checked = submit(rewrite, initial["draft_version"])
    assert checked["stage"] == "grammar_revision" and not checked["completed"]
    assert checked["final_comparison"] is None and "语法" in checked["feedback"]
    saved = client.get(base, headers=headers, params=owner).json()
    assert saved["current_draft"] == rewrite and saved["stage"] == "grammar_revision"
    history = client.get(f"{base}/stages/grammar_revision", headers=headers, params=owner)
    assert history.status_code == 200, history.text
    snapshot = history.json()
    assert snapshot["event_id"] == checked["request_id"] and not snapshot["stage_passed"]
    assert snapshot["view"]["current_draft"] == rewrite
    assert (
        snapshot["view"]["redraft_review"]
        == saved["redraft_review"]
        == {
            "stage": "grammar_revision",
            "feedback": checked["feedback"],
        }
    )
    corrected = rewrite.replace("She go", "She goes")
    fixed = submit(corrected, checked["draft_version"])
    assert (
        fixed["stage"] == "final_evaluation" and fixed["draft_version"] > checked["draft_version"]
    )
    final = client.post(
        f"{base}/turn", headers=headers, json={**owner, "submission": {"kind": "finalize"}}
    )
    assert final.status_code == 200, final.text
    assert final.json()["completed"] and final.json()["draft_id"] == fixed["draft_id"]


def test_incomplete_language_check_can_retry_then_route_language_and_submit_text_only(client):  # noqa: F811
    class LanguageProvider(Provider):
        checked = False

        async def generate_structured(self, *, system_prompt, user_prompt, response_type):
            result = await super().generate_structured(
                system_prompt=system_prompt, user_prompt=user_prompt, response_type=response_type
            )
            if response_type is WorkerJudgement and "language_register" in system_prompt:
                for block in json.loads(user_prompt)["blocks"]:
                    if "red cooperation" in block["text"]:
                        if not self.checked:
                            return result.model_copy(update={"checked_block_ids": []})
                        result.findings.append(
                            CandidateFinding(
                                issue_type="language_clarity",
                                scope="expression",
                                quotes=["red cooperation"],
                                block_ids=[block["id"]],
                                explanation="请具体说明合作的方式。",
                            )
                        )
            return result

    provider = LanguageProvider()
    client.app.state.model_provider = provider
    student_id, session_id, headers = workspace(client)
    sessions = client.app.state.sessions

    def turn(**submission):
        response = client.post(
            f"/sessions/{session_id}/turn",
            headers=headers,
            json={"student_id": student_id, "submission": submission},
        )
        assert response.status_code == 200, response.text
        return response.json()

    with sessions.begin() as db:
        db.get(TeachingSessionRecord, UUID(session_id)).stage = TeachingStage.FIRST_DRAFT
    first = turn(
        kind="response",
        text=(
            "My friend borrowed my favourite storybook during our lunch break. "
            "We talked about its main character after the school bell rang."
        ),
        based_on_version=0,
    )
    with sessions.begin() as db:
        db.get(TeachingSessionRecord, UUID(session_id)).stage = TeachingStage.SECOND_DRAFT
    rewrite = (
        "I enjoyed the red cooperation at our school library. "
        "Two students helped me find storybooks for the new children in our class."
    )
    incomplete = turn(kind="response", text=rewrite, based_on_version=first["draft_version"])
    assert incomplete["stage"] == "second_draft" and not incomplete["stage_passed"]
    assert "语言表达" in incomplete["feedback"] and "尚未完成" in incomplete["feedback"]
    provider.checked = True
    retry = turn(kind="retry_analysis", based_on_version=incomplete["draft_version"])
    assert retry["draft_id"] == incomplete["draft_id"] and retry["stage"] == "language_refinement"
    view = client.get(
        f"/sessions/{session_id}", headers=headers, params={"student_id": student_id}
    ).json()
    assert [item["quote"] for item in view["language_suggestions"]] == ["red cooperation"]
    corrected = turn(
        kind="response",
        text=rewrite.replace("red cooperation", "teamwork"),
        based_on_version=retry["draft_version"],
    )
    assert corrected["stage"] == "final_evaluation" and not corrected["completed"]


def test_finalize_without_report_preserves_rewrite_for_a_same_version_retry(client, monkeypatch):  # noqa: F811
    student_id, session_id, headers = workspace(client)
    sessions = client.app.state.sessions
    base = f"/sessions/{session_id}"

    def turn(**submission):
        response = client.post(
            f"{base}/turn",
            headers=headers,
            json={"student_id": student_id, "submission": submission},
        )
        assert response.status_code == 200, response.text
        return response.json()

    with sessions.begin() as db:
        db.get(TeachingSessionRecord, UUID(session_id)).stage = TeachingStage.FIRST_DRAFT
    first = turn(
        kind="response",
        text=(
            "Yesterday my friend lent me a book at school. We enjoyed the ending and talked "
            "about the story together after class."
        ),
        based_on_version=0,
    )
    with sessions.begin() as db:
        db.get(TeachingSessionRecord, UUID(session_id)).stage = TeachingStage.SECOND_DRAFT
    rewrite = (
        "My classmate lent me her storybook yesterday. We sat together in the library "
        "and compared our favourite characters during the lunch break."
    )
    checked = turn(kind="response", text=rewrite, based_on_version=first["draft_version"])
    assert checked["stage"] == "final_evaluation"

    async def missing_report(*args, **kwargs):
        return None

    with monkeypatch.context() as patch:
        patch.setattr(DiagnosisWorkflow, "run", missing_report)
        held = turn(kind="finalize")
    assert held["stage"] == "second_draft" and not held["completed"] and not held["stage_passed"]
    assert held["report_id"] is None and held["final_comparison"] is None
    assert "报告尚未生成" in held["feedback"]
    view = client.get(base, headers=headers, params={"student_id": student_id}).json()
    assert (
        view["redraft_review"]["feedback"] == held["feedback"] and view["current_draft"] == rewrite
    )
    retry = turn(kind="retry_analysis", based_on_version=checked["draft_version"])
    assert retry["stage"] == "final_evaluation" and retry["report_id"]
    assert retry["draft_id"] == checked["draft_id"]
