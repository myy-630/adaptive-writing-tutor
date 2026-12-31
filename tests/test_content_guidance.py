from uuid import UUID, uuid4

from app.domain.enums import TeachingStage
from app.models import DraftRecord, TeachingSessionRecord, WorkflowEventRecord
from app.tutor.models import DiagnosisReportRecord
from app.workflows.schemas import WorkflowResult
from test_v038 import client, workspace  # noqa: F401


def test_pending_content_suggestions_are_visible_and_saved_work_can_continue(client):  # noqa: F811
    student, session_id, headers = workspace(client)
    _, _, other_headers = workspace(client)
    event_id, draft_id = uuid4(), uuid4()
    essay = "A saved essay with a sharing experience."
    plan = {
        "viewpoint": "sharing",
        "reason": "friendship",
        "example": "a book",
        "detail": "we talked",
        "result_or_feeling": "happy",
    }
    with client.app.state.sessions.begin() as db:
        session = db.get(TeachingSessionRecord, UUID(session_id))
        draft = DraftRecord(
            id=draft_id, student_id=UUID(student), task_id=session.task_id, version=2, content=essay
        )
        db.add(draft)
        db.flush()
        session.stage = TeachingStage.CONTENT_EXPANSION
        session.current_draft_id = draft_id
        message = "当前版本仍有需要检查的问题，请查看对应提示。"
        old_result = WorkflowResult(
            request_id=event_id,
            session_id=session.id,
            stage=session.stage,
            mode=session.mode,
            stage_passed=False,
            completed=False,
            feedback=message,
            retries=0,
            draft_id=draft_id,
            draft_version=2,
        )
        db.add(
            WorkflowEventRecord(
                id=event_id,
                session_id=session.id,
                student_id=UUID(student),
                payload={
                    "kind": "response",
                    "based_on_version": 1,
                    "text": essay,
                    "content_plan": plan,
                },
                stage_before="content_expansion",
                applied=True,
                completed=True,
                context_snapshot={"draft_id": str(draft_id), "draft_version": 2},
                stage_outcome={"passed": False, "stage_after": "content_expansion"},
                result=old_result.model_dump(mode="json"),
            )
        )
        db.flush()
        db.add(
            DiagnosisReportRecord(
                request_id=event_id,
                draft_id=draft_id,
                student_id=UUID(student),
                task_id=session.task_id,
                draft_version=2,
                status="partial",
                payload={
                    "results": [{"kind": "content", "status": "complete"}],
                    "findings": [
                        {
                            "id": "one",
                            "kind": "content",
                            "issue_type": "off_topic",
                            "verification_status": "pending_review",
                            "anchors": [],
                        }
                    ],
                },
            )
        )
    path = f"/sessions/{session_id}"
    view = client.get(path, headers=headers, params={"student_id": student}).json()
    assert view["can_continue_content"] is True
    assert view["content_suggestions"][0]["pending"] is True
    assert view["content_suggestions"][0]["quote"] is None
    assert "自行判断" in view["last_result"]["feedback"]
    request_id = str(uuid4())
    payload = {"student_id": student, "draft_version": 2, "request_id": request_id}
    assert (
        client.post(f"{path}/continue-content", headers=other_headers, json=payload).status_code
        == 403
    )
    assert (
        client.post(
            f"{path}/continue-content", headers=headers, json={**payload, "draft_version": 1}
        ).status_code
        == 409
    )
    response = client.post(f"{path}/continue-content", headers=headers, json=payload)
    assert response.status_code == 200, response.text
    assert response.json()["stage"] == "language_refinement"
    assert (
        client.post(f"{path}/continue-content", headers=headers, json=payload).json()
        == response.json()
    )
    final = client.get(path, headers=headers, params={"student_id": student}).json()
    assert final["current_draft"] == essay
    assert final["draft_version"] == 2
    assert final["can_continue_content"] is False
