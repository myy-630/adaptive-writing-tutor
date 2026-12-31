import asyncio
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from app.domain.enums import TeachingStage
from app.models import DraftRecord, TeachingSessionRecord, WorkflowEventRecord
from app.tutor.jobs import JobQueue, execute_claim
from app.workflows.schemas import WorkflowResult
from test_v038 import client, workspace  # noqa: F401


@pytest.mark.parametrize("mode", ["guided", "independent"])
def test_second_draft_accepts_text_only_and_restores_the_submitted_rewrite(client, mode):  # noqa: F811
    student, session_id, headers = workspace(client, mode=mode)
    base = f"/sessions/{session_id}"
    first = (
        "I brought a book to our school library and shared a story with my friends. "
        "We enjoyed talking about it after class."
    )
    rewrite = (
        "Our school library was quiet until a new student asked to borrow my storybook. "
        "Reading together that afternoon helped us become friends."
    )

    def submit(text, version):
        response = client.post(
            f"{base}/turn",
            headers=headers,
            json={
                "student_id": student,
                "submission": {"kind": "response", "based_on_version": version, "text": text},
            },
        )
        assert response.status_code == 200, response.text
        return response.json()

    with client.app.state.sessions.begin() as db:
        db.get(TeachingSessionRecord, UUID(session_id)).stage = TeachingStage.FIRST_DRAFT
    initial = submit(first, 0)
    with client.app.state.sessions.begin() as db:
        db.get(TeachingSessionRecord, UUID(session_id)).stage = TeachingStage.SECOND_DRAFT
    same = submit(first, initial["draft_version"])
    assert not same["stage_passed"] and "与初稿相同" in same["feedback"]
    short = submit("One day at school.", same["draft_version"])
    assert not short["stage_passed"] and "至少写 20 个词" in short["feedback"]
    current = client.get(base, params={"student_id": student}, headers=headers).json()
    assert current["second_draft_feedback"] == short["feedback"]
    assert current["stage_submission"]["text"] == "One day at school."
    if mode == "independent":
        assert current["last_result"] is None
    result = submit(rewrite, short["draft_version"])
    assert result["stage_passed"] and result["stage"] == "final_evaluation"
    assert result["final_comparison"] is not None
    with client.app.state.sessions() as db:
        event = db.get(WorkflowEventRecord, UUID(result["request_id"]))
        assert event.stage_outcome["evidence"]["independent_revision"] is False
        assert db.get(DraftRecord, UUID(initial["draft_id"])).content == first
    history = client.get(
        f"{base}/stages/second_draft", params={"student_id": student}, headers=headers
    )
    assert history.status_code == 200, history.text
    assert history.json()["view"]["task"]["prompt"] == "Describe school"
    assert history.json()["view"]["stage_submission"]["text"] == rewrite
    assert history.json()["view"]["second_draft_feedback"] is None


def test_reopen_evaluated_rewrite_and_reassess_the_new_version(client):  # noqa: F811
    student, session_id, headers = workspace(client)
    base = f"/sessions/{session_id}"
    owner = {"student_id": student}
    first = (
        "Our class read a story at school. We talked about the characters and read our "
        "favourite parts to each other after class."
    )
    rewritten = (
        "When our teacher opened the library, my friend and I chose a funny book together. "
        "We read the story aloud during lunch."
    )
    edited = (
        "I lent my friend a library book on Monday. At lunch she read her favourite chapter "
        "to me and we both laughed."
    )

    def turn(**submission):
        res = client.post(f"{base}/turn", headers=headers, json={**owner, "submission": submission})
        assert res.status_code == 200, res.text
        return res.json()

    def history(stage):
        res = client.get(f"{base}/stages/{stage}", headers=headers, params=owner)
        assert res.status_code == 200, res.text
        return res.json()

    with client.app.state.sessions.begin() as db:
        db.get(TeachingSessionRecord, UUID(session_id)).stage = TeachingStage.FIRST_DRAFT
    initial = turn(kind="response", text=first, based_on_version=0)
    with client.app.state.sessions.begin() as db:
        db.get(TeachingSessionRecord, UUID(session_id)).stage = TeachingStage.SECOND_DRAFT
    rewrite = turn(kind="response", text=rewritten, based_on_version=initial["draft_version"])
    completed = turn(kind="finalize")
    assert completed["completed"] and completed["draft_id"] == rewrite["draft_id"]
    # Earlier records can have the output draft ID only in the workflow result.
    with client.app.state.sessions.begin() as db:
        db.get(WorkflowEventRecord, UUID(rewrite["request_id"])).context_snapshot = None
    saved = history("second_draft")
    assert saved["submission"]["text"] == rewritten
    res = client.post(
        f"{base}/activate-stage",
        headers=headers,
        json={
            **owner,
            "expected_stage": "final_evaluation",
            "draft_version": completed["draft_version"],
            "target_stage": "second_draft",
            "snapshot_event_id": saved["event_id"],
        },
    )
    assert res.status_code == 200, res.text
    live = client.get(base, headers=headers, params=owner).json()
    assert not live["completed"] and live["stage_submission"]["text"] == rewritten
    short = turn(kind="response", text="A short revision.", based_on_version=live["draft_version"])
    assert not short["stage_passed"]
    assert history("second_draft")["event_id"] == short["request_id"]
    queued = client.post(
        f"{base}/submissions",
        headers=headers,
        json={
            **owner,
            "submission": {
                "kind": "response",
                "text": edited,
                "based_on_version": short["draft_version"],
            },
        },
    )
    assert queued.status_code == 202, queued.text
    queue = JobQueue(client.app.state.sessions, client.app.state.settings)
    claim = queue.claim()
    assert claim and str(claim[0]) == queued.json()["job_id"]
    asyncio.run(execute_claim(client.app, claim))
    checked = client.get(f"/analysis-jobs/{claim[0]}", headers=headers, params=owner).json()
    assert checked["status"] == "complete"
    updated = checked["result"]
    assert updated["stage"] == "final_evaluation"
    assert updated["draft_version"] > rewrite["draft_version"]
    assert updated["draft_id"] != rewrite["draft_id"]
    pending = history("final_evaluation")
    assert pending["view"]["current_draft"] == edited and not pending["stage_passed"]
    final = turn(kind="finalize")
    assert final["completed"] and final["draft_id"] == updated["draft_id"]
    assert final["request_id"] != completed["request_id"]
    assert history("final_evaluation")["event_id"] == final["request_id"]
    assert history("second_draft")["submission"]["text"] == edited
    with client.app.state.sessions() as db:
        assert db.get(DraftRecord, UUID(initial["draft_id"])).content == first
        assert db.get(DraftRecord, UUID(rewrite["draft_id"])).content == rewritten
        assert db.get(DraftRecord, UUID(final["draft_id"])).content == edited


def test_read_and_reopen_visited_stages_without_losing_versions(client):  # noqa: F811
    student, session_id, headers = workspace(client)
    _, _, other_headers = workspace(client)
    stage_data = [
        ("grammar_revision", "structure_revision", "Grammar draft.", True),
        ("structure_revision", "content_expansion", "Structure draft.", True),
        ("content_expansion", "content_expansion", "Content draft.", False),
    ]
    event_ids, draft_ids = [], []
    with client.app.state.sessions.begin() as db:
        session = db.get(TeachingSessionRecord, UUID(session_id))
        for index, (stage, after, text, passed) in enumerate(stage_data, start=1):
            draft_id, event_id = uuid4(), uuid4()
            draft_ids.append(draft_id)
            event_ids.append(event_id)
            db.add(
                DraftRecord(
                    id=draft_id,
                    student_id=UUID(student),
                    task_id=session.task_id,
                    version=index,
                    content=text,
                )
            )
            db.flush()
            result = WorkflowResult(
                request_id=event_id,
                session_id=session.id,
                stage=after,
                mode=session.mode,
                stage_passed=passed,
                completed=False,
                feedback="saved",
                retries=0,
                draft_id=draft_id,
                draft_version=index,
            )
            db.add(
                WorkflowEventRecord(
                    id=event_id,
                    session_id=session.id,
                    student_id=UUID(student),
                    stage_before=stage,
                    completed=True,
                    applied=True,
                    payload={
                        "kind": "response",
                        "text": text,
                        "based_on_version": index - 1,
                        "content_plan": {
                            "viewpoint": "idea",
                            "reason": "reason",
                            "example": "example",
                            "detail": "detail",
                            "result_or_feeling": "happy",
                        },
                    },
                    result=result.model_dump(mode="json"),
                    context_snapshot={"draft_id": str(draft_id), "draft_version": index},
                    created_at=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=index),
                )
            )
        session.current_draft_id = draft_ids[-1]
        session.stage = TeachingStage.CONTENT_EXPANSION
    base = f"/sessions/{session_id}"
    params = {"student_id": student}
    live = client.get(base, headers=headers, params=params).json()
    assert live["stage"] == "content_expansion"
    assert live["stage_submission"]["content_plan"]["result_or_feeling"] == "happy"
    assert {"grammar_revision", "structure_revision", "content_expansion"} <= set(
        live["visited_stages"]
    )
    assert (
        client.get(
            f"{base}/stages/grammar_revision", headers=other_headers, params=params
        ).status_code
        == 403
    )
    assert (
        client.get(f"{base}/stages/language_refinement", headers=headers, params=params).status_code
        == 404
    )
    history = client.get(f"{base}/stages/grammar_revision", headers=headers, params=params)
    assert history.status_code == 200, history.text
    snapshot = history.json()
    assert snapshot["view"]["current_draft"] == "Grammar draft."
    assert snapshot["view"]["draft_version"] == 1
    assert snapshot["stage_passed"] is True
    assert snapshot["view"]["grammar_map"]
    assert (
        client.get(base, headers=headers, params=params).json()["current_draft"] == "Content draft."
    )
    activate = {
        "student_id": student,
        "expected_stage": "content_expansion",
        "draft_version": 3,
        "target_stage": "grammar_revision",
        "snapshot_event_id": str(event_ids[0]),
    }
    assert (
        client.post(
            f"{base}/activate-stage", headers=headers, json={**activate, "draft_version": 2}
        ).status_code
        == 409
    )
    response = client.post(f"{base}/activate-stage", headers=headers, json=activate)
    assert response.status_code == 200, response.text
    live = client.get(base, headers=headers, params=params).json()
    assert live["stage"] == "grammar_revision"
    assert live["current_draft"] == "Grammar draft."
    assert live["draft_version"] == 1
    later = client.get(f"{base}/stages/content_expansion", headers=headers, params=params).json()
    assert later["view"]["current_draft"] == "Content draft."
    assert later["submission"]["content_plan"]["result_or_feeling"] == "happy"
    activate = {
        "student_id": student,
        "expected_stage": "grammar_revision",
        "draft_version": 1,
        "target_stage": "content_expansion",
        "snapshot_event_id": str(event_ids[2]),
    }
    assert client.post(f"{base}/activate-stage", headers=headers, json=activate).status_code == 200
    assert (
        client.get(base, headers=headers, params=params).json()["current_draft"] == "Content draft."
    )
