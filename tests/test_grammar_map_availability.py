from uuid import UUID

from app.domain.enums import TeachingMode, TeachingStage
from app.models import TeachingSessionRecord
from test_v038 import client, workspace  # noqa: F401


def test_grammar_map_is_available_without_a_current_target(client):  # noqa: F811
    student, session_id, headers = workspace(client)
    with client.app.state.sessions.begin() as db:
        db.get(TeachingSessionRecord, UUID(session_id)).stage = TeachingStage.GRAMMAR_REVISION
    path = f"/sessions/{session_id}"
    response = client.get(path, headers=headers, params={"student_id": student})
    assert response.status_code == 200, response.text
    view = response.json()
    assert view["knowledge_paths"] == []
    assert any(node["label"] == "语法" for node in view["grammar_map"])
    assert any(node["label"] == "介词" for node in view["grammar_map"])
    with client.app.state.sessions.begin() as db:
        db.get(TeachingSessionRecord, UUID(session_id)).mode = TeachingMode.INDEPENDENT
    view = client.get(path, headers=headers, params={"student_id": student}).json()
    assert view["grammar_map"] == []
