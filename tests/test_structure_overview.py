import asyncio
import json
from types import SimpleNamespace
from uuid import UUID, uuid4

from app.domain.enums import TeachingMode, TeachingStage
from app.models import DraftRecord, TeachingSessionRecord
from app.tutor.model_gateway import ModelGateway
from app.tutor.structure_overview import StructureObservationBatch, analyze_structure_overview
from test_v038 import Provider, client, workspace  # noqa: F401


class StructureProvider(Provider):
    def __init__(self, invalid_first=False, always_invalid=False):
        super().__init__()
        self.structure_calls = 0
        self.invalid_first = invalid_first
        self.always_invalid = always_invalid

    async def generate_structured(self, *, system_prompt, user_prompt, response_type):
        if response_type is not StructureObservationBatch:
            return await super().generate_structured(
                system_prompt=system_prompt, user_prompt=user_prompt, response_type=response_type
            )
        self.structure_calls += 1
        data = json.loads(user_prompt)
        invalid = self.always_invalid or (self.invalid_first and self.structure_calls == 1)
        return StructureObservationBatch(
            observations=[
                {
                    "section": group["section"],
                    "paragraph_id": group["paragraphs"][0]["id"],
                    "evidence_quote": "invented evidence"
                    if invalid
                    else group["paragraphs"][0]["text"][:12],
                    "summary": "这一部分交代了具体情况。",
                    "diagnosis": "可以检查这一部分与全文主题的关系。",
                }
                for group in data["sections"]
            ]
        )


def sample_draft(text):
    return SimpleNamespace(id=uuid4(), student_id=uuid4(), task_id=uuid4(), version=1, content=text)


def test_structure_overview_grounds_all_sections_and_retries_invalid_evidence():
    draft = sample_draft("Opening text here.\n\nThe middle part follows.\n\nFinally it ends.")
    task = SimpleNamespace(prompt="Describe an event", genre="narrative")
    provider = StructureProvider(invalid_first=True)
    result = asyncio.run(
        analyze_structure_overview(draft, task, ModelGateway(provider, max_calls=3))
    )
    assert provider.structure_calls == 2
    assert [item.status for item in result.sections] == ["available", "available", "available"]
    assert all(item.summary and item.diagnosis for item in result.sections)
    assert "evidence_quote" not in result.model_dump_json()
    assert "Opening text here" not in result.model_dump_json()


def test_structure_overview_handles_short_and_unsupported_results_without_guessing():
    draft = sample_draft("One paragraph is here.")
    task = SimpleNamespace(prompt="Describe an event", genre="narrative")
    result = asyncio.run(
        analyze_structure_overview(
            draft, task, ModelGateway(StructureProvider(always_invalid=True), max_calls=3)
        )
    )
    assert [item.status for item in result.sections] == [
        "unavailable",
        "not_separate",
        "not_separate",
    ]
    assert all(item.summary is None for item in result.sections)


def test_large_structure_overview_splits_without_exceeding_the_call_budget():
    text = "Opening " + "a" * 2600 + ".\n\nMiddle " + "b" * 2600 + ".\n\nEnding " + "c" * 2600
    draft = sample_draft(text)
    task = SimpleNamespace(prompt="Describe an event", genre="narrative")
    provider = StructureProvider()
    result = asyncio.run(
        analyze_structure_overview(draft, task, ModelGateway(provider, max_calls=3))
    )
    assert provider.structure_calls == 3
    assert all(item.status == "available" for item in result.sections)


def test_structure_overview_endpoint_checks_owner_version_and_caches(client):  # noqa: F811
    provider = StructureProvider()
    client.app.state.model_provider = provider
    student, session_id, headers = workspace(client)
    _, other_session, other_headers = workspace(client)
    draft_id = uuid4()
    with client.app.state.sessions.begin() as db:
        session = db.get(TeachingSessionRecord, UUID(session_id))
        draft = DraftRecord(
            id=draft_id,
            student_id=UUID(student),
            task_id=session.task_id,
            version=1,
            content="Opening section.\n\nMiddle section.\n\nFinal section.",
        )
        db.add(draft)
        db.flush()
        session.current_draft_id = draft_id
        session.stage = TeachingStage.STRUCTURE_REVISION
    path = f"/sessions/{session_id}/structure-overview"
    payload = {"student_id": student, "draft_version": 1}
    assert client.post(path, json=payload).status_code == 401
    assert client.post(path, headers=other_headers, json=payload).status_code == 403
    assert (
        client.post(path, headers=headers, json={**payload, "draft_version": 2}).status_code == 409
    )
    response = client.post(path, headers=headers, json=payload)
    assert response.status_code == 200, response.text
    assert all(section["status"] == "available" for section in response.json()["sections"])
    assert client.post(path, headers=headers, json=payload).json() == response.json()
    assert provider.structure_calls == 1
    with client.app.state.sessions.begin() as db:
        db.get(TeachingSessionRecord, UUID(session_id)).mode = TeachingMode.INDEPENDENT
    assert client.post(path, headers=headers, json=payload).status_code == 409
    assert other_session != session_id


def test_structure_overview_rejects_an_answer_for_a_replaced_draft(client):  # noqa: F811
    student, session_id, headers = workspace(client)
    draft_id = uuid4()
    with client.app.state.sessions.begin() as db:
        session = db.get(TeachingSessionRecord, UUID(session_id))
        draft = DraftRecord(
            id=draft_id,
            student_id=UUID(student),
            task_id=session.task_id,
            version=1,
            content="Opening section.\n\nMiddle section.\n\nFinal section.",
        )
        db.add(draft)
        db.flush()
        session.current_draft_id = draft_id
        session.stage = TeachingStage.STRUCTURE_REVISION

    class ChangingProvider(StructureProvider):
        async def generate_structured(self, **kwargs):
            value = await super().generate_structured(**kwargs)
            with client.app.state.sessions.begin() as db:
                session = db.get(TeachingSessionRecord, UUID(session_id))
                updated = DraftRecord(
                    id=uuid4(),
                    student_id=UUID(student),
                    task_id=session.task_id,
                    version=2,
                    content="A newer saved version.",
                )
                db.add(updated)
                db.flush()
                session.current_draft_id = updated.id
            return value

    client.app.state.model_provider = ChangingProvider()
    response = client.post(
        f"/sessions/{session_id}/structure-overview",
        headers=headers,
        json={"student_id": student, "draft_version": 1},
    )
    assert response.status_code == 409
    assert not client.app.state.structure_overview_cache
