import asyncio
import json
import os
from uuid import uuid4

import pytest
from app.agents.schemas import EvaluatorJudgement, TeachingText
from app.api.main import create_app
from app.core.config import Settings
from app.domain.enums import NodeKind
from app.services.grammar.analyzer import GrammarAnalyzer
from app.services.knowledge_graph.schemas import KnowledgeNode
from app.tutor.alignment import anchor, changed_sentences, snapshot, utf16_span
from app.tutor.diagnosis_graph import DiagnosisWorkflow
from app.tutor.schemas import ContentStep, GrammarJudgement, GuidanceReply, WorkerJudgement
from fastapi.testclient import TestClient


class RuleGraph:
    def link_error(self, code):
        return KnowledgeNode(
            id={
                "sva": "subject_verb_agreement",
                "tense_error": "tense",
                "article_error": "article",
            }.get(code, "simple_sentence"),
            label=code,
            kind=NodeKind.CONCEPT,
            description=code,
        )


class Provider:
    def __init__(self):
        self.calls = []

    async def generate_structured(self, *, system_prompt, user_prompt, response_type):
        data = json.loads(user_prompt)
        self.calls.append(response_type)
        if response_type in {ContentStep, WorkerJudgement, GrammarJudgement}:
            ids = list(
                dict.fromkeys(block.get("id", block.get("block_id")) for block in data["blocks"])
            )
            return response_type(
                **({"action": "finish"} if response_type is ContentStep else {}),
                findings=[],
                checked_block_ids=ids,
                **({"checked_language_block_ids": ids} if response_type is WorkerJudgement else {}),
                **(
                    {
                        "checked_sentence_ids": [
                            block["sentence_id"]
                            for block in data["blocks"]
                            if "sentence_id" in block
                        ]
                    }
                    if issubclass(response_type, WorkerJudgement)
                    else {}
                ),
                complete=True,
            )
        if response_type is GuidanceReply:
            return GuidanceReply(sentences=[{"text": "请观察标出句子中的动词，它和主语一致吗？"}])
        if response_type is TeachingText:
            return TeachingText(text="请想一想，题目要求你说明什么？")
        if response_type is EvaluatorJudgement:
            return EvaluatorJudgement(
                accurate_to_issue=True,
                scaffold_too_strong=False,
                scaffold_too_weak=False,
                actionable_next_step=True,
                stage_appropriate=True,
                ghostwriting=False,
                rationale="Test provider",
            )
        raise AssertionError(response_type)


def test_alignment_handles_nfc_utf16_and_ambiguous_quotes():
    draft, changes = snapshot(
        draft_id=uuid4(),
        student_id=uuid4(),
        task_id=uuid4(),
        version=1,
        text="😀 Cafe\u0301.\n\nShe go to school.",
    )
    assert draft.text == "😀 Café.\n\nShe go to school."
    located = anchor(draft, "go")
    assert located is not None
    start, end = utf16_span(draft, located)
    assert start == located.start + 2 and end == located.end + 2
    assert anchor(draft, "school") is not None
    assert changes.full_review
    repeated, _ = snapshot(
        draft_id=uuid4(),
        student_id=uuid4(),
        task_id=uuid4(),
        version=1,
        text="Same sentence.\n\nSame sentence.",
    )
    assert anchor(repeated, "Same sentence.") is None


def test_sentence_diff_includes_adjacent_boundaries():
    old = "One sentence. Two sentences. Three sentences. Four sentences."
    new = "One sentence. Changed sentence! Three sentences. Four sentences."
    selected = changed_sentences(new, old)
    assert [new[start:end] for start, end in selected] == [
        "One sentence.",
        "Changed sentence!",
        "Three sentences.",
    ]


@pytest.mark.parametrize("execution", ["parallel", "serial"])
def test_diagnostic_graph_validates_evidence_and_freezes_results(execution):
    from types import SimpleNamespace

    from app.tutor.essay_status import estimate_essay_status
    from app.tutor.schemas import TaskSpec
    from app.tutor.writing_rubric import CRITERIA, Rating

    student, task_id, draft_id, request_id = uuid4(), uuid4(), uuid4(), uuid4()
    draft, changes = snapshot(
        draft_id=draft_id,
        student_id=student,
        task_id=task_id,
        version=1,
        text="She go to school. I enjoy reading with my friends.",
    )

    class Store:
        saved = None
        branches = {}

        def report_for_request(self, request):
            return self.saved

        def prepare(self, *args, **kwargs):
            return draft, changes, None, None

        def task(self, value):
            return TaskSpec(id=task_id, prompt="Describe school", genre="narrative", grade=9)

        def branch(self, job):
            return self.branches.get(job)

        def save_branch(self, result):
            self.branches[result.job_id] = result
            return result

        def save_report(self, report, prior):
            self.saved = report
            return report

    class ScoringProvider(Provider):
        async def generate_structured(self, **kwargs):
            result = await super().generate_structured(**kwargs)
            prompt = kwargs["system_prompt"]
            for kind, targets in CRITERIA.items():
                if all(f"{code}: {desc}" in prompt for code, (_, _, desc) in targets.items()):
                    result.ratings = [
                        Rating(
                            code=code,
                            level=3 if kind == "language" and code == "register" else 4,
                            reason="与读者交流的语气还可以更自然。",
                            quote="I enjoy reading",
                        )
                        for code in targets
                    ]
            return result

    store, provider = Store(), ScoringProvider()
    workflow = DiagnosisWorkflow(store, provider, GrammarAnalyzer(RuleGraph()), execution=execution)
    report = asyncio.run(workflow.run(request_id, draft_id, student))
    assert report.status == "complete"
    assert {result.kind.value for result in report.results} == {
        "grammar",
        "content",
        "structure",
        "language",
    }
    assert report.findings[0].anchors[0].exact == "go"
    assert report.findings[0].knowledge_node_id == "subject_verb_agreement"
    status = estimate_essay_status(
        SimpleNamespace(draft_version=1, payload=report.model_dump(mode="json")), 1
    )
    assert {row.dimension: row.score for row in status.dimensions} == {
        "grammar": 80,
        "structure": 80,
        "content": 80,
        "language": 76,
    }
    calls = len(provider.calls)
    assert asyncio.run(workflow.run(request_id, draft_id, student)) == report
    assert len(provider.calls) == calls


@pytest.fixture
def client():
    database = os.getenv("DATABASE_URL", "")
    if not database.endswith("/awt_v038_test"):
        pytest.skip("requires the isolated awt_v038_test database")
    settings = Settings(
        database_url=database,
        background_worker_enabled=False,
        retrieval_cache_enabled=False,
        tutor_auth_required=True,
    )
    from app.db.session import create_database_engine, create_session_factory
    from app.services.knowledge_graph.seed import seed_canonical_graph

    engine = create_database_engine(settings)
    seed_canonical_graph(create_session_factory(engine))
    engine.dispose()
    with TestClient(create_app(settings, Provider())) as value:
        yield value


def workspace(client, *, mode="guided"):
    student, task, session = str(uuid4()), str(uuid4()), str(uuid4())
    response = client.post(
        "/students", json={"id": student, "grade": 9, "learning_goal": "Improve writing"}
    )
    assert response.status_code == 200, response.text
    token = response.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    assert (
        client.post(
            "/tasks",
            headers=headers,
            json={
                "id": task,
                "prompt": "Describe school",
                "genre": "narrative",
                "grade": 9,
                "required_points": ["event", "feeling"],
            },
        ).status_code
        == 200
    )
    response = client.post(
        "/sessions",
        headers=headers,
        json={"id": session, "student_id": student, "task_id": task, "mode": mode},
    )
    assert response.status_code == 200, response.text
    return student, session, headers


def test_retry_partial_grammar_preserves_draft_and_populates_workspace(client):
    from app.core.errors import DomainError
    from app.tutor.jobs import JobQueue, execute_claim

    class FlakyProvider(Provider):
        grammar_calls = 0

        async def generate_structured(self, *, system_prompt, user_prompt, response_type):
            if response_type is GrammarJudgement:
                self.grammar_calls += 1
                if self.grammar_calls <= 2:
                    raise DomainError("model_output_invalid", "Invalid structured output", 502)
            return await super().generate_structured(
                system_prompt=system_prompt, user_prompt=user_prompt, response_type=response_type
            )

    provider = FlakyProvider()
    client.app.state.model_provider = provider
    student, session, headers = workspace(client)
    for submission in [
        {"kind": "start"},
        {
            "kind": "response",
            "prompt_analysis": {
                "audience": "friends",
                "purpose": "describe",
                "genre": "narrative",
                "required_points": ["event", "feeling"],
                "tense": "past",
                "person": "first",
                "constraints": "stay on topic",
            },
        },
    ]:
        response = client.post(
            f"/sessions/{session}/turn",
            headers=headers,
            json={"student_id": student, "submission": submission},
        )
        assert response.status_code == 200, response.text

    draft = (
        "She go to school every morning. I enjoy reading books with my friends "
        "after class. We share ideas and discuss interesting stories together."
    )
    queue = JobQueue(client.app.state.sessions, client.app.state.settings)

    def enqueue(submission):
        response = client.post(
            f"/sessions/{session}/submissions",
            headers=headers,
            json={"student_id": student, "submission": submission},
        )
        assert response.status_code == 202, response.text
        claim = queue.claim()
        assert claim is not None
        asyncio.run(execute_claim(client.app, claim))
        return client.get(
            f"/analysis-jobs/{response.json()['job_id']}?student_id={student}", headers=headers
        ).json()

    first = enqueue({"kind": "response", "text": draft, "based_on_version": 0})
    assert first["status"] == "partial" and provider.grammar_calls == 2
    before = client.get(f"/sessions/{session}?student_id={student}", headers=headers).json()
    assert before["stage"] == "grammar_revision" and before["grammar_hints"] == []
    assert before["grammar_highlights"] == []

    stale = client.post(
        f"/sessions/{session}/submissions",
        headers=headers,
        json={
            "student_id": student,
            "submission": {"kind": "retry_analysis", "based_on_version": 0},
        },
    )
    assert stale.status_code == 409
    retried = enqueue({"kind": "retry_analysis", "based_on_version": 1})
    assert retried["status"] == "complete"
    after = client.get(f"/sessions/{session}?student_id={student}", headers=headers).json()
    assert after["stage"] == "grammar_revision"
    assert after["current_draft"] == draft and after["draft_version"] == 1
    assert after["grammar_hints"] and after["knowledge_paths"]
    assert after["grammar_highlights"]
    assert after["grammar_lesson"]["original_expression"] == "go"
    assert any(option["text"] == "goes" for option in after["grammar_lesson"]["options"])
    assert all("correction" not in item for item in after["grammar_highlights"])
    mindmap = {node["id"]: node for node in after["grammar_map"]}
    assert mindmap["subject_verb_agreement"]["parent_id"] == "verb"
    assert mindmap["verb"]["parent_id"] == "word_classes"
    assert mindmap["grammar"]["parent_id"] is None


def test_pending_grammar_issue_does_not_block_a_completed_revision(client):
    from uuid import UUID

    from app.domain.enums import TeachingStage
    from app.models import TeachingSessionRecord, WorkflowEventRecord
    from app.services.knowledge_graph.graph import GrammarKnowledgeGraph
    from app.services.student_state.manager import StudentStateManager
    from app.tutor.models import DiagnosisReportRecord
    from app.tutor.schemas import DiagnosisReport
    from app.workflows.stage_gate import StageGate
    from app.workflows.store import WorkflowStore
    from sqlalchemy import select

    student, session, headers = workspace(client)
    for submission in [
        {"kind": "start"},
        {
            "kind": "response",
            "prompt_analysis": {
                "audience": "friends",
                "purpose": "describe",
                "genre": "narrative",
                "required_points": ["event", "feeling"],
                "tense": "present",
                "person": "first",
                "constraints": "stay on topic",
            },
        },
        {
            "kind": "response",
            "based_on_version": 0,
            "text": (
                "She go to school every morning. I enjoy reading with friends after class. "
                "We share stories and learn new things together in the school library."
            ),
        },
    ]:
        response = client.post(
            f"/sessions/{session}/turn",
            headers=headers,
            json={"student_id": student, "submission": submission},
        )
        assert response.status_code == 200, response.text
    response = client.post(
        f"/sessions/{session}/turn",
        headers=headers,
        json={
            "student_id": student,
            "submission": {"kind": "retry_analysis", "based_on_version": 1},
        },
    )
    assert response.status_code == 200, response.text
    request_id = UUID(response.json()["request_id"])
    sessions = client.app.state.sessions
    settings = client.app.state.settings
    with sessions() as db:
        stored = db.scalar(
            select(DiagnosisReportRecord).where(DiagnosisReportRecord.request_id == request_id)
        )
        report = DiagnosisReport.model_validate(stored.payload)
    original = next(item for item in report.findings if item.kind == "grammar")
    pending = original.model_copy(update={"anchors": [], "verification_status": "pending_review"})
    report = report.model_copy(update={"findings": [pending], "status": "partial"})
    store = WorkflowStore(
        sessions,
        StudentStateManager(sessions, settings),
        StageGate(GrammarAnalyzer(GrammarKnowledgeGraph(sessions))),
    )

    def simulate_pass():
        with sessions.begin() as db:
            event = db.get(WorkflowEventRecord, request_id)
            event.stage_outcome = {
                **event.stage_outcome,
                "passed": True,
                "stage_after": "structure_revision",
                "evidence": {"outcome": "success"},
            }
            db.get(TeachingSessionRecord, UUID(session)).stage = TeachingStage.STRUCTURE_REVISION

    simulate_pass()
    outcome = store.enforce_report(request_id, report)
    assert outcome["stage"] == "structure_revision" and outcome["stage_passed"]
    assert "旧问题仍待核实" in outcome["feedback"]
    with sessions() as db:
        recorded = db.get(WorkflowEventRecord, request_id).stage_outcome["evidence"]
        assert recorded["outcome"] == "uncertain"

    simulate_pass()
    report.findings = [pending.model_copy(update={"anchors": original.anchors})]
    outcome = store.enforce_report(request_id, report)
    assert outcome["stage"] == "structure_revision" and outcome["stage_passed"]

    simulate_pass()
    report.findings = [original]
    outcome = store.enforce_report(request_id, report)
    assert outcome["stage"] == "grammar_revision" and not outcome["stage_passed"]

    simulate_pass()
    report.findings = [
        original.model_copy(
            update={
                "issue_type": "preposition",
                "explanation": "This expression is more idiomatic.",
            }
        )
    ]
    outcome = store.enforce_report(request_id, report)
    assert outcome["stage"] == "structure_revision" and outcome["stage_passed"]
    assert "表达建议" in outcome["feedback"]

    with sessions.begin() as db:
        event = db.get(WorkflowEventRecord, request_id)
        event.stage_before = "structure_revision"
        event.stage_outcome = {
            **event.stage_outcome,
            "passed": True,
            "stage_after": "content_expansion",
            "evidence": {"outcome": "success"},
        }
        db.get(TeachingSessionRecord, UUID(session)).stage = TeachingStage.CONTENT_EXPANSION
    report.findings = [pending.model_copy(update={"kind": "structure"})]
    outcome = store.enforce_report(request_id, report)
    assert outcome["stage"] == "content_expansion" and outcome["stage_passed"]
    assert "结构检查已完成" in outcome["feedback"]

    with sessions.begin() as db:
        event = db.get(WorkflowEventRecord, request_id)
        event.stage_before = "content_expansion"
        event.stage_outcome = {
            **event.stage_outcome,
            "passed": True,
            "stage_after": "language_refinement",
            "evidence": {"outcome": "success"},
        }
        db.get(TeachingSessionRecord, UUID(session)).stage = TeachingStage.LANGUAGE_REFINEMENT
    report.findings = [pending.model_copy(update={"kind": "content"})]
    outcome = store.enforce_report(request_id, report)
    assert outcome["stage"] == "language_refinement" and outcome["stage_passed"]
    assert "内容检查已完成" in outcome["feedback"]


def test_english_teaching_response_falls_back_to_chinese(client):
    from uuid import UUID

    from app.domain.enums import TeachingStage
    from app.models import TeachingSessionRecord
    from app.tutor.jobs import JobQueue, execute_claim
    from app.tutor.teaching import SAFE_PROMPT

    class EnglishTeachingProvider(Provider):
        async def generate_structured(self, *, system_prompt, user_prompt, response_type):
            value = await super().generate_structured(
                system_prompt=system_prompt, user_prompt=user_prompt, response_type=response_type
            )
            if response_type is GuidanceReply:
                value = GuidanceReply(sentences=[{"text": "Check the verb in your sentence."}])
            return value

    client.app.state.model_provider = EnglishTeachingProvider()
    student, session, headers = workspace(client)
    with client.app.state.sessions.begin() as db:
        db.get(TeachingSessionRecord, UUID(session)).stage = TeachingStage.FIRST_DRAFT
    response = client.post(
        f"/sessions/{session}/submissions",
        headers=headers,
        json={
            "student_id": student,
            "submission": {
                "kind": "response",
                "based_on_version": 0,
                "text": (
                    "She go to school every morning. I enjoy reading with my friends after "
                    "class. We share ideas and discuss many stories together."
                ),
            },
        },
    )
    assert response.status_code == 202, response.text
    queue = JobQueue(client.app.state.sessions, client.app.state.settings)
    asyncio.run(execute_claim(client.app, queue.claim()))
    result = queue.view(UUID(response.json()["job_id"]), UUID(student))["result"]
    assert result["teaching_status"] == "degraded" and result["teaching_text"] != SAFE_PROMPT
    assert "「go」" in result["teaching_text"] and not result["case_references"]


def test_structure_revision_submits_without_a_written_structure_plan(client):
    from uuid import UUID

    from app.domain.enums import TeachingStage
    from app.models import TeachingSessionRecord
    from app.tutor.jobs import JobQueue, execute_claim

    student, session, headers = workspace(client)
    with client.app.state.sessions.begin() as db:
        db.get(TeachingSessionRecord, UUID(session)).stage = TeachingStage.FIRST_DRAFT
    original = (
        "Our class visited the library after school. We read books together and shared ideas. "
        "Later, everyone discussed a favorite story and explained why it mattered."
    )
    response = client.post(
        f"/sessions/{session}/submissions",
        headers=headers,
        json={
            "student_id": student,
            "submission": {"kind": "response", "text": original, "based_on_version": 0},
        },
    )
    assert response.status_code == 202, response.text
    queue = JobQueue(client.app.state.sessions, client.app.state.settings)
    asyncio.run(execute_claim(client.app, queue.claim()))
    with client.app.state.sessions.begin() as db:
        db.get(TeachingSessionRecord, UUID(session)).stage = TeachingStage.STRUCTURE_REVISION
    revised = original + " We all went home feeling inspired."
    response = client.post(
        f"/sessions/{session}/submissions",
        headers=headers,
        json={
            "student_id": student,
            "submission": {"kind": "response", "text": revised, "based_on_version": 1},
        },
    )
    assert response.status_code == 202, response.text
    asyncio.run(execute_claim(client.app, queue.claim()))
    job = queue.view(UUID(response.json()["job_id"]), UUID(student))
    assert job["result"]["stage"] == "content_expansion"
    assert job["result"]["stage_passed"]


def test_authenticated_queue_runs_real_pipeline_and_rejects_stale_drafts(client):
    from app.tutor.jobs import JobQueue, execute_claim

    student, session, headers = workspace(client)
    for submission in [
        {"kind": "start"},
        {
            "kind": "response",
            "prompt_analysis": {
                "audience": "friends",
                "purpose": "describe",
                "genre": "narrative",
                "required_points": ["event", "feeling"],
                "tense": "past",
                "person": "first",
                "constraints": "stay on topic",
            },
        },
    ]:
        response = client.post(
            f"/sessions/{session}/turn",
            headers=headers,
            json={"student_id": student, "submission": submission},
        )
        assert response.status_code == 200, response.text
    request_id = str(uuid4())
    data = {
        "student_id": student,
        "submission": {
            "request_id": request_id,
            "kind": "response",
            "based_on_version": 0,
            "text": (
                "She go to school every morning. I enjoy reading books with my friends "
                "after class. We share ideas and discuss interesting stories together."
            ),
        },
    }
    response = client.post(f"/sessions/{session}/submissions", headers=headers, json=data)
    assert response.status_code == 202, response.text
    queue = JobQueue(client.app.state.sessions, client.app.state.settings)
    claim = queue.claim()
    assert claim is not None
    asyncio.run(execute_claim(client.app, claim))
    response = client.get(f"/analysis-jobs/{request_id}?student_id={student}", headers=headers)
    assert response.status_code == 200, response.text
    job = response.json()
    assert job["status"] == "complete", job
    assert job["result"]["draft_version"] == 1
    assert job["result"]["target_issue_id"] is not None
    assert (
        client.post(f"/sessions/{session}/submissions", headers=headers, json=data).json()["job_id"]
        == request_id
    )
    assert client.get(f"/analysis-jobs/{request_id}?student_id={student}").status_code == 401
    data["submission"]["request_id"] = str(uuid4())
    data["submission"]["text"] += " Another change."
    assert (
        client.post(f"/sessions/{session}/submissions", headers=headers, json=data).status_code
        == 409
    )


def test_unreviewed_or_hinted_evidence_cannot_change_knowledge(client):
    from datetime import UTC, datetime

    from app.domain.enums import EvidenceOutcome
    from app.domain.schemas import LearningEvidence
    from app.services.student_state.manager import StudentStateManager
    from app.tutor.exercise_bank import seed_pilot_items

    student, session, headers = workspace(client)
    seed_pilot_items(client.app.state.sessions)
    response = client.post(
        "/exercise-opportunities",
        headers=headers,
        json={"student_id": student, "session_id": session, "skill_id": "article_usage"},
    )
    assert response.status_code == 200 and response.json()["exercise"] is None
    manager = StudentStateManager(client.app.state.sessions, client.app.state.settings)
    manager.record_evidence(
        LearningEvidence(
            student_id=student,
            session_id=session,
            knowledge_node_id="simple_past",
            outcome=EvidenceOutcome.SUCCESS,
            hint_level=3,
            independent_revision=True,
            observed_at=datetime.now(UTC),
        )
    )
    assert manager.read_student_state(student).knowledge == []


def test_verified_opportunity_is_idempotent_and_retraction_replays_state(client):
    from uuid import UUID

    from app.models import KnowledgeStateRecord
    from app.services.student_state.manager import StudentStateManager
    from app.tutor.evidence import EvidenceService
    from app.tutor.models import EvidenceValidationRecord, ExerciseItemRecord
    from sqlalchemy import select

    student, session, headers = workspace(client)
    item_id = f"test:{uuid4()}"
    with client.app.state.sessions.begin() as db:
        db.add(
            ExerciseItemRecord(
                id=item_id,
                skill_id="simple_past",
                version="test-v1",
                prompt="Yesterday I __ home. Choose go or went.",
                accepted_answers=["went"],
                explanation="A past-time context requires the past form.",
                reviewed=True,
                reviewer="Synthetic test reviewer",
                diagnostic=True,
                difficulty="low",
            )
        )
    service = EvidenceService(client.app.state.sessions, client.app.state.settings)
    opportunity = service.offer(UUID(student), UUID(session), "simple_past")
    response = client.post(
        f"/exercise-opportunities/{opportunity['opportunity_id']}/answer",
        headers=headers,
        json={"student_id": student, "answer": "went"},
    )
    assert response.status_code == 200, response.text
    repeated = client.post(
        f"/exercise-opportunities/{opportunity['opportunity_id']}/answer",
        headers=headers,
        json={"student_id": student, "answer": "went"},
    )
    assert repeated.json()["replayed"]
    manager = StudentStateManager(client.app.state.sessions, client.app.state.settings)
    skill = manager.read_student_state(UUID(student)).knowledge[0]
    assert skill.evidence_count == 1
    assert skill.mastery == pytest.approx(0.2 * 0.9 / (0.2 * 0.9 + 0.8 * 0.2))
    assert not skill.path_mastered
    assert (
        client.post(
            f"/exercise-opportunities/{opportunity['opportunity_id']}/answer",
            headers=headers,
            json={"student_id": student, "answer": "go"},
        ).status_code
        == 409
    )
    with client.app.state.sessions() as db:
        receipt = db.scalar(
            select(EvidenceValidationRecord).where(
                EvidenceValidationRecord.opportunity_id == UUID(opportunity["opportunity_id"])
            )
        )
        evidence_id = receipt.evidence_id
    service.retract(evidence_id, "Synthetic test: grading source withdrawn")
    assert manager.read_student_state(UUID(student)).knowledge == []
    with client.app.state.sessions() as db:
        persisted = db.get(KnowledgeStateRecord, (UUID(student), "simple_past"))
        assert persisted.mastery == client.app.state.settings.bkt_initial_mastery
        assert persisted.evidence_count == 0


def test_cross_student_requests_and_forged_provenance_are_rejected(client):
    first, session, headers = workspace(client)
    second, _, other_headers = workspace(client)
    assert (
        client.get(f"/sessions/{session}?student_id={first}", headers=other_headers).status_code
        == 403
    )
    assert (
        client.get(f"/sessions/{session}?student_id={second}", headers=other_headers).status_code
        == 404
    )
    assert (
        client.post(
            "/students", json={"id": first, "grade": 9, "learning_goal": "Improve writing"}
        ).status_code
        == 401
    )
    assert (
        client.post(
            f"/exercise-opportunities/{uuid4()}/answer",
            headers=headers,
            json={"student_id": first, "answer": "went", "independence": True},
        ).status_code
        == 422
    )


def test_tool_total_deadline_classified_retry_and_trace_failure():
    from app.core.errors import DomainError
    from app.tutor.tool_runtime import BoundedToolRuntime, ReadTool, ToolContext, ToolInput

    context = ToolContext("content_review", uuid4(), uuid4(), uuid4(), uuid4(), 1)

    def broken_trace(value):
        raise RuntimeError("trace storage unavailable")

    runtime = BoundedToolRuntime(context, broken_trace)
    attempts = []

    async def transient_handler(args, context):
        attempts.append(1)
        if len(attempts) == 1:
            raise ConnectionError("temporary connection loss")
        return {"found": True}

    runtime.register(
        "lookup", ReadTool(frozenset({"content_review"}), ToolInput, transient_handler)
    )
    observed = asyncio.run(runtime.invoke("lookup", {}))
    assert observed.status == "ok" and len(attempts) == 2
    assert len(runtime.attempts) == 2

    async def permanent(args, context):
        attempts.append(1)
        raise DomainError("bad_version", "Wrong draft version", 409)

    runtime.register("permanent", ReadTool(frozenset({"content_review"}), ToolInput, permanent))
    before = len(attempts)
    assert asyncio.run(runtime.invoke("permanent", {})).status == "unavailable"
    assert len(attempts) == before + 1
    with pytest.raises(DomainError):
        asyncio.run(runtime.invoke("unregistered", {}))


def test_model_budget_and_current_evidence_are_not_silently_truncated():
    from app.core.errors import DomainError
    from app.tutor.model_gateway import ModelGateway

    provider = Provider()
    gateway = ModelGateway(provider)
    with pytest.raises(DomainError, match="budget"):
        asyncio.run(
            gateway.call(
                actor="content_review", system="x" * 8100, payload={}, response_type=ContentStep
            )
        )
    assert not provider.calls


def test_persisted_call_reservations_survive_new_gateway_instances(client):
    from uuid import UUID

    from app.core.errors import DomainError
    from app.models import WorkflowEventRecord
    from app.tutor.traces import ModelTraceRecorder

    student, session, _ = workspace(client)
    request_id = uuid4()
    with client.app.state.sessions.begin() as db:
        db.add(
            WorkflowEventRecord(
                id=request_id,
                session_id=UUID(session),
                student_id=UUID(student),
                payload={"kind": "start"},
                stage_before="prompt_analysis",
            )
        )
    recorder = ModelTraceRecorder(client.app.state.sessions, request_id)
    recorder.reserve("structure", 1)
    with pytest.raises(DomainError, match="Persisted"):
        ModelTraceRecorder(client.app.state.sessions, request_id).reserve("structure", 1)


def test_retention_keeps_minimal_preference_provenance_and_deletion_is_scoped(client):
    from datetime import UTC, datetime, timedelta
    from uuid import UUID

    from app.models import StudentRecord, TeachingSessionRecord, WorkflowEventRecord
    from app.tutor.memory import MemoryStore
    from app.tutor.models import StudentPreferenceRecord, TeachingTurnRecord
    from sqlalchemy import select

    student, session, headers = workspace(client)
    other, other_session, other_headers = workspace(client)
    assert (
        client.post(
            f"/sessions/{session}/turn",
            headers=headers,
            json={"student_id": student, "submission": {"kind": "start"}},
        ).status_code
        == 200
    )
    request_id = uuid4()
    with client.app.state.sessions.begin() as db:
        db.add(
            WorkflowEventRecord(
                id=request_id,
                student_id=UUID(student),
                session_id=UUID(session),
                payload={"kind": "start"},
                stage_before="prompt_analysis",
            )
        )
    memory = MemoryStore(client.app.state.sessions)
    memory.append(
        student_id=UUID(student),
        session_id=UUID(session),
        request_id=request_id,
        role="student",
        content="以后请先给我中文提示",
    )
    memory.append(
        student_id=UUID(student),
        session_id=UUID(session),
        request_id=request_id,
        role="teaching",
        content="Please check the subject.",
    )
    memory.update_note(UUID(student), UUID(session), None, freeze=True)
    with client.app.state.sessions.begin() as db:
        db.get(TeachingSessionRecord, UUID(session)).completed_at = datetime.now(UTC) - timedelta(
            days=91
        )
    assert memory.expire_conversations() >= 2
    with client.app.state.sessions() as db:
        assert (
            db.scalar(
                select(TeachingTurnRecord).where(TeachingTurnRecord.student_id == UUID(student))
            )
            is None
        )
        preference = db.scalar(
            select(StudentPreferenceRecord).where(
                StudentPreferenceRecord.student_id == UUID(student)
            )
        )
        assert preference.exact_quote == "以后请先给我中文提示"
    assert client.delete(f"/students/{student}", headers=other_headers).status_code == 403
    deleted = client.delete(f"/students/{student}", headers=headers)
    assert deleted.status_code == 200, deleted.text
    with client.app.state.sessions() as db:
        assert db.get(StudentRecord, UUID(student)) is None
        assert db.get(StudentRecord, UUID(other)) is not None
        assert (
            db.scalar(
                select(StudentPreferenceRecord).where(
                    StudentPreferenceRecord.student_id == UUID(student)
                )
            )
            is None
        )
    assert (
        client.get(
            f"/sessions/{other_session}?student_id={other}", headers=other_headers
        ).status_code
        == 200
    )


def test_queue_lease_reclaims_expired_work_and_rejects_stale_completion(client):
    from datetime import UTC, datetime, timedelta
    from uuid import UUID

    from app.tutor.api import workflow_store
    from app.tutor.jobs import JobQueue
    from app.tutor.models import AnalysisJobRecord
    from app.workflows.schemas import WorkflowSubmission

    student, session, _ = workspace(client)
    # Exercise the durable queue independently of HTTP processing/model quality.
    from types import SimpleNamespace

    request = SimpleNamespace(app=client.app)
    submission = WorkflowSubmission(kind="start")
    queue = JobQueue(client.app.state.sessions, client.app.state.settings)
    queue.enqueue(UUID(session), UUID(student), submission, workflow_store(request))
    claim = queue.claim()
    assert claim is not None and claim[0] == submission.request_id
    job_id, old_token = claim
    with client.app.state.sessions.begin() as db:
        db.get(AnalysisJobRecord, job_id).lease_until = datetime.now(UTC) - timedelta(seconds=1)
    new_job_id, token = queue.claim()
    assert new_job_id == job_id and old_token != token
    queue.finish(job_id, old_token, result={"feedback": "stale"})
    assert queue.view(job_id, UUID(student))["result"] is None
    queue.finish(job_id, token, result={"feedback": "current", "report_status": "complete"})
    assert queue.view(job_id, UUID(student))["result"]["feedback"] == "current"


def test_expired_lease_preserves_active_worker_even_on_final_attempt(client):
    from datetime import UTC, datetime, timedelta
    from types import SimpleNamespace
    from uuid import UUID

    from app.tutor.api import workflow_store
    from app.tutor.jobs import JobQueue
    from app.tutor.models import AnalysisJobRecord
    from app.workflows.schemas import WorkflowSubmission

    student, session, _ = workspace(client)
    sessions = client.app.state.sessions
    settings = client.app.state.settings.model_copy(update={"job_max_attempts": 1})
    queue = JobQueue(sessions, settings)
    store = workflow_store(SimpleNamespace(app=client.app))
    submission = WorkflowSubmission(kind="start")
    queue.enqueue(UUID(session), UUID(student), submission, store)
    job_id, token = queue.claim()

    def expire():
        with sessions.begin() as db:
            db.get(AnalysisJobRecord, job_id).lease_until = datetime.now(UTC) - timedelta(hours=1)

    expire()
    assert queue.claim((job_id,)) is None  # The same event loop knows this task is alive.
    with store.run_lock(job_id):
        assert queue.claim() is None  # Another worker checks its real PostgreSQL execution lock.
        assert queue.heartbeat(job_id, token)
        assert queue.view(job_id, UUID(student))["status"] == "running"

    expire()
    # Once the worker is genuinely gone, the normal execution allowance still applies.
    assert queue.claim() is None
    assert queue.view(job_id, UUID(student))["error_code"] == "lease_retry_budget_exhausted"


def test_workflow_lock_contention_requeues_without_spending_analysis_attempt(client):
    from datetime import UTC, datetime, timedelta
    from types import SimpleNamespace
    from uuid import UUID

    from app.tutor.api import workflow_store
    from app.tutor.jobs import JobQueue, execute_claim
    from app.tutor.models import AnalysisJobRecord
    from app.workflows.schemas import WorkflowSubmission

    student, session, _ = workspace(client)
    sessions = client.app.state.sessions
    queue = JobQueue(sessions, client.app.state.settings)
    store = workflow_store(SimpleNamespace(app=client.app))
    submission = WorkflowSubmission(kind="start")
    queue.enqueue(UUID(session), UUID(student), submission, store)
    job_id, token = queue.claim()
    with store.task_lock(UUID(session), UUID(student)):
        asyncio.run(execute_claim(client.app, (job_id, token)))
    assert queue.view(job_id, UUID(student))["status"] == "queued"
    assert queue.claim() is None
    with sessions.begin() as db:
        job = db.get(AnalysisJobRecord, job_id)
        assert job.attempts == 0 and job.lease_token is None
        job.lease_until = datetime.now(UTC) - timedelta(seconds=1)
    asyncio.run(execute_claim(client.app, queue.claim()))
    finished = queue.view(job_id, UUID(student))
    assert finished["status"] == "complete" and finished["error_code"] is None
    with sessions() as db:
        assert db.get(AnalysisJobRecord, job_id).attempts == 1


def test_mastery_requires_diverse_independent_success_and_replay_is_stable(client):
    from uuid import UUID

    from app.domain.enums import TeachingMode, TeachingStage
    from app.models import KnowledgeStateRecord, TeachingSessionRecord, WritingTaskRecord
    from app.tutor.evidence import EvidenceService
    from app.tutor.models import ExerciseItemRecord

    student, session, _ = workspace(client)
    service = EvidenceService(client.app.state.sessions, client.app.state.settings)
    # Allocate unique test-only reviewed items; the shipping pilot bank stays unreviewed.
    with client.app.state.sessions.begin() as db:
        for index in range(7):
            db.add(
                ExerciseItemRecord(
                    id=f"!test:{student}:{index}",
                    skill_id="sentence_boundary",
                    version="synthetic-v1",
                    prompt="Choose the valid sentence boundary: A or B.",
                    accepted_answers=["A"],
                    explanation="Synthetic grading fixture.",
                    reviewed=True,
                    reviewer="Synthetic test reviewer",
                    diagnostic=True,
                    difficulty="low",
                )
            )
        task_id, second_session = uuid4(), uuid4()
        db.add(
            WritingTaskRecord(
                id=task_id, prompt="Another synthetic task", genre="narrative", grade=9
            )
        )
        db.flush()
        db.add(
            TeachingSessionRecord(
                id=second_session,
                student_id=UUID(student),
                task_id=task_id,
                stage=TeachingStage.GRAMMAR_REVISION,
                mode=TeachingMode.GUIDED,
            )
        )

    def answer(session_id, value):
        exercise = service.offer(UUID(student), session_id, "sentence_boundary")
        service.answer(UUID(student), UUID(exercise["opportunity_id"]), value)
        with client.app.state.sessions() as db:
            return db.get(KnowledgeStateRecord, (UUID(student), "sentence_boundary")).path_mastered

    assert not answer(UUID(session), "A")
    assert not answer(UUID(session), "A")
    assert answer(second_session, "A")
    assert answer(second_session, "B")  # One failure retains mastery above the exit threshold.
    assert not answer(second_session, "B")
    assert not answer(UUID(session), "A")
    assert answer(second_session, "A")


def test_absence_requires_reviewed_task_and_contradiction_requires_two_quotes():
    from app.tutor.diagnostics import candidate_finding
    from app.tutor.schemas import CandidateFinding, DiagnosisTask, RequiredPoint, TaskSpec

    student, task_id, draft_id = uuid4(), uuid4(), uuid4()
    draft, _ = snapshot(
        draft_id=draft_id,
        student_id=student,
        task_id=task_id,
        version=1,
        text="The trip was enjoyable.",
    )
    spec = TaskSpec(
        id=task_id,
        prompt="Describe a trip and its location",
        genre="narrative",
        grade=9,
        required_points=[RequiredPoint(id="location", description="Location")],
    )
    task = DiagnosisTask(
        job_id="synthetic-content",
        request_id=uuid4(),
        kind="content",
        draft=draft,
        task=spec,
        analyzed_block_ids=[block.id for block in draft.blocks],
    )
    missing = CandidateFinding(
        issue_type="missing_required_point",
        scope="whole_draft",
        required_point_id="location",
        explanation="A required location has not been supplied.",
    )
    assert candidate_finding(task, missing).verification_status == "pending_review"
    approved = task.model_copy(update={"task": spec.model_copy(update={"teacher_reviewed": True})})
    assert candidate_finding(approved, missing).verification_status == "verified"
    unsupported = CandidateFinding(
        issue_type="contradictory_claims",
        scope="paragraph",
        quotes=["The trip was enjoyable."],
        explanation="Synthetic invalid one-sided contradiction.",
    )
    assert candidate_finding(approved, unsupported).verification_status == "pending_review"
    forged = unsupported.model_copy(
        update={"issue_type": "unsupported_claim", "quotes": ["Invented quote"]}
    )
    assert candidate_finding(approved, forged).verification_status == "pending_review"


@pytest.mark.parametrize("reject_teaching", [False, True])
def test_partial_non_target_branch_and_exhausted_evaluation_remain_safe(client, reject_teaching):
    from uuid import UUID

    from app.core.errors import DomainError
    from app.domain.enums import TeachingStage
    from app.models import TeachingSessionRecord
    from app.tutor.jobs import JobQueue, execute_claim
    from app.tutor.teaching import SAFE_PROMPT

    class FailureProvider(Provider):
        async def generate_structured(self, *, system_prompt, user_prompt, response_type):
            if response_type is ContentStep:
                raise DomainError("model_generation_failed", "Injected content timeout", 503)
            value = await super().generate_structured(
                system_prompt=system_prompt, user_prompt=user_prompt, response_type=response_type
            )
            if reject_teaching and response_type is EvaluatorJudgement:
                value = value.model_copy(update={"ghostwriting": True})
            return value

    client.app.state.model_provider = FailureProvider()
    student, session, headers = workspace(client)
    with client.app.state.sessions.begin() as db:
        db.get(TeachingSessionRecord, UUID(session)).stage = TeachingStage.FIRST_DRAFT
    response = client.post(
        f"/sessions/{session}/submissions",
        headers=headers,
        json={
            "student_id": student,
            "submission": {
                "kind": "response",
                "based_on_version": 0,
                "text": (
                    "She go to school every morning. I enjoy studying with my friends "
                    "after school. We discuss interesting books "
                    "and share ideas with our classmates."
                ),
            },
        },
    )
    assert response.status_code == 202, response.text
    queue = JobQueue(client.app.state.sessions, client.app.state.settings)
    claim = queue.claim()
    asyncio.run(execute_claim(client.app, claim))
    job = queue.view(UUID(response.json()["job_id"]), UUID(student))
    assert job["status"] == "partial"
    result = job["result"]
    assert result["report_status"] == "partial" and not result["blocked"]
    if reject_teaching:
        assert result["teaching_text"] == SAFE_PROMPT
        assert result["teaching_status"] == "degraded" and result["hint_level"] == 0
        assert result["retries"] == 2
    else:
        assert result["target_issue_id"] is not None and result["teaching_text"] != SAFE_PROMPT
    report = client.get(
        f"/diagnosis-reports/{result['report_id']}?student_id={student}", headers=headers
    ).json()
    assert {branch["kind"]: branch["status"] for branch in report["branches"]} == {
        "grammar": "complete",
        "content": "failed",
        "structure": "complete",
        "language": "complete",
    }
    if reject_teaching:
        assert all(not issue["anchors"] for issue in report["issues"])


@pytest.mark.parametrize("accepted", [True, False])
def test_only_final_accepted_case_references_survive_reload_and_stage_history(
    client, monkeypatch, accepted
):
    from uuid import UUID

    from app.agents.evaluator import PedagogyEvaluator
    from app.agents.schemas import TeachingTurn
    from app.domain.enums import EvaluationVerdict, TeachingStage
    from app.models import TeachingSessionRecord, WorkflowEventRecord
    from app.tutor.schemas import LeafCaseReference
    from app.tutor.teaching import TutorTeachingService

    quote = "先找出发出动作的主语，再检查动词的形式。"
    reference = LeafCaseReference(
        case_id=uuid4(),
        source_row_id="leaf:test:5",
        corpus_version="fixture",
        teaching_quote=quote,
        feedback_strategy="对照主语确认谓语形式。",
        review_status="research_preview",
    )

    async def generate(self, request):
        return TeachingTurn(
            session_id=request.session_id,
            stage=request.plan.stage,
            mode=request.plan.mode,
            action=request.decision.action,
            target_knowledge_node_id=request.decision.target_knowledge_node_id,
            target_issue_id=request.plan.target_issue_id,
            draft_version=request.plan.draft_version,
            text=f"请检查标记的句子。{quote}",
            used_case_ids=[reference.case_id],
            case_references=[reference],
        )

    async def evaluate(self, request, turn):
        verdict = EvaluationVerdict.PASS if accepted else EvaluationVerdict.BLOCK
        return self._result(request, verdict, [] if accepted else ["wrong_issue"], None)

    monkeypatch.setattr(TutorTeachingService, "generate", generate)
    monkeypatch.setattr(PedagogyEvaluator, "evaluate", evaluate)
    student, session, headers = workspace(client)
    with client.app.state.sessions.begin() as db:
        db.get(TeachingSessionRecord, UUID(session)).stage = TeachingStage.FIRST_DRAFT

    request_id = uuid4()
    body = {
        "student_id": student,
        "submission": {
            "request_id": str(request_id),
            "kind": "response",
            "based_on_version": 0,
            "text": (
                "She go to school every morning. After class we spend time together, "
                "discuss our favourite books and write short stories for each other."
            ),
        },
    }
    url = f"/sessions/{session}"
    result = client.post(f"{url}/turn", json=body, headers=headers)
    assert result.status_code == 200, result.text
    expected = [reference.model_dump(mode="json")] if accepted else []
    assert result.json()["case_references"] == expected
    assert (quote in result.json()["teaching_text"]) == accepted
    with client.app.state.sessions() as db:
        assert db.get(WorkflowEventRecord, request_id).result["case_references"] == expected
    replay = client.post(f"{url}/turn", json=body, headers=headers)
    assert replay.json()["case_references"] == expected
    for path in [url, f"{url}/stages/grammar_revision"]:
        view = client.get(path, params={"student_id": student}, headers=headers).json()
        assert view.get("view", view)["last_result"]["case_references"] == expected


def test_explicit_independent_session_is_preserved_and_scores_need_comparable_context(client):
    from uuid import UUID

    from app.models import TeachingSessionRecord, WritingTaskRecord
    from app.tutor.models import EvidenceValidationRecord
    from sqlalchemy import select

    student, session, headers = workspace(client, mode="independent")
    with client.app.state.sessions.begin() as db:
        row = db.get(TeachingSessionRecord, UUID(session))
        task = db.get(WritingTaskRecord, row.task_id)
        task.task_spec = {
            "teacher_reviewed": True,
            "reviewer": "Synthetic test reviewer",
            "rubric_version": "observable-writing-v1",
        }
    start = client.post(
        f"/sessions/{session}/turn",
        headers=headers,
        json={"student_id": student, "submission": {"kind": "start"}},
    )
    assert start.status_code == 200 and start.json()["mode"] == "independent"
    assert start.json()["teaching_text"] is None
    response = client.post(
        f"/sessions/{session}/turn",
        headers=headers,
        json={
            "student_id": student,
            "submission": {
                "kind": "response",
                "based_on_version": 0,
                "text": (
                    "I plan a narrative for my friends about an event at school, "
                    "and I will explain my feeling with an example."
                ),
            },
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["mode"] == "independent" and response.json()["teaching_text"] is None
    text = (
        "My friends enjoy studying at school. We discuss books after classes and "
        "share ideas about our favorite stories with our classmates every week."
    )
    for version in (0, 1):
        response = client.post(
            f"/sessions/{session}/turn",
            headers=headers,
            json={
                "student_id": student,
                "submission": {"kind": "response", "based_on_version": version, "text": text},
            },
        )
        assert response.status_code == 200, response.text
        assert response.json()["mode"] == "independent"
    state = client.get(f"/students/{student}/state", headers=headers).json()
    score = next(value for value in state["abilities"] if value["dimension"] == "grammar")
    assert score["evidence_count"] == 1
    with client.app.state.sessions() as db:
        receipt = db.scalar(
            select(EvidenceValidationRecord).where(
                EvidenceValidationRecord.student_id == UUID(student),
                EvidenceValidationRecord.target == "ability:grammar",
            )
        )
        assert receipt.payload["rubric_context"]["genre"] == "narrative"
    task_id = str(uuid4())
    client.post(
        "/tasks",
        headers=headers,
        json={"id": task_id, "prompt": "An argument", "genre": "argumentative", "grade": 9},
    )
    new_session = client.post(
        "/sessions",
        headers=headers,
        json={"id": str(uuid4()), "student_id": student, "task_id": task_id, "mode": "independent"},
    )
    assert new_session.status_code == 200, new_session.text
    state = client.get(f"/students/{student}/state", headers=headers).json()
    assert all(value["evidence_count"] == 0 for value in state["abilities"])


def test_deleted_evidence_stays_pending_until_replacement_is_explicitly_validated():
    from app.tutor.schemas import TaskSpec

    student, task_id = uuid4(), uuid4()
    first, first_changes = snapshot(
        draft_id=uuid4(), student_id=student, task_id=task_id, version=1, text="She go to school."
    )
    second, second_changes = snapshot(
        draft_id=uuid4(),
        student_id=student,
        task_id=task_id,
        version=2,
        text="My friends enjoy reading interesting books.",
        previous=first,
    )

    class Store:
        def __init__(self):
            self.current = 0
            self.reports = {}
            self.branches = {}
            self.prior = None

        def report_for_request(self, request_id):
            return self.reports.get(request_id)

        def prepare(self, *args, **kwargs):
            return (
                (first, first_changes, None, None)
                if self.current == 0
                else (second, second_changes, first, self.prior)
            )

        def task(self, _):
            return TaskSpec(id=task_id, prompt="Describe school", genre="narrative", grade=9)

        def branch(self, job_id):
            return self.branches.get(job_id)

        def save_branch(self, value):
            self.branches[value.job_id] = value
            return value

        def save_report(self, report, prior):
            self.reports[report.request_id] = report
            self.prior = report
            return report

    store = Store()
    workflow = DiagnosisWorkflow(store, Provider(), GrammarAnalyzer(RuleGraph()))
    before = asyncio.run(workflow.run(uuid4(), first.id, student))
    assert before.status == "complete" and before.findings
    store.current = 1
    after = asyncio.run(workflow.run(uuid4(), second.id, student))
    assert after.status == "partial"
    pending = next(
        value for value in after.findings if value.issue_id == before.findings[0].issue_id
    )
    assert pending.verification_status == "pending_review" and pending.anchors == []
    assert not any(value.resolved_issue_ids for value in after.results)
