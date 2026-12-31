import asyncio
from time import monotonic
from uuid import UUID

from fastapi import APIRouter, Request
from pydantic import Field
from sqlalchemy import select

from app.core.errors import DomainError
from app.domain.enums import STAGE_ORDER, TeachingMode, TeachingStage
from app.domain.schemas import DomainModel
from app.models import DraftRecord, TeachingSessionRecord, WorkflowEventRecord, WritingTaskRecord
from app.services.grammar.analyzer import GrammarAnalyzer
from app.services.knowledge_graph.graph import GrammarKnowledgeGraph
from app.services.student_state.manager import StudentStateManager
from app.tutor.auth import authorize, require_admin
from app.tutor.content_guidance import can_continue_content
from app.tutor.evidence import EvidenceService
from app.tutor.jobs import JobQueue
from app.tutor.models import AnalysisJobRecord, DiagnosisReportRecord, ExerciseItemRecord
from app.tutor.schemas import RequiredPoint
from app.tutor.stage_history import event_draft_id, stage_snapshot_event, visited_stages
from app.tutor.structure_overview import StructureOverview, analyze_structure_overview
from app.workflows.schemas import WorkflowResult, WorkflowTurnInput
from app.workflows.stage_gate import StageGate
from app.workflows.store import WorkflowStore

router = APIRouter()


def workflow_store(request):
    sessions, settings = request.app.state.sessions, request.app.state.settings
    manager = StudentStateManager(sessions, settings)
    return WorkflowStore(
        sessions,
        manager,
        StageGate(
            GrammarAnalyzer(GrammarKnowledgeGraph(sessions)),
            min_draft_words=settings.workflow_min_draft_words,
        ),
    )


class PreviousStageInput(DomainModel):
    student_id: UUID
    expected_stage: TeachingStage
    draft_version: int = Field(ge=0)


class ActivateStageInput(PreviousStageInput):
    target_stage: TeachingStage
    snapshot_event_id: UUID


@router.post("/sessions/{session_id}/activate-stage")
def activate_stage(session_id: UUID, data: ActivateStageInput, request: Request):
    """Explicitly reopen a saved stage; visiting its history alone is read-only."""
    authorize(request, data.student_id)
    sessions = request.app.state.sessions
    with workflow_store(request).task_lock(session_id, data.student_id):
        with sessions.begin() as db:
            session = db.get(TeachingSessionRecord, session_id, with_for_update=True)
            if not session or session.student_id != data.student_id:
                raise DomainError("session_missing", "Session not found", 404)
            current = (
                db.get(DraftRecord, session.current_draft_id) if session.current_draft_id else None
            )
            if (
                session.stage != data.expected_stage
                or (current.version if current else 0) != data.draft_version
            ):
                raise DomainError("stage_conflict", "写作阶段或作文版本已改变，请刷新页面。", 409)
            running = db.scalar(
                select(AnalysisJobRecord.id)
                .where(
                    AnalysisJobRecord.session_id == session_id,
                    AnalysisJobRecord.status.in_(["queued", "running"]),
                )
                .limit(1)
            )
            if running:
                raise DomainError("analysis_in_progress", "请等待当前分析完成后再切换。", 409)
            events = db.scalars(
                select(WorkflowEventRecord)
                .where(
                    WorkflowEventRecord.session_id == session_id,
                    WorkflowEventRecord.completed.is_(True),
                )
                .order_by(WorkflowEventRecord.created_at, WorkflowEventRecord.id)
            ).all()
            if data.target_stage not in visited_stages(events, session.stage):
                raise DomainError("stage_not_visited", "这个写作阶段还没有到达。", 409)
            last = events[-1] if events else None
            if (
                data.target_stage == TeachingStage.FINAL_EVALUATION
                and last
                and (last.context_snapshot or {}).get("redraft_review")
                and (last.result or {}).get("stage") != TeachingStage.FINAL_EVALUATION.value
            ):
                raise DomainError(
                    "redraft_review_pending", "请先完成这版重写稿的复查，再进入最终评估。", 409
                )
            event = stage_snapshot_event(events, data.target_stage)
            if not event or event.id != data.snapshot_event_id:
                raise DomainError("stage_conflict", "该阶段的记录已更新，请重新打开。", 409)
            draft_id = event_draft_id(event)
            if draft_id:
                draft = db.get(DraftRecord, UUID(draft_id))
                if (
                    not draft
                    or draft.student_id != data.student_id
                    or draft.task_id != session.task_id
                ):
                    raise DomainError("draft_missing", "阶段作文记录不存在。", 404)
                session.current_draft_id = draft.id
            session.stage = data.target_stage
            session.completed_at = None
            return {
                "stage": session.stage.value,
                "draft_version": draft.version if draft_id else (current.version if current else 0),
            }


@router.post("/sessions/{session_id}/previous-stage")
def previous_stage(session_id: UUID, data: PreviousStageInput, request: Request):
    """Reopen the preceding stage without deleting draft versions or workflow events."""
    authorize(request, data.student_id)
    sessions = request.app.state.sessions
    with workflow_store(request).task_lock(session_id, data.student_id):
        with sessions.begin() as db:
            session = db.get(TeachingSessionRecord, session_id, with_for_update=True)
            if session is None or session.student_id != data.student_id:
                raise DomainError("session_missing", "Session not found", 404)
            draft = (
                db.get(DraftRecord, session.current_draft_id) if session.current_draft_id else None
            )
            if (
                session.stage != data.expected_stage
                or (draft.version if draft else 0) != data.draft_version
            ):
                raise DomainError("stage_conflict", "写作阶段或作文版本已改变，请刷新页面。", 409)
            running = db.scalar(
                select(AnalysisJobRecord.id)
                .where(
                    AnalysisJobRecord.session_id == session_id,
                    AnalysisJobRecord.status.in_(["queued", "running"]),
                )
                .limit(1)
            )
            if running:
                raise DomainError("analysis_in_progress", "请等待当前分析完成后再返回。", 409)
            index = STAGE_ORDER.index(session.stage)
            if index == 0:
                raise DomainError("first_stage", "已经是第一个写作阶段。", 409)
            target = STAGE_ORDER[index - 1]
            previous = db.scalar(
                select(WorkflowEventRecord)
                .where(
                    WorkflowEventRecord.session_id == session_id,
                    WorkflowEventRecord.stage_before == target.value,
                    WorkflowEventRecord.completed.is_(True),
                    WorkflowEventRecord.payload["kind"].as_string() == "response",
                )
                .order_by(WorkflowEventRecord.created_at.desc(), WorkflowEventRecord.id.desc())
                .limit(1)
            )
            session.stage = target
            session.completed_at = None
            return {
                "stage": target.value,
                "previous_submission": previous.payload if previous else None,
            }


@router.post("/sessions/{session_id}/submissions", status_code=202)
def submit(session_id: UUID, data: WorkflowTurnInput, request: Request):
    authorize(request, data.student_id)
    if data.submission.text and data.submission.based_on_version is None:
        raise DomainError(
            "draft_version_required", "Reload the current draft before submitting", 422
        )
    queue = JobQueue(request.app.state.sessions, request.app.state.settings)
    return queue.enqueue(session_id, data.student_id, data.submission, workflow_store(request))


@router.get("/analysis-jobs/{job_id}")
def job_status(job_id: UUID, student_id: UUID, request: Request):
    authorize(request, student_id)
    return JobQueue(request.app.state.sessions, request.app.state.settings).view(job_id, student_id)


class StructureOverviewInput(DomainModel):
    student_id: UUID
    draft_version: int = Field(ge=1)


class ContinueContentInput(StructureOverviewInput):
    request_id: UUID


@router.post("/sessions/{session_id}/continue-content", response_model=WorkflowResult)
def continue_content(session_id: UUID, data: ContinueContentInput, request: Request):
    authorize(request, data.student_id)
    sessions = request.app.state.sessions
    with workflow_store(request).task_lock(session_id, data.student_id):
        with sessions.begin() as db:
            prior = db.get(WorkflowEventRecord, data.request_id)
            payload = {"kind": "continue_content", "draft_version": data.draft_version}
            if prior:
                if (
                    prior.session_id != session_id
                    or prior.student_id != data.student_id
                    or prior.payload != payload
                ):
                    raise DomainError("request_conflict", "请求与之前的操作不一致。", 409)
                return WorkflowResult.model_validate(prior.result)
            session = db.get(TeachingSessionRecord, session_id, with_for_update=True)
            if not session or session.student_id != data.student_id:
                raise DomainError("session_missing", "Session not found", 404)
            draft = (
                db.get(DraftRecord, session.current_draft_id) if session.current_draft_id else None
            )
            if not draft or draft.version != data.draft_version:
                raise DomainError("draft_version_conflict", "作文版本已改变，请刷新页面。", 409)
            running = db.scalar(
                select(AnalysisJobRecord.id)
                .where(
                    AnalysisJobRecord.session_id == session_id,
                    AnalysisJobRecord.status.in_(["queued", "running"]),
                )
                .limit(1)
            )
            if running:
                raise DomainError("analysis_in_progress", "请等待当前分析完成。", 409)
            report = db.scalar(
                select(DiagnosisReportRecord)
                .where(
                    DiagnosisReportRecord.draft_id == draft.id,
                )
                .order_by(DiagnosisReportRecord.created_at.desc())
                .limit(1)
            )
            if not can_continue_content(db, session, draft, report):
                raise DomainError("content_not_ready", "当前版本尚不能继续，请刷新页面查看。", 409)
            session.stage = TeachingStage.LANGUAGE_REFINEMENT
            result = WorkflowResult(
                request_id=data.request_id,
                session_id=session_id,
                stage=session.stage,
                mode=session.mode,
                stage_passed=True,
                completed=False,
                feedback="内容补充已保存，未核实的建议可自行参考。",
                retries=0,
                draft_id=draft.id,
                draft_version=draft.version,
            )
            db.add(
                WorkflowEventRecord(
                    id=data.request_id,
                    session_id=session_id,
                    student_id=data.student_id,
                    payload=payload,
                    stage_before=TeachingStage.CONTENT_EXPANSION.value,
                    applied=True,
                    completed=True,
                    result=result.model_dump(mode="json"),
                    context_snapshot={
                        "draft_id": str(draft.id),
                        "draft_version": draft.version,
                        "task_id": str(session.task_id),
                        "submitted_stage": "content_expansion",
                    },
                    stage_outcome={
                        "stage_after": session.stage.value,
                        "passed": True,
                        "completed": False,
                        "feedback": result.feedback,
                        "evidence": None,
                    },
                )
            )
            return result


@router.post("/sessions/{session_id}/structure-overview", response_model=StructureOverview)
async def structure_overview(session_id: UUID, data: StructureOverviewInput, request: Request):
    from app.tutor.model_gateway import ModelGateway

    authorize(request, data.student_id)
    sessions = request.app.state.sessions

    def current():
        with sessions() as db:
            session = db.get(TeachingSessionRecord, session_id)
            if session is None or session.student_id != data.student_id:
                raise DomainError("session_missing", "Session not found", 404)
            if (
                session.stage != TeachingStage.STRUCTURE_REVISION
                or session.mode == TeachingMode.INDEPENDENT
            ):
                raise DomainError(
                    "structure_overview_unavailable", "Structure guidance unavailable", 409
                )
            draft = (
                db.get(DraftRecord, session.current_draft_id) if session.current_draft_id else None
            )
            task = db.get(WritingTaskRecord, session.task_id)
            if not draft or draft.version != data.draft_version or task is None:
                raise DomainError("draft_version_conflict", "The saved draft has changed", 409)
            return draft, task

    draft, _ = current()
    key = (data.student_id, session_id, draft.id)
    cache = request.app.state.structure_overview_cache
    for expired in [key for key, (until, _) in cache.items() if until <= monotonic()]:
        cache.pop(expired, None)
    if key in cache:
        return cache[key][1]
    tasks = request.app.state.structure_overview_tasks
    running = tasks.get(key)
    if running is None:

        async def generate():
            saved, task = current()
            if saved.id != draft.id:
                raise DomainError("draft_version_conflict", "The saved draft has changed", 409)
            gateway = ModelGateway(
                request.app.state.model_provider,
                semaphore=request.app.state.model_semaphore,
                counter=request.app.state.token_counter,
                max_calls=3,
            )
            result = await analyze_structure_overview(saved, task, gateway)
            with workflow_store(request).task_lock(session_id, data.student_id):
                latest, _ = current()
                if latest.id != draft.id:
                    raise DomainError("draft_version_conflict", "The saved draft has changed", 409)
                if all(section.status != "unavailable" for section in result.sections):
                    if len(cache) >= 128:
                        cache.pop(next(iter(cache)))
                    cache[key] = (monotonic() + 900, result)
            return result

        running = asyncio.create_task(generate())
        tasks[key] = running

        def finished(task):
            if tasks.get(key) is task:
                tasks.pop(key, None)
            if not task.cancelled():
                task.exception()

        running.add_done_callback(finished)
    result = await asyncio.shield(running)
    saved, _ = current()
    if saved.id != draft.id:
        raise DomainError("draft_version_conflict", "The saved draft has changed", 409)
    return result


@router.get("/diagnosis-reports/{report_id}")
def report(report_id: UUID, student_id: UUID, request: Request):
    authorize(request, student_id)
    with request.app.state.sessions() as db:
        value = db.get(DiagnosisReportRecord, report_id)
        if value is None or value.student_id != student_id:
            raise DomainError("report_missing", "Report not found", 404)
        # Keep corrections and private grading material off the student-facing API.
        payload = value.payload
        event = db.get(WorkflowEventRecord, value.request_id)
        session = db.get(TeachingSessionRecord, event.session_id) if event else None
        show_issues = session is not None and session.mode != TeachingMode.INDEPENDENT
        show_anchors = show_issues and (event.result or {}).get("hint_level", 0) >= 1
        return {
            "id": str(value.id),
            "draft_id": str(value.draft_id),
            "draft_version": value.draft_version,
            "status": value.status,
            "branches": [
                {"kind": item["kind"], "status": item["status"]} for item in payload["results"]
            ],
            "issues": [
                {
                    "issue_id": item["issue_id"],
                    "kind": item["kind"],
                    "issue_type": item["issue_type"],
                    "anchors": item["anchors"] if show_anchors else [],
                    "verification_status": item["verification_status"],
                }
                for item in payload["findings"]
                if show_issues
            ],
        }


class OfferInput(DomainModel):
    student_id: UUID
    session_id: UUID
    skill_id: str = Field(max_length=100)


@router.post("/exercise-opportunities")
def offer(data: OfferInput, request: Request):
    authorize(request, data.student_id)
    return {
        "exercise": EvidenceService(request.app.state.sessions, request.app.state.settings).offer(
            data.student_id, data.session_id, data.skill_id
        )
    }


class AnswerInput(DomainModel):
    student_id: UUID
    answer: str = Field(min_length=1, max_length=4000)


@router.post("/exercise-opportunities/{opportunity_id}/answer")
def answer(opportunity_id: UUID, data: AnswerInput, request: Request):
    authorize(request, data.student_id)
    return EvidenceService(request.app.state.sessions, request.app.state.settings).answer(
        data.student_id, opportunity_id, data.answer
    )


class RetractionInput(DomainModel):
    reason: str = Field(min_length=1, max_length=1000)


@router.post("/admin/evidence/{evidence_id}/retract")
def retract(evidence_id: UUID, data: RetractionInput, request: Request):
    require_admin(request)
    EvidenceService(request.app.state.sessions, request.app.state.settings).retract(
        evidence_id, data.reason
    )
    return {"status": "retracted"}


class ReviewInput(DomainModel):
    reviewer: str = Field(min_length=1, max_length=120)


class TaskReviewInput(ReviewInput):
    required_points: list[RequiredPoint] | None = Field(default=None, max_length=20)
    required_sections: list[str] = Field(default_factory=list, max_length=8)


@router.post("/admin/exercise-items/{item_id}/review")
def review_item(item_id: str, data: ReviewInput, request: Request):
    require_admin(request)
    with request.app.state.sessions.begin() as db:
        item = db.get(ExerciseItemRecord, item_id, with_for_update=True)
        if item is None:
            raise DomainError("item_missing", "Exercise item not found", 404)
        item.reviewed, item.reviewer = True, data.reviewer
    return {"status": "reviewed", "item_id": item_id}


@router.post("/admin/tasks/{task_id}/review")
def review_task(task_id: UUID, data: TaskReviewInput, request: Request):
    require_admin(request)
    with request.app.state.sessions.begin() as db:
        task = db.get(WritingTaskRecord, task_id, with_for_update=True)
        if task is None:
            raise DomainError("task_missing", "Task not found", 404)
        task.task_spec = {
            **task.task_spec,
            "teacher_reviewed": True,
            "reviewer": data.reviewer,
            "rubric_version": "observable-writing-v1",
            "required_points_structured": [point.model_dump() for point in data.required_points]
            if data.required_points
            else None,
            "required_sections": data.required_sections,
        }
    return {"status": "reviewed", "task_id": str(task_id)}


@router.get("/admin/operations")
def operations(request: Request):
    require_admin(request)
    from app.tutor.operations import operational_snapshot

    return operational_snapshot(request.app.state.sessions)


@router.delete("/students/{student_id}")
def delete_student(student_id: UUID, request: Request):
    authorize(request, student_id)
    from app.tutor.operations import delete_student_data

    delete_student_data(request.app.state.sessions, student_id)
    cache = request.app.state.structure_overview_cache
    for key in [key for key in cache if key[0] == student_id]:
        cache.pop(key, None)
    return {"status": "deleted"}
