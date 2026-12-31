import re
from uuid import UUID

from fastapi import APIRouter, Request
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.agents.evaluator import PedagogyEvaluator
from app.agents.planner import PlannerAgent
from app.agents.teaching import TeachingAgent
from app.agents.tool_runtime import build_agent_tools
from app.agents.tracing import ToolTraceStore
from app.core.config import Settings
from app.core.errors import DomainError
from app.domain.enums import NodeKind, TeachingMode, TeachingStage
from app.domain.schemas import Student, WritingTask
from app.models import (
    DraftRecord,
    StudentRecord,
    TeachingSessionRecord,
    WorkflowEventRecord,
    WritingTaskRecord,
)
from app.services.grammar.analyzer import GrammarAnalyzer
from app.services.knowledge_graph.graph import GrammarKnowledgeGraph
from app.services.knowledge_graph.path import GrammarLearningPathPlanner
from app.services.knowledge_graph.schemas import KnowledgeNode, NodeOverlay
from app.services.pedagogy.policy import PedagogyPolicy
from app.services.student_state.manager import StudentStateManager
from app.services.student_state.schemas import StudentStateSnapshot
from app.tutor.auth import authorize, identity, issue_token
from app.tutor.content_guidance import (
    can_continue_content,
    content_suggestions,
    point_checks,
    structure_suggestions,
)
from app.tutor.diagnosis_graph import DiagnosisWorkflow
from app.tutor.diagnosis_store import DiagnosisStore
from app.tutor.essay_status import (
    confirmed_grammar_edit,
    dimension_status,
    estimate_essay_status,
    finding_dimension,
    pending_details,
)
from app.tutor.language_guidance import language_suggestions
from app.tutor.memory import MemoryStore
from app.tutor.model_gateway import GatewayProvider, ModelGateway
from app.tutor.models import AnalysisJobRecord, DiagnosisReportRecord, ExecutionTraceRecord
from app.tutor.stage_history import (
    event_draft_id,
    redraft_review_for,
    second_draft_feedback,
    stage_snapshot_event,
    stage_submission_event,
    visited_stages,
)
from app.tutor.teaching import TutorTeachingService
from app.tutor.traces import ModelTraceRecorder
from app.workflows.graph import WritingWorkflow
from app.workflows.schemas import (
    GrammarHint,
    GrammarLesson,
    GrammarLessonOption,
    GrammarMapNode,
    KnowledgePath,
    SessionCreate,
    SessionView,
    StageHistoryView,
    WorkflowResult,
    WorkflowTurnInput,
)
from app.workflows.stage_gate import StageGate
from app.workflows.store import WorkflowStore

router = APIRouter()


def _sessions(request: Request) -> sessionmaker[Session]:
    return request.app.state.sessions


def _manager(request: Request) -> StudentStateManager:
    return StudentStateManager(_sessions(request), request.app.state.settings)


def _diagnosis_summary(report, mode: TeachingMode):
    if report is None:
        return None
    results = report.payload["results"]
    branches = [{"kind": item["kind"], "status": item["status"]} for item in results]
    language = dimension_status(results, "language")
    if language != "unavailable" and not any(b["kind"] == "language" for b in branches):
        branches.append(
            {"kind": "language", "status": "complete" if language == "available" else language}
        )
    status = report.status
    if status == "complete" and language in {"partial", "failed"}:
        status = "partial"
    return {
        "draft_version": report.draft_version,
        "status": status,
        "branches": branches if mode != TeachingMode.INDEPENDENT else [],
        "pending": pending_details(report) if mode != TeachingMode.INDEPENDENT else [],
        "reviews": [
            {key: row.get(key, "") for key in ("original", "quote", "status", "reason")}
            for row in report.payload.get("issue_reviews", [])
        ] if mode != TeachingMode.INDEPENDENT else [],
    }


class StudentRegistration(StudentStateSnapshot):
    access_token: str | None = None


@router.post("/students", response_model=StudentRegistration)
def create_student(student: Student, request: Request) -> StudentRegistration:
    with _sessions(request)() as db:
        existing = db.get(StudentRecord, student.id)
    if existing:
        authorize(request, student.id)
    snapshot = _manager(request).initialize_student(student)
    token = issue_token(_sessions(request), student.id) if not existing else None
    return StudentRegistration(**snapshot.model_dump(), access_token=token)


@router.get("/students/{student_id}/state", response_model=StudentStateSnapshot)
def student_state(student_id: UUID, request: Request) -> StudentStateSnapshot:
    authorize(request, student_id)
    return _manager(request).read_student_state(student_id)


@router.post("/tasks", response_model=WritingTask)
def create_task(task: WritingTask, request: Request) -> WritingTask:
    owner = identity(request)
    with _sessions(request).begin() as db:
        existing = db.get(WritingTaskRecord, task.id)
        if existing is not None:
            if owner is not None and existing.owner_student_id != owner:
                raise DomainError("task_missing", "Task not found", 404)
            if (
                existing.prompt != task.prompt
                or existing.genre != task.genre
                or existing.grade != task.grade
                or existing.required_points != task.required_points
            ):
                raise DomainError("task_conflict", "Task ID already has different content", 409)
            return task
        db.add(
            WritingTaskRecord(
                id=task.id,
                prompt=task.prompt,
                genre=task.genre,
                grade=task.grade,
                required_points=task.required_points,
                owner_student_id=owner,
            )
        )
    return task


@router.post("/sessions", response_model=SessionView)
def create_session(data: SessionCreate, request: Request) -> SessionView:
    authorize(request, data.student_id)
    sessions = _sessions(request)
    with sessions.begin() as db:
        student = db.get(StudentRecord, data.student_id)
        task = db.get(WritingTaskRecord, data.task_id)
        if student is None or task is None:
            raise DomainError("session_owner_missing", "Student or task was not found", 404)
        if (
            request.app.state.settings.tutor_auth_required
            and task.owner_student_id != data.student_id
            and not task.task_spec.get("teacher_reviewed")
        ):
            raise DomainError("task_missing", "Task not found", 404)
        if student.grade != task.grade:
            raise DomainError("grade_mismatch", "Task grade differs from student grade", 422)
        existing = db.get(TeachingSessionRecord, data.id)
        if existing is not None:
            if existing.student_id != data.student_id or existing.task_id != data.task_id:
                raise DomainError("session_conflict", "Session ID was already used", 409)
        else:
            db.add(
                TeachingSessionRecord(
                    id=data.id,
                    student_id=data.student_id,
                    task_id=data.task_id,
                    stage=TeachingStage.PROMPT_ANALYSIS,
                    mode=data.mode,
                )
            )
    _manager(request).set_current_session(data.student_id, data.id)
    return get_session(data.id, data.student_id, request)


@router.get("/sessions/{session_id}/practice-prompts")
def practice_prompts(session_id: UUID, student_id: UUID, request: Request) -> list[dict[str, str]]:
    authorize(request, student_id)
    with _sessions(request)() as db:
        session = db.get(TeachingSessionRecord, session_id)
        if session is None or session.student_id != student_id:
            raise DomainError("session_missing", "Teaching session was not found", 404)
        if session.completed_at is None:
            raise DomainError("session_incomplete", "Finish the current writing task first", 409)
        task = db.get(WritingTaskRecord, session.task_id)
        if task is None:
            raise DomainError("task_missing", "Writing task was not found", 404)
        prompt = task.prompt
    results = request.app.state.retrieval_runtime.current().find_writing_prompts(prompt, 3)
    return [
        {
            "prompt": result.resource.content,
            "source": result.resource.source,
            "attribution": result.resource.attribution,
            "license": result.resource.license,
        }
        for result in results
    ]


@router.get("/sessions/{session_id}", response_model=SessionView)
def get_session(session_id: UUID, student_id: UUID, request: Request) -> SessionView:
    authorize(request, student_id)
    sessions = _sessions(request)
    with sessions() as db:
        session = db.get(TeachingSessionRecord, session_id)
        if session is None or session.student_id != student_id:
            raise DomainError("session_missing", "Teaching session was not found", 404)
        task = db.get(WritingTaskRecord, session.task_id)
        if task is None:
            raise DomainError("task_missing", "Writing task was not found", 404)
        draft = db.get(DraftRecord, session.current_draft_id) if session.current_draft_id else None
        latest = db.scalar(
            select(WorkflowEventRecord)
            .where(
                WorkflowEventRecord.session_id == session_id,
                WorkflowEventRecord.completed.is_(True),
            )
            .order_by(WorkflowEventRecord.created_at.desc(), WorkflowEventRecord.id.desc())
            .limit(1)
        )
        # A reopened stage must not display another stage's teaching or targets.
        if latest and latest.result and latest.result.get("stage") != session.stage.value:
            latest = db.scalar(
                select(WorkflowEventRecord)
                .where(
                    WorkflowEventRecord.session_id == session_id,
                    WorkflowEventRecord.completed.is_(True),
                    WorkflowEventRecord.result["stage"].as_string() == session.stage.value,
                    WorkflowEventRecord.result["draft_version"].as_integer()
                    == (draft.version if draft else 0),
                )
                .order_by(WorkflowEventRecord.created_at.desc(), WorkflowEventRecord.id.desc())
                .limit(1)
            )
        snapshot = _manager(request).read_student_state(student_id)
        report = (
            db.scalar(
                select(DiagnosisReportRecord)
                .where(DiagnosisReportRecord.draft_id == draft.id)
                .order_by(DiagnosisReportRecord.created_at.desc())
                .limit(1)
            )
            if draft
            else None
        )
        job = db.scalar(
            select(AnalysisJobRecord)
            .where(AnalysisJobRecord.session_id == session_id)
            .order_by(AnalysisJobRecord.created_at.desc())
            .limit(1)
        )
        events = db.scalars(
            select(WorkflowEventRecord)
            .where(
                WorkflowEventRecord.session_id == session_id,
                WorkflowEventRecord.completed.is_(True),
            )
            .order_by(WorkflowEventRecord.created_at, WorkflowEventRecord.id)
        ).all()
        stage_submission = stage_submission_event(
            events, session.stage, draft.id if draft else None
        )
        can_continue = can_continue_content(db, session, draft, report)
        last_result = (
            WorkflowResult.model_validate(latest.result)
            if latest
            and latest.result
            and session.mode != TeachingMode.INDEPENDENT
            and (not draft or latest.result.get("draft_version") == draft.version)
            else None
        )
        if (
            can_continue
            and last_result
            and last_result.feedback == "当前版本仍有需要检查的问题，请查看对应提示。"
        ):
            last_result = last_result.model_copy(
                update={
                    "feedback": "内容检查已完成。下方建议尚待核实，可以结合题目自行判断后继续。"
                }
            )
        hints, paths = (
            _grammar_workspace(sessions, student_id, report, latest, snapshot)
            if draft
            and session.stage == TeachingStage.GRAMMAR_REVISION
            and session.mode != TeachingMode.INDEPENDENT
            else ([], [])
        )
        view = SessionView(
            id=session.id,
            student_id=session.student_id,
            task=WritingTask(
                id=task.id,
                prompt=task.prompt,
                genre=task.genre,
                grade=task.grade,
                required_points=task.required_points,
            ),
            stage=session.stage,
            mode=session.mode,
            visited_stages=visited_stages(events, session.stage),
            stage_submission=stage_submission.payload if stage_submission else None,
            second_draft_feedback=second_draft_feedback(stage_submission),
            redraft_review=redraft_review_for(latest, session.stage, draft.id if draft else None),
            current_draft=draft.content if draft else None,
            current_draft_id=draft.id if draft else None,
            draft_version=draft.version if draft else 0,
            diagnosis_summary=_diagnosis_summary(report, session.mode),
            essay_status=(
                estimate_essay_status(report, draft.version)
                if draft and session.mode != TeachingMode.INDEPENDENT
                else None
            ),
            point_checks=(point_checks(report,draft)
                if session.stage==TeachingStage.CONTENT_EXPANSION
                and session.mode!=TeachingMode.INDEPENDENT else []),
            structure_suggestions=(structure_suggestions(report,draft)
                if session.stage==TeachingStage.STRUCTURE_REVISION
                and session.mode!=TeachingMode.INDEPENDENT else []),
            content_suggestions=(
                content_suggestions(report, draft)
                if session.stage == TeachingStage.CONTENT_EXPANSION
                and session.mode != TeachingMode.INDEPENDENT
                else []
            ),
            language_suggestions=(
                language_suggestions(report, draft)
                if session.stage == TeachingStage.LANGUAGE_REFINEMENT
                and session.mode != TeachingMode.INDEPENDENT
                else []
            ),
            can_continue_content=can_continue,
            analysis_job={
                "job_id": str(job.id),
                "status": job.status,
                "draft_version": job.draft_version,
            }
            if job
            else None,
            completed=session.completed_at is not None,
            student_state=snapshot,
            last_result=last_result,
            grammar_hints=hints,
            grammar_highlights=(
                _grammar_highlights(report, latest)
                if draft
                and session.stage == TeachingStage.GRAMMAR_REVISION
                and session.mode != TeachingMode.INDEPENDENT
                else []
            ),
            grammar_lesson=(
                _grammar_lesson(report, latest)
                if draft
                and session.stage == TeachingStage.GRAMMAR_REVISION
                and session.mode != TeachingMode.INDEPENDENT
                else None
            ),
            knowledge_paths=paths,
            grammar_map=(
                _grammar_map(sessions)
                if session.stage == TeachingStage.GRAMMAR_REVISION
                and session.mode != TeachingMode.INDEPENDENT
                else []
            ),
        )
    return view


@router.get("/sessions/{session_id}/stages/{stage}", response_model=StageHistoryView)
def stage_history(session_id: UUID, stage: TeachingStage, student_id: UUID, request: Request):
    base = get_session(session_id, student_id, request)
    if stage not in base.visited_stages:
        raise DomainError("stage_not_visited", "这个写作阶段还没有到达。", 404)
    sessions = _sessions(request)
    with sessions() as db:
        session = db.get(TeachingSessionRecord, session_id)
        if session is None or session.student_id != student_id:
            raise DomainError("session_missing", "写作会话不存在。", 404)
        events = db.scalars(
            select(WorkflowEventRecord)
            .where(
                WorkflowEventRecord.session_id == session_id,
                WorkflowEventRecord.completed.is_(True),
            )
            .order_by(WorkflowEventRecord.created_at, WorkflowEventRecord.id)
        ).all()
        event = stage_snapshot_event(events, stage)
        if event is None:
            raise DomainError("stage_snapshot_missing", "这个阶段还没有保存过可查看的记录。", 404)
        draft_id = event_draft_id(event)
        draft = db.get(DraftRecord, UUID(draft_id)) if draft_id else None
        submission_event = stage_submission_event(
            events[: events.index(event) + 1],
            stage,
            draft.id if draft else None,
        )
        if draft and (draft.student_id != student_id or draft.task_id != session.task_id):
            raise DomainError("draft_missing", "阶段作文记录不存在。", 404)
        report = db.scalar(
            select(DiagnosisReportRecord)
            .where(
                DiagnosisReportRecord.request_id == event.id,
            )
            .limit(1)
        )
        if not report and draft:
            report = db.scalar(
                select(DiagnosisReportRecord)
                .where(
                    DiagnosisReportRecord.draft_id == draft.id,
                    DiagnosisReportRecord.created_at <= event.created_at,
                )
                .order_by(DiagnosisReportRecord.created_at.desc())
                .limit(1)
            )
        same_stage = next(
            (
                item
                for item in reversed(events)
                if item.created_at <= event.created_at
                and (item.result or {}).get("stage") == stage.value
                and (item.result or {}).get("draft_version") == (draft.version if draft else 0)
            ),
            None,
        )
        result = (
            WorkflowResult.model_validate(same_stage.result)
            if same_stage and base.mode != TeachingMode.INDEPENDENT
            else None
        )
        hints, paths = (
            _grammar_workspace(sessions, student_id, report, same_stage, base.student_state)
            if draft
            and stage == TeachingStage.GRAMMAR_REVISION
            and base.mode != TeachingMode.INDEPENDENT
            else ([], [])
        )
        view = SessionView.model_validate(
            {
                **base.model_dump(),
                **{
                    "stage": stage,
                    "stage_submission": submission_event.payload if submission_event else None,
                    "second_draft_feedback": second_draft_feedback(submission_event),
                    "redraft_review": redraft_review_for(
                        same_stage, stage, draft.id if draft else None
                    ),
                    "current_draft": draft.content
                    if draft
                    else (
                        (submission_event.payload or {}).get("text")
                        if submission_event
                        and stage == TeachingStage.PROMPT_ANALYSIS
                        and base.mode == TeachingMode.INDEPENDENT
                        else None
                    ),
                    "current_draft_id": draft.id if draft else None,
                    "draft_version": draft.version if draft else 0,
                    "diagnosis_summary": _diagnosis_summary(report, base.mode),
                    "essay_status": estimate_essay_status(report, draft.version)
                    if draft and base.mode != TeachingMode.INDEPENDENT
                    else None,
                    "point_checks": point_checks(report,draft)
                    if stage==TeachingStage.CONTENT_EXPANSION
                    and base.mode!=TeachingMode.INDEPENDENT else [],
                    "structure_suggestions": structure_suggestions(report,draft)
                    if stage==TeachingStage.STRUCTURE_REVISION
                    and base.mode!=TeachingMode.INDEPENDENT else [],
                    "content_suggestions": content_suggestions(report, draft)
                    if stage == TeachingStage.CONTENT_EXPANSION
                    and base.mode != TeachingMode.INDEPENDENT
                    else [],
                    "language_suggestions": language_suggestions(report, draft)
                    if stage == TeachingStage.LANGUAGE_REFINEMENT
                    and base.mode != TeachingMode.INDEPENDENT
                    else [],
                    "can_continue_content": False,
                    "analysis_job": None,
                    "completed": False,
                    "last_result": result,
                    "grammar_hints": hints,
                    "grammar_highlights": _grammar_highlights(report, same_stage)
                    if draft
                    and stage == TeachingStage.GRAMMAR_REVISION
                    and base.mode != TeachingMode.INDEPENDENT
                    else [],
                    "grammar_lesson": _grammar_lesson(report, same_stage)
                    if draft
                    and stage == TeachingStage.GRAMMAR_REVISION
                    and base.mode != TeachingMode.INDEPENDENT
                    else None,
                    "knowledge_paths": paths,
                    "grammar_map": _grammar_map(sessions)
                    if stage == TeachingStage.GRAMMAR_REVISION
                    and base.mode != TeachingMode.INDEPENDENT
                    else [],
                },
            }
        )
        return StageHistoryView(
            view=view,
            event_id=event.id,
            submission=submission_event.payload if submission_event else None,
            stage_passed=event.stage_before == stage.value
            and bool((event.result or {}).get("stage_passed")),
        )


def _grammar_map(sessions: sessionmaker[Session]) -> list[GrammarMapNode]:
    """Expose the curated concept hierarchy, distinct from prerequisite links."""
    graph = GrammarKnowledgeGraph(sessions)
    result = []
    for node in graph.nodes.values():
        if node.kind != NodeKind.CONCEPT:
            continue
        parent = graph.parent(node.id)
        result.append(
            GrammarMapNode(id=node.id, label=node.label, parent_id=parent.id if parent else None)
        )
    return sorted(result, key=lambda node: node.id)


def _visible_grammar_findings(report, latest):
    result = latest.result
    if result.get("draft_version") != report.draft.version or (
        result.get("draft_id") and str(result["draft_id"]) != str(report.draft.id)
    ):
        return []
    if (getattr(latest, "context_snapshot", None) or {}).get("redraft_review") and result.get(
        "stage"
    ) == TeachingStage.GRAMMAR_REVISION.value:
        return [item for item in report.findings if confirmed_grammar_edit(report, item)]
    if (
        result.get("hint_level", 0) < 1
        or dimension_status(report.results, "grammar") != "available"
    ):
        return []
    return [
        item
        for item in report.findings
        if item.kind == "grammar" and item.verification_status == "verified"
    ]


def _grammar_highlights(report_record, latest) -> list[GrammarHint]:
    """Return verified locations in the current report without exposing corrections."""
    from app.tutor.alignment import utf16_span, validate_anchor
    from app.tutor.schemas import DiagnosisReport

    if report_record is None or latest is None or not latest.result:
        return []
    report = DiagnosisReport.model_validate(report_record.payload)
    highlights = []
    seen = set()
    for finding in _visible_grammar_findings(report, latest):
        if finding_dimension(finding) != "grammar":
            continue
        for evidence in finding.anchors:
            if not validate_anchor(report.draft, evidence):
                continue
            start, end = utf16_span(report.draft, evidence)
            if (start, end) in seen:
                continue
            seen.add((start, end))
            highlights.append(
                GrammarHint(
                    start_offset=start,
                    end_offset=end,
                    original_expression=report.draft.original_text[
                        report.draft.original_offsets[
                            evidence.start
                        ] : report.draft.original_offsets[evidence.end]
                    ],
                    category=finding.issue_type,
                    knowledge_node_id=finding.knowledge_node_id,
                )
            )
    return sorted(highlights, key=lambda item: (item.start_offset, item.end_offset))


def _grammar_lesson(report_record, latest) -> GrammarLesson | None:
    """Show one current, anchored suggestion; it remains advice, not a grading oracle."""
    from app.services.grammar.analyzer import PAST_FORMS, THIRD_SINGULAR
    from app.tutor.alignment import validate_anchor
    from app.tutor.grammar_corrections import is_expression_advice
    from app.tutor.schemas import DiagnosisReport

    if report_record is None or latest is None or not latest.result:
        return None
    report = DiagnosisReport.model_validate(report_record.payload)
    target = next(
        (
            item
            for item in _visible_grammar_findings(report, latest)
            if str(item.issue_id) == latest.result.get("target_issue_id")
        ),
        None,
    )
    if (
        target is None
        or len(target.anchors) != 1
        or not target.expected_correction
        or not validate_anchor(report.draft, target.anchors[0])
    ):
        return None
    evidence = target.anchors[0]
    original = report.draft.original_text[
        report.draft.original_offsets[evidence.start] : report.draft.original_offsets[evidence.end]
    ]
    explanations = {
        "subject_verb_agreement": (
            "一般现在时中，单数第三人称主语通常要搭配动词的第三人称单数形式；"
            "描述过去发生的事时，还要检查动词时态。"
        ),
        "past_tense": "描述过去发生的事情时，注意时间词与谓语动词的时态是否一致。",
        "a_an_choice": "a 和 an 的选择取决于后面单词开头的读音，而不是只看字母。",
        "missing_article": "检查这里的单数可数名词是否需要冠词，并结合具体语境选择。",
        "wrong_article": "检查冠词是否符合名词的单复数和句子表达的含义。",
        "preposition": "这里涉及介词搭配；不同说法的含义和自然程度可能不同，需结合上下文判断。",
        "incorrect_verb_form": "检查动词形式是否符合句子的时态和主语。",
        "word_order": "检查句子成分的顺序，尤其注意陈述句和疑问句的语序。",
        "spelling": "检查这个词的拼写是否符合句意。",
        "punctuation": "检查标点是否准确表达句子之间的关系。",
        "pronoun_reference": "检查代词是否清楚地指向前文的对象。",
    }
    explanation = explanations.get(target.issue_type, "检查这处表达是否符合句子的语法和上下文。")
    if is_expression_advice(target):
        explanation = "这是一条用词自然度建议，不一定是语法错误；请结合上下文比较不同表达的含义。"
    correction = target.expected_correction
    options = [GrammarLessonOption(label="参考修改", text=correction)]
    if target.issue_type == "subject_verb_agreement":
        original_words = list(re.finditer(r"\b[A-Za-z]+\b", original))
        corrected_words = list(re.finditer(r"\b[A-Za-z]+\b", correction))
        if len(original_words) == len(corrected_words):
            differences = [
                (before, after)
                for before, after in zip(original_words, corrected_words, strict=True)
                if before.group().casefold() != after.group().casefold()
            ]
            if len(differences) == 1:
                before, after = differences[0]
                base = before.group().casefold()
                literal_change = (
                    original[: before.start()] + after.group() + original[before.end() :]
                )
                if (
                    literal_change == correction
                    and THIRD_SINGULAR.get(base) == after.group().casefold()
                    and base in PAST_FORMS
                ):
                    past_word = PAST_FORMS[base]
                    if after.group()[0].isupper():
                        past_word = past_word.capitalize()
                    past = correction[: after.start()] + past_word + correction[after.end() :]
                    options = [
                        GrammarLessonOption(label="描述过去发生的事", text=past),
                        GrammarLessonOption(label="描述现在的情况或习惯", text=correction),
                    ]
    return GrammarLesson(original_expression=original, explanation=explanation, options=options)


def _grammar_workspace(
    sessions: sessionmaker[Session],
    student_id: UUID,
    report_record,
    latest,
    snapshot: StudentStateSnapshot,
) -> tuple[list[GrammarHint], list[KnowledgePath]]:
    graph = GrammarKnowledgeGraph(sessions)
    path_planner = GrammarLearningPathPlanner(graph)
    from app.tutor.alignment import utf16_span
    from app.tutor.grammar_corrections import is_expression_advice
    from app.tutor.schemas import DiagnosisReport

    if report_record is None or latest is None or not latest.result:
        return [], []
    report = DiagnosisReport.model_validate(report_record.payload)
    target_id = latest.result.get("target_issue_id")
    errors = [
        item
        for item in _visible_grammar_findings(report, latest)
        if str(item.issue_id) == target_id
    ]

    def display_node_id(issue):
        if issue.knowledge_node_id:
            return issue.knowledge_node_id
        # Older reports may omit the optional skill even for an unambiguous
        # a/an replacement. Infer this display-only link from the literal edit;
        # it does not create or alter learning evidence.
        if issue.issue_type != "a_an_choice" or len(issue.anchors) != 1:
            return None
        original = re.fullmatch(r"\s*(a|an)\s+(.+?)\s*", issue.anchors[0].exact, re.I | re.S)
        correction = re.fullmatch(
            r"\s*(a|an)\s+(.+?)\s*", issue.expected_correction or "", re.I | re.S
        )
        if (
            original
            and correction
            and original.group(1).casefold() != correction.group(1).casefold()
            and original.group(2).casefold() == correction.group(2).casefold()
        ):
            return "article_usage"
        return None

    hints = []
    for issue in errors:
        for evidence in issue.anchors:
            start, end = utf16_span(report.draft, evidence)
            hints.append(
                GrammarHint(
                    start_offset=start,
                    end_offset=end,
                    original_expression=report.draft.original_text[
                        report.draft.original_offsets[
                            evidence.start
                        ] : report.draft.original_offsets[evidence.end]
                    ],
                    category=issue.issue_type,
                    knowledge_node_id=display_node_id(issue),
                    is_advisory=is_expression_advice(issue),
                )
            )
    mastery = {item.node_id: item for item in snapshot.knowledge}

    def overlay(node: KnowledgeNode) -> NodeOverlay:
        current = mastery.get(node.id)
        return NodeOverlay(
            student_id=student_id,
            node=node,
            mastery=current.mastery if current else None,
            confidence=current.confidence if current else None,
            evidence_count=current.evidence_count if current else 0,
        )

    paths = []
    for node_id in dict.fromkeys(display_node_id(issue) for issue in errors):
        if node_id is None:
            continue
        node = graph.get_node(node_id)
        if node is not None:
            paths.append(
                KnowledgePath(
                    target=overlay(node),
                    prerequisites=[overlay(item) for item in graph.prerequisites(node_id)],
                    learning_path=path_planner.plan(node_id, snapshot),
                )
            )
    return hints, paths


@router.post("/sessions/{session_id}/turn", response_model=WorkflowResult)
async def workflow_turn(
    session_id: UUID, data: WorkflowTurnInput, request: Request
) -> WorkflowResult:
    authorize(request, data.student_id)
    return await run_turn(request.app, session_id, data)


async def run_turn(app, session_id: UUID, data: WorkflowTurnInput) -> WorkflowResult:
    if data.submission.text and data.submission.based_on_version is None:
        raise DomainError(
            "draft_version_required", "Reload the workspace before submitting a draft", 422
        )
    settings: Settings = app.state.settings
    sessions = app.state.sessions
    manager = StudentStateManager(sessions, settings)
    knowledge_graph = GrammarKnowledgeGraph(sessions)
    analyzer = GrammarAnalyzer(knowledge_graph)
    retriever = app.state.retrieval_runtime.current()
    trace_store = ToolTraceStore(sessions)
    tools = build_agent_tools(manager, knowledge_graph, retriever, trace_store.record)
    policy = PedagogyPolicy()
    provider = app.state.model_provider
    memory = MemoryStore(sessions)

    record_model = ModelTraceRecorder(sessions, data.submission.request_id)

    def record_tool(value):
        with sessions.begin() as db:
            db.add(
                ExecutionTraceRecord(
                    request_id=data.submission.request_id, kind="tool", payload=value
                )
            )

    teacher_service = TutorTeachingService(
        provider,
        memory,
        retriever,
        knowledge_graph,
        semaphore=app.state.model_semaphore,
        counter=app.state.token_counter,
        recorder=record_model,
        tool_recorder=record_tool,
        validation_recorder=record_model.teaching_validation,
        teaching_mode=settings.teaching_mode,
    )
    teaching_provider = GatewayProvider(
        ModelGateway(
            provider,
            semaphore=app.state.model_semaphore,
            counter=app.state.token_counter,
            recorder=record_model,
        ),
        "teaching",
    )
    evaluator_provider = GatewayProvider(
        ModelGateway(
            provider,
            semaphore=app.state.model_semaphore,
            counter=app.state.token_counter,
            recorder=record_model,
        ),
        "evaluator",
    )
    async with WritingWorkflow.postgres_checkpointer(settings) as saver:
        workflow = WritingWorkflow(
            store=WorkflowStore(
                sessions,
                manager,
                StageGate(analyzer, min_draft_words=settings.workflow_min_draft_words),
            ),
            manager=manager,
            planner=PlannerAgent(tools),
            analyzer=analyzer,
            policy=policy,
            teacher=TeachingAgent(
                teaching_provider, tools, policy, versioned_service=teacher_service
            ),
            evaluator=PedagogyEvaluator(evaluator_provider, policy),
            checkpointer=saver,
            max_regenerations=settings.workflow_max_regenerations,
            diagnosis_workflow=DiagnosisWorkflow(
                DiagnosisStore(sessions),
                provider,
                analyzer,
                semaphore=app.state.model_semaphore,
                counter=app.state.token_counter,
                recorder=record_model,
                tool_recorder=record_tool,
                rubric_lookup=retriever.rubric_examples,
                suspend_grammar_audit=app.state.pause_optional_grammar_audits,
                grammar_specialist_bundle=(
                    settings.grammar_specialist_bundle
                    if settings.deployment_scope == "noncommercial_research" else None
                ),
            ),
            memory=memory,
        )
        return await workflow.run(
            session_id=session_id,
            student_id=data.student_id,
            submission=data.submission,
        )
