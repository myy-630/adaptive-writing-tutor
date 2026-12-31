from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.core.errors import DomainError
from app.domain.enums import TeachingStage
from app.domain.schemas import LearningEvidence
from app.models import DraftRecord, TeachingSessionRecord, WorkflowEventRecord, WritingTaskRecord
from app.services.student_state.manager import StudentStateManager
from app.tutor.alignment import text_hash
from app.workflows.ability_rubric import RubricAssessment
from app.workflows.draft_comparison import DraftComparison
from app.workflows.schemas import WorkflowResult, WorkflowSubmission
from app.workflows.stage_gate import StageGate, StageOutcome


def advisory_lock_key(request_id: UUID) -> int:
    return request_id.int & ((1 << 63) - 1)


class WorkflowStore:
    """Owns workflow event idempotency and transactional stage/draft writes."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        state_manager: StudentStateManager,
        stage_gate: StageGate,
    ) -> None:
        self.sessions = sessions
        self.state_manager = state_manager
        self.stage_gate = stage_gate

    @contextmanager
    def task_lock(self, session_id: UUID, student_id: UUID):
        with self.sessions() as db:
            session = db.get(TeachingSessionRecord, session_id)
            if session is None or session.student_id != student_id:
                raise DomainError("session_missing", "Session not found", 404)
            key = uuid5(NAMESPACE_URL, f"student-task:{student_id}:{session.task_id}")
        with self.run_lock(key):
            yield

    @contextmanager
    def run_lock(self, request_id: UUID) -> Iterator[None]:
        """Serialize concurrent runs of one request without changing durable event state."""
        engine = self.sessions.kw["bind"]
        key = advisory_lock_key(request_id)
        with engine.connect() as connection:
            acquired = connection.scalar(text("SELECT pg_try_advisory_lock(:key)"), {"key": key})
            connection.commit()
            if not acquired:
                raise DomainError("request_in_progress", "Workflow request is already running", 409)
            try:
                yield
            finally:
                connection.scalar(text("SELECT pg_advisory_unlock(:key)"), {"key": key})
                connection.commit()

    def register(
        self, session_id: UUID, student_id: UUID, submission: WorkflowSubmission
    ) -> WorkflowResult | None:
        payload = submission.model_dump(mode="json")
        try:
            with self.sessions.begin() as db:
                event = db.get(WorkflowEventRecord, submission.request_id)
                if event is not None:
                    if (
                        event.session_id != session_id
                        or event.student_id != student_id
                        or event.payload != payload
                    ):
                        raise DomainError("request_conflict", "Request ID was already used", 409)
                    return WorkflowResult.model_validate(event.result) if event.result else None
                session = db.get(TeachingSessionRecord, session_id, with_for_update=True)
                if session is None or session.student_id != student_id:
                    raise DomainError("session_missing", "Teaching session was not found", 404)
                if session.completed_at is not None:
                    raise DomainError("session_completed", "Teaching session is complete", 409)
                db.add(
                    WorkflowEventRecord(
                        id=submission.request_id,
                        session_id=session_id,
                        student_id=student_id,
                        payload=payload,
                        stage_before=session.stage.value,
                    )
                )
        except IntegrityError as exc:
            with self.sessions() as db:
                event = db.get(WorkflowEventRecord, submission.request_id)
                if (
                    event is not None
                    and event.session_id == session_id
                    and event.student_id == student_id
                    and event.payload == payload
                ):
                    return WorkflowResult.model_validate(event.result) if event.result else None
            raise DomainError("request_conflict", "Request ID was already used", 409) from exc
        return None

    def apply(self, request_id: UUID, *, diagnostic_routing: bool = False) -> StageOutcome:
        with self.sessions.begin() as db:
            event = db.get(WorkflowEventRecord, request_id, with_for_update=True)
            if event is None:
                raise DomainError("request_missing", "Workflow request was not registered", 404)
            if event.applied:
                if event.stage_outcome is None:
                    raise DomainError("outcome_missing", "Applied event has no outcome", 500)
                outcome = self._outcome(event.stage_outcome)
            else:
                outcome = self._apply_new(db, event, diagnostic_routing)
        return outcome

    def _apply_new(
        self, db: Session, event: WorkflowEventRecord, diagnostic_routing: bool = False
    ) -> StageOutcome:
        session = db.get(TeachingSessionRecord, event.session_id, with_for_update=True)
        if session is None or session.student_id != event.student_id:
            raise DomainError("session_missing", "Teaching session was not found", 404)
        if session.stage.value != event.stage_before:
            raise DomainError("stage_conflict", "Session stage changed before request", 409)
        task = db.get(WritingTaskRecord, session.task_id)
        if task is None:
            raise DomainError("task_missing", "Writing task was not found", 404)
        current, first = self._drafts(db, session)
        previous = db.scalar(
            select(WorkflowEventRecord)
            .where(
                WorkflowEventRecord.session_id == event.session_id,
                WorkflowEventRecord.stage_before == event.stage_before,
                WorkflowEventRecord.completed.is_(True),
                WorkflowEventRecord.result["blocked"].as_boolean().is_(False),
                WorkflowEventRecord.id != event.id,
            )
            .order_by(WorkflowEventRecord.created_at.desc(), WorkflowEventRecord.id.desc())
            .limit(1)
        )
        prior_policy = previous.policy_decision if previous else None
        submission = WorkflowSubmission.model_validate(event.payload)
        existing_draft = (
            db.get(DraftRecord, session.current_draft_id) if session.current_draft_id else None
        )
        current_version = existing_draft.version if existing_draft else 0
        if (
            submission.based_on_version is not None
            and submission.based_on_version != current_version
        ):
            raise DomainError(
                "draft_version_conflict", "This page is based on an older draft; reload it", 409
            )
        if submission.text and len(submission.text.split()) > 1200:
            raise DomainError("draft_over_budget", "The draft limit is 1200 English words", 422)
        redraft_review = False
        if diagnostic_routing and existing_draft:
            # Follow the specific submission that placed THIS draft on THIS stage.
            # Browsing or activating an earlier, unrelated version must not switch it into review.
            source_event = db.scalar(
                select(WorkflowEventRecord)
                .where(
                    WorkflowEventRecord.session_id == session.id,
                    WorkflowEventRecord.completed.is_(True),
                    WorkflowEventRecord.result["draft_id"].as_string() == str(existing_draft.id),
                    WorkflowEventRecord.result["stage"].as_string() == session.stage.value,
                )
                .order_by(WorkflowEventRecord.created_at.desc(), WorkflowEventRecord.id.desc())
                .limit(1)
            )
            redraft_review = (
                submission.kind == "finalize" and session.stage == TeachingStage.FINAL_EVALUATION
            ) or bool(source_event and (source_event.context_snapshot or {}).get("redraft_review"))
        outcome = self.stage_gate.assess(
            request_id=event.id,
            student_id=event.student_id,
            session_id=event.session_id,
            observed_at=event.created_at,
            stage=session.stage,
            mode=session.mode,
            submission=submission,
            task_genre=task.genre,
            task_required_points=task.required_points,
            current_draft=current,
            first_draft=first,
            needs_transfer=bool(prior_policy and prior_policy.get("needs_practice")),
            transfer_node_id=(
                str(prior_policy.get("target_knowledge_node_id"))
                if prior_policy and prior_policy.get("target_knowledge_node_id")
                else None
            ),
            prior_hint_level=int(prior_policy.get("scaffold_level", 0)) if prior_policy else 0,
            redraft_review=redraft_review,
        )
        if (
            submission.text
            and session.stage != TeachingStage.PROMPT_ANALYSIS
            and (current is None or text_hash(current) != text_hash(submission.text))
        ):
            version = (
                db.scalar(
                    select(func.max(DraftRecord.version)).where(
                        DraftRecord.student_id == event.student_id,
                        DraftRecord.task_id == session.task_id,
                    )
                )
                or 0
            )
            draft = DraftRecord(
                id=uuid4(),
                student_id=event.student_id,
                task_id=session.task_id,
                version=version + 1,
                content=submission.text,
            )
            db.add(draft)
            session.current_draft_id = draft.id
        db.flush()
        applied_draft = (
            db.get(DraftRecord, session.current_draft_id) if session.current_draft_id else None
        )
        event.context_snapshot = {
            "draft_id": str(applied_draft.id) if applied_draft else None,
            "draft_version": applied_draft.version if applied_draft else 0,
            "task_id": str(task.id),
            "submitted_stage": event.stage_before,
        }
        if redraft_review or (
            diagnostic_routing
            and session.stage == TeachingStage.SECOND_DRAFT
            and submission.kind == "response"
            and outcome.passed
        ):
            event.context_snapshot = {
                **event.context_snapshot,
                "redraft_review": True,
                "review_input_valid": outcome.passed,
            }
            # Publish the destination only after checking the new draft, including on retries.
            outcome = replace(outcome, stage_after=session.stage, completed=False, comparison=None)
        session.stage = outcome.stage_after
        if outcome.completed:
            session.completed_at = datetime.now(UTC)
        event.applied = True
        event.stage_outcome = {
            "stage_after": outcome.stage_after.value,
            "passed": outcome.passed,
            "completed": outcome.completed,
            "feedback": outcome.feedback,
            "evidence": outcome.evidence.model_dump(mode="json") if outcome.evidence else None,
            "comparison": outcome.comparison.model_dump(mode="json")
            if outcome.comparison
            else None,
            "rubric": outcome.rubric.model_dump(mode="json") if outcome.rubric else None,
        }
        return outcome

    def context(self, request_id: UUID) -> dict[str, object]:
        with self.sessions() as db:
            event = db.get(WorkflowEventRecord, request_id)
            if event is None:
                raise DomainError("request_missing", "Workflow request was not registered", 404)
            session = db.get(TeachingSessionRecord, event.session_id)
            if session is None:
                raise DomainError("session_missing", "Teaching session was not found", 404)
            task = db.get(WritingTaskRecord, session.task_id)
            if task is None:
                raise DomainError("task_missing", "Writing task was not found", 404)
            current, first = self._drafts(db, session)
            frozen = event.context_snapshot or {}
            frozen_draft = (
                db.get(DraftRecord, UUID(frozen["draft_id"])) if frozen.get("draft_id") else None
            )
            if frozen_draft is not None:
                current = frozen_draft.content
            return {
                "request_id": str(event.id),
                "session_id": str(event.session_id),
                "student_id": str(event.student_id),
                "submission": event.payload,
                "stage": session.stage.value,
                "mode": session.mode.value,
                "task_prompt": task.prompt,
                "task_genre": task.genre,
                "current_draft": current or "",
                "first_draft": first or "",
                "draft_id": str(frozen_draft.id) if frozen_draft else "",
                "draft_version": frozen_draft.version if frozen_draft else 0,
                "submitted_stage": event.stage_before,
                "redraft_review": bool(frozen.get("redraft_review")),
            }

    def enforce_report(self, request_id: UUID, report) -> dict:
        from app.tutor.essay_status import finding_dimension
        from app.tutor.grammar_corrections import is_expression_advice
        from app.tutor.models import DiagnosisReportRecord, WritingIssueRecord
        from app.tutor.schemas import DiagnosticKind
        from app.workflows.redraft_review import review_destination

        with self.sessions.begin() as db:
            event = db.get(WorkflowEventRecord, request_id, with_for_update=True)
            if event is None or event.stage_outcome is None:
                raise DomainError(
                    "outcome_missing", "The request has no applied stage outcome", 409
                )
            session = db.get(TeachingSessionRecord, event.session_id, with_for_update=True)
            if session is None:
                raise DomainError("session_missing", "Session not found", 404)
            review = event.context_snapshot or {}
            if review.get("draft_id") and str(session.current_draft_id) != review["draft_id"]:
                raise DomainError("draft_superseded", "A newer draft has replaced this result", 409)
            if report is not None and (
                session.current_draft_id != report.draft.id or report.request_id != request_id
            ):
                raise DomainError(
                    "report_mismatch", "Diagnosis does not match this submission", 409
                )
            # A queued submission may have passed the old linear gate before a worker restarted.
            if (
                not review.get("redraft_review")
                and event.stage_outcome["passed"]
                and (
                    (
                        event.stage_before == "second_draft"
                        and event.payload.get("kind") == "response"
                    )
                    or (
                        event.stage_before == "final_evaluation"
                        and event.payload.get("kind") == "finalize"
                    )
                )
            ):
                review = {**review, "redraft_review": True, "review_input_valid": True}
                event.context_snapshot = review
            ready_for_evaluation = False
            if review.get("redraft_review") and review.get("review_input_valid"):
                submitted_stage = TeachingStage(event.stage_before)
                destination, feedback = review_destination(report)
                ready_for_evaluation = destination == TeachingStage.FINAL_EVALUATION
                completed = ready_for_evaluation and event.payload.get("kind") == "finalize"
                passed = completed or (
                    destination is not None
                    and destination != submitted_stage
                    and submitted_stage != TeachingStage.FINAL_EVALUATION
                )
                session.stage = destination or TeachingStage.SECOND_DRAFT
                session.completed_at = datetime.now(UTC) if completed else None
                outcome = dict(event.stage_outcome)
                outcome.update(
                    stage_after=session.stage.value,
                    completed=completed,
                    passed=passed,
                    feedback=feedback,
                    comparison=None,
                )
                if outcome.get("evidence") and not passed:
                    outcome["evidence"] = {**outcome["evidence"], "outcome": "uncertain"}
                event.stage_outcome = outcome
            if report is None:
                if not review.get("redraft_review"):
                    raise DomainError(
                        "diagnosis_missing", "这版作文的诊断报告尚未生成，请重试。", 503
                    )
                return self._report_state(event, session)
            relevant = {
                "grammar_revision": DiagnosticKind.GRAMMAR,
                "structure_revision": DiagnosticKind.STRUCTURE,
                "content_expansion": DiagnosticKind.CONTENT,
            }.get(event.stage_before)
            branch = next((value for value in report.results if value.kind == relevant), None)
            current_findings = [
                item
                for item in report.findings
                if item.kind == relevant
                and (finding_dimension(item) == relevant or is_expression_advice(item))
            ]
            # Pending observations are not confirmed errors. Keep them in
            # the report without blocking an otherwise complete revision or counting
            # their uncertainty as evidence of a successful correction.
            actionable = [
                item
                for item in current_findings
                if item.verification_status == "verified"
                and (relevant != DiagnosticKind.GRAMMAR or not is_expression_advice(item))
            ]
            pending = relevant is not None and (
                branch is None or branch.status != "complete" or bool(actionable)
            )
            incomplete_final = (
                session.stage == TeachingStage.FINAL_EVALUATION and report.status != "complete"
            )
            if not review.get("redraft_review") and (pending or incomplete_final):
                session.stage = TeachingStage(event.stage_before)
                session.completed_at = None
                outcome = dict(event.stage_outcome)
                outcome.update(
                    stage_after=event.stage_before,
                    passed=False,
                    completed=False,
                    feedback=(
                        "本轮分析尚未完成，请稍后重试。"
                        if branch is None or branch.status != "complete"
                        else "当前版本仍有需要检查的问题，请查看对应提示。"
                    ),
                )
                if outcome.get("evidence"):
                    outcome["evidence"] = {**outcome["evidence"], "outcome": "uncertain"}
                event.stage_outcome = outcome
            elif (
                not review.get("redraft_review")
                and relevant
                in {DiagnosticKind.GRAMMAR, DiagnosticKind.STRUCTURE, DiagnosticKind.CONTENT}
                and current_findings
            ):
                outcome = dict(event.stage_outcome)
                if outcome.get("passed"):
                    has_pending = any(
                        item.verification_status == "pending_review" for item in current_findings
                    )
                    has_advice = any(is_expression_advice(item) for item in current_findings)
                    dimension = {
                        DiagnosticKind.GRAMMAR: "语法",
                        DiagnosticKind.STRUCTURE: "结构",
                        DiagnosticKind.CONTENT: "内容",
                    }[relevant]
                    outcome["feedback"] = (
                        f"本轮{dimension}检查已完成，部分旧问题仍待核实。"
                        if has_pending
                        else "本轮语法检查已完成，另有表达建议供参考。"
                        if has_advice
                        else outcome["feedback"]
                    )
                    if outcome.get("evidence"):
                        outcome["evidence"] = {**outcome["evidence"], "outcome": "uncertain"}
                    event.stage_outcome = outcome
            if ready_for_evaluation or (
                not review.get("redraft_review")
                and session.stage == TeachingStage.FINAL_EVALUATION
                and report.status == "complete"
            ):
                baseline = db.scalar(
                    select(DiagnosisReportRecord)
                    .join(
                        WorkflowEventRecord,
                        WorkflowEventRecord.id == DiagnosisReportRecord.request_id,
                    )
                    .where(
                        DiagnosisReportRecord.student_id == report.draft.student_id,
                        DiagnosisReportRecord.task_id == report.draft.task_id,
                        WorkflowEventRecord.stage_before == TeachingStage.FIRST_DRAFT.value,
                    )
                    .order_by(DiagnosisReportRecord.draft_version)
                    .limit(1)
                )
                before = {
                    value["issue_id"]: value
                    for value in (baseline.payload["findings"] if baseline else [])
                    if value.get("verification_status") == "verified"
                }
                current = {
                    str(value.issue_id): value
                    for value in report.findings
                    if value.verification_status == "verified" and not is_expression_advice(value)
                }
                resolved = [
                    value
                    for issue_id, value in before.items()
                    if issue_id not in current
                    and (issue := db.get(WritingIssueRecord, UUID(issue_id))) is not None
                    and issue.current_status == "resolved"
                ]
                comparison = DraftComparison(
                    resolved=dict(
                        Counter(f"{value['kind']}:{value['issue_type']}" for value in resolved)
                    ),
                    repeated=dict(
                        Counter(
                            f"{value.kind.value}:{value.issue_type}"
                            for issue_id, value in current.items()
                            if issue_id in before
                        )
                    ),
                    new=dict(
                        Counter(
                            f"{value.kind.value}:{value.issue_type}"
                            for issue_id, value in current.items()
                            if issue_id not in before
                        )
                    ),
                    remaining_count=len(current),
                )
                outcome = dict(event.stage_outcome)
                outcome["comparison"] = comparison.model_dump(mode="json")
                if not review.get("redraft_review"):
                    outcome["feedback"] = f"作文评估完成，仍有 {len(current)} 处已确认的问题。"
                event.stage_outcome = outcome
            return self._report_state(event, session)

    @staticmethod
    def _report_state(event, session) -> dict:
        return {
            "stage": session.stage.value,
            "final_comparison": event.stage_outcome.get("comparison") or {},
            "completed": session.completed_at is not None,
            "stage_passed": bool(event.stage_outcome["passed"]),
            "feedback": event.stage_outcome["feedback"],
            "redraft_review": bool((event.context_snapshot or {}).get("redraft_review")),
        }

    def complete(
        self, request_id: UUID, result: WorkflowResult, policy_decision: dict | None
    ) -> WorkflowResult:
        with self.sessions.begin() as db:
            event = db.get(WorkflowEventRecord, request_id, with_for_update=True)
            if event is None:
                raise DomainError("request_missing", "Workflow request was not registered", 404)
            if event.result is not None:
                return WorkflowResult.model_validate(event.result)
            session = db.get(TeachingSessionRecord, event.session_id, with_for_update=True)
            if session is None:
                raise DomainError("session_missing", "Teaching session was not found", 404)
            frozen = event.context_snapshot or {}
            if frozen.get("draft_id") and str(session.current_draft_id) != frozen["draft_id"]:
                raise DomainError("draft_superseded", "A newer draft has replaced this result", 409)
            session.mode = result.mode
            event.policy_decision = policy_decision
            event.completed = True
            event.result = result.model_dump(mode="json")
            evidence = event.stage_outcome.get("evidence") if event.stage_outcome else None
        if evidence:
            self.state_manager.record_evidence(LearningEvidence.model_validate(evidence))
        return result

    @staticmethod
    def _drafts(db: Session, session: TeachingSessionRecord) -> tuple[str | None, str | None]:
        current = (
            db.get(DraftRecord, session.current_draft_id) if session.current_draft_id else None
        )
        first = db.scalar(
            select(DraftRecord)
            .where(
                DraftRecord.student_id == session.student_id,
                DraftRecord.task_id == session.task_id,
            )
            .order_by(DraftRecord.version)
            .limit(1)
        )
        return current.content if current else None, first.content if first else None

    @staticmethod
    def _outcome(raw: dict) -> StageOutcome:
        return StageOutcome(
            stage_after=TeachingStage(raw["stage_after"]),
            passed=bool(raw["passed"]),
            completed=bool(raw["completed"]),
            feedback=str(raw["feedback"]),
            evidence=(
                LearningEvidence.model_validate(raw["evidence"]) if raw.get("evidence") else None
            ),
            comparison=(
                DraftComparison.model_validate(raw["comparison"]) if raw.get("comparison") else None
            ),
            rubric=(RubricAssessment.model_validate(raw["rubric"]) if raw.get("rubric") else None),
        )
