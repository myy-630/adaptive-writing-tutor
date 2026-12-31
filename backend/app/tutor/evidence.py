"""Only scored, reviewed, independent opportunities change long-term skill estimates."""

from datetime import UTC, datetime, timedelta
from uuid import NAMESPACE_URL, UUID, uuid5

from sqlalchemy import select

from app.core.errors import DomainError
from app.domain.enums import AbilityDimension, EvidenceOutcome, TeachingMode
from app.domain.schemas import LearningEvidence
from app.models import (
    AbilityStateRecord,
    DraftRecord,
    KnowledgeNodeRecord,
    KnowledgeStateRecord,
    LearningEvidenceRecord,
    StudentRecord,
    TeachingSessionRecord,
    WorkflowEventRecord,
    WritingTaskRecord,
)
from app.services.student_state.tracing import evidence_confidence, update_ability, update_bkt
from app.tutor.models import (
    EvidenceValidationRecord,
    ExerciseItemRecord,
    ExerciseOpportunityRecord,
    StudentStateVersionRecord,
    TeachingTurnRecord,
)

TRACKABLE = {
    "simple_past",
    "subject_verb_agreement",
    "article_usage",
    "sentence_boundary",
    "identify_subject_predicate",
}


class EvidenceService:
    def __init__(self, sessions, settings) -> None:
        self.sessions, self.settings = sessions, settings

    def offer(self, student_id: UUID, session_id: UUID, skill_id: str) -> dict | None:
        if skill_id not in TRACKABLE:
            return None
        with self.sessions.begin() as db:
            student = db.get(StudentRecord, student_id, with_for_update=True)
            session = db.get(TeachingSessionRecord, session_id)
            if student is None or session is None or session.student_id != student_id:
                raise DomainError("session_missing", "Session not found", 404)
            pending = db.scalar(
                select(ExerciseOpportunityRecord).where(
                    ExerciseOpportunityRecord.student_id == student_id,
                    ExerciseOpportunityRecord.session_id == session_id,
                    ExerciseOpportunityRecord.skill_id == skill_id,
                    ExerciseOpportunityRecord.answered_at.is_(None),
                )
            )
            if pending:
                item = db.get(ExerciseItemRecord, pending.item_id)
                return (
                    {"opportunity_id": str(pending.id), "skill_id": skill_id, "prompt": item.prompt}
                    if item and item.reviewed
                    else None
                )
            used = select(ExerciseOpportunityRecord.item_id).where(
                ExerciseOpportunityRecord.student_id == student_id
            )
            item = db.scalar(
                select(ExerciseItemRecord)
                .where(
                    ExerciseItemRecord.skill_id == skill_id,
                    ExerciseItemRecord.reviewed.is_(True),
                    ExerciseItemRecord.reviewer.is_not(None),
                    ExerciseItemRecord.reviewer != "",
                    ExerciseItemRecord.id.not_in(used),
                )
                .order_by(ExerciseItemRecord.id)
                .limit(1)
            )
            if item is None or not item.reviewer:
                return None
            opportunity = ExerciseOpportunityRecord(
                student_id=student_id,
                session_id=session_id,
                task_id=session.task_id,
                item_id=item.id,
                skill_id=skill_id,
                diagnostic=item.diagnostic,
                hint_level=0,
            )
            db.add(opportunity)
            db.flush()
            return {
                "opportunity_id": str(opportunity.id),
                "skill_id": skill_id,
                "prompt": item.prompt,
            }

    def answer(self, student_id: UUID, opportunity_id: UUID, answer: str) -> dict:
        if not answer.strip() or len(answer) > 4000:
            raise DomainError("invalid_answer", "Provide a bounded exercise answer", 422)
        with self.sessions.begin() as db:
            db.get(StudentRecord, student_id, with_for_update=True)
            opportunity = db.get(ExerciseOpportunityRecord, opportunity_id, with_for_update=True)
            if opportunity is None or opportunity.student_id != student_id:
                raise DomainError("opportunity_missing", "Exercise opportunity not found", 404)
            if opportunity.answer is not None:
                if opportunity.answer != answer:
                    raise DomainError(
                        "answer_conflict", "This opportunity was already answered", 409
                    )
                return {"outcome": opportunity.outcome, "replayed": True}
            item = db.get(ExerciseItemRecord, opportunity.item_id)
            node = db.get(KnowledgeNodeRecord, opportunity.skill_id)
            if (
                item is None
                or not item.reviewed
                or not item.reviewer
                or not node
                or not node.trackable
                or opportunity.hint_level != 0
            ):
                raise DomainError(
                    "evidence_unverified",
                    "Exercise is not eligible for an independent observation",
                    409,
                )
            normalized = " ".join(answer.casefold().split())
            correct = normalized in {
                " ".join(value.casefold().split()) for value in item.accepted_answers
            }
            now = datetime.now(UTC)
            opportunity.answer, opportunity.answered_at = answer, now
            opportunity.outcome = "success" if correct else "failure"
            evidence = LearningEvidence(
                id=uuid5(NAMESPACE_URL, f"opportunity:{opportunity.id}:{opportunity.skill_id}"),
                student_id=student_id,
                session_id=opportunity.session_id,
                knowledge_node_id=opportunity.skill_id,
                outcome=EvidenceOutcome.SUCCESS if correct else EvidenceOutcome.FAILURE,
                hint_level=0,
                independent_revision=True,
                observed_at=now,
            )
            db.add(LearningEvidenceRecord(**evidence.model_dump()))
            db.flush()
            db.add(
                EvidenceValidationRecord(
                    evidence_id=evidence.id,
                    student_id=student_id,
                    opportunity_id=opportunity.id,
                    target=opportunity.skill_id,
                    status="valid",
                    payload={
                        "item_id": item.id,
                        "item_version": item.version,
                        "prompt": item.prompt,
                        "answer": answer,
                        "accepted_answers": item.accepted_answers,
                        "independence": "server_scored_unassisted_opportunity",
                        "diagnostic": opportunity.diagnostic,
                        "task_id": str(opportunity.task_id),
                        "rubric_version": "exact-answer-v1",
                    },
                )
            )
            db.flush()
            self._replay_skill(db, student_id, opportunity.skill_id)
            return {
                "outcome": opportunity.outcome,
                "explanation": item.explanation,
                "replayed": False,
            }

    def retract(self, evidence_id: UUID, reason: str) -> None:
        if not reason.strip():
            raise ValueError("retraction requires a reason")
        with self.sessions.begin() as db:
            value = db.get(EvidenceValidationRecord, evidence_id)
            if value is None:
                raise DomainError("evidence_missing", "Validated evidence not found", 404)
            db.get(StudentRecord, value.student_id, with_for_update=True)
            value.status, value.retraction_reason = "retracted", reason
            db.flush()
            if value.target.startswith("ability:"):
                self._replay_ability(db, value.student_id, AbilityDimension(value.target[8:]))
            else:
                self._replay_skill(db, value.student_id, value.target)

    def observe_independent_rubric(self, request_id: UUID) -> bool:
        """Consume server-generated rubric evidence only from unassisted, reviewed tasks."""
        from app.tutor.models import DiagnosisReportRecord

        with self.sessions.begin() as db:
            event = db.get(WorkflowEventRecord, request_id)
            if not event or not event.context_snapshot or not event.stage_outcome:
                return False
            db.get(StudentRecord, event.student_id, with_for_update=True)
            session = db.get(TeachingSessionRecord, event.session_id)
            report = db.scalar(
                select(DiagnosisReportRecord).where(DiagnosisReportRecord.request_id == request_id)
            )
            draft_id = event.context_snapshot.get("draft_id")
            draft = db.get(DraftRecord, UUID(draft_id)) if draft_id else None
            task = db.get(WritingTaskRecord, session.task_id) if session else None
            raw = event.stage_outcome.get("evidence")
            assistance = (
                db.scalar(
                    select(TeachingTurnRecord.id)
                    .where(
                        TeachingTurnRecord.student_id == event.student_id,
                        TeachingTurnRecord.task_id == session.task_id,
                        TeachingTurnRecord.role == "teaching",
                        TeachingTurnRecord.hint_level > 0,
                    )
                    .limit(1)
                )
                if session
                else None
            )
            if (
                not session
                or session.mode != TeachingMode.INDEPENDENT
                or assistance
                or not report
                or report.status != "complete"
                or not draft
                or not task
                or not task.task_spec.get("teacher_reviewed")
                or not raw
                or raw.get("rubric_score") is None
                or raw.get("ability_dimension") is None
            ):
                return False
            evidence = LearningEvidence.model_validate(raw)
            if evidence.ability_dimension is None:
                return False
            target = f"ability:{evidence.ability_dimension.value}"
            rubric_context = {
                "grade": task.grade,
                "genre": task.genre,
                "rubric_version": task.task_spec.get("rubric_version", "observable-writing-v1"),
            }
            previous_receipts = db.scalars(
                select(EvidenceValidationRecord).where(
                    EvidenceValidationRecord.student_id == event.student_id,
                    EvidenceValidationRecord.target == target,
                    EvidenceValidationRecord.status == "valid",
                )
            ).all()
            if any(
                value.payload.get("rubric_context") != rubric_context for value in previous_receipts
            ):
                return False  # Preserve process scoring; do not mix incomparable EMA observations.
            opportunity = uuid5(NAMESPACE_URL, f"writing:{draft.id}:{target}")
            prior = db.scalar(
                select(EvidenceValidationRecord).where(
                    EvidenceValidationRecord.opportunity_id == opportunity,
                    EvidenceValidationRecord.target == target,
                )
            )
            if prior:
                return False
            if db.get(LearningEvidenceRecord, evidence.id) is None:
                db.add(LearningEvidenceRecord(**evidence.model_dump()))
                db.flush()
            db.add(
                EvidenceValidationRecord(
                    evidence_id=evidence.id,
                    student_id=event.student_id,
                    opportunity_id=opportunity,
                    target=target,
                    status="valid",
                    payload={
                        "rubric_context": rubric_context,
                        "source_request_id": str(request_id),
                        "draft_id": str(draft.id),
                        "draft_version": draft.version,
                        "task_id": str(task.id),
                        "rubric_version": (event.stage_outcome.get("rubric") or {}).get(
                            "version", "observable-writing-v1"
                        ),
                        "independence": "independent_mode_no_recorded_task_assistance",
                    },
                )
            )
            db.flush()
            self._replay_ability(db, event.student_id, evidence.ability_dimension)
            return True

    def _replay_ability(self, db, student_id, dimension):
        events = db.scalars(
            select(LearningEvidenceRecord)
            .join(
                EvidenceValidationRecord,
                EvidenceValidationRecord.evidence_id == LearningEvidenceRecord.id,
            )
            .where(
                LearningEvidenceRecord.student_id == student_id,
                EvidenceValidationRecord.target == f"ability:{dimension.value}",
                EvidenceValidationRecord.status == "valid",
            )
            .order_by(LearningEvidenceRecord.observed_at, LearningEvidenceRecord.id)
        ).all()
        row = db.get(AbilityStateRecord, (student_id, dimension), with_for_update=True)
        if row is None:
            return
        score = self.settings.ability_initial_score
        for evidence in events:
            score = update_ability(score, evidence.rubric_score, self.settings)
        row.rubric_score, row.evidence_count = score, len(events)
        row.confidence = evidence_confidence(len(events), self.settings)
        row.updated_at = events[-1].observed_at if events else datetime.now(UTC)
        version = db.get(StudentStateVersionRecord, student_id)
        if version is None:
            version = StudentStateVersionRecord(student_id=student_id, version=0, watermark={})
            db.add(version)
        version.version += 1
        version.watermark = {
            **version.watermark,
            f"ability:{dimension.value}": str(events[-1].id) if events else None,
        }

    def _replay_skill(self, db, student_id: UUID, skill_id: str) -> None:
        events = db.execute(
            select(LearningEvidenceRecord, EvidenceValidationRecord, ExerciseOpportunityRecord)
            .join(
                EvidenceValidationRecord,
                EvidenceValidationRecord.evidence_id == LearningEvidenceRecord.id,
            )
            .join(
                ExerciseOpportunityRecord,
                ExerciseOpportunityRecord.id == EvidenceValidationRecord.opportunity_id,
            )
            .where(
                LearningEvidenceRecord.student_id == student_id,
                EvidenceValidationRecord.target == skill_id,
                EvidenceValidationRecord.status == "valid",
            )
            .order_by(LearningEvidenceRecord.observed_at, LearningEvidenceRecord.id)
        ).all()
        row = db.get(KnowledgeStateRecord, (student_id, skill_id), with_for_update=True)
        if row is None:
            row = KnowledgeStateRecord(student_id=student_id, node_id=skill_id)
            db.add(row)
        mastery = self.settings.bkt_initial_mastery
        successes: list[tuple[LearningEvidenceRecord, ExerciseOpportunityRecord]] = []
        failures: list[tuple[LearningEvidenceRecord, ExerciseOpportunityRecord]] = []
        path_mastered = False
        for index, (evidence, _validation, opportunity) in enumerate(events):
            success = evidence.outcome == EvidenceOutcome.SUCCESS
            config = (
                self.settings.model_copy(update={"bkt_learn": 0})
                if opportunity.diagnostic
                else self.settings
            )
            mastery = update_bkt(mastery, success, config)
            (successes if success else failures).append((evidence, opportunity))
            recent = [
                event
                for event, _ in failures
                if event.observed_at >= evidence.observed_at - timedelta(days=30)
            ]
            qualified = [
                (event, item)
                for event, item in successes
                if not failures or event.observed_at > failures[-1][0].observed_at
            ]
            diverse = len({item.task_id for _, item in qualified}) >= 2
            reopened = len(recent) >= 2 and len(qualified) < 2
            if path_mastered:
                path_mastered = mastery >= 0.65 and not reopened
            else:
                path_mastered = mastery >= 0.8 and index + 1 >= 3 and diverse and not reopened
        row.mastery, row.evidence_count = mastery, len(events)
        row.confidence = evidence_confidence(len(events), self.settings)
        row.occurrence_count = len(events)
        row.independent_discovery_count = 0
        row.independent_revision_count = len(successes)
        row.hint_level_total = row.micro_lesson_count = row.post_lesson_success_count = 0
        row.transfer_success_count = sum(not opportunity.diagnostic for _, opportunity in successes)
        row.next_essay_recurrence_count = 0
        row.last_success_at = successes[-1][0].observed_at if successes else None
        row.last_failure_at = failures[-1][0].observed_at if failures else None
        row.last_evidence_at = events[-1][0].observed_at if events else None
        row.path_mastered = path_mastered
        state = db.get(StudentStateVersionRecord, student_id)
        if state is None:
            state = StudentStateVersionRecord(student_id=student_id, version=0, watermark={})
            db.add(state)
        state.version += 1
        state.watermark = {**state.watermark, skill_id: str(events[-1][0].id) if events else None}
