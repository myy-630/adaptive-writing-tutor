"""Private data lifecycle and ten-minute operational signals; no model calls."""

import asyncio
import logging
import math
from datetime import UTC, datetime, timedelta
from uuid import NAMESPACE_URL, UUID, uuid5

from sqlalchemy import delete, inspect, select, text, update

from app.core.errors import DomainError
from app.db.base import Base
from app.models import (
    StudentRecord,
    TeachingSessionRecord,
    WritingTaskRecord,
)
from app.tutor.memory import MemoryStore
from app.tutor.models import (
    AnalysisJobRecord,
    ExecutionTraceRecord,
)

logger = logging.getLogger(__name__)


def operational_snapshot(sessions) -> dict:
    now = datetime.now(UTC)
    cutoff = now - timedelta(minutes=10)
    with sessions() as db:
        jobs = db.scalars(
            select(AnalysisJobRecord).where(AnalysisJobRecord.created_at >= cutoff)
        ).all()
        waits = sorted(
            max(0, ((job.started_at or now) - job.created_at).total_seconds()) for job in jobs
        )
        models = db.scalars(
            select(ExecutionTraceRecord).where(
                ExecutionTraceRecord.kind == "model", ExecutionTraceRecord.created_at >= cutoff
            )
        ).all()
        failed = sum(job.status == "failed" for job in jobs)
        limited = sum(item.payload.get("error_code") == "model_rate_limited" for item in models)
        stale = (
            db.scalar(
                select(ExecutionTraceRecord.id)
                .where(
                    ExecutionTraceRecord.kind == "invariant",
                    ExecutionTraceRecord.payload["event"].as_string() == "stale_result_published",
                    ExecutionTraceRecord.created_at >= cutoff,
                )
                .limit(1)
            )
            is not None
        )
        # Only projections owned by the validated updater are checked; legacy rows stay unknown.
        from app.models import AbilityStateRecord, KnowledgeStateRecord
        from app.tutor.models import EvidenceValidationRecord, StudentStateVersionRecord

        violations = 0
        states = db.scalars(select(StudentStateVersionRecord)).all()
        for state in states:
            for target in state.watermark:
                receipts = db.scalars(
                    select(EvidenceValidationRecord).where(
                        EvidenceValidationRecord.student_id == state.student_id,
                        EvidenceValidationRecord.target == target,
                        EvidenceValidationRecord.status == "valid",
                    )
                ).all()
                if target.startswith("ability:"):
                    row = db.get(AbilityStateRecord, (state.student_id, target[8:]))
                else:
                    row = db.get(KnowledgeStateRecord, (state.student_id, target))
                violations += int(row is None or row.evidence_count != len(receipts))
        failure_rate = failed / len(jobs) if jobs else 0
        rate_limit_rate = limited / len(models) if models else 0
        p95 = waits[max(0, math.ceil(len(waits) * 0.95) - 1)] if waits else 0
        alerts = []
        if failure_rate > 0.02:
            alerts.append("job_failure_rate")
        if p95 > 60:
            alerts.append("queue_wait_p95")
        if stale:
            alerts.append("stale_result_published")
        if violations:
            alerts.append("unvalidated_state_projection")
        if rate_limit_rate > 0.05:
            alerts.append("model_rate_limit")
        return {
            "window_minutes": 10,
            "jobs": len(jobs),
            "failed_jobs": failed,
            "failure_rate": failure_rate,
            "queue_wait_p95_seconds": p95,
            "model_calls": len(models),
            "rate_limit_rate": rate_limit_rate,
            "state_projection_violations": violations,
            "alerts": alerts,
            "pause_optional_grammar_audits": rate_limit_rate > 0.05,
        }


def delete_student_data(sessions, student_id: UUID) -> None:
    """Called only by an authenticated, explicit account deletion request."""
    with sessions.begin() as db:
        student = db.get(StudentRecord, student_id, with_for_update=True)
        if student is None:
            raise DomainError("student_missing", "Student not found", 404)
        session_rows = db.scalars(
            select(TeachingSessionRecord).where(TeachingSessionRecord.student_id == student_id)
        ).all()
        for task_id in {row.task_id for row in session_rows}:
            key = uuid5(NAMESPACE_URL, f"student-task:{student_id}:{task_id}").int & ((1 << 63) - 1)
            if not db.scalar(text("SELECT pg_try_advisory_xact_lock(:key)"), {"key": key}):
                raise DomainError(
                    "analysis_in_progress", "Wait for active analysis before deletion", 409
                )
        if db.scalar(
            select(AnalysisJobRecord.id)
            .where(
                AnalysisJobRecord.student_id == student_id,
                AnalysisJobRecord.status.in_(["queued", "running"]),
            )
            .limit(1)
        ):
            raise DomainError(
                "analysis_in_progress", "Wait for active analysis before deletion", 409
            )
        owned = set(
            db.scalars(
                select(WritingTaskRecord.id).where(WritingTaskRecord.owner_student_id == student_id)
            )
        )
        shared = set(
            db.scalars(
                select(TeachingSessionRecord.task_id).where(
                    TeachingSessionRecord.task_id.in_(owned),
                    TeachingSessionRecord.student_id != student_id,
                )
            )
        )
        db.execute(
            update(WritingTaskRecord)
            .where(WritingTaskRecord.id.in_(shared))
            .values(owner_student_id=None)
        )
        roots = {
            "students": {student_id},
            "teaching_sessions": {row.id for row in session_rows},
            "writing_tasks": owned - shared,
        }
        for root_name in (
            "drafts",
            "workflow_events",
            "diagnosis_reports",
            "writing_issues",
            "learning_evidence",
        ):
            root_table = Base.metadata.tables[root_name]
            roots[root_name] = set(
                db.scalars(select(root_table.c.id).where(root_table.c.student_id == student_id))
            )
        thread_ids = [str(value) for value in roots["workflow_events"]]
        existing_tables = set(inspect(db.connection()).get_table_names())
        for table_name in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
            if table_name in existing_tables and thread_ids:
                db.execute(
                    text(f"DELETE FROM {table_name} WHERE thread_id = ANY(:ids)"),
                    {"ids": thread_ids},
                )
        # FK ordering deletes dependent notes, traces, receipts and projections before roots.
        from sqlalchemy import or_

        for table in reversed(Base.metadata.sorted_tables):
            predicates = []
            if table.name in roots and "id" in table.c:
                predicates.append(table.c.id.in_(roots[table.name]))
            for column in table.c:
                for foreign_key in column.foreign_keys:
                    target = foreign_key.column.table.name
                    if target in roots:
                        predicates.append(column.in_(roots[target]))
            if predicates:
                db.execute(delete(table).where(or_(*predicates)))


async def maintenance_loop(app) -> None:
    last_retention = None
    while True:
        try:
            snapshot = await asyncio.to_thread(operational_snapshot, app.state.sessions)
            app.state.pause_optional_grammar_audits = snapshot["pause_optional_grammar_audits"]
            if snapshot["alerts"]:
                logger.error("tutor operational alerts: %s", snapshot)
            today = datetime.now(UTC).date()
            if today != last_retention:
                await asyncio.to_thread(MemoryStore(app.state.sessions).expire_conversations)
                last_retention = today
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("tutor maintenance failed")
        await asyncio.sleep(60)
