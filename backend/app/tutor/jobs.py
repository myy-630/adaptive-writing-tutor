"""Durable PostgreSQL queue with leases; no in-memory task is the source of truth."""

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from sqlalchemy import and_, or_, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import OperationalError

from app.core.errors import DomainError
from app.models import TeachingSessionRecord, WorkflowEventRecord
from app.tutor.models import AnalysisJobRecord
from app.workflows.schemas import WorkflowSubmission, WorkflowTurnInput
from app.workflows.store import advisory_lock_key

logger = logging.getLogger(__name__)
LOCK_RETRY_DELAY = timedelta(seconds=2)


class JobQueue:
    def __init__(self, sessions, settings) -> None:
        self.sessions, self.settings = sessions, settings

    def enqueue(self, session_id, student_id, submission: WorkflowSubmission, store) -> dict:
        with store.task_lock(session_id, student_id):
            self._enqueue_locked(session_id, student_id, submission, store)
        return self.view(submission.request_id, student_id)

    def _enqueue_locked(self, session_id, student_id, submission, store):
        with self.sessions.begin() as db:
            session = db.get(TeachingSessionRecord, session_id, with_for_update=True)
            if session is None or session.student_id != student_id:
                raise DomainError("session_missing", "Session not found", 404)
            prior = db.get(WorkflowEventRecord, submission.request_id)
            if prior and (
                prior.session_id != session_id
                or prior.student_id != student_id
                or prior.payload != submission.model_dump(mode="json")
            ):
                raise DomainError("request_conflict", "Request ID was already used", 409)
            running = db.scalar(
                select(AnalysisJobRecord)
                .join(
                    TeachingSessionRecord, TeachingSessionRecord.id == AnalysisJobRecord.session_id
                )
                .where(
                    AnalysisJobRecord.student_id == student_id,
                    TeachingSessionRecord.task_id == session.task_id,
                    AnalysisJobRecord.status.in_(["queued", "running"]),
                    AnalysisJobRecord.id != submission.request_id,
                )
                .limit(1)
            )
            if running:
                raise DomainError(
                    "analysis_in_progress", "Wait for the current draft analysis to finish", 409
                )
            if prior is None:
                if session.completed_at is not None:
                    raise DomainError("session_completed", "Session is already complete", 409)
                prior = WorkflowEventRecord(
                    id=submission.request_id,
                    session_id=session_id,
                    student_id=student_id,
                    payload=submission.model_dump(mode="json"),
                    stage_before=session.stage.value,
                )
                db.add(prior)
                db.flush()
            if not prior.applied:
                store._apply_new(db, prior, diagnostic_routing=True)
            context = prior.context_snapshot or {}
            db.execute(
                insert(AnalysisJobRecord)
                .values(
                    id=submission.request_id,
                    student_id=student_id,
                    session_id=session_id,
                    draft_id=UUID(context["draft_id"]) if context.get("draft_id") else None,
                    draft_version=context.get("draft_version") or None,
                    status="complete" if prior.result else "queued",
                    result=prior.result,
                    attempts=0,
                )
                .on_conflict_do_nothing(index_elements=["id"])
            )

    def claim(self, active_job_ids: tuple[UUID, ...] = ()) -> tuple[UUID, UUID] | None:
        now = datetime.now(UTC)
        with self.sessions.begin() as db:
            eligible = select(AnalysisJobRecord).where(
                or_(
                    and_(
                        AnalysisJobRecord.status == "queued",
                        AnalysisJobRecord.attempts < self.settings.job_max_attempts,
                        or_(
                            AnalysisJobRecord.lease_until.is_(None),
                            AnalysisJobRecord.lease_until <= now,
                        ),
                    ),
                    and_(
                        AnalysisJobRecord.status == "running", AnalysisJobRecord.lease_until < now
                    ),
                )
            )
            if active_job_ids:
                eligible = eligible.where(AnalysisJobRecord.id.not_in(active_job_ids))
            job = db.scalar(
                eligible.order_by(AnalysisJobRecord.created_at)
                .with_for_update(skip_locked=True)
                .limit(1)
            )
            if not job:
                return None
            completed = db.get(WorkflowEventRecord, job.id)
            if completed and completed.result:
                job.result = completed.result
                job.error_code = None
                job.status = (
                    "partial"
                    if completed.result.get("report_status") in {"partial", "failed"}
                    else "complete"
                )
                job.lease_token = job.lease_until = None
                return None
            if job.status == "running":
                # Sleep or an event-loop stall can expire the heartbeat of a live workflow.
                # Its PostgreSQL lock survives the pause, even across worker processes.
                if not db.scalar(
                    text("SELECT pg_try_advisory_xact_lock(:key)"),
                    {"key": advisory_lock_key(job.id)},
                ):
                    job.lease_until = now + LOCK_RETRY_DELAY
                    return None
                if job.attempts >= self.settings.job_max_attempts:
                    job.status, job.error_code = "failed", "lease_retry_budget_exhausted"
                    job.lease_token = job.lease_until = None
                    return None
            token = uuid4()
            job.status, job.lease_token = "running", token
            job.error_code = None
            job.started_at = job.started_at or now
            job.lease_until = now + timedelta(seconds=self.settings.job_lease_seconds)
            job.attempts += 1
            return job.id, token

    def heartbeat(self, job_id, token) -> bool:
        with self.sessions.begin() as db:
            job = db.get(AnalysisJobRecord, job_id, with_for_update=True)
            if job is None or job.lease_token != token or job.status != "running":
                return False
            job.lease_until = datetime.now(UTC) + timedelta(seconds=self.settings.job_lease_seconds)
            return True

    def finish(self, job_id, token, result=None, error=None) -> None:
        with self.sessions.begin() as db:
            job = db.get(AnalysisJobRecord, job_id, with_for_update=True)
            if job is None or job.lease_token != token:
                return
            if isinstance(error, DomainError) and error.code == "request_in_progress":
                # The workflow never entered its execution lock; keep the budget for real attempts.
                job.status, job.error_code, job.lease_token = "queued", None, None
                job.attempts -= 1
                job.lease_until = datetime.now(UTC) + LOCK_RETRY_DELAY
                return
            if error:
                retryable = isinstance(error, DomainError) and error.status_code in {
                    429,
                    502,
                    503,
                    504,
                }
                retryable = retryable or isinstance(
                    error, (TimeoutError, ConnectionError, OperationalError)
                )
                job.status = (
                    "queued"
                    if retryable and job.attempts < self.settings.job_max_attempts
                    else "failed"
                )
                job.error_code = getattr(error, "code", type(error).__name__)
            else:
                job.result = result
                job.error_code = None
                job.status = (
                    "partial"
                    if result.get("report_status") in {"partial", "failed"}
                    else "complete"
                )
            job.lease_until, job.lease_token = None, None

    def view(self, job_id, student_id) -> dict:
        with self.sessions() as db:
            job = db.get(AnalysisJobRecord, job_id)
            if job is None or job.student_id != student_id:
                raise DomainError("job_missing", "Analysis job not found", 404)
            return {
                "job_id": str(job.id),
                "status": job.status,
                "draft_id": str(job.draft_id) if job.draft_id else None,
                "draft_version": job.draft_version,
                "error_code": job.error_code,
                "result": job.result,
            }


async def execute_claim(app, claim) -> None:
    from app.api.workflow import run_turn

    queue = JobQueue(app.state.sessions, app.state.settings)
    job_id, token = claim
    with app.state.sessions() as db:
        event = db.get(WorkflowEventRecord, job_id)
        data = WorkflowTurnInput(
            student_id=event.student_id, submission=WorkflowSubmission.model_validate(event.payload)
        )
        session_id = event.session_id

    async def renew():
        while True:
            await asyncio.sleep(max(1, app.state.settings.job_lease_seconds // 3))
            if not await asyncio.to_thread(queue.heartbeat, job_id, token):
                raise DomainError("lease_lost", "Analysis job lease was lost", 409)

    heartbeat = asyncio.create_task(renew())
    operation = asyncio.create_task(run_turn(app, session_id, data))
    try:
        done, _ = await asyncio.wait({operation, heartbeat}, return_when=asyncio.FIRST_COMPLETED)
        if heartbeat in done:
            heartbeat.result()
            raise DomainError("lease_lost", "Analysis job lease was lost", 409)
        value = operation.result()
        queue.finish(job_id, token, result=value.model_dump(mode="json"))
    except Exception as exc:
        queue.finish(job_id, token, error=exc)
    finally:
        heartbeat.cancel()
        if not operation.done():
            operation.cancel()
        await asyncio.gather(operation, heartbeat, return_exceptions=True)


async def worker_loop(app) -> None:
    queue = JobQueue(app.state.sessions, app.state.settings)
    tasks: dict[UUID, asyncio.Task[None]] = {}
    try:
        while True:
            tasks = {job_id: task for job_id, task in tasks.items() if not task.done()}
            try:
                if len(tasks) >= app.state.settings.job_worker_concurrency:
                    await asyncio.wait(
                        tasks.values(), timeout=0.25, return_when=asyncio.FIRST_COMPLETED
                    )
                    continue
                claim = await asyncio.to_thread(queue.claim, tuple(tasks))
                if claim:
                    tasks[claim[0]] = asyncio.create_task(execute_claim(app, claim))
                else:
                    await asyncio.sleep(0.25)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("analysis queue temporarily unavailable")
                await asyncio.sleep(2)
    finally:
        for task in tasks.values():
            task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)
