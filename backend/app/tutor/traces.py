from uuid import UUID, uuid4

from sqlalchemy import func, select, text

from app.core.errors import DomainError
from app.tutor.models import ExecutionTraceRecord


class ModelTraceRecorder:
    """Reserve paid-call budgets transactionally before sending any network request."""

    def __init__(self, sessions, request_id):
        self.sessions, self.request_id = sessions, request_id

    def teaching_validation(self, metadata):
        with self.sessions.begin() as db:
            db.add(
                ExecutionTraceRecord(
                    request_id=self.request_id, kind="teaching_validation", payload=metadata
                )
            )

    def reserve(self, actor, maximum):
        import hashlib

        key = int.from_bytes(
            hashlib.sha256(f"{self.request_id}:{actor}".encode()).digest()[:8], "big"
        ) & ((1 << 63) - 1)
        with self.sessions.begin() as db:
            db.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": key})
            count = (
                db.scalar(
                    select(func.count())
                    .select_from(ExecutionTraceRecord)
                    .where(
                        ExecutionTraceRecord.request_id == self.request_id,
                        ExecutionTraceRecord.kind == "model",
                        ExecutionTraceRecord.payload["actor"].as_string() == actor,
                    )
                )
                or 0
            )
            if count >= maximum:
                raise DomainError(
                    "model_budget_exhausted", "Persisted model call budget exhausted", 503
                )
            call_id = uuid4()
            db.add(
                ExecutionTraceRecord(
                    id=call_id,
                    request_id=self.request_id,
                    kind="model",
                    payload={
                        "actor": actor,
                        "status": "reserved",
                        "attempt": count + 1,
                        "input_tokens": None,
                        "output_tokens": None,
                    },
                )
            )
            return str(call_id)

    def __call__(self, metadata):
        payload = dict(metadata)
        reservation = payload.pop("reservation_id", None)
        with self.sessions.begin() as db:
            row = db.get(ExecutionTraceRecord, UUID(reservation)) if reservation else None
            if row is not None:
                row.payload = payload
            else:
                db.add(
                    ExecutionTraceRecord(request_id=self.request_id, kind="model", payload=payload)
                )
