"""Private SQL-backed memory; quotations and notes never become mastery evidence."""

import json
import re
from datetime import UTC, datetime, timedelta
from uuid import NAMESPACE_URL, UUID, uuid5

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert

from app.core.errors import DomainError
from app.models import StudentRecord, TeachingSessionRecord
from app.tutor.model_gateway import TokenCounter
from app.tutor.models import (
    SessionMemoryNoteRecord,
    StudentPreferenceRecord,
    StudentStateVersionRecord,
    TeachingTurnRecord,
    WritingIssueEventRecord,
)


class MemoryStore:
    def __init__(self, sessions) -> None:
        self.sessions = sessions

    def append(
        self,
        *,
        student_id,
        session_id,
        request_id,
        role,
        content,
        draft_version=None,
        issue_id=None,
        hint_level=0,
    ) -> UUID:
        turn_id = uuid5(NAMESPACE_URL, f"turn:{request_id}:{role}")
        with self.sessions.begin() as db:
            session = db.get(TeachingSessionRecord, session_id)
            if not session or session.student_id != student_id:
                raise DomainError("session_missing", "Session not found", 404)
            values = dict(
                id=turn_id,
                student_id=student_id,
                session_id=session_id,
                task_id=session.task_id,
                request_id=request_id,
                role=role,
                content=content,
                draft_version=draft_version,
                issue_id=issue_id,
                hint_level=hint_level,
            )
            db.execute(
                insert(TeachingTurnRecord)
                .values(**values)
                .on_conflict_do_nothing(index_elements=["id"])
            )
            prior = db.get(TeachingTurnRecord, turn_id)
            if prior is None or any(getattr(prior, key) != value for key, value in values.items()):
                raise DomainError("turn_conflict", "Turn ID has different content", 409)
        if role == "student":
            self.promote_explicit_preference(turn_id)
        return turn_id

    def promote_explicit_preference(self, turn_id: UUID) -> None:
        with self.sessions.begin() as db:
            turn = db.get(TeachingTurnRecord, turn_id)
            if turn is None or turn.role != "student":
                return
            # Deliberately narrow: ambiguous self-reports remain in raw conversation.
            match = re.match(
                r"^\s*(?:以后|今后|每次|from now on|please always)\s*(.{1,400})$",
                turn.content,
                re.I,
            )
            if not match or not re.search(
                r"提示|例子|示例|讲解|中文|英文|改写|hint|example|explain|English|Chinese",
                match.group(1),
                re.I,
            ):
                return
            if not re.search(
                r"请|希望|尽量|给我|先|不要|使用|用中文|用英文|prefer|please|give|use|explain",
                match.group(1),
                re.I,
            ):
                return
            db.get(StudentRecord, turn.student_id, with_for_update=True)
            key, value = "teaching_style", turn.content.strip()
            existing = db.scalar(
                select(StudentPreferenceRecord).where(
                    StudentPreferenceRecord.source_turn_id == turn_id,
                    StudentPreferenceRecord.key == key,
                )
            )
            if existing:
                return
            preferences = db.scalars(
                select(StudentPreferenceRecord).where(
                    StudentPreferenceRecord.student_id == turn.student_id,
                    StudentPreferenceRecord.key == key,
                )
            ).all()
            version = max((item.version for item in preferences), default=0) + 1
            for item in preferences:
                item.status = "superseded"
            db.add(
                StudentPreferenceRecord(
                    student_id=turn.student_id,
                    key=key,
                    value=value,
                    scope="cross_session",
                    source_turn_id=turn_id,
                    exact_quote=turn.content,
                    version=version,
                    status="active",
                )
            )

    def context(self, student_id: UUID, session_id: UUID, issue_id: UUID | None) -> dict:
        with self.sessions() as db:
            session = db.get(TeachingSessionRecord, session_id)
            if session is None or session.student_id != student_id:
                raise DomainError("session_missing", "Session not found", 404)
            turns = db.scalars(
                select(TeachingTurnRecord)
                .where(
                    TeachingTurnRecord.student_id == student_id,
                    TeachingTurnRecord.session_id == session_id,
                )
                .order_by(TeachingTurnRecord.created_at.desc(), TeachingTurnRecord.id.desc())
                .limit(16)
            ).all()
            # Group complete request turns rather than cutting arbitrary messages in half.
            groups: dict[UUID, list] = {}
            for turn in reversed(turns):
                groups.setdefault(turn.request_id, []).append(turn)
            recent = [
                group
                for group in groups.values()
                if {turn.role for turn in group} >= {"student", "teaching"}
            ][-3:]
            note = db.scalar(
                select(SessionMemoryNoteRecord)
                .where(
                    SessionMemoryNoteRecord.student_id == student_id,
                    SessionMemoryNoteRecord.session_id == session_id,
                )
                .order_by(SessionMemoryNoteRecord.note_version.desc())
                .limit(1)
            )
            preferences = db.scalars(
                select(StudentPreferenceRecord)
                .where(
                    StudentPreferenceRecord.student_id == student_id,
                    StudentPreferenceRecord.status == "active",
                )
                .order_by(StudentPreferenceRecord.effective_at.desc())
                .limit(4)
            ).all()
            events = (
                db.scalars(
                    select(WritingIssueEventRecord)
                    .where(
                        WritingIssueEventRecord.issue_id == issue_id,
                    )
                    .order_by(WritingIssueEventRecord.observed_at.desc())
                    .limit(5)
                ).all()
                if issue_id
                else []
            )
            version = db.get(StudentStateVersionRecord, student_id)
            student = db.get(StudentRecord, student_id)
            return {
                "student_profile": {"grade": student.grade, "learning_goal": student.learning_goal},
                "recent_rounds": [
                    [
                        {
                            "turn_id": str(turn.id),
                            "role": turn.role,
                            "content": turn.content,
                            "draft_version": turn.draft_version,
                            "hint_level": turn.hint_level,
                        }
                        for turn in group
                    ]
                    for group in recent
                ],
                "session_note": note.payload if note else None,
                "preferences": [
                    {
                        "value": item.value,
                        "source_turn_id": str(item.source_turn_id),
                        "version": item.version,
                    }
                    for item in preferences
                ],
                "issue_events": [
                    {
                        "draft_version": event.draft_version,
                        "status": event.status,
                        "source_report_id": str(event.report_id),
                    }
                    for event in events
                ],
                "student_state_version": version.version if version else 0,
            }

    def update_note(
        self, student_id: UUID, session_id: UUID, issue_id: UUID | None, *, freeze=False
    ) -> None:
        with self.sessions.begin() as db:
            session = db.get(TeachingSessionRecord, session_id, with_for_update=True)
            if session is None or session.student_id != student_id:
                raise DomainError("session_missing", "Session not found", 404)
            turns = db.scalars(
                select(TeachingTurnRecord)
                .where(
                    TeachingTurnRecord.student_id == student_id,
                    TeachingTurnRecord.session_id == session_id,
                )
                .order_by(TeachingTurnRecord.created_at.desc(), TeachingTurnRecord.id.desc())
                .limit(12)
            ).all()
            previous = db.scalar(
                select(SessionMemoryNoteRecord)
                .where(SessionMemoryNoteRecord.session_id == session_id)
                .order_by(SessionMemoryNoteRecord.note_version.desc())
                .limit(1)
            )
            source_ids = [str(turn.id) for turn in reversed(turns)]
            if previous and previous.source_turn_ids == source_ids and previous.frozen == freeze:
                return
            last_student = next((turn for turn in turns if turn.role == "student"), None)
            payload = {
                "target_issue_id": str(issue_id) if issue_id else None,
                "last_hint_level": next(
                    (turn.hint_level for turn in turns if turn.role == "teaching"), 0
                ),
                "student_attempt_quote": last_student.content[:500] if last_student else None,
                "source_turn_ids": source_ids,
                "status": "session_context_only_not_mastery_evidence",
            }
            db.add(
                SessionMemoryNoteRecord(
                    session_id=session_id,
                    student_id=student_id,
                    note_version=previous.note_version + 1 if previous else 1,
                    payload=payload,
                    source_turn_ids=source_ids,
                    frozen=freeze,
                )
            )

    def expire_conversations(self, *, retention_days=90) -> int:
        cutoff = datetime.now(UTC) - timedelta(days=retention_days)
        with self.sessions.begin() as db:
            expired = select(TeachingSessionRecord.id).where(
                TeachingSessionRecord.completed_at < cutoff
            )
            db.execute(
                delete(SessionMemoryNoteRecord).where(
                    SessionMemoryNoteRecord.session_id.in_(expired)
                )
            )
            result = db.execute(
                delete(TeachingTurnRecord).where(TeachingTurnRecord.session_id.in_(expired))
            )
            return result.rowcount


class MemoryContextBuilder:
    def __init__(self, memory: MemoryStore, counter: TokenCounter | None = None) -> None:
        self.memory, self.counter = memory, counter or TokenCounter()

    def build(self, *, student_id, session_id, draft, target, policy, current_question="") -> dict:
        # Current evidence and policy are never summarized or silently truncated.
        context = {
            "draft_id": str(draft.id),
            "draft_version": draft.version,
            "target": target.model_dump(mode="json") if target else None,
            "policy": policy,
            "current_student_question": current_question,
        }
        memory = self.memory.context(student_id, session_id, target.issue_id if target else None)
        context["memory"] = memory

        def count():
            return self.counter.count(json.dumps(context, ensure_ascii=False))

        if count() >= 6000:
            self.memory.update_note(student_id, session_id, target.issue_id if target else None)
            memory["session_note"] = self.memory.context(
                student_id, session_id, target.issue_id if target else None
            )["session_note"]
            while count() >= 6000 and len(memory["recent_rounds"]) > 1:
                memory["recent_rounds"].pop(0)
            while count() >= 6000 and memory["issue_events"]:
                memory["issue_events"].pop()
        if count() + 800 > 8000:
            raise DomainError(
                "context_over_budget", "Current evidence needs a smaller teaching scope", 422
            )
        context["context_budget"] = {
            "count": count(),
            "method": self.counter.method,
            "input_limit": 8000,
        }
        return context
