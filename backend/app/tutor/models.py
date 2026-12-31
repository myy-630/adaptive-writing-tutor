"""Business persistence for v0.38; checkpoint state is deliberately separate."""

import math
from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import UserDefinedType

from app.db.base import Base


def now() -> datetime:
    return datetime.now(UTC)


class Vector768(UserDefinedType):
    cache_ok = True

    def __init__(self, dimension=768):
        if int(dimension) != 768:
            raise ValueError("this corpus requires 768-dimensional vectors")

    def get_col_spec(self, **kw) -> str:
        return "VECTOR(768)"

    def bind_processor(self, dialect):
        def process(value):
            if value is None:
                return None
            if (
                len(value) != 768
                or not all(math.isfinite(float(item)) for item in value)
                or not any(float(item) != 0 for item in value)
            ):
                raise ValueError("a finite 768-dimensional embedding is required")
            return "[" + ",".join(str(float(item)) for item in value) + "]"

        return process

    def result_processor(self, dialect, coltype):
        def process(value):
            if value is None:
                return None
            if isinstance(value, str):
                return [float(item) for item in value.strip("[]").split(",")]
            return list(value)

        return process


class DraftSnapshotRecord(Base):
    __tablename__ = "draft_snapshots"
    draft_id: Mapped[UUID] = mapped_column(ForeignKey("drafts.id"), primary_key=True)
    student_id: Mapped[UUID] = mapped_column(ForeignKey("students.id"), index=True)
    task_id: Mapped[UUID] = mapped_column(ForeignKey("writing_tasks.id"))
    version: Mapped[int] = mapped_column(Integer)
    content_hash: Mapped[str] = mapped_column(String(64))
    payload: Mapped[dict] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    __table_args__ = (UniqueConstraint("student_id", "task_id", "version"),)


class DiagnosisReportRecord(Base):
    __tablename__ = "diagnosis_reports"
    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    request_id: Mapped[UUID] = mapped_column(ForeignKey("workflow_events.id"), unique=True)
    draft_id: Mapped[UUID] = mapped_column(ForeignKey("drafts.id"), index=True)
    student_id: Mapped[UUID] = mapped_column(ForeignKey("students.id"))
    task_id: Mapped[UUID] = mapped_column(ForeignKey("writing_tasks.id"))
    draft_version: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(24))
    payload: Mapped[dict] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    __table_args__ = (
        Index("ix_diagnosis_student_task_version", "student_id", "task_id", "draft_version"),
    )


class DiagnosisRunRecord(Base):
    __tablename__ = "diagnosis_runs"
    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    report_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("diagnosis_reports.id", ondelete="CASCADE")
    )
    job_id: Mapped[str] = mapped_column(String(160), unique=True)
    draft_id: Mapped[UUID] = mapped_column(ForeignKey("drafts.id"))
    kind: Mapped[str] = mapped_column(String(24))
    status: Mapped[str] = mapped_column(String(24))
    analyzer_version: Mapped[str] = mapped_column(String(80))
    coverage: Mapped[list] = mapped_column(JSONB)
    payload: Mapped[dict] = mapped_column(JSONB)


class WritingIssueRecord(Base):
    __tablename__ = "writing_issues"
    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    student_id: Mapped[UUID] = mapped_column(ForeignKey("students.id"), index=True)
    task_id: Mapped[UUID] = mapped_column(ForeignKey("writing_tasks.id"))
    kind: Mapped[str] = mapped_column(String(24))
    issue_type: Mapped[str] = mapped_column(String(80))
    current_status: Mapped[str] = mapped_column(String(24))
    latest_draft_version: Mapped[int] = mapped_column(Integer)
    summary: Mapped[str] = mapped_column(Text)


class FindingRecord(Base):
    __tablename__ = "findings"
    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    issue_id: Mapped[UUID] = mapped_column(ForeignKey("writing_issues.id"), index=True)
    report_id: Mapped[UUID] = mapped_column(ForeignKey("diagnosis_reports.id", ondelete="CASCADE"))
    draft_id: Mapped[UUID] = mapped_column(ForeignKey("drafts.id"))
    payload: Mapped[dict] = mapped_column(JSONB)


class WritingIssueEventRecord(Base):
    __tablename__ = "writing_issue_events"
    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    issue_id: Mapped[UUID] = mapped_column(ForeignKey("writing_issues.id"), index=True)
    draft_id: Mapped[UUID] = mapped_column(ForeignKey("drafts.id"))
    draft_version: Mapped[int] = mapped_column(Integer)
    report_id: Mapped[UUID] = mapped_column(ForeignKey("diagnosis_reports.id", ondelete="CASCADE"))
    finding_id: Mapped[UUID | None] = mapped_column(ForeignKey("findings.id"))
    status: Mapped[str] = mapped_column(String(24))
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    __table_args__ = (UniqueConstraint("issue_id", "report_id"),)


class TeachingTurnRecord(Base):
    __tablename__ = "teaching_turns"
    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    student_id: Mapped[UUID] = mapped_column(ForeignKey("students.id"), index=True)
    session_id: Mapped[UUID] = mapped_column(ForeignKey("teaching_sessions.id"))
    task_id: Mapped[UUID] = mapped_column(ForeignKey("writing_tasks.id"))
    request_id: Mapped[UUID] = mapped_column(ForeignKey("workflow_events.id"))
    draft_version: Mapped[int | None] = mapped_column(Integer)
    issue_id: Mapped[UUID | None] = mapped_column(ForeignKey("writing_issues.id"))
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    hint_level: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    __table_args__ = (
        UniqueConstraint("request_id", "role"),
        Index("ix_turn_session_created", "session_id", "created_at"),
    )


class SessionMemoryNoteRecord(Base):
    __tablename__ = "session_memory_notes"
    session_id: Mapped[UUID] = mapped_column(ForeignKey("teaching_sessions.id"), primary_key=True)
    note_version: Mapped[int] = mapped_column(Integer, primary_key=True)
    student_id: Mapped[UUID] = mapped_column(ForeignKey("students.id"))
    payload: Mapped[dict] = mapped_column(JSONB)
    source_turn_ids: Mapped[list] = mapped_column(JSONB)
    frozen: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class StudentPreferenceRecord(Base):
    __tablename__ = "student_preferences"
    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    student_id: Mapped[UUID] = mapped_column(ForeignKey("students.id"), index=True)
    key: Mapped[str] = mapped_column(String(80))
    value: Mapped[str] = mapped_column(Text)
    scope: Mapped[str] = mapped_column(String(24))
    source_turn_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True))
    exact_quote: Mapped[str] = mapped_column(Text)
    version: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(24), default="active")
    effective_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    __table_args__ = (
        UniqueConstraint("student_id", "key", "version"),
        UniqueConstraint("source_turn_id", "key", "value"),
    )


class ExerciseItemRecord(Base):
    __tablename__ = "exercise_items"
    id: Mapped[str] = mapped_column(String(120), primary_key=True)
    skill_id: Mapped[str] = mapped_column(String(100), index=True)
    version: Mapped[str] = mapped_column(String(40))
    prompt: Mapped[str] = mapped_column(Text)
    accepted_answers: Mapped[list] = mapped_column(JSONB)
    explanation: Mapped[str] = mapped_column(Text)
    reviewed: Mapped[bool] = mapped_column(Boolean, default=False)
    reviewer: Mapped[str | None] = mapped_column(String(120))
    diagnostic: Mapped[bool] = mapped_column(Boolean, default=True)
    difficulty: Mapped[str] = mapped_column(String(20))


class ExerciseOpportunityRecord(Base):
    __tablename__ = "exercise_opportunities"
    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    student_id: Mapped[UUID] = mapped_column(ForeignKey("students.id"), index=True)
    session_id: Mapped[UUID] = mapped_column(ForeignKey("teaching_sessions.id"))
    task_id: Mapped[UUID] = mapped_column(ForeignKey("writing_tasks.id"))
    item_id: Mapped[str] = mapped_column(ForeignKey("exercise_items.id"))
    skill_id: Mapped[str] = mapped_column(String(100))
    draft_version: Mapped[int | None] = mapped_column(Integer)
    answer: Mapped[str | None] = mapped_column(Text)
    outcome: Mapped[str | None] = mapped_column(String(24))
    hint_level: Mapped[int] = mapped_column(Integer, default=0)
    diagnostic: Mapped[bool] = mapped_column(Boolean)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    answered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (UniqueConstraint("student_id", "item_id"),)


class EvidenceValidationRecord(Base):
    __tablename__ = "evidence_validations"
    evidence_id: Mapped[UUID] = mapped_column(ForeignKey("learning_evidence.id"), primary_key=True)
    student_id: Mapped[UUID] = mapped_column(ForeignKey("students.id"), index=True)
    opportunity_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True))
    target: Mapped[str] = mapped_column(String(100))
    status: Mapped[str] = mapped_column(String(24))
    payload: Mapped[dict] = mapped_column(JSONB)
    validator_version: Mapped[str] = mapped_column(String(40), default="v038.1")
    retraction_reason: Mapped[str | None] = mapped_column(Text)
    __table_args__ = (UniqueConstraint("opportunity_id", "target"),)


class StudentStateVersionRecord(Base):
    __tablename__ = "student_state_versions"
    student_id: Mapped[UUID] = mapped_column(ForeignKey("students.id"), primary_key=True)
    version: Mapped[int] = mapped_column(Integer, default=0)
    watermark: Mapped[dict] = mapped_column(JSONB, default=dict)


class AnalysisJobRecord(Base):
    __tablename__ = "analysis_jobs"
    id: Mapped[UUID] = mapped_column(ForeignKey("workflow_events.id"), primary_key=True)
    student_id: Mapped[UUID] = mapped_column(ForeignKey("students.id"), index=True)
    session_id: Mapped[UUID] = mapped_column(ForeignKey("teaching_sessions.id"))
    draft_id: Mapped[UUID | None] = mapped_column(ForeignKey("drafts.id"))
    draft_version: Mapped[int | None] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(24), default="queued")
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    lease_token: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True))
    lease_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    error_code: Mapped[str | None] = mapped_column(String(100))
    result: Mapped[dict | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    __table_args__ = (Index("ix_analysis_jobs_lease", "status", "lease_until"),)


class StudentAccessRecord(Base):
    __tablename__ = "student_access"
    student_id: Mapped[UUID] = mapped_column(ForeignKey("students.id"), primary_key=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class CorpusPublicationRecord(Base):
    __tablename__ = "corpus_publications"
    version: Mapped[str] = mapped_column(String(100), primary_key=True)
    model_version: Mapped[str] = mapped_column(String(100))
    active: Mapped[bool] = mapped_column(Boolean, default=False)
    manifest: Mapped[dict] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class LeafSourceRecord(Base):
    __tablename__ = "leaf_source_records"
    id: Mapped[str] = mapped_column(String(160), primary_key=True)
    split: Mapped[str] = mapped_column(String(16))
    raw_essay: Mapped[str] = mapped_column(Text)
    raw_feedback: Mapped[str] = mapped_column(Text)
    source_hash: Mapped[str] = mapped_column(String(64))
    license: Mapped[str] = mapped_column(String(80), default="CC BY-NC 4.0")
    source_url: Mapped[str] = mapped_column(Text)
    access_scope: Mapped[str] = mapped_column(String(40), default="restricted_research")


class LeafTextUnitRecord(Base):
    __tablename__ = "leaf_text_units"
    id: Mapped[str] = mapped_column(String(180), primary_key=True)
    source_row_id: Mapped[str] = mapped_column(ForeignKey("leaf_source_records.id"))
    start: Mapped[int] = mapped_column(Integer)
    end: Mapped[int] = mapped_column(Integer)
    cleaned_text: Mapped[str] = mapped_column(Text)
    scope: Mapped[str] = mapped_column(String(24))


class FeedbackCaseRecord(Base):
    __tablename__ = "feedback_cases"
    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    source_row_id: Mapped[str] = mapped_column(ForeignKey("leaf_source_records.id"))
    split: Mapped[str] = mapped_column(String(16))
    license_scope: Mapped[str] = mapped_column(String(40))
    publication_status: Mapped[str] = mapped_column(String(24))
    alignment_status: Mapped[str] = mapped_column(String(24))
    issue_type: Mapped[str] = mapped_column(String(24))
    issue_subtype: Mapped[str | None] = mapped_column(String(100))
    problem_description: Mapped[str] = mapped_column(Text)
    evidence_excerpt: Mapped[str] = mapped_column(Text)
    feedback_excerpt: Mapped[str] = mapped_column(Text)
    feedback_strategy: Mapped[str] = mapped_column(Text)
    case_quality: Mapped[float] = mapped_column(Float)
    retrieval_text: Mapped[str] = mapped_column(Text)
    source_metadata: Mapped[dict] = mapped_column(JSONB)
    model_version: Mapped[str] = mapped_column(String(100))
    corpus_version: Mapped[str] = mapped_column(ForeignKey("corpus_publications.version"))
    embedding: Mapped[list] = mapped_column(Vector768(), deferred=True)
    __table_args__ = (
        Index(
            "ix_feedback_eligibility",
            "corpus_version",
            "issue_type",
            "publication_status",
            "alignment_status",
        ),
    )


class ResourceEmbeddingRecord(Base):
    __tablename__ = "resource_embeddings"
    resource_id: Mapped[UUID] = mapped_column(
        ForeignKey("retrieval_resources.id"), primary_key=True
    )
    corpus_version: Mapped[str] = mapped_column(
        ForeignKey("corpus_publications.version"), primary_key=True
    )
    embedding: Mapped[list] = mapped_column(Vector768())


class ExecutionTraceRecord(Base):
    __tablename__ = "execution_traces"
    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    request_id: Mapped[UUID] = mapped_column(ForeignKey("workflow_events.id"), index=True)
    kind: Mapped[str] = mapped_column(String(24))
    payload: Mapped[dict] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
