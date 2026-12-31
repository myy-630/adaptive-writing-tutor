"""Versioned diagnostics, private memory, verified opportunities, jobs and pgvector.

Revision ID: v038_001
Revises: 8ce71d8e49aa
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql


class Vector768(sa.types.UserDefinedType):
    cache_ok = True

    def get_col_spec(self, **kw):
        return "VECTOR(768)"



revision = "v038_001"
down_revision = "8ce71d8e49aa"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.add_column(
        "writing_tasks", sa.Column("owner_student_id", postgresql.UUID(as_uuid=True), nullable=True)
    )
    op.create_foreign_key(
        "fk_task_owner", "writing_tasks", "students", ["owner_student_id"], ["id"]
    )
    op.add_column(
        "writing_tasks",
        sa.Column("task_spec", postgresql.JSONB(), server_default="{}", nullable=False),
    )
    op.add_column(
        "workflow_events", sa.Column("context_snapshot", postgresql.JSONB(), nullable=True)
    )
    op.add_column(
        "kg_nodes", sa.Column("trackable", sa.Boolean(), server_default=sa.false(), nullable=False)
    )
    op.add_column(
        "kg_nodes",
        sa.Column("graph_version", sa.String(40), server_default="v038.1", nullable=False),
    )
    op.add_column(
        "kg_edges",
        sa.Column("hard_prerequisite", sa.Boolean(), server_default=sa.false(), nullable=False),
    )
    op.create_table(
        "corpus_publications",
        sa.Column("version", sa.String(100), primary_key=True, nullable=False),
        sa.Column("model_version", sa.String(100), primary_key=False, nullable=False),
        sa.Column("active", sa.Boolean(), primary_key=False, nullable=False),
        sa.Column("manifest", postgresql.JSONB(), primary_key=False, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), primary_key=False, nullable=False),
    )
    op.create_table(
        "exercise_items",
        sa.Column("id", sa.String(120), primary_key=True, nullable=False),
        sa.Column("skill_id", sa.String(100), primary_key=False, nullable=False),
        sa.Column("version", sa.String(40), primary_key=False, nullable=False),
        sa.Column("prompt", sa.Text(), primary_key=False, nullable=False),
        sa.Column("accepted_answers", postgresql.JSONB(), primary_key=False, nullable=False),
        sa.Column("explanation", sa.Text(), primary_key=False, nullable=False),
        sa.Column("reviewed", sa.Boolean(), primary_key=False, nullable=False),
        sa.Column("reviewer", sa.String(120), primary_key=False, nullable=True),
        sa.Column("diagnostic", sa.Boolean(), primary_key=False, nullable=False),
        sa.Column("difficulty", sa.String(20), primary_key=False, nullable=False),
    )
    op.create_index("ix_exercise_items_skill_id", "exercise_items", ["skill_id"], unique=False)
    op.create_table(
        "leaf_source_records",
        sa.Column("id", sa.String(160), primary_key=True, nullable=False),
        sa.Column("split", sa.String(16), primary_key=False, nullable=False),
        sa.Column("raw_essay", sa.Text(), primary_key=False, nullable=False),
        sa.Column("raw_feedback", sa.Text(), primary_key=False, nullable=False),
        sa.Column("source_hash", sa.String(64), primary_key=False, nullable=False),
        sa.Column("license", sa.String(80), primary_key=False, nullable=False),
        sa.Column("source_url", sa.Text(), primary_key=False, nullable=False),
        sa.Column("access_scope", sa.String(40), primary_key=False, nullable=False),
    )
    op.create_table(
        "feedback_cases",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("source_row_id", sa.String(160), primary_key=False, nullable=False),
        sa.Column("split", sa.String(16), primary_key=False, nullable=False),
        sa.Column("license_scope", sa.String(40), primary_key=False, nullable=False),
        sa.Column("publication_status", sa.String(24), primary_key=False, nullable=False),
        sa.Column("alignment_status", sa.String(24), primary_key=False, nullable=False),
        sa.Column("issue_type", sa.String(24), primary_key=False, nullable=False),
        sa.Column("issue_subtype", sa.String(100), primary_key=False, nullable=True),
        sa.Column("problem_description", sa.Text(), primary_key=False, nullable=False),
        sa.Column("evidence_excerpt", sa.Text(), primary_key=False, nullable=False),
        sa.Column("feedback_excerpt", sa.Text(), primary_key=False, nullable=False),
        sa.Column("feedback_strategy", sa.Text(), primary_key=False, nullable=False),
        sa.Column("case_quality", sa.Float(), primary_key=False, nullable=False),
        sa.Column("retrieval_text", sa.Text(), primary_key=False, nullable=False),
        sa.Column("source_metadata", postgresql.JSONB(), primary_key=False, nullable=False),
        sa.Column("model_version", sa.String(100), primary_key=False, nullable=False),
        sa.Column("corpus_version", sa.String(100), primary_key=False, nullable=False),
        sa.Column("embedding", Vector768(), primary_key=False, nullable=False),
        sa.ForeignKeyConstraint(["corpus_version"], ["corpus_publications.version"], ondelete=None),
        sa.ForeignKeyConstraint(["source_row_id"], ["leaf_source_records.id"], ondelete=None),
    )
    op.create_index(
        "ix_feedback_eligibility",
        "feedback_cases",
        ["corpus_version", "issue_type", "publication_status", "alignment_status"],
        unique=False,
    )
    op.create_table(
        "leaf_text_units",
        sa.Column("id", sa.String(180), primary_key=True, nullable=False),
        sa.Column("source_row_id", sa.String(160), primary_key=False, nullable=False),
        sa.Column("start", sa.Integer(), primary_key=False, nullable=False),
        sa.Column("end", sa.Integer(), primary_key=False, nullable=False),
        sa.Column("cleaned_text", sa.Text(), primary_key=False, nullable=False),
        sa.Column("scope", sa.String(24), primary_key=False, nullable=False),
        sa.ForeignKeyConstraint(["source_row_id"], ["leaf_source_records.id"], ondelete=None),
    )
    op.create_table(
        "resource_embeddings",
        sa.Column("resource_id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("corpus_version", sa.String(100), primary_key=True, nullable=False),
        sa.Column("embedding", Vector768(), primary_key=False, nullable=False),
        sa.ForeignKeyConstraint(["corpus_version"], ["corpus_publications.version"], ondelete=None),
        sa.ForeignKeyConstraint(["resource_id"], ["retrieval_resources.id"], ondelete=None),
    )
    op.create_table(
        "student_access",
        sa.Column("student_id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("token_hash", sa.String(64), primary_key=False, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), primary_key=False, nullable=False),
        sa.ForeignKeyConstraint(["student_id"], ["students.id"], ondelete=None),
        sa.UniqueConstraint("token_hash"),
    )
    op.create_table(
        "student_preferences",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("student_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("key", sa.String(80), primary_key=False, nullable=False),
        sa.Column("value", sa.Text(), primary_key=False, nullable=False),
        sa.Column("scope", sa.String(24), primary_key=False, nullable=False),
        sa.Column(
            "source_turn_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False
        ),
        sa.Column("exact_quote", sa.Text(), primary_key=False, nullable=False),
        sa.Column("version", sa.Integer(), primary_key=False, nullable=False),
        sa.Column("status", sa.String(24), primary_key=False, nullable=False),
        sa.Column("effective_at", sa.DateTime(timezone=True), primary_key=False, nullable=False),
        sa.ForeignKeyConstraint(["student_id"], ["students.id"], ondelete=None),
        sa.UniqueConstraint("student_id", "key", "version"),
        sa.UniqueConstraint("source_turn_id", "key", "value"),
    )
    op.create_index(
        "ix_student_preferences_student_id", "student_preferences", ["student_id"], unique=False
    )
    op.create_table(
        "student_state_versions",
        sa.Column("student_id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("version", sa.Integer(), primary_key=False, nullable=False),
        sa.Column("watermark", postgresql.JSONB(), primary_key=False, nullable=False),
        sa.ForeignKeyConstraint(["student_id"], ["students.id"], ondelete=None),
    )
    op.create_table(
        "writing_issues",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("student_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("task_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("kind", sa.String(24), primary_key=False, nullable=False),
        sa.Column("issue_type", sa.String(80), primary_key=False, nullable=False),
        sa.Column("current_status", sa.String(24), primary_key=False, nullable=False),
        sa.Column("latest_draft_version", sa.Integer(), primary_key=False, nullable=False),
        sa.Column("summary", sa.Text(), primary_key=False, nullable=False),
        sa.ForeignKeyConstraint(["student_id"], ["students.id"], ondelete=None),
        sa.ForeignKeyConstraint(["task_id"], ["writing_tasks.id"], ondelete=None),
    )
    op.create_index("ix_writing_issues_student_id", "writing_issues", ["student_id"], unique=False)
    op.create_table(
        "draft_snapshots",
        sa.Column("draft_id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("student_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("task_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("version", sa.Integer(), primary_key=False, nullable=False),
        sa.Column("content_hash", sa.String(64), primary_key=False, nullable=False),
        sa.Column("payload", postgresql.JSONB(), primary_key=False, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), primary_key=False, nullable=False),
        sa.ForeignKeyConstraint(["draft_id"], ["drafts.id"], ondelete=None),
        sa.ForeignKeyConstraint(["student_id"], ["students.id"], ondelete=None),
        sa.ForeignKeyConstraint(["task_id"], ["writing_tasks.id"], ondelete=None),
        sa.UniqueConstraint("student_id", "task_id", "version"),
    )
    op.create_index(
        "ix_draft_snapshots_student_id", "draft_snapshots", ["student_id"], unique=False
    )
    op.create_table(
        "exercise_opportunities",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("student_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("session_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("task_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("item_id", sa.String(120), primary_key=False, nullable=False),
        sa.Column("skill_id", sa.String(100), primary_key=False, nullable=False),
        sa.Column("draft_version", sa.Integer(), primary_key=False, nullable=True),
        sa.Column("answer", sa.Text(), primary_key=False, nullable=True),
        sa.Column("outcome", sa.String(24), primary_key=False, nullable=True),
        sa.Column("hint_level", sa.Integer(), primary_key=False, nullable=False),
        sa.Column("diagnostic", sa.Boolean(), primary_key=False, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), primary_key=False, nullable=False),
        sa.Column("answered_at", sa.DateTime(timezone=True), primary_key=False, nullable=True),
        sa.ForeignKeyConstraint(["item_id"], ["exercise_items.id"], ondelete=None),
        sa.ForeignKeyConstraint(["session_id"], ["teaching_sessions.id"], ondelete=None),
        sa.ForeignKeyConstraint(["student_id"], ["students.id"], ondelete=None),
        sa.ForeignKeyConstraint(["task_id"], ["writing_tasks.id"], ondelete=None),
        sa.UniqueConstraint("student_id", "item_id"),
    )
    op.create_index(
        "ix_exercise_opportunities_student_id",
        "exercise_opportunities",
        ["student_id"],
        unique=False,
    )
    op.create_table(
        "session_memory_notes",
        sa.Column("session_id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("note_version", sa.Integer(), primary_key=True, nullable=False),
        sa.Column("student_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("payload", postgresql.JSONB(), primary_key=False, nullable=False),
        sa.Column("source_turn_ids", postgresql.JSONB(), primary_key=False, nullable=False),
        sa.Column("frozen", sa.Boolean(), primary_key=False, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), primary_key=False, nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["teaching_sessions.id"], ondelete=None),
        sa.ForeignKeyConstraint(["student_id"], ["students.id"], ondelete=None),
    )
    op.create_table(
        "analysis_jobs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("student_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("session_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("draft_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=True),
        sa.Column("draft_version", sa.Integer(), primary_key=False, nullable=True),
        sa.Column("status", sa.String(24), primary_key=False, nullable=False),
        sa.Column("lease_token", postgresql.UUID(as_uuid=True), primary_key=False, nullable=True),
        sa.Column("lease_until", sa.DateTime(timezone=True), primary_key=False, nullable=True),
        sa.Column("attempts", sa.Integer(), primary_key=False, nullable=False),
        sa.Column("error_code", sa.String(100), primary_key=False, nullable=True),
        sa.Column("result", postgresql.JSONB(), primary_key=False, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), primary_key=False, nullable=False),
        sa.ForeignKeyConstraint(["draft_id"], ["drafts.id"], ondelete=None),
        sa.ForeignKeyConstraint(["id"], ["workflow_events.id"], ondelete=None),
        sa.ForeignKeyConstraint(["session_id"], ["teaching_sessions.id"], ondelete=None),
        sa.ForeignKeyConstraint(["student_id"], ["students.id"], ondelete=None),
    )
    op.create_index(
        "ix_analysis_jobs_lease", "analysis_jobs", ["status", "lease_until"], unique=False
    )
    op.create_index("ix_analysis_jobs_student_id", "analysis_jobs", ["student_id"], unique=False)
    op.create_table(
        "diagnosis_reports",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("request_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("draft_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("student_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("task_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("draft_version", sa.Integer(), primary_key=False, nullable=False),
        sa.Column("status", sa.String(24), primary_key=False, nullable=False),
        sa.Column("payload", postgresql.JSONB(), primary_key=False, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), primary_key=False, nullable=False),
        sa.ForeignKeyConstraint(["draft_id"], ["drafts.id"], ondelete=None),
        sa.ForeignKeyConstraint(["request_id"], ["workflow_events.id"], ondelete=None),
        sa.ForeignKeyConstraint(["student_id"], ["students.id"], ondelete=None),
        sa.ForeignKeyConstraint(["task_id"], ["writing_tasks.id"], ondelete=None),
        sa.UniqueConstraint("request_id"),
    )
    op.create_index(
        "ix_diagnosis_reports_draft_id", "diagnosis_reports", ["draft_id"], unique=False
    )
    op.create_index(
        "ix_diagnosis_student_task_version",
        "diagnosis_reports",
        ["student_id", "task_id", "draft_version"],
        unique=False,
    )
    op.create_table(
        "evidence_validations",
        sa.Column("evidence_id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("student_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column(
            "opportunity_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False
        ),
        sa.Column("target", sa.String(100), primary_key=False, nullable=False),
        sa.Column("status", sa.String(24), primary_key=False, nullable=False),
        sa.Column("payload", postgresql.JSONB(), primary_key=False, nullable=False),
        sa.Column("validator_version", sa.String(40), primary_key=False, nullable=False),
        sa.Column("retraction_reason", sa.Text(), primary_key=False, nullable=True),
        sa.ForeignKeyConstraint(["evidence_id"], ["learning_evidence.id"], ondelete=None),
        sa.ForeignKeyConstraint(["student_id"], ["students.id"], ondelete=None),
        sa.UniqueConstraint("opportunity_id", "target"),
    )
    op.create_index(
        "ix_evidence_validations_student_id", "evidence_validations", ["student_id"], unique=False
    )
    op.create_table(
        "execution_traces",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("request_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("kind", sa.String(24), primary_key=False, nullable=False),
        sa.Column("payload", postgresql.JSONB(), primary_key=False, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), primary_key=False, nullable=False),
        sa.ForeignKeyConstraint(["request_id"], ["workflow_events.id"], ondelete=None),
    )
    op.create_index(
        "ix_execution_traces_request_id", "execution_traces", ["request_id"], unique=False
    )
    op.create_table(
        "teaching_turns",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("student_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("session_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("task_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("request_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("draft_version", sa.Integer(), primary_key=False, nullable=True),
        sa.Column("issue_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=True),
        sa.Column("role", sa.String(16), primary_key=False, nullable=False),
        sa.Column("content", sa.Text(), primary_key=False, nullable=False),
        sa.Column("hint_level", sa.Integer(), primary_key=False, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), primary_key=False, nullable=False),
        sa.ForeignKeyConstraint(["issue_id"], ["writing_issues.id"], ondelete=None),
        sa.ForeignKeyConstraint(["request_id"], ["workflow_events.id"], ondelete=None),
        sa.ForeignKeyConstraint(["session_id"], ["teaching_sessions.id"], ondelete=None),
        sa.ForeignKeyConstraint(["student_id"], ["students.id"], ondelete=None),
        sa.ForeignKeyConstraint(["task_id"], ["writing_tasks.id"], ondelete=None),
        sa.UniqueConstraint("request_id", "role"),
    )
    op.create_index("ix_teaching_turns_student_id", "teaching_turns", ["student_id"], unique=False)
    op.create_index(
        "ix_turn_session_created", "teaching_turns", ["session_id", "created_at"], unique=False
    )
    op.create_table(
        "diagnosis_runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("report_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=True),
        sa.Column("job_id", sa.String(160), primary_key=False, nullable=False),
        sa.Column("draft_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("kind", sa.String(24), primary_key=False, nullable=False),
        sa.Column("status", sa.String(24), primary_key=False, nullable=False),
        sa.Column("analyzer_version", sa.String(80), primary_key=False, nullable=False),
        sa.Column("coverage", postgresql.JSONB(), primary_key=False, nullable=False),
        sa.Column("payload", postgresql.JSONB(), primary_key=False, nullable=False),
        sa.ForeignKeyConstraint(["draft_id"], ["drafts.id"], ondelete=None),
        sa.ForeignKeyConstraint(["report_id"], ["diagnosis_reports.id"], ondelete="CASCADE"),
        sa.UniqueConstraint("job_id"),
    )
    op.create_table(
        "findings",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("issue_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("report_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("draft_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("payload", postgresql.JSONB(), primary_key=False, nullable=False),
        sa.ForeignKeyConstraint(["draft_id"], ["drafts.id"], ondelete=None),
        sa.ForeignKeyConstraint(["issue_id"], ["writing_issues.id"], ondelete=None),
        sa.ForeignKeyConstraint(["report_id"], ["diagnosis_reports.id"], ondelete="CASCADE"),
    )
    op.create_index("ix_findings_issue_id", "findings", ["issue_id"], unique=False)
    op.create_table(
        "writing_issue_events",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("issue_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("draft_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("draft_version", sa.Integer(), primary_key=False, nullable=False),
        sa.Column("report_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=False),
        sa.Column("finding_id", postgresql.UUID(as_uuid=True), primary_key=False, nullable=True),
        sa.Column("status", sa.String(24), primary_key=False, nullable=False),
        sa.Column("observed_at", sa.DateTime(timezone=True), primary_key=False, nullable=False),
        sa.ForeignKeyConstraint(["draft_id"], ["drafts.id"], ondelete=None),
        sa.ForeignKeyConstraint(["finding_id"], ["findings.id"], ondelete=None),
        sa.ForeignKeyConstraint(["issue_id"], ["writing_issues.id"], ondelete=None),
        sa.ForeignKeyConstraint(["report_id"], ["diagnosis_reports.id"], ondelete="CASCADE"),
        sa.UniqueConstraint("issue_id", "report_id"),
    )
    op.create_index(
        "ix_writing_issue_events_issue_id", "writing_issue_events", ["issue_id"], unique=False
    )


def downgrade() -> None:
    op.drop_table("writing_issue_events")
    op.drop_table("findings")
    op.drop_table("diagnosis_runs")
    op.drop_table("teaching_turns")
    op.drop_table("execution_traces")
    op.drop_table("evidence_validations")
    op.drop_table("diagnosis_reports")
    op.drop_table("analysis_jobs")
    op.drop_table("session_memory_notes")
    op.drop_table("exercise_opportunities")
    op.drop_table("draft_snapshots")
    op.drop_table("writing_issues")
    op.drop_table("student_state_versions")
    op.drop_table("student_preferences")
    op.drop_table("student_access")
    op.drop_table("resource_embeddings")
    op.drop_table("leaf_text_units")
    op.drop_table("feedback_cases")
    op.drop_table("leaf_source_records")
    op.drop_table("exercise_items")
    op.drop_table("corpus_publications")
    op.drop_column("kg_edges", "hard_prerequisite")
    op.drop_column("kg_nodes", "graph_version")
    op.drop_column("kg_nodes", "trackable")
    op.drop_column("workflow_events", "context_snapshot")
    op.drop_column("writing_tasks", "task_spec")
    op.drop_constraint("fk_task_owner", "writing_tasks", type_="foreignkey")
    op.drop_column("writing_tasks", "owner_student_id")
