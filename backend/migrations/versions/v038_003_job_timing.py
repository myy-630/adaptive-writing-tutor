"""Persist the first claim time for queue latency monitoring."""

import sqlalchemy as sa
from alembic import op

revision = "v038_003"
down_revision = "v038_002"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        "analysis_jobs", sa.Column("started_at", sa.DateTime(timezone=True), nullable=True)
    )


def downgrade():
    op.drop_column("analysis_jobs", "started_at")
