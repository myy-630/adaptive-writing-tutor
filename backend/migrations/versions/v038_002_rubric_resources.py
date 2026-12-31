"""Add reviewed rubric reference material to the teaching resource taxonomy."""

from alembic import op

revision = "v038_002"
down_revision = "v038_001"
branch_labels = None
depends_on = None

VALUES = [
    "writing_prompt",
    "student_essay",
    "model_paragraph",
    "grammar_error",
    "human_correction",
    "basic_sentence",
    "sentence_transformation",
    "grammar_explanation",
    "structure_example",
    "transfer_exercise",
]


def constraint(values):
    return "resource_type IN (" + ",".join("'" + value + "'" for value in values) + ")"


def upgrade():
    op.drop_constraint("resourcetype", "retrieval_resources", type_="check")
    op.create_check_constraint(
        "resourcetype", "retrieval_resources", constraint(VALUES + ["rubric_example"])
    )


def downgrade():
    op.drop_constraint("resourcetype", "retrieval_resources", type_="check")
    op.create_check_constraint("resourcetype", "retrieval_resources", constraint(VALUES))
