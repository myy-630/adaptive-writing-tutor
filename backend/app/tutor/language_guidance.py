"""Student-facing language feedback for the displayed draft."""

from app.agents.prompts import has_chinese_guidance
from app.tutor.alignment import validate_anchor
from app.tutor.case_query import grammar_case_subtype
from app.tutor.essay_status import LANGUAGE_LABELS, finding_dimension
from app.tutor.grammar_corrections import is_expression_advice
from app.tutor.guided_revision import revision_action
from app.tutor.schemas import DiagnosisReport


def language_suggestions(record, draft):
    if (
        not record
        or not draft
        or record.draft_id != draft.id
        or record.draft_version != draft.version
    ):
        return []
    if not any(finding_dimension(f) == "language" for f in record.payload.get("findings", [])):
        return []
    report = DiagnosisReport.model_validate(record.payload)
    hints = []
    for finding in report.findings:
        if finding_dimension(finding) != "language":
            continue
        anchor = next((a for a in finding.anchors if validate_anchor(report.draft, a)), None)
        if not anchor:
            continue
        label = finding.subtype or finding.issue_type
        if finding.kind == "grammar":
            label = "language_" + grammar_case_subtype(finding, label)
        category = LANGUAGE_LABELS.get(label, "语言表达")
        if is_expression_advice(finding):
            category = "可选润色"
            advice = "比较这个搭配在上下文中是否自然，你也可以保留原来的说法。"
        elif has_chinese_guidance(finding.explanation):
            advice = finding.explanation
        else:
            advice = revision_action(finding)
        hints.append(
            {
                "category": category,
                "advice": advice,
                "quote": anchor.exact,
                "pending": finding.verification_status != "verified",
            }
        )
    return hints
