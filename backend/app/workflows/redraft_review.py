from collections import Counter

from app.domain.enums import TeachingStage
from app.tutor.essay_status import confirmed_grammar_edit, dimension_status, finding_dimension
from app.tutor.grammar_corrections import is_expression_advice
from app.tutor.schemas import DiagnosisReport

REVIEW_STAGES = {
    "grammar": (TeachingStage.GRAMMAR_REVISION, "语法"),
    "structure": (TeachingStage.STRUCTURE_REVISION, "结构"),
    "content": (TeachingStage.CONTENT_EXPANSION, "内容"),
    "language": (TeachingStage.LANGUAGE_REFINEMENT, "语言表达"),
}


def review_destination(report: DiagnosisReport | None) -> tuple[TeachingStage | None, str]:
    """Use only this draft's completed checks and confirmed issues to choose its next page."""
    if report is None:
        return None, "这版二稿的诊断报告尚未生成，请重新诊断已保存的二稿。"
    counts = Counter(
        finding_dimension(finding)
        for finding in report.findings
        if finding.verification_status == "verified" and not is_expression_advice(finding)
    )
    incomplete = []
    for dimension, (stage, label) in REVIEW_STAGES.items():
        if dimension_status(report.results, dimension) != "available":
            if dimension == "grammar":
                confirmed = sum(confirmed_grammar_edit(report, item) for item in report.findings)
                if confirmed:
                    return (
                        stage,
                        f"已标出 {confirmed} 处已确认的语法问题。"
                        "可以先修改，提交后会继续检查全文。",
                    )
            incomplete.append(label)
        elif counts[dimension]:
            return stage, f"二稿中有 {counts[dimension]} 处已确认的{label}问题，请修改后再次提交。"
    if incomplete:
        return None, f"二稿的{'、'.join(incomplete)}检查尚未完成，请重新分析已保存的这一稿。"
    pending = [item for item in report.findings if item.verification_status == "pending_review"]
    grammar = sum(finding_dimension(item) == "grammar" for item in pending)
    if grammar:
        return None, (
            f"二稿还有 {grammar} 处语法疑点待核实。请先点“重新诊断这版二稿”，"
            "等出现已确认的原句和修改提示后再修改。"
        )
    note = f"另有 {len(pending)} 条待核实提示。" if pending else ""
    return TeachingStage.FINAL_EVALUATION, f"二稿的四项检查已完成，当前没有已确认的待改问题。{note}"
