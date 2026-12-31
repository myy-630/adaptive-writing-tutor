"""Version-specific quality scores with independently validated rubric evidence."""

from typing import Literal

from pydantic import Field, ValidationError

from app.domain.schemas import DomainModel
from app.tutor.alignment import validate_anchor
from app.tutor.case_query import grammar_case_subtype
from app.tutor.grammar_corrections import is_expression_advice
from app.tutor.schemas import (
    DiagnosisReport,
    DiagnosisResult,
    DraftSnapshot,
    EvidenceAnchor,
    Finding,
)
from app.tutor.writing_rubric import VERSION, Criterion, validated

EssayDimension = Literal["content", "structure", "grammar", "language"]
DimensionStatus = Literal["available", "partial", "failed", "unavailable"]
DIMENSIONS: tuple[EssayDimension, ...] = ("content", "structure", "grammar", "language")
LANGUAGE_LABELS = {
    "language_word_choice": "用词不准确",
    "language_collocation": "搭配不当",
    "language_redundancy": "表达冗余",
    "language_clarity": "表意不清",
    "language_register": "语气与读者",
    "language_vocabulary": "词汇运用",
    "language_variety": "句式运用",
}


class EssayDimensionScore(DomainModel):
    criteria: list[Criterion] = Field(default_factory=list)
    summary: str | None = None
    dimension: EssayDimension
    status: DimensionStatus
    score: int | None = Field(default=None, ge=0, le=100)
    verified_count: int = Field(default=0, ge=0)
    pending_count: int = Field(default=0, ge=0)


class EssayStatus(DomainModel):
    draft_version: int = Field(ge=1)
    dimensions: list[EssayDimensionScore]


def finding_dimension(finding: Finding | dict) -> str:
    """Map the worker's finding to the student-facing skill it actually checks."""
    if isinstance(finding, dict):
        kind = finding.get("kind", "")
        issue = finding.get("subtype") or finding.get("issue_type", "")
    else:
        kind = str(finding.kind)
        issue = finding.subtype or finding.issue_type
    if (kind == "structure" and issue in LANGUAGE_LABELS) or is_expression_advice(finding):
        return "language"
    if kind == "grammar" and issue in {"word_choice", "collocation"}:
        return "language"
    if kind == "grammar" and issue in {"other_grammar", "spelling", "word_order"}:
        # Historic grammar reviews sometimes label a word-meaning edit as spelling.
        # Use the same evidence-backed distinction made by the feedback-case lookup.
        if not isinstance(finding, Finding):
            try:
                finding = Finding.model_validate(finding)
            except ValidationError:
                return kind
        if grammar_case_subtype(finding, issue) in {"word_choice", "collocation"}:
            return "language"
    return kind


def dimension_status(results: list, dimension: str) -> DimensionStatus:
    statuses = []
    legacy = dimension == "language" and not any(
        (r.kind if isinstance(r, DiagnosisResult) else r.get("kind")) == "language" for r in results
    )
    branch_kind = "structure" if legacy else dimension
    for result in results:
        kind = result.kind if isinstance(result, DiagnosisResult) else result.get("kind")
        if kind != branch_kind:
            continue
        field = "language_status" if legacy else "status"
        status = (
            getattr(result, field) if isinstance(result, DiagnosisResult) else result.get(field)
        )
        statuses.append(status)
    if not any(statuses):
        return "unavailable"
    if "failed" in statuses:
        return "failed"
    return "available" if all(value == "complete" for value in statuses) else "partial"


def confirmed_grammar_edit(report: DiagnosisReport, finding: Finding) -> bool:
    """A local correction can be shown even if a different sentence still needs checking."""
    return (
        finding.verification_status == "verified"
        and len(finding.anchors) == 1
        and finding.expected_correction is not None
        and finding.expected_correction != finding.anchors[0].exact
        and finding_dimension(finding) == "grammar"
        and validate_anchor(report.draft, finding.anchors[0])
    )


def pending_details(report) -> list[dict]:
    """Keep unlocated prior feedback visible without attributing it to new text."""
    pending = [
        item
        for item in report.payload.get("findings") or []
        if item.get("verification_status") == "pending_review"
    ]
    if not pending:
        return []
    try:
        draft = DraftSnapshot.model_validate(report.payload.get("draft"))
    except ValidationError:
        draft = None
    details = []
    seen = set()
    for item in pending:
        dimension = finding_dimension(item)
        identity = item.get("issue_id") or item.get("id")
        if identity and (dimension, identity) in seen:
            continue
        seen.add((dimension, identity))
        quotes = []
        if draft and draft.version == report.draft_version:
            for raw in item.get("anchors") or []:
                try:
                    anchor = EvidenceAnchor.model_validate(raw)
                except ValidationError:
                    continue
                if validate_anchor(draft, anchor):
                    quotes.append(anchor.exact)
        details.append(
            {
                "dimension": dimension,
                "explanation": item.get("explanation") or "请对照本版作文检查这一项。",
                "quotes": quotes,
                "from_previous": bool(item.get("origin_finding_id")),
            }
        )
    return details


def estimate_essay_status(report, draft_version: int) -> EssayStatus | None:
    """Only a fully checked dimension earns a score; optional polish is not an error."""
    if report is None or report.draft_version != draft_version:
        return None
    payload = report.payload
    results = payload.get("results", [])
    findings = payload.get("findings")
    if not isinstance(findings, list):
        return EssayStatus(
            draft_version=draft_version,
            dimensions=[
                EssayDimensionScore(dimension=dimension, status="unavailable")
                for dimension in DIMENSIONS
            ],
        )
    dimensions = []
    draft = payload.get("draft") or {}
    grouped: dict[str, list] = {dimension: [] for dimension in DIMENSIONS}
    seen = set()
    for finding in findings:
        kind = finding_dimension(finding)
        if kind not in grouped or is_expression_advice(finding):
            continue
        identity = finding.get("issue_id") or finding.get("id")
        if identity and (kind, identity) in seen:
            continue
        if identity:
            seen.add((kind, identity))
        grouped[kind].append(finding)
    for dimension in DIMENSIONS:
        status = dimension_status(results, dimension)
        relevant = grouped[dimension]
        branch: dict = next((r for r in results if r.get("kind") == dimension), {})
        criteria = []
        if (
            status == "available"
            and branch.get("rubric_version") == VERSION
            and branch.get("draft_version") == draft.get("version") == draft_version
            and branch.get("draft_id") == draft.get("id")
        ):
            criteria = validated(dimension, branch.get("ratings", []), draft.get("text", ""))
        if (
            dimension == "content"
            and any(
                point.get("status") in {"partial", "missing"}
                for point in branch.get("point_checks", [])
            )
            and any(c.code == "coverage" and c.level == 5 for c in criteria)
        ):
            criteria = []
        if (
            criteria
            and all(c.level == 5 for c in criteria)
            and any(item.get("verification_status") == "verified" for item in relevant)
        ):
            # A perfect assessment contradicting a confirmed problem needs a fresh review.
            criteria = []
        score = sum(c.weight * c.level for c in criteria) // 5 if criteria else None
        focus = max(criteria, key=lambda c: (5 - c.level) * c.weight, default=None)
        dimensions.append(
            EssayDimensionScore(
                dimension=dimension,
                status=status,
                score=score,
                criteria=criteria,
                summary=focus.reason if focus else None,
                verified_count=sum(
                    item.get("verification_status") == "verified" for item in relevant
                ),
                pending_count=sum(
                    item.get("verification_status") != "verified" for item in relevant
                ),
            )
        )
    return EssayStatus(draft_version=draft_version, dimensions=dimensions)
