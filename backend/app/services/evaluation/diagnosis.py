"""Offline diagnosis evaluation against explicitly scoped reference annotations.

These metrics compare with a reference, not with an assumed complete ground truth.
The evaluator never calls a model or changes an online diagnosis.
"""

from collections import Counter
from typing import Literal

import networkx as nx
from app.domain.schemas import DomainModel
from app.tutor.alignment import validate_anchor
from app.tutor.essay_status import LANGUAGE_LABELS
from app.tutor.schemas import DiagnosisReport, DiagnosticKind
from pydantic import Field, model_validator

Coverage = Literal["complete", "targeted", "unlabeled"]


class ReferenceSpan(DomainModel):
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    text: str

    @model_validator(mode="after")
    def ordered(self):
        if self.end <= self.start:
            raise ValueError("invalid span")
        return self


class ReferenceIssue(DomainModel):
    id: str = Field(min_length=1)
    kind: DiagnosticKind
    issue_type: str = Field(min_length=1)
    # Each entry is an acceptable single anchor, not a set of required anchors.
    spans: list[ReferenceSpan] = Field(default_factory=list)
    required_point_id: str | None = None
    required_section: str | None = None
    knowledge_node_id: str | None = None
    acceptable_corrections: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def has_evidence(self):
        if not (self.spans or self.required_point_id or self.required_section):
            raise ValueError("reference requires a span or requirement identifier")
        return self


class DiagnosisCase(DomainModel):
    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    source: dict
    split: str
    # Coverage is per branch: targeted labels may measure known-target recall,
    # but unlabelled extra findings cannot be counted as false positives.
    coverage: dict[DiagnosticKind, Coverage]
    issues: list[ReferenceIssue] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_reference(self):
        if len({issue.id for issue in self.issues}) != len(self.issues):
            raise ValueError("duplicate reference issue id")
        for issue in self.issues:
            if issue.kind == DiagnosticKind.STRUCTURE and issue.issue_type in LANGUAGE_LABELS:
                raise ValueError("language-expression findings need a separate evaluation")
            if self.coverage.get(issue.kind, "unlabeled") == "unlabeled":
                raise ValueError("reference issue belongs to an unlabeled branch")
            for span in issue.spans:
                if span.end > len(self.text) or self.text[span.start : span.end] != span.text:
                    raise ValueError("reference span does not match the original text")
        return self


def _matches(reference: ReferenceIssue, finding) -> bool:
    if finding.kind != reference.kind:
        return False
    absence = finding.absence_evidence
    if reference.required_point_id:
        return bool(absence and absence.required_point_id == reference.required_point_id)
    if reference.required_section:
        return bool(absence and absence.required_section == reference.required_section)
    return any(
        (anchor.start, anchor.end, anchor.exact) == (span.start, span.end, span.text)
        for anchor in finding.anchors
        for span in reference.spans
    )


def evaluate_case(case: DiagnosisCase, report: DiagnosisReport) -> dict:
    """Match findings one-to-one. Only complete branches contribute accuracy metrics."""
    if report.draft.text != case.text:
        raise ValueError("report draft does not match reference text")
    if len({result.kind for result in report.results}) != len(report.results):
        raise ValueError("multiple results for the same diagnostic branch")
    if any(
        result.draft_id != report.draft.id or result.draft_version != report.draft.version
        for result in report.results
    ):
        raise ValueError("diagnostic branch refers to a different draft")
    branch = {result.kind: result.status for result in report.results}
    details = {}
    for kind in DiagnosticKind:
        coverage = case.coverage.get(kind, "unlabeled")
        status = branch.get(kind, "missing")

        def in_dimension(finding, branch_kind=kind):
            return finding.kind == branch_kind and not (
                branch_kind == DiagnosticKind.STRUCTURE and finding.issue_type in LANGUAGE_LABELS
            )

        predictions = [
            f for f in report.findings if in_dimension(f) and f.verification_status == "verified"
        ]
        pending = sum(
            in_dimension(f) and f.verification_status != "verified" for f in report.findings
        )

        def valid_evidence(finding):
            if finding.anchors:
                return all(validate_anchor(report.draft, a) for a in finding.anchors)
            absence = finding.absence_evidence
            return bool(
                absence
                and (absence.required_point_id or absence.required_section)
                and absence.checked_block_ids
                and set(absence.checked_block_ids) <= {b.id for b in report.draft.blocks}
            )

        invalid = sum(not valid_evidence(f) for f in predictions)
        row = {
            "coverage": coverage,
            "status": status,
            "predictions": len(predictions),
            "pending": pending,
            "language_expression_excluded": sum(
                f.kind == kind and f.issue_type in LANGUAGE_LABELS for f in report.findings
            ),
            "invalid_evidence": invalid,
            "scored": False,
        }
        if coverage == "unlabeled" or status != "complete":
            details[kind.value] = row
            continue
        references = [issue for issue in case.issues if issue.kind == kind]
        graph = nx.Graph()
        # Maximum-cardinality matching avoids counting one finding for two references.
        # Within equal-cardinality assignments prefer the same issue type.
        for i, reference in enumerate(references):
            for j, finding in enumerate(predictions):
                if _matches(reference, finding) and valid_evidence(finding):
                    graph.add_edge(
                        ("r", i), ("p", j), weight=1 + (reference.issue_type == finding.issue_type)
                    )
        pairs = []
        for a, b in nx.max_weight_matching(graph, maxcardinality=True):
            r, p = (a, b) if a[0] == "r" else (b, a)
            pairs.append((r[1], p[1]))
        pairs.sort()
        counts = Counter({"matched": len(pairs), "reference": len(references)})
        if coverage == "complete":
            counts["predicted_for_precision"] = len(predictions)
        for reference_index, prediction_index in pairs:
            reference, finding = references[reference_index], predictions[prediction_index]
            counts["type_total"] += 1
            counts["type_correct"] += reference.issue_type == finding.issue_type
            if reference.knowledge_node_id is not None:
                counts["knowledge_total"] += 1
                counts["knowledge_correct"] += (
                    reference.knowledge_node_id == finding.knowledge_node_id
                )
            if reference.acceptable_corrections:
                counts["correction_total"] += 1
                counts["correction_correct"] += (
                    finding.expected_correction in reference.acceptable_corrections
                )
        matched_reference_indices = {reference for reference, _ in pairs}
        matched_prediction_indices = {prediction for _, prediction in pairs}
        row.update(
            scored=True,
            counts=dict(counts),
            matched_pairs=[
                {"reference_id": references[r].id, "finding_id": str(predictions[p].id)}
                for r, p in pairs
            ],
            unmatched_reference_ids=[
                r.id for i, r in enumerate(references) if i not in matched_reference_indices
            ],
            unmatched_finding_ids=[
                str(f.id) for i, f in enumerate(predictions) if i not in matched_prediction_indices
            ],
        )
        details[kind.value] = row
    return {"case_id": case.id, "branches": details}


def summarize(results: list[dict]) -> dict:
    """Keep complete-reference precision separate from targeted-reference recall."""
    output = {}
    for kind in DiagnosticKind:
        rows = [result["branches"][kind.value] for result in results]
        full: Counter[str] = Counter()
        targets: Counter[str] = Counter()
        for row in rows:
            if row["scored"]:
                (full if row["coverage"] == "complete" else targets).update(row["counts"])

        def ratio(a, b):
            return a / b if b else None

        precision = ratio(full["matched"], full["predicted_for_precision"])
        recall = ratio(full["matched"], full["reference"])
        if precision is None or recall is None:
            f05 = None
        elif precision + recall == 0:
            f05 = 0.0
        else:
            f05 = 1.25 * precision * recall / (0.25 * precision + recall)
        output[kind.value] = {
            "branch_status": dict(Counter(row["status"] for row in rows)),
            "invalid_evidence": sum(row["invalid_evidence"] for row in rows),
            "pending": sum(row["pending"] for row in rows),
            "complete_reference_counts": dict(full),
            "targeted_reference_counts": dict(targets),
            "exact_evidence_precision": precision,
            "exact_evidence_recall": recall,
            "exact_evidence_f0_5": f05,
            "known_target_evidence_recall": ratio(targets["matched"], targets["reference"]),
            "type_accuracy_on_matched": ratio(
                full["type_correct"] + targets["type_correct"],
                full["type_total"] + targets["type_total"],
            ),
            "knowledge_accuracy_on_matched": ratio(
                full["knowledge_correct"] + targets["knowledge_correct"],
                full["knowledge_total"] + targets["knowledge_total"],
            ),
            "correction_match_on_matched": ratio(
                full["correction_correct"] + targets["correction_correct"],
                full["correction_total"] + targets["correction_total"],
            ),
        }
    return output
