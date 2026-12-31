"""Produce offline, deterministic rule-only reports for diagnostic controls.

This intentionally does not run the LLM or the full online diagnostic workflow.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid5

from app.services.evaluation.diagnosis import DiagnosisCase
from app.services.grammar.analyzer import GrammarAnalyzer
from app.tutor.alignment import anchor, snapshot
from app.tutor.schemas import DiagnosisReport, DiagnosisResult, Finding


class RuleGraph:
    def link_error(self, code):
        return SimpleNamespace(
            id={
                "sva": "subject_verb_agreement",
                "tense_error": "simple_past",
                "article_error": "article_usage",
                "fragment": "sentence_boundary",
                "run_on": "sentence_boundary",
            }.get(code, "other")
        )


def report(case: DiagnosisCase) -> DiagnosisReport:
    def ident(key):
        return uuid5(NAMESPACE_URL, f"diagnosis-control:{case.id}:{key}")

    draft, changes = snapshot(
        draft_id=ident("draft"),
        student_id=ident("student"),
        task_id=ident("task"),
        version=1,
        text=case.text,
    )
    findings = []
    for error in GrammarAnalyzer(RuleGraph()).analyze(draft.text).errors:
        located = anchor(draft, error.original_expression)
        if located is None or (located.start, located.end) != (
            error.start_offset,
            error.end_offset,
        ):
            # Skip ambiguous textual matches; never pretend they were uniquely aligned.
            continue
        findings.append(
            Finding(
                id=ident(f"finding:{error.start_offset}:{error.subtype}"),
                issue_id=ident(f"issue:{error.start_offset}:{error.subtype}"),
                kind="grammar",
                issue_type=error.subtype,
                scope="expression",
                anchors=[located],
                dependencies=[located.block_id],
                explanation=error.reason,
                verification_status="verified" if error.confidence >= 0.8 else "pending_review",
                knowledge_node_id=error.knowledge_node_id,
                expected_correction=error.corrected_expression,
            )
        )
    branch = DiagnosisResult(
        id=ident("branch"),
        job_id=f"{case.id}:grammar",
        kind="grammar",
        draft_id=draft.id,
        draft_version=1,
        analyzed_block_ids=[b.id for b in draft.blocks],
        status="complete",
        findings=findings,
    )
    return DiagnosisReport(
        id=ident("report"),
        request_id=ident("request"),
        draft=draft,
        changes=changes,
        selected_jobs=[branch.job_id],
        results=[branch],
        findings=findings,
        status="partial",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = [
        DiagnosisCase.model_validate_json(line)
        for line in args.cases.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    records = [
        {"case_id": case.id, "report": report(case).model_dump(mode="json")} for case in cases
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
