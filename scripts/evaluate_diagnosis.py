"""Compare saved DiagnosisReport JSONL against a frozen offline case set."""

import argparse
import hashlib
import json
from pathlib import Path

from app.services.evaluation.diagnosis import DiagnosisCase, evaluate_case, summarize
from app.tutor.schemas import DiagnosisReport


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument(
        "--reports",
        type=Path,
        required=True,
        help="JSONL objects with case_id and complete diagnosis report",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = [DiagnosisCase.model_validate(value) for value in read_jsonl(args.cases)]
    records = read_jsonl(args.reports)
    case_ids = [case.id for case in cases]
    report_ids = [record["case_id"] for record in records]
    if len(set(case_ids)) != len(case_ids) or len(set(report_ids)) != len(report_ids):
        raise ValueError("case IDs and report case IDs must each be unique")
    if set(case_ids) != set(report_ids):
        raise ValueError("case and report IDs must match exactly; do not silently drop failures")
    reports = {
        value["case_id"]: DiagnosisReport.model_validate(value["report"]) for value in records
    }
    results = [evaluate_case(case, reports[case.id]) for case in cases]
    output = {
        "method": "exact-original-span-one-to-one-v1",
        "cases_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
        "reports_sha256": hashlib.sha256(args.reports.read_bytes()).hexdigest(),
        "case_count": len(cases),
        "summary": summarize(results),
        "cases": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
