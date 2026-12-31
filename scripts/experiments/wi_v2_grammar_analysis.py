"""Offline grammar-only metrics; never infer worker p95 from whole-report latency."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "data/processed/wi-v2-triples-bailian-2026-11-23"


def stats(values):
    values = sorted(v for v in values if v is not None)
    return {
        "n": len(values),
        "mean": sum(values) / len(values) if values else None,
        "p95": values[math.ceil(0.95 * len(values)) - 1] if values else None,
        "total": sum(values) if values else None,
    }


def measurement(folder, record):
    report = json.loads((folder / f"report-{record['request_id']}.json").read_text())
    branch = next(b for b in report["results"] if b["kind"] == "grammar")
    traces = [t for t in record["traces"] if t["actor"] == "grammar"]
    known = all(
        t.get("input_tokens") is not None and t.get("output_tokens") is not None for t in traces
    )
    # No call means zero API tokens. A call with unknown usage means unknown.
    tokens = sum(t["input_tokens"] + t["output_tokens"] for t in traces) if known else None
    checked = set(branch["checked_sentence_ids"] + branch["reused_sentence_ids"])
    complete = branch["status"] == "complete" and checked == {
        s["id"] for s in report["draft"]["sentences"]
    }
    return {
        "request_id": record["request_id"],
        "complete": complete,
        "error": branch.get("error_code"),
        "tokens": tokens,
        "input_tokens": sum(t["input_tokens"] for t in traces) if known else None,
        "output_tokens": sum(t["output_tokens"] for t in traces) if known else None,
        "calls": len(traces),
        "worker_elapsed_ms": branch.get("worker_elapsed_ms"),
        "model_call_duration_sum_ms_auxiliary": sum(t["duration_ms"] for t in traces)
        if all(t.get("duration_ms") is not None for t in traces)
        else None,
        "sentences": len(report["draft"]["sentences"]),
        "changed_sentences": len(report["changes"]["changed_sentence_ids"]),
        "affected_sentences": len(report["changes"]["affected_sentence_ids"]),
        "selected_sentences": len(branch["analyzed_sentence_ids"]),
        "selected_words": record["grammar_selected_words"],
        "routing_reasons": branch["routing_reasons"],
    }


def summarize(rows):
    result = {"pairs": len(rows)}
    known_pairs = [
        r for r in rows if all(r[a]["tokens"] is not None for a in ("full", "incremental"))
    ]
    timed_pairs = [
        r
        for r in rows
        if all(r[a]["worker_elapsed_ms"] is not None for a in ("full", "incremental"))
    ]
    for arm in ("full", "incremental"):
        samples = [r[arm] for r in rows]
        result[arm] = {
            "tokens_per_revision": stats([r[arm]["tokens"] for r in known_pairs]),
            "input_tokens": stats([r[arm]["input_tokens"] for r in known_pairs]),
            "output_tokens": stats([r[arm]["output_tokens"] for r in known_pairs]),
            "worker_elapsed_ms_paired": stats([r[arm]["worker_elapsed_ms"] for r in timed_pairs]),
            "model_call_duration_sum_ms_auxiliary": stats(
                [s["model_call_duration_sum_ms_auxiliary"] for s in samples]
            ),
            "model_calls": sum(s["calls"] for s in samples),
            "complete_branches": sum(s["complete"] for s in samples),
            "incomplete_branches": sum(not s["complete"] for s in samples),
            "branch_errors": dict(
                Counter(
                    s["error"] or "incomplete_without_error_code"
                    for s in samples
                    if not s["complete"]
                )
            ),
        }
    full = sum(r["full"]["tokens"] for r in known_pairs)
    inc = sum(r["incremental"]["tokens"] for r in known_pairs)
    result["token_paired_n"] = len(known_pairs)
    result["token_reduction"] = 1 - inc / full if full else None
    result["worker_timing_paired_n"] = len(timed_pairs)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT)
    args = parser.parse_args()
    folder = args.input.resolve()
    if not folder.is_relative_to(ROOT / "data/processed"):
        raise ValueError("Keep corpus-derived results inside private data/processed")
    pairs = json.loads((folder / "pairs-real.json").read_text())
    rows = [
        {
            "case_id": r["case_id"],
            "transition": r["transition"],
            **{a: measurement(folder, r[a]) for a in ("full", "incremental")},
        }
        for r in pairs
    ]
    complete_pairs = [r for r in rows if all(r[a]["complete"] for a in ("full", "incremental"))]
    result = {
        "metric_scope": "grammar only; no content/structure/teaching/evaluator tokens or time",
        "token_unit": "actual input+output usage, summed over all grammar calls per revision",
        "latency_unit": (
            "grammar worker wall time including rules, waiting, calls, validation and retries; "
            "excludes shared draft preparation and SQL persistence"
        ),
        "historical_timing_note": (
            "Missing worker timers remain null. Model-call duration sums are auxiliary, "
            "not worker p95. Historical run still executed other branches in parallel."
        ),
        "primary_both_complete": summarize(complete_pairs),
        "all_attempted_pairs": summarize(rows),
        "incomplete_pair_ids": [r["case_id"] for r in rows if r not in complete_pairs],
        "routing": {
            "total_sentences": sum(r["incremental"]["sentences"] for r in rows),
            "changed_sentences": sum(r["incremental"]["changed_sentences"] for r in rows),
            "affected_with_neighbors": sum(r["incremental"]["affected_sentences"] for r in rows),
            "actual_selected_sentences": sum(r["incremental"]["selected_sentences"] for r in rows),
            "reasons": dict(
                Counter(reason for r in rows for reason in r["incremental"]["routing_reasons"])
            ),
        },
        "pairs": rows,
        "new_model_calls": 0,
    }
    (folder / "grammar-only-summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        json.dumps({k: v for k, v in result.items() if k != "pairs"}, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
