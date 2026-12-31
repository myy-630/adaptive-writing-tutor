"""Score frozen cases. Reference edits never enter the model prompt."""

import argparse
import json
from collections import Counter
from pathlib import Path

from long_diagnosis_audit import OUT, authored, compact, library_controls, write


def grammar_patches(text, findings):
    patches = []
    for f in findings:
        if f["kind"] != "grammar" or f["verification_status"] != "verified":
            continue
        fix = f["expected_correction"]
        if len(f["anchors"]) != 1 or fix is None:
            continue
        anchor = f["anchors"][0]
        a, b = anchor["start"], anchor["end"]
        assert text[a:b] == anchor["exact"]
        patches.append(text[:a] + fix + text[b:])
    return patches


def score(c, r):
    text = c["text"]
    fs = r["findings"]
    patches = grammar_patches(text, fs)
    row = Counter(
        reports=1,
        complete=int(r["status"] == "complete"),
        findings=len(fs),
        pending=sum(f["verification_status"] == "pending_review" for f in fs),
        with_pending=int(any(f["verification_status"] == "pending_review" for f in fs)),
        duplicate_patches=len(patches) - len(set(patches)),
        grammar_patches=len(patches),
    )
    row["incomplete_branches"] = sum(v[0] != "complete" for v in r["branches"].values())
    if "gold" in c:
        tokens = c["tokens"]
        targets = set()
        for lft, right, _kind, fix in c["gold"]:
            corrected = "".join(tokens[:lft]) + compact(fix) + "".join(tokens[right:])
            if corrected != "".join(tokens):
                targets.add(corrected)
        predicted = {compact(v) for v in patches} - {compact(text)}
        row.update(
            reference_edits=len(targets),
            reference_match=len(targets & predicted),
            reference_predictions=len(predicted),
        )
        return row
    if "changes" not in c:
        return row
    targets = {
        text.replace(wrong, right, 1)
        for right, wrong in (s.split(" | ") for s in c["changes"])
        if c["id"].endswith(("-errors", "-mixed", "-dense"))
    }
    row.update(
        injected=len(targets),
        repaired=len(targets & set(patches)),
        extra_grammar_patches=len(set(patches) - targets),
    )
    if c["id"].endswith("-clean"):
        row["clean_controls"] = 1
        row["clean_with_flags"] = int(bool(fs))
    if c["id"].endswith("-unsupported"):
        row["unsupported_expected"] = 1
        row["unsupported_found"] = int(
            any(
                f["kind"] == "content"
                and f["issue_type"] == "unsupported_claim"
                and f["verification_status"] == "verified"
                and any(
                    len(a["exact"].split()) >= 3 and a["exact"] in c["unsupported"]
                    for a in f["anchors"]
                )
                for f in fs
            )
        )
    if "thesis" not in c:
        return row
    thesis, opposite = c["thesis"].split(" | ")
    contradictory = text.endswith(opposite)
    for kind, code in [
        ("structure", "intro_conclusion_mismatch"),
        ("content", "contradictory_claims"),
    ]:
        matches = []
        for f in fs:
            if (
                f["kind"] != kind
                or f["issue_type"] != code
                or f["verification_status"] != "verified"
            ):
                continue
            spans = [a["exact"] for a in f["anchors"] if len(a["exact"].split()) >= 3]
            if any(q in thesis or thesis in q for q in spans) and any(
                q in opposite or opposite in q for q in spans
            ):
                matches.append(f)
        row[kind + "_expected"] = int(contradictory)
        row[kind + "_found"] = int(contradictory and bool(matches))
    return row


def summarize(stage, split):
    cases = (
        json.loads((OUT / "cohort.json").read_text())
        if split in {"tune", "holdout"}
        else library_controls() + authored()
    )
    summary = Counter()
    rows = []
    for c in cases:
        if c["split"] != split:
            continue
        f = OUT / stage / (c["id"] + ".json")
        if not f.exists():
            summary["not_run"] += 1
            continue
        r = json.loads(f.read_text())
        counts = score(c, r)
        rows.append({"case": c["id"], "words": len(c["text"].split()), **counts})
        summary.update(counts)
    return {"stage": stage, "split": split, "counts": dict(summary), "rows": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage")
    p.add_argument("split")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    data = summarize(args.stage, args.split)
    if args.out:
        write(args.out, data)
    print(json.dumps(data["counts"], indent=2))
