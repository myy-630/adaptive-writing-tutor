"""Compare location, exact reference edits, and nonconflicting supplemental suggestions locally."""

import json
import re
import unicodedata
from bisect import bisect_right
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from uuid import NAMESPACE_URL, uuid5

from app.tutor.alignment import snapshot
from app.tutor.grammar_corrections import only_changes_negation
from app.tutor.grammar_proofread import TOKEN, minimal_edits
from long_diagnosis_audit import OUT, ROOT, authored, compact, write
from long_diagnosis_second_pass import STAGE, VERIFY

REPORT = ROOT / "reports/experiments/long-diagnosis-20261201"
NEG = re.compile(r"\b(?:no|not|never|cannot)\b|n['’]t\b", re.I)


def boundaries(tokens):
    starts = [0]
    for token in tokens:
        starts.append(starts[-1] + len(token))
    return starts


def touched(old, new, offset, starts):
    positions = set()
    for op, left, right, _, _ in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        if left == right:
            point = offset + left
            slot = bisect_right(starts, point) - 1
            positions.add(("gap" if starts[slot] == point else "token", slot))
        else:
            positions.update(
                ("token", bisect_right(starts, i) - 1) for i in range(offset + left, offset + right)
            )
    return positions


def effect(text, a, b, fix):
    return compact(text[:a] + fix + text[b:])


def facts(case, report, extra):
    text = case["text"]
    words = TOKEN.findall(text)
    slots = boundaries(words)
    base = set()
    blocked = set()
    grammar = [f for f in report["findings"] if f["kind"] == "grammar"]
    for f in grammar:
        fix = f["expected_correction"]
        for a in f["anchors"]:
            left, right = a["start"], a["end"]
            assert text[left:right] == a["exact"]
            offset = len(compact(text[:left]))
            old = compact(a["exact"])
            if (
                f["verification_status"] == "verified"
                and len(f["anchors"]) == 1
                and fix is not None
            ):
                result = effect(text, left, right, fix)
                if result != compact(text):
                    base.add(result)
                    blocked.update(touched(old, compact(fix), offset, slots))
            else:
                blocked.update(
                    ("token", bisect_right(slots, pos) - 1)
                    for pos in range(offset, offset + len(old))
                )
    proposals = {}
    accepted = set()
    for e in extra:
        a, b, source, fix = e["start"], e["end"], e["source"], e["replacement"]
        assert text[a:b] == source
        result = effect(text, a, b, fix)
        if result == compact(text):
            continue
        proposals[result] = e
        if max(len(TOKEN.findall(v)) for v in (source, fix)) > 3:
            continue
        if only_changes_negation(source, fix) or NEG.findall(source.lower()) != NEG.findall(
            fix.lower()
        ):
            continue
        if re.findall(r"\d+", source) != re.findall(r"\d+", fix):
            continue
        changed = touched(compact(source), compact(fix), len(compact(text[:a])), slots)
        if not changed.intersection(blocked):
            accepted.add(result)
    solo = set(proposals)
    added = accepted - base
    return {
        "baseline": base,
        "proofread": solo,
        "agreement": base & solo,
        "added": added,
        "combined": base | added,
    }, proposals


def without_punctuation(s):
    return "".join(ch for ch in compact(s) if not unicodedata.category(ch).startswith("P"))


def references(case):
    text = case["text"]
    if "gold" not in case:
        if case["id"].endswith("-clean"):
            return {}
        gold = {}
        for change in case["changes"]:
            correct, wrong = change.split(" | ")
            assert text.count(wrong) == 1
            gold[compact(text.replace(wrong, correct, 1))] = ("injected", wrong, correct, set())
        return gold
    tokens = case["tokens"]
    starts = boundaries(tokens)
    raw = compact(text)
    assert "".join(tokens) == raw
    gold = {}
    for left, right, kind, fix in case["gold"]:
        old = "".join(tokens[left:right])
        target = raw[: starts[left]] + compact(fix) + raw[starts[right] :]
        if target != raw and target not in gold:
            gold[target] = (
                kind.split(":", 1)[1],
                old,
                fix,
                touched(old, compact(fix), starts[left], starts),
            )
    return gold


def location_counts(case, report, refs, base):
    text = case["text"]
    slots = boundaries(case["tokens"])
    edited, pending = set(), set()
    for f in report["findings"]:
        if f["kind"] != "grammar":
            continue
        for a in f["anchors"]:
            start = len(compact(text[: a["start"]]))
            old = compact(a["exact"])
            if (
                f["verification_status"] == "verified"
                and len(f["anchors"]) == 1
                and f["expected_correction"] is not None
            ):
                edited.update(touched(old, compact(f["expected_correction"]), start, slots))
            elif f["verification_status"] == "pending_review":
                pending.update(
                    ("token", bisect_right(slots, p) - 1) for p in range(start, start + len(old))
                )
    counts = Counter()
    for target, (_, _, _, span) in refs.items():
        label = (
            "exact"
            if target in base
            else "changed_token_or_gap"
            if edited & span
            else "pending_anchor_only"
            if pending & span
            else "neither"
        )
        counts[label] += 1
    return counts


def recovered(case, record):
    if "sentences" not in record:
        return []
    uid = uuid5(NAMESPACE_URL, case["id"])
    draft, _ = snapshot(draft_id=uid, task_id=uid, student_id=uid, version=1, text=case["text"])
    assert record["sentences"].keys() == {f"s{i}" for i in range(len(draft.sentences))}
    return [
        edit
        for i, s in enumerate(draft.sentences)
        for edit in minimal_edits(s.text, record["sentences"][f"s{i}"], s.start)
    ]


def evaluate(cases):
    sums = defaultdict(Counter)
    locations = Counter()
    groups = defaultdict(Counter)
    coverage = Counter()
    examples = []
    rows = []
    for c in cases:
        path = OUT / STAGE / (c["id"] + ".json")
        if not path.exists():
            continue
        rec = json.loads(path.read_text())
        assert rec["input_sha256"] == c["sha256"]
        coverage["essays"] += 1
        coverage["success" if "sentences" in rec else "failure"] += 1
        stage = ("learner" if "gold" in c else "self") + "-fresh-reviews-v038.11"
        baseline = json.loads((OUT / stage / (c["id"] + ".json")).read_text())
        refs = references(c)
        modes, proposals = facts(c, baseline, recovered(c, rec))
        existing_atoms = set()
        for finding in baseline["findings"]:
            if (
                finding["kind"] == "grammar"
                and finding["verification_status"] == "verified"
                and len(finding["anchors"]) == 1
                and finding["expected_correction"] is not None
            ):
                anchor = finding["anchors"][0]
                for edit in minimal_edits(
                    anchor["exact"], finding["expected_correction"], anchor["start"]
                ):
                    existing_atoms.add(
                        effect(c["text"], edit["start"], edit["end"], edit["replacement"])
                    )
        existing_atoms.discard(compact(c["text"]))
        modes["atomic_baseline"] = existing_atoms
        modes["atomic_agreement"] = existing_atoms & modes["proofread"]
        modes["atomic_combined"] = existing_atoms | modes["added"]
        # Exploratory routing after inspecting optional comma insertions on clean controls.
        non_punctuation = {
            key
            for key in modes["added"]
            if without_punctuation(proposals[key]["source"])
            != without_punctuation(proposals[key]["replacement"])
        }
        modes["non_punctuation_additions"] = non_punctuation
        modes["triaged"] = modes["baseline"] | non_punctuation
        modes["atomic_triaged"] = existing_atoms | non_punctuation
        decisions = OUT / VERIFY / (c["id"] + ".json")
        if decisions.exists():
            review = json.loads(decisions.read_text())
            assert review["input_sha256"] == c["sha256"]
            coverage["verification_records"] += 1
            coverage["verification_calls"] += len(review["traces"])
            coverage["verification_failures"] += int("error" in review)
            accepted = {
                effect(c["text"], e["start"], e["end"], e["replacement"])
                for e in review["accepted"]
            }
            assert accepted <= modes["added"]
            modes["accepted_additions"] = accepted
            modes["after_verification"] = modes["baseline"] | accepted
            modes["atomic_after_verification"] = existing_atoms | accepted
            modes["verified_non_punctuation_additions"] = accepted & non_punctuation
        row = {"id": c["id"], "success": "sentences" in rec, "gold": len(refs), "modes": {}}
        for mode, vals in modes.items():
            count = Counter(
                gold=len(refs),
                matches=len(vals & refs.keys()),
                proposals=len(vals),
                essays_with_suggestion=int(bool(vals)),
            )
            sums[mode].update(count)
            row["modes"][mode] = dict(count)
        if "gold" in c:
            loc = location_counts(c, baseline, refs, modes["baseline"])
            locations.update(loc)
            row["location"] = dict(loc)
        for target, (kind, old, fix, _) in refs.items():
            group = groups[kind]
            group["gold"] += 1
            group["baseline"] += int(target in modes["baseline"])
            group["combined"] += int(target in modes["combined"])
            group["atomic_baseline"] += int(target in existing_atoms)
            group["proofread"] += int(target in modes["proofread"])
            if "after_verification" in modes:
                group["after_verification"] += int(target in modes["after_verification"])
            if without_punctuation(old) == without_punctuation(fix) and "gold" in c:
                groups["punctuation_by_characters"]["gold"] += 1
                for m in (
                    "baseline",
                    "atomic_baseline",
                    "proofread",
                    "combined",
                    "after_verification",
                ):
                    if m not in modes:
                        continue
                    groups["punctuation_by_characters"][m] += int(target in modes[m])
        for target in sorted(modes["added"]):
            e = proposals[target]
            examples.append(
                {
                    "id": c["id"],
                    "source": e["source"],
                    "replacement": e["replacement"],
                    "context": c["text"][max(0, e["start"] - 36) : e["end"] + 36],
                    "exact": target in refs,
                }
            )
        rows.append(row)
    return {
        "coverage": dict(coverage),
        "modes": dict(sums),
        "locations": dict(locations),
        "types": dict(groups),
        "rows": rows,
    }, examples


def main():
    corpus = json.loads((OUT / "cohort.json").read_text())
    synthetic = authored()
    groups = {s: [c for c in corpus if c["split"] == s] for s in ("tune", "holdout")}
    for variant in ("clean", "errors"):
        groups[variant] = [
            c
            for c in synthetic
            if c["split"] in {"self_tune", "self_holdout"} and c["id"].endswith("-" + variant)
        ]
    result = {}
    for k, cs in groups.items():
        result[k], examples = evaluate(cs)
        write(OUT / STAGE / (k + "-additions.json"), examples)
        print(k, result[k]["coverage"], result[k]["modes"])
    write(REPORT / "second-pass-metrics.json", result)


if __name__ == "__main__":
    main()
