"""Score independent diagnosis and teaching benchmarks against a fixed local edit set."""

import argparse
import json
import re
from collections import Counter
from html import escape
from pathlib import Path
from statistics import mean

from wi_diagnosis_bench import digest, ids_for, load, save, verified_file
from wi_diagnosis_score import compact, metrics, project
from wi_local_tutor import DIM, NODES, REPORT, ROOT, Rating, Tip, cases, validate


def submission(file):
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("duplicate submission key")
        return dict(pairs)

    return json.loads(file.read_text(), object_pairs_hook=unique)


def ratio(n, d):
    return n / d if d else None


def explanation_pass(r):
    return r["correctness"] >= 4 and min(r[k] for k in DIM) >= 3 and mean(r[k] for k in DIM) >= 4


def passed(r):
    return r["need"] == "necessary" and explanation_pass(r)


def teaching(rows):
    return dict(
        n=len(rows),
        explanation_passed=sum(explanation_pass(x) for x in rows),
        explanation_pass_rate=ratio(sum(explanation_pass(x) for x in rows), len(rows)),
        passed=sum(passed(x) for x in rows),
        pass_rate=ratio(sum(passed(x) for x in rows), len(rows)),
        means={k: mean(x[k] for x in rows) if rows else None for k in DIM},
        need=Counter(x["need"] for x in rows),
        low_correctness=sum(x["correctness"] <= 2 for x in rows),
    )


def categories(rows):
    cats = sorted({x["gold"] for x in rows})
    by = {}
    for k in cats:
        by[k] = metrics(
            sum(x["gold"] == x["category"] == k for x in rows),
            sum(x["category"] == k for x in rows),
            sum(x["gold"] == k for x in rows),
        )
    return dict(
        exact=sum(x["category"] == x["gold"] for x in rows),
        accuracy=ratio(sum(x["category"] == x["gold"] for x in rows), len(rows)),
        macro_f1=mean(m["f1"] for m in by.values()) if by else None,
        by_reference_class=by,
    )


def attribution(rows):
    return dict(
        **categories(rows),
        nodes=sum(x["node"] != "none" for x in rows),
        node_review=Counter(x["attribution"] if x["node"] != "none" else "unmapped" for x in rows),
    )


def references(text, g):
    if compact(text) != "".join(g["tokens"]):
        raise ValueError("unaligned")
    return {(a, b, " ".join(f.split())): k.split(":", 1)[1] for a, b, f, k in g["edits"]}


def diagnosis_only(group, run, predictions):
    """Accept any corrector's independent character edits, including zero-width insertions."""
    ids = ids_for(group)
    if set(ids) != set(predictions):
        raise ValueError("include every essay, using [] for no edits")
    inputs = verified_file("inputs")
    gold = verified_file("gold")
    hit = []
    refs = pred = 0
    for i in ids:
        text = inputs[i]["text"]
        g = gold[i]
        ref = references(text, g)
        refs += len(ref)
        seen = {}
        for x in predictions[i]:
            a, b = x["start"], x["end"]
            if not 0 <= a <= b <= len(text) or text[a:b] != x["original"]:
                raise ValueError("invalid character anchor")
            y = project(text, g["tokens"], a, b, x["replacement"])
            if y[0] == y[1] and not y[2]:
                continue
            category = x.get("category")
            if y in seen and seen[y] != category:
                raise ValueError("conflicting categories for one correction")
            seen[y] = category
        pred += len(seen)
        hit.extend(dict(gold=ref[y], category=cat) for y, cat in seen.items() if y in ref)
    attr = categories(hit)
    result = dict(
        essays=len(ids),
        references=digest({i: gold[i] for i in ids}),
        predictions=digest(predictions),
        correction=metrics(len(hit), pred, refs),
        attribution_on_hits=attr,
        joint_category=metrics(attr["exact"], pred, refs),
    )
    save(REPORT / group / "diagnosis-only" / (run + ".json"), result)
    return result


def freeze(group):
    data = cases(group)
    gold = verified_file("gold")
    rows = []
    refs = 0
    fixed = {}
    for i, c in data.items():
        g = gold[i]
        ref = references(c["text"], g)
        refs += len(ref)
        seen = set()
        fixed[i] = dict(text=c["text"], edits=[])
        for x in c["edits"]:
            y = project(c["text"], g["tokens"], x["start"], x["end"], x["replacement"])
            if y in seen or (y[0] == y[1] and not y[2]):
                continue
            seen.add(y)
            if y in ref:
                fixed[i]["edits"].append(x)
            rows.append(dict(x, essay=i, gold=ref.get(y), input=digest([c["text"], x])))
    frozen = dict(
        group=group,
        essays=len(data),
        inputs=digest(data),
        references=digest({i: gold[i] for i in data}),
        reference_edits=refs,
        teaching_inputs=digest(fixed),
        fixed_hits=[[x["essay"], x["id"]] for x in rows if x["gold"] is not None],
    )
    manifest = REPORT / group / "manifest.json"
    if manifest.exists() and load(manifest) != frozen:
        raise ValueError("benchmark changed")
    save(manifest, frozen)
    save(ROOT / group / "teaching-inputs.json", fixed)
    save(ROOT / group / "diagnosis-inputs.json", data)
    save(
        REPORT / group / "local-correction.json",
        metrics(len(frozen["fixed_hits"]), len(rows), refs),
    )
    return frozen, rows


def collect(group, run, frozen, rows):
    folder = ROOT / group / run
    config = load(folder / "config.json")
    if config["inputs"] != frozen["inputs"]:
        raise ValueError("local predictions changed")
    for x in rows:
        d = load(folder / x["essay"] / f"{x['id']}.json")
        if d["input"] != x["input"]:
            raise ValueError("stale response")
        tip = Tip.model_validate(d["tip"])
        rating = Rating.model_validate(d["rating"])
        validate([tip], [x])
        validate([rating], [x])
        x.update(tip.model_dump(), **rating.model_dump(exclude={"id"}))
    return config


def summarize(rows, refs):
    hit = [x for x in rows if x["gold"] is not None]
    visible = [x for x in rows if x["advice"] == "teach"]
    matched = [x for x in hit if x["advice"] == "teach"]
    other = [x for x in visible if x["gold"] is None]
    attr = attribution(hit)
    diagnosis = dict(
        correction=metrics(len(hit), len(rows), refs),
        attribution_on_hits=attr,
        joint_category=metrics(attr["exact"], len(rows), refs),
        mapped_all=sum(x["node"] != "none" for x in rows),
        optional_release_filter=metrics(len(matched), len(visible), refs),
    )
    teach = dict(
        fixed_reference_hits=teaching(hit),
        released_hits=teaching(matched),
        released_unmatched=teaching(other),
        released_all=teaching(visible),
        held=len(rows) - len(visible),
        held_hits=len(hit) - len(matched),
        delivered_pass_rate_on_fixed=ratio(sum(passed(x) for x in matched), len(hit)),
        held_need=Counter(x["need"] for x in rows if x["advice"] == "hold"),
    )
    return diagnosis, teach


def render(rows, folder):
    e = escape
    parts = [
        '<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" '
        'content="width=device-width, initial-scale=1"><title>语法归因与教学复核</title>'
        "<style>body{max-width:880px;margin:3em auto;padding:1em;font:17px/1.7 system-ui;"
        "color:#193641}details{padding:1em;border-bottom:1px solid #bbb}summary{cursor:pointer}"
        "pre{white-space:pre-wrap;background:#edf5f6;padding:1em}</style>"
        "<h1>语法归因与教学复核</h1><p>评分顺序为正确性、针对性、清晰度、可操作性、迁移性。"
        "未匹配可能包含合理替代。暂缓的解释仅供复核。按建议展示但评审未通过的条目优先排列。</p>"
    ]
    for x in sorted(rows, key=lambda x: (x["advice"] != "teach", passed(x))):
        state = "建议展示" if x["advice"] == "teach" else "暂缓"
        status = "通过" if passed(x) else "未通过"
        parts.append(
            f"<details><summary>{state} · {status} · {e(x['essay'])} #{x['id']} · "
            f"{e(repr(x['original']))} → {e(repr(x['replacement']))}</summary>"
            f"<pre>{e(x['before'])}\n→ {e(x['after'])}</pre>"
            f"<p>参考类别 {e(x['gold'] or '未匹配')} · 预测 {e(x['category'])} · "
            f"{e(NODES.get(x['node'], '未映射'))} · 节点评审 {e(x['attribution'])}</p>"
            f"<p>{e(x['explanation'])}</p><p>评审 {e(x['need'])} · "
            f"{' / '.join(str(x[k]) for k in DIM)} · {e(x['reason'])}</p></details>"
        )
    (folder / "review.html").write_text("".join(parts) + "</html>")


def score(group, run, prepare=False):
    frozen, rows = freeze(group)
    if prepare:
        print(len(rows), "local edits,", len(frozen["fixed_hits"]), "fixed teaching examples")
        return
    config = collect(group, run, frozen, rows)
    refs = frozen["reference_edits"]
    folder = ROOT / group / run
    save(folder / "rows.json", rows)
    edits = {i: [] for i in ids_for(group)}
    for x in rows:
        edits[x["essay"]].append(
            {k: x[k] for k in ("start", "end", "original", "replacement", "category")}
        )
    save(folder / "edits.json", edits)
    save(
        folder / "explanations.json",
        {
            f"{x['essay']}/{x['id']}": dict(
                explanation=x["explanation"], node=x["node"], deliver=x["advice"] == "teach"
            )
            for x in rows
            if x["gold"] is not None
        },
    )
    render(rows, folder)
    for name, result in zip(("diagnosis", "teaching"), summarize(rows, refs), strict=True):
        save(
            REPORT / group / run / (name + ".json"),
            dict(config=config, benchmark=digest(frozen), records=digest(rows), **result),
        )
        print(name, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", choices=["short32", "long24"], default="short32")
    p.add_argument("--run", default="qwen")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--diagnosis-only", type=Path)
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.run):
        p.error("invalid run name")
    if args.diagnosis_only:
        print(diagnosis_only(args.group, args.run, submission(args.diagnosis_only)))
    else:
        score(args.group, args.run, args.prepare)
