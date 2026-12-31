"""Project independent corrections onto W&I tokens. Export ERRANT-compatible M2."""

import math
import random
from collections import Counter, defaultdict

from wi_diagnosis_bench import (
    MANIFEST,
    OUT,
    PUBLIC,
    digest,
    ids_for,
    load,
    path,
    save,
    verified_file,
)


def compact(s):
    return "".join(s.split())


def project(text, tokens, a, b, fix):
    # Expand partial-token anchors to whole source tokens, then trim unchanged context.
    positions = [i for i, c in enumerate(text) if not c.isspace()]
    starts = []
    ends = []
    n = 0
    for t in tokens:
        starts.append(positions[n])
        n += len(t)
        ends.append(positions[n - 1] + 1)
    left = sum(x <= a for x in ends)
    right = sum(x < b for x in starts)
    # A replacement can consume the space *after* the preceding token or
    # *before* the next one. Include touching neighbours before tokenizing
    # so "honest" + ", the" yields "honest," rather than a free comma.
    if left and ends[left - 1] == a:
        left -= 1
    if right < len(tokens) and starts[right] == b:
        right += 1
    if left == right:
        return left, right, " ".join(fix.split())
    new = (text[starts[left] : a] + fix + text[b : ends[right - 1]]).split()
    while left < right and new and tokens[left] == new[0]:
        left += 1
        new.pop(0)
    while left < right and new and tokens[right - 1] == new[-1]:
        right -= 1
        new.pop()
    return left, right, " ".join(new)


def metrics(hit, pred, ref):
    return dict(
        hit=hit,
        predicted=pred,
        reference=ref,
        precision=hit / pred if pred else None,
        recall=hit / ref if ref else None,
        f1=2 * hit / (pred + ref) if pred + ref else None,
        f05=5 * hit / (4 * pred + ref) if pred + ref else None,
    )


def counts(p, r):
    return [len(p & r), len(p), len(r)]


def m2(tokens, edits):
    lines = ["S " + " ".join(tokens)]
    for a, b, fix, kind in sorted(edits):
        if "|||" in fix:
            raise ValueError("M2 separator in correction")
        lines.append(f"A {a} {b}|||{kind}|||{fix}|||REQUIRED|||-NONE-|||0")
    return "\n".join(lines + ([] if edits else ["A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0"]))


def evaluate(text, g, d):
    tokens = g["tokens"]
    if compact(text) != "".join(tokens):
        raise ValueError("unaligned input")
    ref = {(a, b, " ".join(f.split())): k for a, b, f, k in g["edits"]}
    pred = set()
    effects = set()
    pending = unscored = 0
    for f in d["findings"]:
        if f["kind"] != "grammar":
            continue
        if f["verification_status"] != "verified":
            pending += 1
            continue
        fix = f.get("expected_correction")
        if fix is None or len(f["anchors"]) != 1:
            unscored += 1
            continue
        span = f["anchors"][0]
        a = span["start"]
        b = span["end"]
        if not 0 <= a < b <= len(text) or text[a:b] != span["exact"]:
            raise ValueError("invalid anchor")
        edit = project(text, tokens, a, b, fix)
        if edit[0] != edit[1] or edit[2]:
            pred.add(edit)
        effects.add(compact(text[:a] + fix + text[b:]))
    gold_effects = {"".join(tokens[:a]) + compact(f) + "".join(tokens[b:]) for a, b, f in ref}
    raw = compact(text)
    categories = Counter(ref.values())
    hits = Counter(ref[e] for e in pred if e in ref)
    row = dict(
        m2=counts(pred, set(ref)),
        span=counts({e[:2] for e in pred}, {e[:2] for e in ref}),
        legacy=counts(effects - {raw}, gold_effects - {raw}),
        pending=pending,
        unscored=unscored,
        status=d["branches"]["grammar"],
        author=g["author"],
        words=len(text.split()),
        categories=categories,
        hits=hits,
    )
    return (
        row,
        m2(tokens, [(a, b, f, "R:OTHER") for a, b, f in pred]),
        m2(tokens, [(*e, k) for e, k in ref.items()]),
    )


def total(rows, key):
    return metrics(*(sum(r[key][j] for r in rows) for j in range(3)))


def interval(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["author"]].append(r)
    if len(by) < 2:
        return None
    rng = random.Random(20261203)
    values = []
    for _ in range(2000):
        sample = [r for group in rng.choices(list(by.values()), k=len(by)) for r in group]
        v = total(sample, "m2")["f05"]
        if v is not None:
            values.append(v)
    values.sort()
    return [values[int(len(values) * q)] for q in (0.025, 0.975)] if values else None


def score(args):
    inputs = verified_file("inputs")
    gold = verified_file("gold")
    ids = ids_for(args.group, args.limit)
    rows = {}
    hyp = []
    ref = []
    runs = []
    times = []
    calls = []
    configs = set()
    usage = []
    for i in ids:
        d = load(path(args.run, i))
        if d["input"] != digest(inputs[i]):
            raise ValueError("wrong input " + i)
        usage.extend(d.get("traces", []))
        configs.add(digest(d["config"]))
        runs.append(digest(d))
        if "elapsed_s" in d and d["config"]["engine"] == "live":
            times.append(d["elapsed_s"])
            calls.append(d["calls"])
        rows[i], h, r = evaluate(inputs[i]["text"], gold[i], d)
        hyp.append(h)
        ref.append(r)
    if len(configs) != 1:
        raise ValueError("mixed settings")
    cases = list(rows.values())
    cats = sum((r["categories"] for r in cases), Counter())
    hits = sum((r["hits"] for r in cases), Counter())
    name = args.run + "-" + args.group + ("-first" + str(args.limit) if args.limit else "")
    folder = OUT / "scores" / name
    save(folder / "cases.json", rows)
    for key, blocks in [("hyp", hyp), ("ref", ref)]:
        (folder / (key + ".m2")).write_text("\n\n".join(blocks) + "\n\n")
    summary = dict(
        protocol="wi-diagnosis-v1.1",
        manifest=digest(load(MANIFEST)),
        predictions=digest(runs),
        group=args.group,
        full_group=ids == ids_for(args.group),
        config=d["config"],
        essays=len(ids),
        authors=len({r["author"] for r in cases}),
        status=Counter(r["status"] for r in cases),
        pending=sum(r["pending"] for r in cases),
        unscored_verified=sum(r["unscored"] for r in cases),
        m2_f05_author_bootstrap95=interval(cases),
        **{k: total(cases, k) for k in ("m2", "span", "legacy")},
        by_length={
            k: total(rs, "m2")
            for k, rs in [
                ("under200", [r for r in cases if r["words"] < 200]),
                ("200plus", [r for r in cases if r["words"] >= 200]),
            ]
            if rs
        },
        category_recall={
            k: dict(hit=hits[k], reference=n, recall=hits[k] / n) for k, n in cats.items()
        },
        p95_seconds=sorted(times)[math.ceil(0.95 * len(times)) - 1] if times else None,
        calls=sum(calls) if calls else None,
        token_usage={
            k: dict(
                known_calls=sum(isinstance(t.get(k), int) for t in usage),
                traces=len(usage),
                reported_total=sum(t.get(k) or 0 for t in usage),
            )
            for k in ("input_tokens", "output_tokens")
        }
        if usage
        else None,
    )
    save(PUBLIC / (name + ".json"), summary)
    print(name, summary["status"], summary["m2"], summary["legacy"])


def compare(args):
    """Paired micro-score differences, resampling whole authors including all their essays."""
    suffix = "-" + args.group + ("-first" + str(args.limit) if args.limit else "")
    names = [args.run + suffix, args.against + suffix]
    ids = ids_for(args.group, args.limit)
    rows = []
    for run, name in zip([args.run, args.against], names, strict=True):
        summary = load(PUBLIC / (name + ".json"))
        if summary["protocol"] != "wi-diagnosis-v1.1":
            raise ValueError("rescore using v1.1")
        if summary["manifest"] != digest(load(MANIFEST)) or summary["predictions"] != digest(
            [digest(load(path(run, i))) for i in ids]
        ):
            raise ValueError("stale scores, run score again")
        rows.append(load(OUT / "scores" / name / "cases.json"))
    by = defaultdict(list)
    for i in ids:
        if rows[0][i]["author"] != rows[1][i]["author"]:
            raise ValueError("author mismatch")
        by[rows[0][i]["author"]].append(i)

    def delta(sample):
        a, b = [total([r[i] for i in sample], "m2") for r in rows]
        return {
            k: a[k] - b[k] if None not in (a[k], b[k]) else None
            for k in ("precision", "recall", "f05")
        }

    rng = random.Random(20261203)
    samples = (
        [
            delta([i for group in rng.choices(list(by.values()), k=len(by)) for i in group])
            for _ in range(2000)
        ]
        if len(by) > 1
        else []
    )
    result = dict(
        first=names[0],
        second=names[1],
        authors=len(by),
        essays=len(ids),
        first_minus_second=delta(ids),
        bootstrap95={},
    )
    for k in result["first_minus_second"]:
        values = sorted(s[k] for s in samples if s[k] is not None)
        result["bootstrap95"][k] = (
            [values[int(len(values) * q)] for q in (0.025, 0.975)] if values else None
        )
    save(PUBLIC / (args.run + "-vs-" + args.against + suffix + ".json"), result)
    print(result)
