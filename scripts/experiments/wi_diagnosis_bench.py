"""Frozen W&I first-draft benchmark. Only scoring reads the local answer file."""

import argparse
import asyncio
import csv
import hashlib
import json
import re
import time
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid5

from app.core.config import Settings
from app.core.responses_provider import configured_responses_provider
from app.services.grammar.analyzer import GrammarAnalyzer
from app.tutor.alignment import snapshot
from app.tutor.diagnosis_graph import DiagnosisWorkflow
from app.tutor.model_gateway import TokenCounter
from app.tutor.schemas import ANALYZER_VERSION, TaskSpec
from diagnosis_rule_baseline import report as rules
from wi_v2_grammar_n5k import Store, canonical_graph

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
RAW = ROOT / "data/raw/write_improve_2024"
OLD = DATA / "long-diagnosis-audit-20261201"
OUT = DATA / "wi-diagnosis-v1"
PUBLIC = ROOT / "reports/experiments/wi-diagnosis-v1"
MANIFEST = PUBLIC / "manifest.json"


def load(p):
    return json.loads(p.read_text())


def save(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    tmp.replace(p)


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def table(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def norm(s):
    return re.sub(r"\W", "", s.casefold())


def decode(s):
    return unicodedata.normalize(
        "NFC", re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), s)
    )


def align(raw, source):
    # Restore M2 quotation conventions only. Preserve original paragraph breaks.
    raw = unicodedata.normalize("NFC", raw)
    pos = [i for i, c in enumerate(raw) if not c.isspace()]
    a = "".join(raw.split())
    b = "".join(decode(source).split())
    if a == b:
        return raw
    for op, i, j, k, end in reversed(SequenceMatcher(None, a, b, autojunk=False).get_opcodes()):
        if op == "equal":
            continue
        if op != "replace" or set(a[i:j] + b[k:end]) - set(chr(39) + '"`'):
            return None
        if pos[j - 1] - pos[i] != j - i - 1:
            return None
        raw = raw[: pos[i]] + b[k:end] + raw[pos[j - 1] + 1 :]
    return raw


def prepare():
    base = RAW / "user-prompt-first-versions"
    meta = table(next(base.glob("*essay-info.tsv")))
    all_rows = table(next((RAW / "whole-corpus").glob("*corpus.tsv")))
    essays = {r["public_essay_id"]: r for r in all_rows}
    prompts = {
        r["public_prompt_id"]: r
        for r in table(next((RAW / "whole-corpus").glob("*prompts-info.tsv")))
    }
    blocks = {
        s: next(base.glob(f"*-{s}-essays.m2")).read_text().strip().split("\n\n")
        for s in ("train", "dev")
    }
    if MANIFEST.exists():
        frozen = load(MANIFEST)
        groups = frozen["groups"]
    else:
        used = load(PUBLIC.parent / "learner-word-edits-20261202/cohorts.json")
        old = [
            c for f in ("cohort", "blind20") for c in load(OLD / (f + ".json")) if c["id"] in essays
        ]
        groups = {
            "history20": [c["id"] for c in old if c["split"] == "blind20"],
            "short32": used["unseen_authors"],
            "long24": used["long_test"],
            "reserve": [],
        }
        seen = set(sum(used.values(), [])) | {c["id"] for c in old}
        # Also exclude authors identifiable in earlier local diagnosis experiments,
        # including intermediate and final drafts. Never scan the corpus as experiment output.
        for folder in [*DATA.glob("wi-v2-*"), *DATA.glob("n5k-*"), DATA / "v038-first-pass"]:
            for p in folder.rglob("*"):
                if p.is_file() and p.suffix in {".json", ".jsonl", ".html", ".log", ".txt"}:
                    seen.update(re.findall(r"essay_[a-f0-9]{16}", p.read_text(errors="ignore")))
        authors = {essays[i]["public_user_id"] for i in seen if i in essays}
        texts = {norm(r["text"]) for r in all_rows if r["public_user_id"] in authors}
        rejected = Counter()
        for r in sorted(meta, key=lambda x: digest(x["public_essay_id"])):
            i = r["public_essay_id"]
            if r["split"] == "test" or r["public_user_id"] in authors:
                continue
            t = essays[i]["text"]
            if len(t.split()) < 20:
                rejected["short"] += 1
            elif re.search(r"@|https?://|\b\d{7,}\b", t):
                rejected["contact_pattern"] += 1
            elif not norm(t) or norm(t) in texts:
                rejected["duplicate"] += 1
            elif align(t, blocks[r["split"]][int(r["index_in_split"])].splitlines()[0][2:]) is None:
                rejected["alignment"] += 1
            else:
                groups["reserve"].append(i)
                texts.add(norm(t))
        frozen = {"version": 1, "groups": groups, "excluded_in_remaining_pool": dict(rejected)}
    index = {r["public_essay_id"]: r for r in meta}
    inputs = {}
    gold = {}
    stats = {}
    authors = set()
    for group, ids in groups.items():
        users = {index[i]["public_user_id"] for i in ids}
        if authors & users or len(set(ids)) != len(ids) or not ids:
            raise ValueError(f"invalid cohort {group}")
        authors.update(users)
        for i in ids:
            r = index[i]
            p = prompts[r["public_prompt_id"]]
            raw = essays[i]["text"]
            lines = blocks[r["split"]][int(r["index_in_split"])].splitlines()
            text = align(raw, lines[0][2:])
            tokens = decode(lines[0][2:]).split()
            if text is None or "".join(tokens) != "".join(text.split()):
                raise ValueError("unaligned " + i)
            edits = []
            for line in lines[1:]:
                span, kind, fix, _, _, coder = line.split("|||")
                a, b = map(int, span[2:].split())
                if coder != "0":
                    raise ValueError("multiple references")
                if a >= 0 and kind != "noop":
                    if not 0 <= a <= b <= len(tokens):
                        raise ValueError("invalid M2 span")
                    edits.append([a, b, decode(fix), kind])
            inputs[i] = dict(id=i, text=text, prompt=p["prompt"], genre=p["genre"])
            gold[i] = dict(
                tokens=tokens, edits=edits, author=digest(r["public_user_id"]), split=r["split"]
            )
        lengths = [len(inputs[i]["text"].split()) for i in ids]
        stats[group] = dict(
            essays=len(ids),
            authors=len(users),
            words=[min(lengths), max(lengths)],
            edits=sum(len(gold[i]["edits"]) for i in ids),
            under200=sum(n < 200 for n in lengths),
        )
    actual = {
        **frozen,
        "stats": stats,
        "inputs_sha256": digest(inputs),
        "gold_sha256": digest(gold),
    }
    if MANIFEST.exists() and actual != frozen:
        raise ValueError("corpus differs from frozen v1")
    if not MANIFEST.exists():
        save(MANIFEST, actual)
    save(OUT / "inputs.json", inputs)
    save(OUT / "gold.json", gold)
    print(stats)


def verified_file(name):
    d = load(OUT / (name + ".json"))
    if digest(d) != load(MANIFEST)[name + "_sha256"]:
        raise ValueError("changed " + name)
    return d


def inputs_for(group):
    if group == "leaf20":
        from discourse_trial import leaf

        return leaf()
    if group == "links":
        return load(ROOT / "tests/fixtures/discourse-links-v1.json")
    if group == "pairs":
        return load(ROOT / "tests/fixtures/discourse-pairs-v1.json")
    return verified_file("inputs")


def ids_for(group, limit=None):
    if group in ("pairs", "links", "leaf20"):
        return list(inputs_for(group))[:limit]
    return load(MANIFEST)["groups"][group][:limit]


def path(run, i):
    return OUT / "runs" / run / (i + ".json")


def local_engine(engine):
    """Replay cached neural inference without loading reference edits."""
    from app.tutor.grammar_specialist_score import collect_edits
    from app.tutor.learner_word_edits import load_model
    from gector_local_trial import sentences

    root = DATA / "learner-word-edits-20261202"
    cache = root / "neural"
    if engine == "ranked":
        ranked = load(cache / "ranked.json")
    else:
        inputs, lattice, revisions = [
            load(cache / f) for f in ("inputs.json", "candidates.json", "outputs-author.json")
        ]
        model = load_model(root / "model.json.gz")

    def run(c):
        text = c["text"]
        if engine == "ranked":
            edits = [e for e in ranked[c["id"]] if e["prob"] >= 0.44]
        else:
            pool = collect_edits(text, sentences(c), inputs, lattice, revisions, model)
            edits = [e for e in pool.values() if e["author"]]
        findings = []
        for e in edits:
            a, b, fix = e["a"], e["b"], e["fix"]
            if text[a:b] != e["source"]:
                raise ValueError("wrong cached source")
            if a == b:
                if a:
                    a -= 1
                    fix = text[a] + fix
                else:
                    b += 1
                    fix += text[0]
            findings.append(
                dict(
                    kind="grammar",
                    verification_status="verified",
                    anchors=[dict(start=a, end=b, exact=text[a:b])],
                    expected_correction=fix,
                )
            )
        return dict(findings=findings, branches={"grammar": "complete"})

    return run


async def predict(args):
    inputs = inputs_for(args.group)
    live = args.engine == "live"
    settings = Settings() if live else None
    provider = configured_responses_provider(settings) if live else None
    if live and provider is None:
        raise ValueError("configure provider")
    if args.bundle and (
        not live
        or settings.deployment_scope != "noncommercial_research"
        or not args.bundle.is_file()
    ):
        raise ValueError("invalid research bundle")
    sem = asyncio.Semaphore(args.jobs)
    slots = asyncio.Semaphore(6)
    analyzer = GrammarAnalyzer(canonical_graph()) if live else None
    local = local_engine(args.engine) if args.engine in ("gector", "ranked") else None
    config = dict(
        engine=args.engine,
        version="cached-20261202"
        if local
        else ("v038.20" if args.engine == "history" else ANALYZER_VERSION),
        model=provider.model if live else args.engine,
        grammar_only=args.grammar_only,
        bundle=hashlib.sha256(args.bundle.read_bytes()).hexdigest() if args.bundle else None,
    )

    async def one(i):
        c = inputs[i]
        target = path(args.run, i)
        if target.exists():
            saved = load(target)
            if saved["config"] != config or saved["input"] != digest(c):
                raise ValueError("use a different run name")
            if not args.retry or all(v == "complete" for v in saved["branches"].values()):
                return
        async with sem:
            start = time.monotonic()
            if local:
                result = local(c)
            elif args.engine == "history":
                d = load(OLD / "strategy-final20" / (i + ".json"))
                if (
                    d["sha256"] != hashlib.sha256(c["text"].encode()).hexdigest()
                    or d["version"] != "v038.20"
                ):
                    raise ValueError(i)
                result = dict(
                    findings=d["findings"],
                    branches={k: v[0] for k, v in d["branches"].items()},
                    model=d["model"],
                )
            else:
                if live:
                    key = uuid5(NAMESPACE_URL, "wi-v1:" + i)
                    draft, changes = snapshot(
                        draft_id=uuid5(key, "draft"),
                        student_id=uuid5(key, "student"),
                        task_id=key,
                        version=1,
                        text=c["text"],
                    )
                    task = TaskSpec(id=key, prompt=c["prompt"], genre=c["genre"], grade=10)
                    traces = []
                    report = await DiagnosisWorkflow(
                        Store(draft, changes, None, task),
                        provider,
                        analyzer,
                        semaphore=slots,
                        counter=TokenCounter(settings.generation_tokenizer_path),
                        recorder=traces.append,
                        grammar_only=args.grammar_only,
                        grammar_specialist_bundle=args.bundle,
                    ).run(uuid5(key, "request"), draft.id, draft.student_id)
                else:
                    report = rules(SimpleNamespace(**c))
                result = dict(
                    findings=[f.model_dump(mode="json") for f in report.findings],
                    branches={r.kind.value: r.status for r in report.results},
                    errors={r.kind.value: r.error_code for r in report.results},
                    elapsed_s=round(time.monotonic() - start, 3),
                    calls=sum(r.model_calls for r in report.results),
                )
                if live:
                    result["traces"] = traces
            save(target, dict(input=digest(c), config=config, **result))
            print(i, result["branches"], result.get("errors"), flush=True)

    try:
        await asyncio.gather(*(one(i) for i in ids_for(args.group, args.limit)))
    finally:
        if provider:
            await provider.aclose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["prepare", "predict", "score", "judge", "inspect", "compare"]
    )
    parser.add_argument(
        "--group",
        choices=["history20", "short32", "long24", "reserve", "pairs", "links", "leaf20"],
        default="history20",
    )
    parser.add_argument("--run", default="rules")
    parser.add_argument(
        "--engine", choices=["rules", "live", "history", "gector", "ranked"], default="rules"
    )
    parser.add_argument("--against", default="ranked")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--grammar-only", action="store_true")
    parser.add_argument("--retry", action="store_true")
    parser.add_argument("--bundle", type=Path)
    parser.add_argument(
        "--judge-provider", choices=["bailian", "n5k", "openai", "deepseek"], default="bailian"
    )
    args = parser.parse_args()
    if (
        not re.fullmatch("[a-zA-Z0-9_-]+", args.run)
        or not re.fullmatch("[a-zA-Z0-9_-]+", args.against)
        or args.jobs < 1
        or (args.limit is not None and args.limit < 1)
    ):
        parser.error("invalid run/jobs/limit")
    if args.group in ("pairs", "links", "leaf20") and args.action not in ("predict", "judge"):
        parser.error("this group is for discourse prediction and judging only")
    if args.action == "prepare":
        prepare()
    elif args.action == "predict":
        asyncio.run(predict(args))
    elif args.action == "inspect":
        from wi_diagnosis_inspect import render

        render(args)
    elif args.action == "compare":
        from wi_diagnosis_score import compare

        compare(args)
    elif args.action == "score":
        from wi_diagnosis_score import score

        score(args)
    else:
        from wi_diagnosis_judge import judge

        asyncio.run(judge(args))


if __name__ == "__main__":
    main()
