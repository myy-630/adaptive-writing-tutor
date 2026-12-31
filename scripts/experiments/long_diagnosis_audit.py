"""Paired first-draft audit using the production graph and an isolated in-memory store."""

import argparse
import asyncio
import contextvars
import csv
import hashlib
import json
import random
import re
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from app.core.config import Settings
from app.core.responses_provider import configured_responses_provider
from app.services.grammar.analyzer import GrammarAnalyzer
from app.tutor.alignment import snapshot, validate_anchor
from app.tutor.diagnosis_graph import DiagnosisWorkflow
from app.tutor.model_gateway import CALL_OPTIONS, TokenCounter
from app.tutor.schemas import ANALYZER_VERSION, TaskSpec
from wi_v2_grammar_n5k import Store, canonical_graph

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/processed/long-diagnosis-audit-20261201"
SOURCE = ROOT / "data/raw/write_improve_2024"
SEED = 20261201
CONTROL = (ROOT / "reports/experiments/long-diagnosis-20261201/library.txt").read_text().strip()
CONTROL_PROMPT = (
    "Should your school try longer library hours? Explain your recommendation and how the "
    "school could evaluate it."
)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def compact(text):
    return "".join(text.split())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def freeze(*, blind=False):
    base = SOURCE / "user-prompt-first-versions"
    info = table(next(base.glob("*m2-essay-info.tsv")))
    annotations = {
        split: next(base.glob(f"*-{split}-essays.m2")).read_text().strip().split("\n\n")
        for split in ("train", "dev")
    }
    essays = {
        r["public_essay_id"]: r for r in table(next((SOURCE / "whole-corpus").glob("*corpus.tsv")))
    }
    prompts = {
        r["public_prompt_id"]: r
        for r in table(next((SOURCE / "whole-corpus").glob("*prompts-info.tsv")))
    }
    random.Random(SEED + int(blind)).shuffle(info)
    cases, authors = [], set()
    if blind:
        prior_ids = {c["id"] for c in json.loads((OUT / "cohort.json").read_text())}
        authors.update(r["public_user_id"] for r in info if r["public_essay_id"] in prior_ids)
        rows = sorted(info, key=lambda r: len(essays[r["public_essay_id"]]["text"].split()) < 400)
    else:
        rows = sorted(info, key=lambda row: row["split"] != "dev")
    for row in rows:
        split = row["split"]
        if (
            split not in ("train", "dev")
            or (not blind and split == "dev" and len(cases) >= 20)
            or row["public_user_id"] in authors
        ):
            continue
        case = row["public_essay_id"]
        text = essays[case]["text"]
        if blind and len(cases) >= 10 and len(text.split()) >= 400:
            continue
        if not 250 <= len(text.split()) <= 1200 or re.search(r"@|https?://|\b\d{7,}\b", text):
            continue
        lines = annotations[split][int(row["index_in_split"])].splitlines()
        tokens = lines[0][2:].split()
        if compact(text) != "".join(tokens):
            continue
        gold = []
        for line in lines[1:]:
            span, kind, fix, *_ = line.split("|||")
            left, right = map(int, span[2:].split())
            if left >= 0 and kind != "noop":
                gold.append([left, right, kind, fix])
        prompt = prompts[row["public_prompt_id"]]
        cases.append(
            dict(
                id=case,
                split="blind20" if blind else ("tune" if split == "train" else "holdout"),
                text=text,
                prompt=prompt["prompt"],
                genre=prompt["genre"],
                tokens=tokens,
                gold=gold,
                sha256=sha(text),
            )
        )
        authors.add(row["public_user_id"])
        if len(cases) == (20 if blind else 32):
            break
    assert len(cases) == (20 if blind else 32), len(cases)
    return cases


def library_controls():
    cases = []
    damaged = CONTROL.replace("the sun was shining", "the sun were shining").replace(
        "the school council could review", "the school council could reviews"
    )
    for name, text in [
        ("clean", CONTROL),
        ("grammar", damaged),
        (
            "argument",
            CONTROL
            + "\n\nI have always opposed even a one-month trial and I recommend that the school "
            "never try longer hours.",
        ),
    ]:
        cases.append(
            dict(
                id=name,
                split="controls",
                text=text,
                sha256=sha(text),
                prompt=CONTROL_PROMPT,
                genre="essay",
            )
        )
    return cases


def authored():
    path = ROOT / "reports/experiments/long-diagnosis-20261201/controls.txt"
    cases = []
    for index, unit in enumerate(path.read_text().strip().split("\n===\n")):
        header, essay = unit.split("\n\n", 1)
        title, thesis, *changes = header.splitlines()
        topic, prompt = title.split(" | ")
        original, contradiction = thesis.split(" | ")
        assert original in essay
        defective = essay
        for pair in changes:
            before, after = pair.split(" | ")
            assert defective.count(before) == 1
            defective = defective.replace(before, after)
        for name, text in (
            ("clean", essay),
            ("errors", defective),
            ("contradiction", essay + "\n\n" + contradiction),
            ("mixed", defective + "\n\n" + contradiction),
        ):
            cases.append(
                dict(
                    id=f"{topic}-{name}",
                    text=text,
                    sha256=sha(text),
                    split="self_tune" if index < 4 else "self_holdout",
                    prompt=prompt,
                    genre="essay",
                    changes=changes,
                    thesis=thesis,
                )
            )
    # A council briefing naturally combines independent proposals into a single long document.
    clean = [c for c in cases if c["id"].endswith("-clean")]
    for name, indices in (("pair", (0, 2)), ("trio", (1, 3, 6)), ("four", (4, 5, 6, 7))):
        group = [clean[i] for i in indices]
        for variant in ("clean", "errors"):
            text = "\n\n".join(c["text"] for c in group)
            changes = [c["changes"][0] for c in group]
            if variant == "errors":
                for pair in changes:
                    good, bad = pair.split(" | ")
                    assert text.count(good) == 1
                    text = text.replace(good, bad)
            cases.append(
                dict(
                    id=f"briefing-{name}-{variant}",
                    text=text,
                    sha256=sha(text),
                    split="stress",
                    changes=changes,
                    thesis=group[0]["thesis"],
                    prompt=(
                        "Write a collection of separate recommendations for a council briefing. "
                        "Give each proposal its own argument and practical test. Each proposal "
                        "may have its own opening and conclusion."
                    ),
                    genre="collection of proposals",
                )
            )
    path = path.with_name("transfer.txt")
    for unit in path.read_text().strip().split("\n===\n"):
        header, essay = unit.split("\n\n", 1)
        title, *changes = header.splitlines()
        topic, prompt = title.split(" | ")
        defective = essay
        for pair in changes:
            good, bad = pair.split(" | ")
            assert defective.count(good) == 1
            defective = defective.replace(good, bad)
        for variant, text in (("clean", essay), ("errors", defective)):
            cases.append(
                dict(
                    id=f"{topic}-{variant}",
                    text=text,
                    sha256=sha(text),
                    split="transfer",
                    changes=changes,
                    prompt=prompt,
                    genre="letter" if topic == "canoe" else "story",
                )
            )
    extra = json.loads(path.with_name("dense-edits.json").read_text())
    for topic, pairs in extra.items():
        original = next(c for c in cases if c["id"] == topic + "-clean")
        text = original["text"]
        for good, bad in pairs:
            assert text.count(good) == 1
            text = text.replace(good, bad)
        cases.append(
            {
                **original,
                "text": text,
                "sha256": sha(text),
                "id": topic + "-dense",
                "split": "dense",
                "changes": [" | ".join(pair) for pair in pairs],
            }
        )
    for unit in path.with_name("blind.txt").read_text().strip().split("\n===\n"):
        header, essay = unit.split("\n\n", 1)
        title, thesis, *changes, unsupported = header.splitlines()
        topic, prompt = title.split(" | ")
        claim = unsupported.removeprefix("!!! ")
        damaged = essay
        for pair in changes:
            good, bad = pair.split(" | ")
            assert damaged.count(good) == 1
            damaged = damaged.replace(good, bad)
        opposite = thesis.split(" | ")[1]
        for variant, text in (
            ("clean", essay),
            ("errors", damaged),
            ("contradiction", essay + "\n\n" + opposite),
            ("unsupported", essay + "\n\n" + claim),
        ):
            cases.append(
                dict(
                    id=f"{topic}-{variant}",
                    text=text,
                    sha256=sha(text),
                    split="blind",
                    changes=changes,
                    prompt=prompt,
                    thesis=thesis,
                    unsupported=claim,
                    genre="essay",
                )
            )
    return cases


async def run(args):
    path = OUT / ("blind20.json" if args.split == "blind20" else "cohort.json")
    if args.split in {"tune", "holdout", "blind20"}:
        if not path.exists():
            write(path, freeze(blind=args.split == "blind20"))
        cases = [c for c in json.loads(path.read_text()) if c["split"] == args.split]
    else:
        cases = [
            c for c in library_controls() + authored() if args.split in (c["split"], "self_suite")
        ]
    if args.cases:
        selected = set(args.cases)
        missing = selected - {c["id"] for c in cases}
        if missing:
            raise ValueError(f"Unknown case IDs for {args.split}: {sorted(missing)}")
        cases = [c for c in cases if c["id"] in selected]
    cases = cases[: args.limit]
    if args.stage == "prepare":
        print(args.split, len(cases), [len(c["text"].split()) for c in cases])
        return
    settings = Settings()
    assert settings.model_provider == "n5k"
    provider = configured_responses_provider(settings)
    limiter = asyncio.Semaphore(2)
    model_slots = asyncio.Semaphore(6)
    analyzer = GrammarAnalyzer(canonical_graph())

    raw_calls = contextvars.ContextVar("raw_calls")

    async def capture(response):
        await response.aread()
        if response.status_code == 200:
            option = CALL_OPTIONS.get()
            raw_calls.get().append(
                {
                    "actor": option.actor if option else "",
                    "choices": response.json().get("choices", []),
                }
            )

    provider.client._client.event_hooks["response"].append(capture)
    sources = {
        str(p.relative_to(ROOT)): sha(p.read_text())
        for folder in (
            "backend/app/tutor",
            "backend/app/core",
            "backend/app/services/grammar",
            "scripts/experiments",
        )
        for p in (ROOT / folder).glob("*.py")
    }

    async def one(c):
        target = OUT / args.stage / (c["id"] + ".json")
        if target.exists():
            return
        async with limiter:
            text = c["text"]
            key = uuid5(NAMESPACE_URL, "long-diagnosis:" + c["id"])
            draft, changes = snapshot(
                draft_id=uuid5(key, "draft"),
                task_id=key,
                student_id=uuid5(key, "learner"),
                version=1,
                text=text,
            )
            spec = TaskSpec(id=key, prompt=c["prompt"], genre=c["genre"], grade=10)
            traces = []
            raw_calls.set([])
            store = Store(draft, changes, None, spec)
            report = await DiagnosisWorkflow(
                store,
                provider,
                analyzer,
                semaphore=model_slots,
                recorder=traces.append,
                counter=TokenCounter(settings.generation_tokenizer_path),
            ).run(uuid5(key, "request"), draft.id, draft.student_id)
            assert all(validate_anchor(draft, a) for f in report.findings for a in f.anchors)
            record = dict(
                id=c["id"],
                version=ANALYZER_VERSION,
                model=provider.model,
                sha256=c["sha256"],
                status=report.status,
                traces=traces,
                sources=sources,
                raw_calls=raw_calls.get(),
                branches={r.kind.value: [r.status, r.error_code] for r in report.results},
                findings=[f.model_dump(mode="json") for f in report.findings],
            )
            write(target, record)
            print(c["id"], record["status"], record["branches"], len(report.findings), flush=True)

    try:
        await asyncio.gather(*(one(c) for c in cases))
    finally:
        await provider.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument(
        "split",
        choices=[
            "controls",
            "tune",
            "holdout",
            "blind20",
            "self_tune",
            "self_holdout",
            "stress",
            "transfer",
            "self_suite",
            "dense",
            "blind",
        ],
    )
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--cases", nargs="+", help="Run only the listed case IDs in this split")
    asyncio.run(run(parser.parse_args()))
