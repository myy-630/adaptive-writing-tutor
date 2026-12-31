"""Judge another tutor on frozen edits, without rerunning correction or attribution."""

import argparse
import asyncio
import re
from pathlib import Path

from app.core.config import Settings
from app.core.responses_provider import configured_responses_provider
from app.domain.schemas import DomainModel
from pydantic import Field
from wi_diagnosis_bench import digest, load, save
from wi_local_tutor import JUDGE, NODES, REPORT, ROOT, Ratings, request
from wi_local_tutor_score import passed, submission, teaching


class Explanation(DomainModel):
    explanation: str = Field(min_length=1)
    node: str = "none"
    deliver: bool = True


def prepare(group, predictions):
    manifest = load(REPORT / group / "manifest.json")
    data = load(ROOT / group / "teaching-inputs.json")
    if digest(data) != manifest["teaching_inputs"]:
        raise ValueError("changed teaching set")
    keys = {f"{i}/{x['id']}" for i, c in data.items() for x in c["edits"]}
    if set(predictions) != keys:
        raise ValueError("provide exactly one entry per fixed edit, including withheld items")
    parsed = {k: Explanation.model_validate(v) for k, v in predictions.items()}
    if any(
        not x.explanation.strip() or x.node not in NODES and x.node != "none"
        for x in parsed.values()
    ):
        raise ValueError("empty explanation or unknown concept")
    return data, parsed, manifest


async def evaluate(group, run, predictions):
    data, tips, manifest = prepare(group, predictions)
    judge = configured_responses_provider(Settings(model_provider="bailian"))
    lock = asyncio.Semaphore(3)

    async def batch(i, c, edits):
        items = []
        for x in edits:
            tip = tips[f"{i}/{x['id']}"]
            items.append(dict(**x, node=NODES.get(tip.node, "none"), explanation=tip.explanation))
        ratings = await request(judge, lock, JUDGE, Ratings, dict(essay=c["text"], items=items))
        return [
            dict(essay=i, deliver=tips[f"{i}/{r.id}"].deliver, **r.model_dump()) for r in ratings
        ]

    try:
        batches = await asyncio.gather(
            *(
                batch(i, c, c["edits"][a : a + 6])
                for i, c in data.items()
                for a in range(0, len(c["edits"]), 6)
            )
        )
    finally:
        await judge.aclose()
    rows = [r for b in batches for r in b]
    released = [x for x in rows if x["deliver"]]
    result = dict(
        benchmark=digest(manifest),
        predictions=digest(predictions),
        judge=judge.model,
        review=digest([JUDGE, Ratings.model_json_schema()]),
        batch_scope="fixed_hits_only",
        fixed_reference_hits=teaching(rows),
        released_hits=teaching(released),
        delivered_pass_rate_on_fixed=sum(passed(x) for x in released) / len(rows) if rows else None,
    )
    save(
        ROOT / group / "teaching-only" / (run + ".json"),
        dict(predictions=predictions, ratings=rows),
    )
    save(REPORT / group / "teaching-only" / (run + ".json"), result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path)
    p.add_argument("--group", choices=["short32", "long24"], default="short32")
    p.add_argument("--run", required=True)
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.run):
        p.error("invalid run name")
    asyncio.run(evaluate(args.group, args.run, submission(args.predictions)))
