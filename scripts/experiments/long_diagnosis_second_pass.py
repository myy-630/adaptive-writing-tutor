"""Evaluate an additional minimal-proofreading pass. Store proposals outside student reports."""

import argparse
import asyncio
import json
from uuid import NAMESPACE_URL, uuid5

from app.core.config import Settings
from app.core.responses_provider import configured_responses_provider
from app.tutor.alignment import snapshot
from app.tutor.grammar_proofread import PROOFREAD_SYSTEM, Revision, minimal_edits
from app.tutor.model_gateway import ModelGateway, TokenCounter
from long_diagnosis_audit import OUT, authored, sha, write

STAGE = "minimal-proofreading-01"
VERIFY = "minimal-proofreading-verification-01"


async def run(split):
    settings = Settings()
    provider = configured_responses_provider(settings)
    assert provider.provider_name == "n5k"
    if split == "controls":
        cases = [
            c
            for c in authored()
            if c["split"] in {"self_tune", "self_holdout"}
            and c["id"].endswith(("-clean", "-errors"))
        ]
    else:
        cases = [c for c in json.loads((OUT / "cohort.json").read_text()) if c["split"] == split]
    slots = asyncio.Semaphore(2)

    async def one(case):
        dest = OUT / STAGE / (case["id"] + ".json")
        if dest.exists():
            return
        uid = uuid5(NAMESPACE_URL, case["id"])
        draft, _ = snapshot(draft_id=uid, task_id=uid, student_id=uid, version=1, text=case["text"])
        assert draft.text == case["text"]
        sentences = {f"s{i}": s for i, s in enumerate(draft.sentences)}
        traces = []
        record = {
            "id": case["id"],
            "split": split,
            "input_sha256": sha(draft.text),
            "model": provider.model,
            "traces": traces,
        }
        async with slots:
            gateway = ModelGateway(
                provider,
                max_calls=1,
                recorder=traces.append,
                counter=TokenCounter(settings.generation_tokenizer_path),
            )
            try:
                result = await gateway.call(
                    actor="grammar",
                    system=PROOFREAD_SYSTEM,
                    payload={"sentences": {k: s.text for k, s in sentences.items()}},
                    response_type=Revision,
                    output_tokens=2500,
                )
                assert result.sentences.keys() == sentences.keys(), "coverage"
                assert all(t.strip() for t in result.sentences.values()), "empty_sentence"
                record["edits"] = [
                    edit
                    for key, s in sentences.items()
                    for edit in minimal_edits(s.text, result.sentences[key], s.start)
                ]
                record["sentences"] = result.sentences
            except Exception as exc:
                record["error"] = getattr(exc, "code", type(exc).__name__)
            write(dest, record)
            print(case["id"], record.get("error", "ok"), len(record.get("edits", [])), flush=True)

    try:
        await asyncio.gather(*(one(c) for c in cases))
    finally:
        await provider.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["tune", "holdout", "controls"])
    asyncio.run(run(parser.parse_args().split))
