"""Run production discourse workers without the unrelated grammar branch."""

import argparse
import asyncio
from uuid import NAMESPACE_URL, uuid5

from app.core.config import Settings
from app.core.responses_provider import configured_responses_provider
from app.tutor.alignment import snapshot
from app.tutor.diagnostics import content_worker, structure_worker
from app.tutor.discourse import inspect_links, merge_related, recover_points
from app.tutor.model_gateway import ModelGateway, TokenCounter
from app.tutor.schemas import ANALYZER_VERSION, DiagnosisResult, DiagnosisTask, TaskSpec
from leaf_draft_cohort import REVISION, SOURCE_HASH, select_cohort
from wi_diagnosis_bench import PUBLIC, digest, inputs_for, load, path, save


def leaf():
    previous = {r["line"] for r in select_cohort()}
    rows = [
        r
        for r in select_cohort(150, 20261203)
        if r["line"] not in previous
        and 130 <= r["word_count"] <= 350
        and 3 <= len(r["text"].split("\n\n")) <= 7
    ][:20]
    if len(rows) != 20:
        raise ValueError("insufficient LEAF essays")
    cases = {}
    manifest = []
    for r in rows:
        i = "leaf-" + str(r["line"])
        cases[i] = dict(
            id=i,
            text=r["text"],
            genre="essay",
            prompt="Forum title only. The assignment is unavailable. Do not infer mandatory "
            "points or judge prompt coverage. Title: " + r["title"],
        )
        manifest.append(
            dict(
                id=i,
                url=r["source_url"],
                paragraphs=len(r["text"].split("\n\n")),
                words=r["word_count"],
                sha256=r["draft_sha256"],
            )
        )
    p = PUBLIC / "leaf20-manifest.json"
    data = dict(
        source="Behzad et al., LEAF, EssayForum, dev",
        license="CC BY-NC 4.0",
        revision=REVISION,
        file_sha256=SOURCE_HASH,
        inputs=digest(cases),
        records=manifest,
    )
    if p.exists() and load(p) != data:
        raise ValueError("LEAF cohort changed")
    if not p.exists():
        save(p, data)
    return cases


async def run(args):
    cases = inputs_for(args.group)
    if args.group == "short32":
        from wi_diagnosis_bench import ids_for

        cases = {i: cases[i] for i in ids_for("short32")}
    settings = Settings()
    provider = configured_responses_provider(settings)
    slots = asyncio.Semaphore(6)
    limit = asyncio.Semaphore(4)
    config = dict(engine="discourse", version=ANALYZER_VERSION, model=provider.model)

    async def one(c):
        i = c["id"]
        target = path(args.run, i)
        if target.exists():
            old = load(target)
            if old["input"] != digest(c) or old["config"] != config:
                raise ValueError("stale run")
            if not args.retry or all(v == "complete" for v in old["branches"].values()):
                return
        async with limit:
            key = uuid5(NAMESPACE_URL, "wi-v1:" + i)
            draft, _ = snapshot(
                draft_id=uuid5(key, "draft"),
                student_id=uuid5(key, "student"),
                task_id=key,
                version=1,
                text=c["text"],
            )
            spec = TaskSpec(id=key, prompt=c["prompt"], genre=c["genre"], grade=10)
            traces = []

            prior = load(path(args.reuse, i)) if args.reuse else None
            if prior and prior["input"] != digest(c):
                raise ValueError("input mismatch")

            async def branch(kind):
                task = DiagnosisTask(
                    job_id=i + kind,
                    request_id=key,
                    kind=kind,
                    draft=draft,
                    task=spec,
                    analyzed_block_ids=[b.id for b in draft.blocks],
                    full_review=True,
                )
                gateway = ModelGateway(
                    provider,
                    semaphore=slots,
                    counter=TokenCounter(settings.generation_tokenizer_path),
                    recorder=traces.append,
                    max_calls=3 if kind == "content" else 2,
                )
                if prior:
                    value = DiagnosisResult.model_validate(
                        next(r for r in prior["results"] if r["kind"] == kind)
                    )
                    original = value.model_calls
                    gateway.max_calls = max(0, gateway.max_calls - original)
                    if (
                        kind == "content"
                        and value.status == "complete"
                        and value.analyzer_version == "v038.24"
                    ):
                        value.point_checks, value.point_check_status = await recover_points(
                            task, gateway, value.point_checks, value.point_check_status
                        )
                else:
                    original = 0
                    value = await (content_worker if kind == "content" else structure_worker)(
                        task, gateway, []
                    )
                if kind == "structure":
                    value = await inspect_links(task, value, gateway)
                value.model_calls = original + gateway.calls
                return value

            results = await asyncio.gather(branch("content"), branch("structure"))
            findings = await merge_related(
                draft,
                [f for r in results for f in r.findings],
                ModelGateway(provider, semaphore=slots, recorder=traces.append, max_calls=1),
            )
            record = dict(
                replayed_from=digest(prior) if prior else None,
                input=digest(c),
                config=config,
                branches={r.kind.value: r.status for r in results},
                results=[r.model_dump(mode="json") for r in results],
                findings=[f.model_dump(mode="json") for f in findings],
                traces=traces,
            )
            save(target, record)
            print(
                i,
                record["branches"],
                [r.error_code for r in results],
                len(results[0].point_checks),
                [f.issue_type for f in findings if not f.issue_type.startswith("language")],
                flush=True,
            )

    try:
        await asyncio.gather(*(one(c) for c in list(cases.values())[: args.limit]))
    finally:
        await provider.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["short32", "leaf20", "links", "pairs"])
    parser.add_argument("--run", default="deep26")
    parser.add_argument("--reuse")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--retry", action="store_true")
    asyncio.run(run(parser.parse_args()))
