"""Blind shortlist first, then review each verified finding. Cache locally by input."""

import asyncio
import re
from collections import Counter
from statistics import mean

from app.core.config import Settings
from app.core.responses_provider import configured_responses_provider
from app.domain.schemas import DomainModel
from app.services.evaluation.discourse_judge import (
    BLIND,
    REVIEW,
    VERSION,
    Assessment,
    Dimension,
    Inventory,
    Issue,
    Review,
    call,
    candidates,
    check_inventory,
    grade,
)
from wi_diagnosis_bench import OUT, PUBLIC, digest, ids_for, inputs_for, load, path, save


class LocatedIssue(DomainModel):
    dimension: Dimension
    issue: str
    reason: str
    evidence_ids: list[int]


class LocatedInventory(DomainModel):
    issues: list[LocatedIssue]


async def locate(provider, case):
    # Retry with numbered excerpts so that quotes always come from the source.
    spans = [
        (field, s.strip())
        for field in ("prompt", "text")
        for s in re.split(r"(?<=[.!?])\s+|\n+", case[field])
        if s.strip()
    ]
    payload = dict(
        genre=case["genre"],
        excerpts=[dict(id=i, field=k, text=s) for i, (k, s) in enumerate(spans)],
    )
    inv = await call(
        provider,
        BLIND + " Cite evidence using the provided zero-based evidence_ids instead of copying"
        " quotes. Each issue needs at least one ID.",
        payload,
        LocatedInventory,
    )
    issues = []
    for x in inv.issues:
        if any(i < 0 or i >= len(spans) for i in x.evidence_ids):
            raise ValueError("invalid evidence id")

        def quotes(field, ids):
            return [spans[i][1] for i in ids if spans[i][0] == field]

        issues.append(
            Issue(
                dimension=x.dimension,
                issue=x.issue,
                reason=x.reason,
                essay_quotes=quotes("text", x.evidence_ids),
                prompt_quotes=quotes("prompt", x.evidence_ids),
            )
        )
    return Inventory(issues=issues)


async def review_by_dimension(provider, case, items, inv):
    """Keep the frozen shortlist. Restrict retries to eligible matches by construction."""
    assessments = []
    for dim in ("structure", "content"):
        subset = [f for f in items if f["dimension"] == dim]
        if not subset:
            continue
        shortlist = [
            dict(index=j, **x.model_dump()) for j, x in enumerate(inv.issues) if x.dimension == dim
        ]
        payload = dict(
            **case,
            findings=subset,
            shortlist=shortlist,
            other_dimension_context_only=[f for f in items if f["dimension"] != dim],
            eligible_matches=[None] + [x["index"] for x in shortlist],
        )
        result = await call(
            provider,
            REVIEW + " Assess only findings, preserving their original IDs."
            " Use the other dimension only to check duplication. Choose only from eligible_matches."
            " When the shortlist is empty every match MUST be JSON null.",
            payload,
            Review,
        )
        if sorted(a.id for a in result.assessments) != [f["id"] for f in subset]:
            raise ValueError("missing or duplicate assessment")
        assessments.extend(result.assessments)
    return Review(assessments=assessments)


def summary(records, dim):
    statuses = Counter(r["branches"].get(dim, "missing") for r in records)
    usable = [
        r
        for r in records
        if r.get("results") is not None and r["branches"].get(dim) in ("complete", "partial")
    ]
    ratings = [a for r in usable for a in r["results"] if a["dimension"] == dim]
    gates = Counter(a["gate"] for a in ratings)
    targets = sum(x["dimension"] == dim for r in usable for x in r["inventory"]["issues"])
    hit = sum(a["match"] is not None and a["gate"] == "pass" for a in ratings)
    return dict(
        branches=statuses,
        assessed_essays=len(usable),
        findings=len(ratings),
        gates=gates,
        model_pass_fraction=gates["pass"] / len(ratings) if ratings else None,
        blind_priority_issues=targets,
        matched_and_passed=hit,
        model_priority_coverage=hit / targets if targets else None,
        essays_with_findings=sum(any(a["dimension"] == dim for a in r["results"]) for r in usable),
        assessments={
            k: Counter(str(a[k]) for a in ratings) for k in ("necessary", "evidence", "duplicate")
        },
        means={
            k: mean(a[k] for a in ratings if a["gate"] != "uncertain")
            if gates["pass"] + gates["fail"]
            else None
            for k in ["validity", "specificity", "helpfulness"]
        },
    )


async def judge(args):
    inputs = inputs_for(args.group)
    provider = configured_responses_provider(Settings(model_provider=args.judge_provider))
    if provider is None:
        raise ValueError("judge provider unavailable")
    config = dict(
        version=VERSION,
        provider=args.judge_provider,
        model=provider.model,
        prompts=digest([BLIND, REVIEW]),
    )
    folder = OUT / "judges" / digest(config)
    sem = asyncio.Semaphore(args.jobs)

    async def one(i):
        c = inputs[i]
        d = load(path(args.run, i))
        if digest(c) != d["input"]:
            raise ValueError("input mismatch")
        case = {k: c[k] for k in ("text", "prompt", "genre")}
        items = candidates(case, d)
        key = digest(case)
        cache = folder / "blind" / (key + ".json")
        target = folder / args.run / (digest([case, d]) + ".json")
        if target.exists():
            return load(target)
        base = dict(branches=d["branches"], input=digest(c), report=digest(d), config=config)
        if not any(
            d["branches"].get(k) in ("complete", "partial") for k in ["structure", "content"]
        ):
            return dict(**base, error="no_reviewable_branch")
        async with sem:
            try:
                if cache.exists():
                    inv = Inventory.model_validate(load(cache))
                else:
                    try:
                        inv = await call(provider, BLIND, case, Inventory)
                        check_inventory(inv, case)
                    except Exception as exc:
                        if not isinstance(exc, ValueError) and getattr(exc, "code", "") not in (
                            "model_output_invalid",
                            "model_output_incomplete",
                        ):
                            raise
                        inv = await locate(provider, case)
                        check_inventory(inv, case)
                        save(cache.with_suffix(".recovery.json"), dict(method="numbered excerpts"))
                    save(cache, inv.model_dump())
                payload = dict(
                    **case,
                    shortlist=[dict(index=j, **x.model_dump()) for j, x in enumerate(inv.issues)],
                    findings=items,
                )
                review = (
                    await call(provider, REVIEW, payload, Review)
                    if items
                    else Review(assessments=[])
                )
                try:
                    assessed = grade(case, items, inv, review)
                except ValueError as invalid:
                    allowed = {
                        str(f["id"]): [None]
                        + [j for j, x in enumerate(inv.issues) if x.dimension == f["dimension"]]
                        for f in items
                    }
                    review = await call(
                        provider,
                        REVIEW,
                        dict(
                            **payload,
                            previous_invalid=review.model_dump(),
                            error=str(invalid),
                            allowed_match_values_by_finding_id=allowed,
                            correction=(
                                "Return each ID once. Use unique same-dimension "
                                "shortlist matches or JSON null. Never use -1."
                            ),
                        ),
                        Review,
                    )
                    if len(items) == 1 and [a.id for a in review.assessments] != [0]:
                        single = await call(
                            provider,
                            REVIEW + " There is exactly ONE finding."
                            " Return its assessment directly as a JSON object with id 0,"
                            " even if invalid or unmatched. Use null for no match.",
                            payload,
                            Assessment,
                        )
                        review = Review(assessments=[single])
                    try:
                        assessed = grade(case, items, inv, review)
                    except ValueError:
                        review = await review_by_dimension(provider, case, items, inv)
                        assessed = grade(case, items, inv, review)
                result = dict(
                    **base,
                    inventory=inv.model_dump(),
                    findings=items,
                    results=assessed,
                    numbered_evidence=cache.with_suffix(".recovery.json").exists(),
                )
                save(target, result)
                print(i, "reviewed", len(items), flush=True)
                return result
            except Exception as exc:
                code = getattr(exc, "code", type(exc).__name__)
                if type(exc) is ValueError and str(exc) in {
                    "invalid shortlist match",
                    "missing or duplicate assessment",
                    "unsupported or oversized blind inventory",
                    "invalid evidence id",
                }:
                    code = str(exc)
                print(i, code, flush=True)
                return dict(**base, error=code)

    try:
        records = await asyncio.gather(*(one(i) for i in ids_for(args.group, args.limit)))
    finally:
        await provider.aclose()
    name = (
        args.run
        + "-"
        + args.group
        + "-"
        + args.judge_provider
        + ("-first" + str(args.limit) if args.limit else "")
    )
    result = dict(
        config=config,
        group=args.group,
        run=args.run,
        essays=len(records),
        records_sha256=digest(records),
        numbered_evidence=sum(bool(r.get("numbered_evidence")) for r in records),
        errors=Counter(r["error"] for r in records if "error" in r),
        **{dim: summary(records, dim) for dim in ("structure", "content")},
    )
    save(folder / (name + ".json"), records)
    if args.group == "pairs":
        result["controls"] = {
            i: dict(error=r["error"])
            if "error" in r
            else dict(inventory=r["inventory"], results=r["results"], findings=r["findings"])
            for i, r in zip(ids_for(args.group, args.limit), records, strict=True)
        }
    save(PUBLIC / (name + ".json"), result)
    print({k: v for k, v in result.items() if k != "controls"})
    if result["errors"]:
        raise SystemExit(1)
