"""Small, unreviewed LEAF retrieval comparison; never publishes or assigns quality labels.

This exploratory experiment compares BM25, pgvector dense search, RRF, and a
provisional BM25-first gate using exactly the same manually proposed taxonomy.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

from app.core.config import Settings
from app.db.session import create_database_engine, create_session_factory
from app.services.retrieval.hybrid import reciprocal_rank_fusion, tokenize
from app.tutor.models import (
    CorpusPublicationRecord,
    FeedbackCaseRecord,
    LeafSourceRecord,
    Vector768,
)
from app.tutor.retrieval import MODEL, lexical_scores
from sqlalchemy import bindparam, select
from sqlalchemy.engine import make_url

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v038_first_pass import Encoder  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/raw/v038-first-pass/leaf.jsonl"
OUT = ROOT / "reports/experiments/leaf-bm25-dense-examples-2026-11-30-v3"
DB = "awt_leaf_eval_20261130"
REVISION = "685ad279d0b42d6c1e2b1b70ac8aae5a6d8fb60f"
SHA = "6873856178eccd5abb9032b007212a3cf106b28f077fcb418f0c89457900ddfc"
STOP = frozenset(
    "a an and are as at be been being but by can could did do does for from had has have "
    "in into is it its may might more not of on or our should so than that the their there "
    "these they this those to under was were what when where which while with would you "
    "your".split()
)

# Keep all verbatim excerpts in the private input directory. Each row contains
# [source_line, kind, subtype, evidence_excerpt, feedback_excerpt, problem].
INPUTS = ROOT / "data/leaf/comparison-inputs.json"


def source_id(line):
    return f"leaf:{REVISION}:{line}"


def context(text, needle):
    if text.count(needle) != 1:
        raise ValueError(f"Expected one occurrence for {needle!r}; found {text.count(needle)}")
    pos = text.index(needle)
    # Display a bounded, exact source window; the matched excerpt is separately retained.
    return text[max(0, pos - 100) : min(len(text), pos + len(needle) + 180)]


def content_tokens(text):
    return {word for word in tokenize(text) if len(word) >= 3 and word not in STOP}


def gate(bm25_candidates):
    """Provisional exploratory gate, not a validated confidence score."""
    selected = []
    sources = set()
    for candidate in bm25_candidates:
        if candidate["score"] <= 0 or candidate["source_line"] in sources:
            continue
        selected.append(candidate)
        sources.add(candidate["source_line"])
        if len(selected) == 2:
            break
    return len(selected) == 2 and all(item["content_overlap"] >= 2 for item in selected)


def prepare_records(rows, specs, expected_split):
    records = []
    for index, (line, kind, subtype, evidence, feedback_needle, problem) in enumerate(specs):
        row = rows[line - 1]
        if row["split"] != expected_split:
            raise ValueError(f"Wrong split for source line {line}")
        feedback = context(row["human_feedback_text"], feedback_needle)
        evidence_context = context(row["essay_text"], evidence)
        records.append(
            {
                "line": line,
                "source_id": source_id(line),
                "kind": kind,
                "subtype": subtype,
                "problem": problem,
                "evidence": evidence,
                "evidence_context": evidence_context,
                "feedback": feedback,
                "feedback_needle": feedback_needle,
                "source_url": row["source_url"],
                "index": index,
            }
        )
    return records


def ranked_distinct(ids, cases):
    result = []
    sources = set()
    for value in ids:
        case = cases[value]
        if case["source_id"] in sources:
            continue
        sources.add(case["source_id"])
        result.append(value)
        if len(result) == 2:
            break
    return result


def main():
    settings = Settings(background_worker_enabled=False, retrieval_cache_enabled=False)
    if make_url(settings.database_url).database != DB:
        raise ValueError(f"Only isolated database {DB} is allowed")
    data = DATA.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("LEAF source checksum does not match")
    rows = [json.loads(line) for line in data.decode().splitlines()]
    specs = json.loads(INPUTS.read_text(encoding="utf-8"))
    cases = prepare_records(rows, specs["cases"], "train")
    queries = prepare_records(rows, specs["queries"], "dev")
    if {c["source_url"] for c in cases} & {q["source_url"] for q in queries}:
        raise ValueError("Train/dev source URL collision")
    case_hashes = {
        hashlib.sha256(rows[c["line"] - 1]["essay_text"].encode()).hexdigest() for c in cases
    }
    if any(
        hashlib.sha256(rows[q["line"] - 1]["essay_text"].encode()).hexdigest() in case_hashes
        for q in queries
    ):
        raise ValueError("Train/dev duplicate essay")
    OUT.mkdir(parents=True, exist_ok=False)
    version = "comparison-proposals-" + uuid4().hex[:12]
    encoder = Encoder()
    list(encoder.embed(["Warm the embedding model."]))
    case_texts = [f"{c['problem']} | {c['evidence']}" for c in cases]
    vectors = list(encoder.embed(case_texts))
    if len(vectors) != len(cases):
        raise ValueError("Embedding count mismatch")
    engine = create_database_engine(settings)
    sessions = create_session_factory(engine)
    with sessions.begin() as db:
        db.add(
            CorpusPublicationRecord(
                version=version,
                model_version=MODEL,
                active=False,
                manifest={
                    "kind": "experimental_unreviewed_comparison",
                    "never_production_published": True,
                    "taxonomy_origin": "assistant_proposed_not_teacher_reviewed",
                },
            )
        )
        db.flush()
        for line in sorted({c["line"] for c in cases}):
            row = rows[line - 1]
            if db.get(LeafSourceRecord, source_id(line)) is None:
                db.add(
                    LeafSourceRecord(
                        id=source_id(line),
                        split="train",
                        raw_essay=row["essay_text"],
                        raw_feedback=row["human_feedback_text"],
                        source_hash=hashlib.sha256(
                            json.dumps(row, sort_keys=True).encode()
                        ).hexdigest(),
                        source_url=row["source_url"],
                        license="CC BY-NC 4.0",
                    )
                )
        db.flush()
        for c, text, vector in zip(cases, case_texts, vectors, strict=True):
            case_id = uuid5(NAMESPACE_URL, f"{version}:{c['index']}")
            c["case_id"] = str(case_id)
            db.add(
                FeedbackCaseRecord(
                    id=case_id,
                    source_row_id=c["source_id"],
                    split="train",
                    license_scope="noncommercial_research",
                    publication_status="pending_review",
                    alignment_status="proposed_exact_source",
                    issue_type=c["kind"],
                    issue_subtype=c["subtype"],
                    problem_description=c["problem"],
                    evidence_excerpt=c["evidence"],
                    feedback_excerpt=c["feedback"],
                    feedback_strategy=c["feedback"],
                    case_quality=0.5,
                    retrieval_text=text,
                    source_metadata={
                        "source_url": c["source_url"],
                        "review_status": "pending",
                        "quality_origin": "required_db_placeholder_not_reviewed",
                    },
                    model_version=MODEL,
                    corpus_version=version,
                    embedding=list(vector),
                )
            )
    cases_by_id = {c["case_id"]: c for c in cases}
    outcomes = []
    for query in queries:
        eligible = [
            c for c in cases if c["kind"] == query["kind"] and c["subtype"] == query["subtype"]
        ]
        if not eligible:
            raise ValueError("No eligible candidates for a query")
        query_text = f"{query['problem']} | {query['evidence']}"
        docs = [f"{c['problem']} | {c['evidence']}" for c in eligible]
        scores = lexical_scores(docs, tokenize(query_text))
        lexical = sorted(
            [
                {
                    "case_id": c["case_id"],
                    "source_line": c["line"],
                    "score": float(score),
                    "content_overlap": len(content_tokens(query_text) & content_tokens(text)),
                }
                for c, text, score in zip(eligible, docs, scores, strict=True)
                if score > 0
            ],
            key=lambda x: (-x["score"], x["source_line"], cases_by_id[x["case_id"]]["index"]),
        )
        lexical_ids = [c["case_id"] for c in lexical]

        def dense_search(query_text=query_text, kind=query["kind"], subtype=query["subtype"]):
            vector = list(next(iter(encoder.embed([query_text]))))
            distance = FeedbackCaseRecord.embedding.op("<=>")(bindparam("vec", type_=Vector768()))
            with sessions() as db:
                values = db.scalars(
                    select(FeedbackCaseRecord.id)
                    .where(
                        FeedbackCaseRecord.corpus_version == version,
                        FeedbackCaseRecord.issue_type == kind,
                        FeedbackCaseRecord.issue_subtype == subtype,
                        FeedbackCaseRecord.publication_status == "pending_review",
                    )
                    .order_by(
                        distance,
                        FeedbackCaseRecord.source_row_id,
                        FeedbackCaseRecord.problem_description,
                    ),
                    {"vec": vector},
                )
                return [str(x) for x in values]

        before = encoder.calls
        dense_ids = dense_search()
        assert encoder.calls - before == 1
        fused = reciprocal_rank_fusion(lexical_ids, dense_ids, 60)
        hybrid_ids = sorted(
            fused,
            key=lambda key: (-fused[key], cases_by_id[key]["line"], cases_by_id[key]["index"]),
        )
        bm25_top = ranked_distinct(lexical_ids, cases_by_id)
        dense_top = ranked_distinct(dense_ids, cases_by_id)
        hybrid_top = ranked_distinct(hybrid_ids, cases_by_id)
        should_skip = gate(lexical)
        before = encoder.calls
        if should_skip:
            cascade_top = bm25_top
        else:
            cascade_dense = dense_search()
            cascade_fused = reciprocal_rank_fusion(lexical_ids, cascade_dense, 60)
            cascade_top = ranked_distinct(
                sorted(
                    cascade_fused,
                    key=lambda k: (
                        -cascade_fused[k],
                        cases_by_id[k]["line"],
                        cases_by_id[k]["index"],
                    ),
                ),
                cases_by_id,
            )
        cascade_calls = encoder.calls - before
        outcomes.append(
            {
                "query": query,
                "eligible_count": len(eligible),
                "lexical_scores": lexical,
                "gate_min_sources": 2,
                "gate_min_content_overlap": 2,
                "gate_passed": should_skip,
                "arms": {
                    "bm25": {"case_ids": bm25_top, "query_embedding_calls": 0},
                    "dense": {"case_ids": dense_top, "query_embedding_calls": 1},
                    "hybrid": {"case_ids": hybrid_top, "query_embedding_calls": 1},
                    "cascade": {"case_ids": cascade_top, "query_embedding_calls": cascade_calls},
                },
            }
        )
    (OUT / "cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n")
    (OUT / "results.json").write_text(json.dumps(outcomes, ensure_ascii=False, indent=2) + "\n")
    summary = {
        "created_at": datetime.now(UTC).isoformat(),
        "source_sha256": SHA,
        "version": version,
        "queries": len(queries),
        "case_cards": len(cases),
        "case_source_essays": len({c["source_id"] for c in cases}),
        "query_counts": dict(Counter(q["kind"] for q in queries)),
        "encoder_calls_by_arm": {
            arm: sum(r["arms"][arm]["query_embedding_calls"] for r in outcomes)
            for arm in ("bm25", "dense", "hybrid", "cascade")
        },
        "gate_passes": sum(r["gate_passed"] for r in outcomes),
        "model": MODEL,
        "cache_enabled": False,
        "teacher_reviewed": False,
        "taxonomy": "assistant proposed; coarse taxonomy may group distinct problems",
        "quality": "not measured; teacher feedback and categories need review",
        "note": (
            "dense and hybrid share encoded queries for comparison; cascade was "
            "executed separately and encodes only when the gate fails"
        ),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    engine.dispose()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for r in outcomes:
        print(
            "QUERY",
            r["query"]["line"],
            "gate",
            r["gate_passed"],
            "overlaps",
            [(x["source_line"], x["content_overlap"]) for x in r["lexical_scores"]],
            "arms",
            {arm: [cases_by_id[c]["line"] for c in x["case_ids"]] for arm, x in r["arms"].items()},
        )


if __name__ == "__main__":
    main()
