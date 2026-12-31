"""Auditable first-pass v0.38 engineering experiments, isolated from student data.

LEAF candidates and programmatic revisions are NOT teacher annotations or learning outcomes.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import platform
import random
import re
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from uuid import NAMESPACE_URL, uuid4, uuid5

from app.agents.tool_runtime import build_agent_tools
from app.agents.tracing import ToolTraceStore
from app.core.config import Settings
from app.core.responses_provider import configured_responses_provider
from app.db.session import create_database_engine, create_session_factory
from app.domain.enums import TeachingMode, TeachingStage
from app.domain.schemas import Student
from app.models import DraftRecord, TeachingSessionRecord, WorkflowEventRecord, WritingTaskRecord
from app.services.grammar.analyzer import GrammarAnalyzer
from app.services.knowledge_graph.graph import GrammarKnowledgeGraph
from app.services.retrieval.cache import RedisRetrievalCache
from app.services.retrieval.schemas import RetrievalQuery
from app.services.retrieval.store import ResourceStore
from app.services.student_state.manager import StudentStateManager
from app.tutor.corpus import publish_resources
from app.tutor.diagnosis_graph import DiagnosisWorkflow
from app.tutor.diagnosis_store import DiagnosisStore
from app.tutor.model_gateway import CALL_OPTIONS, TokenCounter
from app.tutor.models import (
    CorpusPublicationRecord,
    DraftSnapshotRecord,
    FeedbackCaseRecord,
    LeafSourceRecord,
)
from app.tutor.retrieval import MODEL, PublishedRetriever
from app.tutor.traces import ModelTraceRecorder
from fastembed import TextEmbedding
from redis import Redis

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/experiments/v038-first-pass-2026-11-23"
DATA = ROOT / "data/raw/v038-first-pass"
SEED = 20261123
DB_NAME = "awt_v038_experiments_20261123"
SENTENCES = re.compile(r"\S[^.!?]*(?:[.!?]|$)")


def now():
    return datetime.now(UTC).isoformat()


def save(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str))


def append(name, data):
    with (OUT / name).open("a") as stream:
        stream.write(json.dumps(data, ensure_ascii=False, default=str) + "\n")


def load(name):
    return json.loads((OUT / name).read_text())


def stats(values):
    values = sorted(values)
    return {
        "n": len(values),
        "mean": sum(values) / len(values) if values else None,
        "p50": values[math.ceil(len(values) * 0.5) - 1] if values else None,
        "p95": values[math.ceil(len(values) * 0.95) - 1] if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def rows():
    return [
        dict(json.loads(line), source_line=i + 1)
        for i, line in enumerate((DATA / "leaf.jsonl").read_text().splitlines())
    ]


def valid(row):
    return isinstance(row.get("essay_text"), str) and isinstance(
        row.get("human_feedback_text"), str
    )


def row_id(row):
    return f"leaf:{load('manifest.json')['source_revision']}:{row['source_line']}"


class Encoder:
    def __init__(self):
        self.inner = TextEmbedding(
            MODEL,
            cache_dir=str(ROOT / "data/indexes/model_cache"),
            local_files_only=True,
            threads=4,
        )
        self.calls = self.texts = 0
        self.seconds = 0.0

    @property
    def model(self):
        return self.inner.model

    def embed(self, texts):
        texts = list(texts)
        self.calls += 1
        self.texts += len(texts)
        start = perf_counter()
        try:
            yield from self.inner.embed(texts)
        finally:
            self.seconds += perf_counter() - start


class CountingCache(RedisRetrievalCache):
    def __init__(self, settings, client):
        super().__init__(settings, client)
        self.events = []

    def get(self, version, query):
        value = super().get(version, query)
        self.events.append({"key_hash": digest(self.key(version, query)), "hit": value is not None})
        return value


class CandidateRetriever(PublishedRetriever):
    """Experiment-only pending cohort. Does not publish or mark any human review."""

    def __init__(self, *args, version, **kwargs):
        super().__init__(*args, **kwargs)
        self.version = version

    def publication(self, kind):
        return (self.version, MODEL) if kind == "leaf" else super().publication(kind)

    def _case_conditions(self, version, model, kind):
        return [
            FeedbackCaseRecord.corpus_version == version,
            FeedbackCaseRecord.model_version == model,
            FeedbackCaseRecord.split == "train",
            FeedbackCaseRecord.issue_type == kind,
            FeedbackCaseRecord.publication_status == "pending_review",
            FeedbackCaseRecord.alignment_status == "machine_exact_quote",
            FeedbackCaseRecord.license_scope == "noncommercial_research",
        ]


class Bench:
    def __init__(self):
        self.settings = Settings(
            background_worker_enabled=False,
            retrieval_cache_enabled=False,
            redis_url="redis://127.0.0.1:56379/0",
        )
        from sqlalchemy.engine import make_url

        if make_url(self.settings.database_url).database != DB_NAME:
            raise ValueError(f"DATABASE_URL must name the isolated {DB_NAME} database")
        self.engine = create_database_engine(self.settings)
        self.sessions = create_session_factory(self.engine)
        self.graph = GrammarKnowledgeGraph(self.sessions)
        self.analyzer = GrammarAnalyzer(self.graph)
        self.counter = TokenCounter(DATA / "generation-tokenizer.json")
        self.provider = None
        self.model_semaphore = asyncio.Semaphore(12)
        self.model_requests = 0
        self.max_model_requests = 400

    def fixture(self, source, text=None):
        student = Student(grade=9, learning_goal="Engineering fixture; not a real student")
        StudentStateManager(self.sessions, self.settings).initialize_student(student)
        task_id, session_id, draft_id = uuid4(), uuid4(), uuid4()
        text = source["essay_text"] if text is None else text
        with self.sessions.begin() as db:
            db.add(
                WritingTaskRecord(
                    id=task_id,
                    owner_student_id=student.id,
                    prompt=(source.get("essay_title") or "Review this English essay.")[:1500],
                    genre="argumentative",
                    grade=9,
                    required_points=[],
                    task_spec={
                        "teacher_reviewed": False,
                        "engineering_fixture": True,
                        "source_row_id": row_id(source) if "split" in source else None,
                        "grade_origin": "assigned_not_source_metadata",
                    },
                )
            )
            db.flush()
            db.add(
                DraftRecord(
                    id=draft_id, student_id=student.id, task_id=task_id, version=1, content=text
                )
            )
            db.flush()
            db.add(
                TeachingSessionRecord(
                    id=session_id,
                    student_id=student.id,
                    task_id=task_id,
                    stage=TeachingStage.FIRST_DRAFT,
                    mode=TeachingMode.GUIDED,
                    current_draft_id=draft_id,
                )
            )
        return {"student": student.id, "task": task_id, "session": session_id, "draft": draft_id}

    def request(self, fixture, stage="first_draft"):
        request_id = uuid4()
        with self.sessions.begin() as db:
            draft = db.get(DraftRecord, fixture["draft"])
            db.add(
                WorkflowEventRecord(
                    id=request_id,
                    student_id=fixture["student"],
                    session_id=fixture["session"],
                    stage_before=stage,
                    payload={"kind": "response"},
                    context_snapshot={"draft_id": str(draft.id), "draft_version": draft.version},
                )
            )
        return request_id

    def setup_provider(self):
        if self.provider is not None:
            return
        self.provider = configured_responses_provider(self.settings)
        if self.provider is None:
            raise RuntimeError("Model API key missing")

        # Capture usage before SDK parsing; truncated output is still billed.
        async def capture(response):
            await response.aread()
            if response.status_code != 200:
                return
            try:
                data = response.json()
            except ValueError:
                return
            usage = data.get("usage") or {}
            options = CALL_OPTIONS.get()
            if options and options.usage_callback:
                options.usage_callback(
                    {
                        "input_tokens": usage.get("input_tokens"),
                        "output_tokens": usage.get("output_tokens"),
                        "provider_model": data.get("model"),
                        "response_status": data.get("status"),
                        "incomplete_details": data.get("incomplete_details"),
                        "input_token_details": usage.get("input_tokens_details"),
                        "output_token_details": usage.get("output_tokens_details"),
                    }
                )

        self.provider.client._client.event_hooks["response"].append(capture)

    async def diagnose(self, fixture, *, arm, case_id, force_full=False):
        self.setup_provider()
        request_id = self.request(fixture)
        recorder = ModelTraceRecorder(self.sessions, request_id)
        traces = []
        bench = self

        class Recorder:
            def reserve(self, actor, maximum):
                if bench.model_requests >= bench.max_model_requests:
                    raise RuntimeError("First-pass model request cap reached")
                bench.model_requests += 1
                return recorder.reserve(actor, maximum)

            def __call__(self, data):
                traces.append(data)
                recorder(data)

        workflow = DiagnosisWorkflow(
            DiagnosisStore(self.sessions),
            self.provider,
            self.analyzer,
            semaphore=self.model_semaphore,
            counter=self.counter,
            recorder=Recorder(),
            execution="serial" if arm == "serial" else "parallel",
        )
        started = perf_counter()
        try:
            report = await workflow.run(
                request_id, fixture["draft"], fixture["student"], force_full_review=force_full
            )
            record = {
                "case_id": case_id,
                "arm": arm,
                "request_id": str(request_id),
                "elapsed_ms": (perf_counter() - started) * 1000,
                "status": report.status,
                "branches": {
                    value.kind.value: {
                        "status": value.status,
                        "error": value.error_code,
                        "model_calls": value.model_calls,
                    }
                    for value in report.results
                },
                "selected_jobs": report.selected_jobs,
                "finding_count": len(report.findings),
                "verified_findings": sum(
                    v.verification_status == "verified" for v in report.findings
                ),
                "traces": traces,
                "completed_at": now(),
            }
            known = [
                v
                for v in traces
                if v.get("input_tokens") is not None and v.get("output_tokens") is not None
            ]
            record.update(
                {
                    "model_calls": len(traces),
                    "calls_with_usage": len(known),
                    "tokens_known_sum": sum(v["input_tokens"] + v["output_tokens"] for v in known),
                    "total_tokens": sum(v["input_tokens"] + v["output_tokens"] for v in known)
                    if len(known) == len(traces)
                    else None,
                }
            )
            save(f"report-{request_id}.json", report.model_dump(mode="json"))
            append("diagnosis-raw.jsonl", record)
            print(
                json.dumps(
                    {
                        k: record[k]
                        for k in (
                            "case_id",
                            "arm",
                            "elapsed_ms",
                            "status",
                            "model_calls",
                            "total_tokens",
                        )
                    }
                ),
                flush=True,
            )
            return record, report
        except Exception as exc:
            append(
                "diagnosis-raw.jsonl",
                {
                    "case_id": case_id,
                    "arm": arm,
                    "status": "exception",
                    "elapsed_ms": (perf_counter() - started) * 1000,
                    "error": type(exc).__name__,
                    "message": str(exc),
                    "traces": traces,
                },
            )
            raise

    def fork(self, source, original_report, revised_text):
        fixture = self.fixture(source, original_report.draft.original_text)
        request_id = self.request(fixture)
        report = original_report.model_copy(deep=True)
        report.id = uuid5(NAMESPACE_URL, f"report:{request_id}")
        report.request_id = request_id
        report.draft.id, report.draft.student_id, report.draft.task_id = (
            fixture["draft"],
            fixture["student"],
            fixture["task"],
        )
        mapping = {value.issue_id: uuid4() for value in report.findings}
        for value in report.findings:
            value.issue_id = mapping[value.issue_id]
            value.id = uuid5(NAMESPACE_URL, f"{request_id}:{value.issue_id}")
            for evidence in value.anchors:
                evidence.draft_id = fixture["draft"]
        for value in report.results:
            value.id = uuid5(NAMESPACE_URL, f"{request_id}:{value.kind.value}")
            value.job_id = f"{request_id}:{value.kind.value}"
            value.draft_id = fixture["draft"]
            value.findings = [v for v in report.findings if v.kind == value.kind]
            value.resolved_issue_ids = []
        with self.sessions.begin() as db:
            db.add(
                DraftSnapshotRecord(
                    draft_id=fixture["draft"],
                    student_id=fixture["student"],
                    task_id=fixture["task"],
                    version=1,
                    content_hash=report.draft.content_hash,
                    payload=report.draft.model_dump(mode="json"),
                )
            )
        DiagnosisStore(self.sessions).save_report(report, None)
        draft_id = uuid4()
        with self.sessions.begin() as db:
            db.add(
                DraftRecord(
                    id=draft_id,
                    student_id=fixture["student"],
                    task_id=fixture["task"],
                    version=2,
                    content=revised_text,
                )
            )
            db.flush()
            db.get(TeachingSessionRecord, fixture["session"]).current_draft_id = draft_id
        fixture["draft"] = draft_id
        return fixture

    async def diagnostics(self, n, revisions):
        save(
            "execution-config.json",
            {
                "started_at": now(),
                "reasoning_effort": self.settings.deepseek_reasoning_effort,
                "diagnostic_output_limit": 2400,
                "max_model_requests": self.max_model_requests,
                "source_tree_sha256": digest(
                    "".join(
                        path.read_text() for path in sorted((ROOT / "backend/app").rglob("*.py"))
                    )
                ),
            },
        )
        source_rows = {v["source_line"]: v for v in rows()}
        selected = [source_rows[v] for v in load("cohort.json")["diagnostic_source_lines"][:n]]
        records, parallel_reports = [], {}
        # Counterbalance two arms in blocks to reduce service-time and prompt-cache drift.
        slots = asyncio.Semaphore(5)

        async def one(source, arm):
            fixture = self.fixture(source)
            async with slots:
                record, report = await self.diagnose(
                    fixture, arm=arm, case_id=f"leaf-{source['source_line']}"
                )
            records.append(record)
            if arm == "parallel":
                parallel_reports[source["source_line"]] = report

        for start in range(0, len(selected), 5):
            block = selected[start : start + 5]
            arms = ["serial", "parallel"] if (start // 5) % 2 == 0 else ["parallel", "serial"]
            for arm in arms:
                await asyncio.gather(*(one(source, arm) for source in block))
        save(
            "diagnostics-summary.json",
            {
                "scope": "diagnosis service only; excludes HTTP, queue and Teaching/Evaluator",
                "samples_per_arm": len(selected),
                "client_concurrency": 5,
                "model_concurrency_limit": 12,
                "arms": {
                    arm: summarize([v for v in records if v["arm"] == arm])
                    for arm in ("serial", "parallel")
                },
                "quality_assessed": False,
                "note": "All original LEAF essays in the selected cohort have one paragraph.",
            },
        )
        pairs = []
        for index, source in enumerate(selected[:revisions]):
            layout = (
                "original_single_paragraph"
                if index < math.ceil(revisions / 2)
                else "programmatic_5_paragraph_layout"
            )
            prior = parallel_reports[source["source_line"]]
            if layout != "original_single_paragraph":
                sentences = [v.group() for v in SENTENCES.finditer(source["essay_text"])]
                groups = [
                    sentences[len(sentences) * i // 5 : len(sentences) * (i + 1) // 5]
                    for i in range(5)
                ]
                text = "\n\n".join(" ".join(group) for group in groups if group)
                _, prior = await self.diagnose(
                    self.fixture(source, text),
                    arm="layout_seed",
                    case_id=f"layout-{source['source_line']}",
                )
            text = prior.draft.original_text
            start_last = text.rfind("\n\n") + 2 if "\n\n" in text else len(text) // 2
            replacements = list(
                re.finditer(r"\b(?:people|important|many)\b", text[start_last:], re.I)
            )
            if replacements:
                match = replacements[-1]
                a, b = start_last + match.start(), start_last + match.end()
                replacement = {
                    "people": "individuals",
                    "important": "significant",
                    "many": "numerous",
                }[match.group().lower()]
                revised = text[:a] + replacement + text[b:]
                edit = {
                    "kind": "programmatic_word_substitution",
                    "original": text[a:b],
                    "replacement": replacement,
                }
            else:
                revised = text + " This point also deserves careful consideration."
                edit = {"kind": "programmatic_sentence_append"}
            case_id = f"revision-{source['source_line']}"
            pair_records, reports = {}, {}
            arms = ["full", "incremental"] if index % 2 == 0 else ["incremental", "full"]
            for arm in arms:
                fixture = self.fork(source, prior, revised)
                record, report = await self.diagnose(
                    fixture, arm=arm, case_id=case_id, force_full=arm == "full"
                )
                pair_records[arm], reports[arm] = record, report

            def keys(report):
                return sorted(
                    (
                        v.kind.value,
                        v.issue_type,
                        v.verification_status,
                        tuple(sorted(a.exact.casefold() for a in v.anchors)),
                    )
                    for v in report.findings
                )

            pair = {
                "case_id": case_id,
                "layout": layout,
                "edit": edit,
                "original_report_status": prior.status,
                "change_ratio": reports["incremental"].changes.ratio,
                "incremental_full_review": reports["incremental"].changes.full_review,
                "full": pair_records["full"],
                "incremental": pair_records["incremental"],
                "exact_finding_set_agreement": keys(reports["full"])
                == keys(reports["incremental"]),
                "agreement_is_not_human_accuracy": True,
            }
            pairs.append(pair)
            append("revision-pairs-raw.jsonl", pair)
        save(
            "incremental-summary.json",
            {
                "source": "public LEAF + programmatic modifications, not real student revisions",
                "pairs": len(pairs),
                "groups": {
                    layout: {
                        "pairs": len(group),
                        "full": summarize([v["full"] for v in group]),
                        "incremental": summarize([v["incremental"] for v in group]),
                        "full_review_fallbacks": sum(v["incremental_full_review"] for v in group),
                        "exact_finding_agreement_count": sum(
                            v["exact_finding_set_agreement"] for v in group
                        ),
                    }
                    for layout in sorted({v["layout"] for v in pairs})
                    for group in [[v for v in pairs if v["layout"] == layout]]
                },
                "human_verified_accuracy": None,
            },
        )

    async def planning(self):
        manager = StudentStateManager(self.sessions, self.settings)
        fixtures = [
            self.fixture(
                {
                    "essay_text": "Engineering planning scenario.",
                    "essay_title": "Planning",
                    "source_line": 1,
                }
            )
            for _ in range(20)
        ]
        for fixture in fixtures:
            manager.set_current_session(fixture["student"], fixture["session"])
        tools = build_agent_tools(manager, self.graph, None, ToolTraceStore(self.sessions).record)
        goals = [
            "simple_past",
            "subject_verb_agreement",
            "article_usage",
            "sentence_boundary",
            "identify_subject_predicate",
        ]
        output = []
        for index in range(220):
            fixture, goal = fixtures[index % 20], goals[index % 5]
            start = perf_counter()
            path = await tools.invoke(
                actor="planner",
                session_id=fixture["session"],
                name="plan_learning_path",
                arguments={"student_id": fixture["student"], "goal_node_id": goal},
            )
            elapsed = (perf_counter() - start) * 1000
            if index >= 20:
                record = {
                    "index": index - 20,
                    "goal": goal,
                    "elapsed_ms": elapsed,
                    "path_length": len(path.steps),
                    "probe": path.probe_node_id,
                    "next_node": path.next_node_id,
                    "state": "cold_start_real_SQL",
                }
                output.append(record)
                append("planning-raw.jsonl", record)
        save(
            "planning-summary.json",
            {
                "scope": (
                    "full plan_learning_path tool: SQL student read + graph "
                    "+ PostgreSQL trace write"
                ),
                "warmups_excluded": 20,
                "timing_ms": stats([v["elapsed_ms"] for v in output]),
                "graph_nodes": len(self.graph.nodes),
                "graph_edges": self.graph.graph.number_of_edges(),
                "model_calls": 0,
                "state_coverage": "20 synthetic student profiles, no observed mastery evidence",
                "all_sva_probes_correct": all(
                    v["probe"] == "identify_subject_predicate"
                    for v in output
                    if v["goal"] == "subject_verb_agreement"
                ),
            },
        )

    async def cache(self):
        encoder = Encoder()
        list(encoder.embed(["Warm the embedding model."]))
        version = "eng-materials-" + load("manifest.json")["run_id"][:10]
        with self.sessions() as db:
            exists = db.get(CorpusPublicationRecord, version)
        if not exists:
            publish_resources(self.sessions, version=version, encoder=encoder)
        client = Redis.from_url(self.settings.redis_url.get_secret_value())
        client.ping()
        cache = CountingCache(self.settings, client)
        resources = ResourceStore(self.sessions).list_resources()
        rng = random.Random(SEED)
        queries = [RetrievalQuery(text=value.content, top_k=3) for value in resources[:100]]
        indices = rng.choices(
            range(len(queries)), weights=[1 / (i + 1) ** 1.1 for i in range(len(queries))], k=1000
        )
        workload = [queries[i] for i in indices]
        for q in queries:
            client.delete(cache.key(version + ":" + MODEL, q))
        summaries = {}
        from sqlalchemy import event

        sql_counts = Counter()

        def count_sql(connection, cursor, statement, parameters, context, executemany):
            upper = statement.upper()
            if upper.lstrip().startswith("SELECT"):
                sql_counts["all_selects"] += 1
                if "CORPUS_PUBLICATIONS" in upper:
                    sql_counts["publication_metadata_selects"] += 1
                if "RETRIEVAL_RESOURCES" in upper:
                    sql_counts["material_resource_scans"] += 1
                if "<=>" in upper:
                    sql_counts["dense_vector_searches"] += 1

        event.listen(self.engine, "before_cursor_execute", count_sql)
        # Replay the same sequence against real Redis, SQL and vectors; model preloaded.
        for arm in ("cache_off", "cache_on"):
            sql_counts.clear()
            retriever = PublishedRetriever(
                self.sessions,
                self.settings,
                encoder=encoder,
                cache=cache if arm == "cache_on" else None,
            )
            before = encoder.calls
            values = []
            for index, query in enumerate(workload):
                start = perf_counter()
                found = retriever.search(query)
                elapsed = (perf_counter() - start) * 1000
                values.append(elapsed)
                append(
                    "cache-raw.jsonl",
                    {
                        "arm": arm,
                        "index": index,
                        "query_hash": digest(query.text),
                        "elapsed_ms": elapsed,
                        "result_count": len(found),
                    },
                )
                if (index + 1) % 200 == 0:
                    print("cache_progress", arm, index + 1, flush=True)
            summaries[arm] = {
                "timing_ms": stats(values),
                "query_encoder_calls": encoder.calls - before,
                "database_reads": dict(sql_counts),
            }
        event.remove(self.engine, "before_cursor_execute", count_sql)
        hits = sum(v["hit"] for v in cache.events)
        save(
            "cache-summary.json",
            {
                "workload": (
                    "synthetic Zipf repetition over 100 public Tatoeba sentence queries; "
                    "not real student traffic"
                ),
                "requests": 1000,
                "unique_keys": len(set(indices)),
                "ttl_seconds": 300,
                "hits": hits,
                "misses": len(cache.events) - hits,
                "hit_rate": hits / len(cache.events),
                "cache_type": "public teaching material only",
                "arms": summaries,
                "online_hit_rate": None,
            },
        )
        cache.close()

    def candidate(self, row):
        text, feedback = row["essay_text"], row["human_feedback_text"]
        errors = self.analyzer.analyze(text).errors
        output = []
        for error in errors[:2]:
            if error.confidence >= 0.8 and error.original_sentence in text:
                output.append(("grammar", error.subtype, error.reason, error.original_sentence))
        if not output:
            kind = (
                "structure"
                if re.search(r"paragraph|organization|transition|conclusion", feedback, re.I)
                else "content"
            )
            subtype = "transition_break" if kind == "structure" else "unsupported_claim"
            sentence = next(iter(SENTENCES.finditer(text)), None)
            if sentence:
                output.append(
                    (
                        kind,
                        subtype,
                        "Heuristic candidate; teacher diagnosis not verified.",
                        sentence.group(),
                    )
                )
        for kind, subtype, problem, evidence in output:
            if len(evidence) > 800:
                continue
            strategy = next(
                (
                    m.group().strip()
                    for m in SENTENCES.finditer(feedback)
                    if 20 <= len(m.group()) <= 400
                ),
                None,
            )
            if strategy:
                yield {
                    "source_row_id": row_id(row),
                    "kind": kind,
                    "subtype": subtype,
                    "description": problem[:500],
                    "evidence": evidence,
                    "strategy": strategy,
                    "source_url": row["source_url"],
                    "source_line": row["source_line"],
                }

    async def retrieval(self):
        encoder = Encoder()
        list(encoder.embed(["Warm the embedding model."]))
        raw = rows()
        candidates = []
        counts = Counter()
        for row in raw:
            if row["split"] != "train" or not valid(row) or len(row["essay_text"].split()) > 1200:
                continue
            for candidate in self.candidate(row):
                if counts[candidate["kind"]] < 100:
                    candidates.append(candidate)
                    counts[candidate["kind"]] += 1
            if all(counts[k] >= 100 for k in ("grammar", "content", "structure")):
                break
        version = "eng-pending-" + load("manifest.json")["run_id"][:10]
        with self.sessions() as db:
            exists = db.get(CorpusPublicationRecord, version)
        if not exists:
            texts = [f"{v['kind']} | {v['subtype']} | {v['evidence']}" for v in candidates]
            vectors = list(encoder.embed(texts))
            by_line = {v["source_line"]: v for v in raw}
            with self.sessions.begin() as db:
                db.add(
                    CorpusPublicationRecord(
                        version=version,
                        model_version=MODEL,
                        active=False,
                        manifest={
                            "kind": "engineering_unreviewed_candidates",
                            "review_status": "pending_review",
                            "never_production_published": True,
                            "counts": dict(counts),
                        },
                    )
                )
                db.flush()
                for line in sorted({v["source_line"] for v in candidates}):
                    row = by_line[line]
                    source_id = row_id(row)
                    db.add(
                        LeafSourceRecord(
                            id=source_id,
                            split="train",
                            raw_essay=row["essay_text"],
                            raw_feedback=row["human_feedback_text"],
                            source_hash=digest(json.dumps(row, sort_keys=True)),
                            source_url=row["source_url"],
                            license="CC BY-NC 4.0",
                        )
                    )
                db.flush()
                for index, (candidate, vector) in enumerate(zip(candidates, vectors, strict=True)):
                    db.add(
                        FeedbackCaseRecord(
                            id=uuid5(NAMESPACE_URL, f"{version}:{index}"),
                            source_row_id=candidate["source_row_id"],
                            split="train",
                            license_scope="noncommercial_research",
                            publication_status="pending_review",
                            alignment_status="machine_exact_quote",
                            issue_type=candidate["kind"],
                            issue_subtype=candidate["subtype"],
                            problem_description=candidate["description"],
                            evidence_excerpt=candidate["evidence"],
                            feedback_excerpt=candidate["strategy"],
                            feedback_strategy=candidate["strategy"],
                            case_quality=0.5,
                            retrieval_text=texts[index],
                            source_metadata={
                                "source_url": candidate["source_url"],
                                "review_status": "pending_review",
                                "quality_origin": "uncalibrated_heuristic_not_teacher_review",
                                "source_attribution": "LEAF / Behzad et al. 2024 / EssayForum",
                            },
                            model_version=MODEL,
                            corpus_version=version,
                            embedding=list(vector),
                        )
                    )
        train_hashes = {digest(v["essay_text"]) for v in raw if v["split"] == "train" and valid(v)}
        queries = []
        qcounts = Counter()
        for row in raw:
            if row["split"] != "dev" or not valid(row) or digest(row["essay_text"]) in train_hashes:
                continue
            for candidate in self.candidate(row):
                if qcounts[candidate["kind"]] < 100:
                    queries.append(candidate)
                    qcounts[candidate["kind"]] += 1
            if len(queries) >= 200:
                break
        queries = queries[:200]
        rng = random.Random(SEED)
        rng.shuffle(queries)
        retriever = CandidateRetriever(
            self.sessions, self.settings, encoder=encoder, version=version
        )
        records = []
        blind = []
        for index, query in enumerate(queries):
            strategies = ["bm25", "hybrid", "adaptive"]
            rng.shuffle(strategies)
            for strategy in strategies:
                before = encoder.calls
                start = perf_counter()
                result = retriever.feedback_cases(
                    kind=query["kind"],
                    subtype=query["subtype"],
                    description=query["description"],
                    evidence=query["evidence"],
                    strategy=strategy,
                )
                record = {
                    "query_index": index,
                    "query_source": query["source_row_id"],
                    "query_kind": query["kind"],
                    "query_subtype": query["subtype"],
                    "strategy": strategy,
                    "elapsed_ms": (perf_counter() - start) * 1000,
                    "actual_encoder_calls": encoder.calls - before,
                    "result": result,
                }
                records.append(record)
                append("rag-raw.jsonl", record)
                blind_id = str(uuid4())
                allowed = {
                    "case_id",
                    "problem",
                    "evidence_excerpt",
                    "feedback_strategy",
                    "source_row_id",
                    "source",
                    "license",
                }
                review_cases = [
                    {key: value for key, value in case.items() if key in allowed}
                    for case in result.get("cases", [])
                ]
                blind.append(
                    {
                        "blind_id": blind_id,
                        "query_source": query["source_row_id"],
                        "query_problem": query["description"],
                        "query_evidence": query["evidence"],
                        "case_1": json.dumps(review_cases[:1], ensure_ascii=False),
                        "case_2": json.dumps(review_cases[1:2], ensure_ascii=False),
                        "query_issue_valid": "",
                        "teacher_usable": "",
                        "teacher_notes": "",
                    }
                )
                append(
                    "rag-blinding-map.jsonl",
                    {"blind_id": blind_id, "strategy": strategy, "query_index": index},
                )
            if (index + 1) % 25 == 0:
                print("rag_progress", index + 1, flush=True)
        with (OUT / "rag-teacher-review.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(blind[0]))
            writer.writeheader()
            writer.writerows(blind)
        arms = {
            strategy: {
                "timing_ms": stats([v["elapsed_ms"] for v in records if v["strategy"] == strategy]),
                "query_encoder_calls": sum(
                    v["actual_encoder_calls"] for v in records if v["strategy"] == strategy
                ),
                "paths": dict(
                    Counter(v["result"].get("path") for v in records if v["strategy"] == strategy)
                ),
                "nonempty_top2": sum(
                    bool(v["result"].get("cases")) for v in records if v["strategy"] == strategy
                ),
                "teacher_top2_usability": None,
            }
            for strategy in ("bm25", "hybrid", "adaptive")
        }
        save(
            "rag-summary.json",
            {
                "corpus": (
                    "pending LEAF train candidates, machine alignment; no human quality labels"
                ),
                "production_published": False,
                "candidate_counts": dict(counts),
                "queries": len(queries),
                "query_counts": dict(Counter(v["kind"] for v in queries)),
                "query_source": "held-out LEAF dev, heuristic issue labels",
                "redis_enabled": False,
                "embedding_model": MODEL,
                "embedding_dimensions": 768,
                "arms": arms,
                "encoder_reduction": 1
                - arms["adaptive"]["query_encoder_calls"] / arms["hybrid"]["query_encoder_calls"],
                "teacher_top2_usability": None,
                "not_a_quality_or_learning_effect_benchmark": True,
            },
        )


def summarize(records):
    return {
        "returned_report_timing_ms": stats([v["elapsed_ms"] for v in records]),
        "complete_report_timing_ms": stats(
            [v["elapsed_ms"] for v in records if v["status"] == "complete"]
        ),
        "statuses": dict(Counter(v["status"] for v in records)),
        "model_calls": sum(v["model_calls"] for v in records),
        "calls_with_usage": sum(v["calls_with_usage"] for v in records),
        "tokens_per_request": stats(
            [v["total_tokens"] for v in records if v["total_tokens"] is not None]
        ),
        "provider_errors": dict(
            Counter(
                t.get("error_code") for v in records for t in v["traces"] if t.get("error_code")
            )
        ),
        "incomplete_responses": sum(
            t.get("response_status") == "incomplete" for v in records for t in v["traces"]
        ),
    }


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "manifest.json").exists():
        print("Existing experiment manifest retained; use a new output directory for a new run.")
        return
    raw = rows()
    eligible = [
        v
        for v in raw
        if v["split"] == "dev" and valid(v) and 300 <= len(v["essay_text"].split()) <= 600
    ]
    rng = random.Random(SEED)
    rng.shuffle(eligible)
    source = json.loads((DATA / "source.json").read_text())
    save(
        "manifest.json",
        {
            "run_id": str(uuid4()),
            "created_at": now(),
            "seed": SEED,
            "source_revision": source["revision"],
            "source_url": source["source"],
            "leaf_sha256": hashlib.sha256((DATA / "leaf.jsonl").read_bytes()).hexdigest(),
            "tokenizer_sha256": hashlib.sha256(
                (DATA / "generation-tokenizer.json").read_bytes()
            ).hexdigest(),
            "model_alias": "deepseek-flash",
            "provider_snapshot_not_reported": True,
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "python": platform.python_version(),
            "git_head": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "tracked_diff_sha256": hashlib.sha256(
                subprocess.check_output(["git", "diff"], cwd=ROOT)
            ).hexdigest(),
            "input_splits": dict(Counter(v["split"] for v in raw)),
            "invalid_rows": sum(not valid(v) for v in raw),
            "purpose": "first-pass engineering; no human quality or student outcomes",
        },
    )
    save(
        "cohort.json",
        {
            "diagnostic_source_lines": [v["source_line"] for v in eligible[:20]],
            "word_counts": [len(v["essay_text"].split()) for v in eligible[:20]],
            "paragraph_counts": [len(re.split(r"\n\s*\n", v["essay_text"])) for v in eligible[:20]],
            "source_split": "dev",
            "grade_assignment": "9, engineering fixture only",
            "task_specs_teacher_reviewed": False,
        },
    )


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "diagnostics", "planning", "cache", "rag"])
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--revisions", type=int, default=10)
    parser.add_argument(
        "--allow-legacy-heuristics",
        action="store_true",
        help="Explicitly reproduce the historical, misaligned RAG extraction only",
    )
    args = parser.parse_args()
    if args.phase == "rag" and not args.allow_legacy_heuristics:
        parser.error(
            "Historical RAG extraction pairs unverified text; use the new review-queue "
            "extractor, or pass --allow-legacy-heuristics only to reproduce old results"
        )
    if args.phase == "prepare":
        prepare()
        return
    bench = Bench()
    try:
        if args.phase == "diagnostics":
            await bench.diagnostics(args.n, args.revisions)
        elif args.phase == "planning":
            await bench.planning()
        elif args.phase == "cache":
            await bench.cache()
        else:
            await bench.retrieval()
    finally:
        if bench.provider:
            await bench.provider.aclose()
        bench.engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
