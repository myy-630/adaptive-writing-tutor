"""Frozen twenty real V1/V2/V3 sequences, grammar-only N5K model comparisons."""

import argparse
import asyncio
import hashlib
import html
import json
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from uuid import NAMESPACE_URL, uuid4, uuid5

import networkx as nx
import wi_v2_grammar_analysis as analysis
from app.core.config import Settings
from app.core.errors import DomainError
from app.core.responses_provider import configured_responses_provider
from app.domain.enums import NodeKind
from app.services.grammar.analyzer import GrammarAnalyzer
from app.services.knowledge_graph.graph import GrammarKnowledgeGraph
from app.services.knowledge_graph.seed import canonical_edges, canonical_nodes
from app.tutor.alignment import snapshot, validate_anchor
from app.tutor.diagnosis_graph import DiagnosisWorkflow
from app.tutor.model_gateway import TokenCounter
from app.tutor.schemas import ANALYZER_VERSION, DiagnosisReport, TaskSpec
from wi_v2_pilot import read_rows

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/processed/wi-v2-grammar-n5k-round2-2026-11-29"


def save(name, value):
    path = OUT / name
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")
    tmp.replace(path)


def load(name):
    return json.loads((OUT / name).read_text())


def sha(value):
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def canonical_graph():
    # Use the exact production graph definitions and query implementation; only
    # storage is in memory, as SQL persistence is outside the measured worker.
    graph = GrammarKnowledgeGraph.__new__(GrammarKnowledgeGraph)
    graph.nodes = {n.id: n for n in canonical_nodes()}
    graph.graph = nx.MultiDiGraph()
    graph.graph.add_nodes_from(graph.nodes)
    for edge in canonical_edges():
        graph.graph.add_edge(
            edge.source_id,
            edge.target_id,
            key=edge.relation.value,
            hard_prerequisite=edge.hard_prerequisite,
        )
    graph.error_aliases = {
        alias.strip().casefold(): n.id
        for n in graph.nodes.values()
        if n.kind == NodeKind.ERROR
        for alias in [n.id, *n.aliases]
    }
    return graph


class Store:
    def __init__(self, draft, changes, prior, task):
        self.draft, self.changes, self.prior, self.spec = draft, changes, prior, task
        self.branches = {}
        self.report = None

    def report_for_request(self, request):
        return self.report

    def prepare(self, *args, **kwargs):
        return self.draft, self.changes, self.prior.draft if self.prior else None, self.prior

    def task(self, task_id):
        return self.spec

    def branch(self, job):
        return self.branches.get(job)

    def save_branch(self, result):
        self.branches[result.job_id] = result
        return result

    def save_report(self, report, prior):
        self.report = report
        return report


class Bench:
    def __init__(self):
        self.settings = Settings()
        assert self.settings.model_provider == "n5k"
        self.provider = configured_responses_provider(self.settings)
        assert self.provider is not None and self.provider.provider_name == "n5k"
        self.counter = TokenCounter()  # honest byte upper bound, never a DeepSeek tokenizer
        self.analyzer = GrammarAnalyzer(canonical_graph())
        self.requests = 0
        self.used = 0
        self.reserved = 0
        self.exhausted = False
        self.missing_http_usage = 0
        self.consecutive_missing_jobs = 0

        async def reserve(request):
            data = json.loads(request.content)
            assert data["model"] == self.settings.n5k_model
            ceiling = len(request.content) + data["max_completion_tokens"] + 256
            if self.requests >= 350 or self.used + self.reserved + ceiling > 1_200_000:
                self.exhausted = True
                raise DomainError("experiment_budget_exhausted", "Local experiment ceiling", 429)
            self.requests += 1
            self.reserved += ceiling
            request.extensions["experiment_reservation"] = ceiling
            print(
                json.dumps(
                    {
                        "event": "http_started",
                        "request": self.requests,
                        "body_bytes": len(request.content),
                    }
                ),
                flush=True,
            )

        async def settle(response):
            await response.aread()
            reservation = response.request.extensions.pop("experiment_reservation", 0)
            self.reserved -= reservation
            try:
                u = response.json()["usage"]
                total = u["prompt_tokens"] + u["completion_tokens"]
            except (ValueError, KeyError, TypeError):
                self.used += reservation
                self.missing_http_usage += 1
            else:
                self.used += total

        self.provider.client._client.event_hooks["request"].append(reserve)
        self.provider.client._client.event_hooks["response"].append(settle)

    async def diagnose(self, case, arm, draft, changes, prior, task):
        key = f"{case}-{arm}"
        path = OUT / f"{key}.json"
        if path.exists():
            saved = load(path.name)
            return saved["record"], DiagnosisReport.model_validate(saved["report"])
        traces = []
        print(json.dumps({"event": "diagnosis_started", "case": case, "arm": arm}), flush=True)
        started = perf_counter()

        async def heartbeat():
            while True:
                await asyncio.sleep(10)
                print(
                    json.dumps(
                        {
                            "event": "waiting",
                            "case": case,
                            "arm": arm,
                            "elapsed_seconds": round(perf_counter() - started, 1),
                        }
                    ),
                    flush=True,
                )

        pulse = asyncio.create_task(heartbeat())
        store = Store(
            draft.model_copy(deep=True),
            changes.model_copy(deep=True),
            prior.model_copy(deep=True) if prior else None,
            task,
        )
        try:
            report = await asyncio.wait_for(
                DiagnosisWorkflow(
                    store,
                    self.provider,
                    self.analyzer,
                    counter=self.counter,
                    recorder=traces.append,
                    grammar_only=True,
                ).run(uuid4(), draft.id, draft.student_id, force_full_review=arm == "full"),
                timeout=self.settings.n5k_timeout_seconds * 2 + 15,
            )
        finally:
            pulse.cancel()
            await asyncio.gather(pulse, return_exceptions=True)
        assert len(report.results) == 1 and report.results[0].kind == "grammar"
        branch = report.results[0]
        assert all(validate_anchor(report.draft, a) for f in report.findings for a in f.anchors)
        known = all(
            t.get("input_tokens") is not None and t.get("output_tokens") is not None for t in traces
        )
        tokens = sum(t["input_tokens"] + t["output_tokens"] for t in traces) if known else None
        selected = set(branch.analyzed_sentence_ids)
        record = {
            "case_id": case,
            "arm": arm,
            "request_id": str(report.request_id),
            "status": report.status,
            "elapsed_ms": branch.worker_elapsed_ms,
            "traces": traces,
            "model_calls": len(traces),
            "total_tokens": tokens,
            "tokens_known_sum": sum(
                (t.get("input_tokens") or 0) + (t.get("output_tokens") or 0) for t in traces
            ),
            "grammar_selected_words": sum(
                len(s.text.split()) for s in draft.sentences if s.id in selected
            ),
            "branches": {"grammar": {"status": branch.status, "error": branch.error_code}},
        }
        save(f"report-{report.request_id}.json", report.model_dump(mode="json"))
        save(path.name, {"record": record, "report": report.model_dump(mode="json")})
        with (OUT / "diagnosis-raw.jsonl").open("a") as file:
            file.write(json.dumps(record) + "\n")
        print(
            json.dumps(
                {
                    k: record[k]
                    for k in (
                        "case_id",
                        "arm",
                        "elapsed_ms",
                        "model_calls",
                        "total_tokens",
                        "branches",
                    )
                }
            ),
            flush=True,
        )
        if self.exhausted:
            raise RuntimeError("Local experiment budget reached; attempts preserved")
        if traces and not any(t.get("input_tokens") is not None for t in traces):
            self.consecutive_missing_jobs += 1
        else:
            self.consecutive_missing_jobs = 0
        if self.consecutive_missing_jobs >= 4:
            raise RuntimeError(
                "Four consecutive jobs had no model response/usage; stopped, attempts preserved"
            )
        if any(t.get("error_code") == "model_configuration_invalid" for t in traces):
            raise RuntimeError("Server configuration failed; stopped without later requests")
        return record, report


def prepare():
    cohort = load("cohort.json")
    manifest = load("source-manifest.json")
    source = Path(manifest["source_path"])
    assert sha(source.read_bytes()) == manifest["corpus_sha256"]
    ids = {v["public_essay_id"] for group in cohort for v in group["versions"]}
    rows = {r["public_essay_id"]: r for r in read_rows(source) if r["public_essay_id"] in ids}
    prompts = {
        r["public_prompt_id"]: r
        for r in read_rows(source.parent / "en-writeandimprove2024-prompts-info.tsv")
    }
    assert len(rows) == 60 and len({g["public_user_id"] for g in cohort}) == 20
    selected = []
    for group in cohort:
        triple = [rows[v["public_essay_id"]] for v in group["versions"]]
        assert [int(r["essay_version_num"]) for r in triple] == [1, 2, 3]
        assert len({r["user_prompt"] for r in triple}) == 1
        assert all(
            sha(r["text"]) == v["text_sha256"]
            for r, v in zip(triple, group["versions"], strict=True)
        )
        selected.append((group, triple, prompts[group["public_prompt_id"]]))
    return selected


def render(pairs):
    measures = [
        {
            "case_id": p["case_id"],
            "transition": p["transition"],
            **{a: analysis.measurement(OUT, p[a]) for a in ("full", "incremental")},
        }
        for p in pairs
    ]
    complete = [p for p in measures if all(p[a]["complete"] for a in ("full", "incremental"))]
    summary = {
        "completed_pairs": len(pairs),
        "expected_pairs": 40,
        "provider": "n5k",
        "model": Settings().n5k_model,
        "analyzer_version": ANALYZER_VERSION,
        "primary_both_complete": analysis.summarize(complete),
        "all_attempted_pairs": analysis.summarize(measures),
        "incomplete_pair_ids": [p["case_id"] for p in measures if p not in complete],
    }
    save("summary.json", summary)
    rows = []
    for p in measures:
        cells = [p["case_id"]]
        for a in ("full", "incremental"):
            v = p[a]
            cells.extend(
                [
                    v["tokens"],
                    f"{v['worker_elapsed_ms'] / 1000:.2f}"
                    if v["worker_elapsed_ms"] is not None
                    else "缺失",
                    v["selected_sentences"],
                    v["complete"],
                    v["error"] or "",
                ]
            )
        rows.append("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in cells) + "</tr>")
    (OUT / "report.html").write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>N5K 语法重检对照</title><style>
body{{font:16px/1.7 system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#172033}}
table{{border-collapse:collapse;font-size:14px}}td,th{{padding:8px;border:1px solid #ddd}}
pre{{white-space:pre-wrap;background:#f5f7fb;padding:20px}}.scroll{{overflow:auto}}</style>
<h1>20 组真实三稿：语法重检</h1><p>两臂均为老师部署的模型与优化后的输入格式，
比较强制全量和优化增量。同一修订共用实际旧报告，V3 共用实际 V2 增量报告。
只运行正式 LangGraph 语法分支，不运行内容、结构、教学或审核。
本地内存存储使用正式快照、路由、规则、规范图谱与证据合并逻辑；SQL 不在计时范围内。</p>
<p>固定最多两组同时进行，每组内两臂顺序交替；p95 对应此实验负载。
两侧使用相同的模型、180 秒单次调用时限和 4096-token 输出上限。</p>
<p>token 来自实际 API 输入和输出用量；每轮汇总全部调用及重试。p95 使用完整语法 worker 耗时，
包括规则、等待、模型、校验和重试，排除共享 diff/路由及持久化。主结果为两臂覆盖均完整的配对；
失败消耗和样本另列。完整覆盖不表示教师确认诊断正确。模型与之前百炼不同，不能跨模型相减归因。</p>
<p>原文及派生结果仅本地私有保留。一次运行的 40 个对照用于看趋势；没有教师准确率和学习效果结论。</p>
<h2>汇总</h2><pre>{html.escape(json.dumps(summary, ensure_ascii=False, indent=2))}</pre>
<h2>逐轮对照</h2><div class="scroll"><table><tr><th>修订</th><th>全量 token</th>
<th>全量秒</th><th>全量句数</th><th>全量覆盖完整</th><th>错误</th>
<th>增量 token</th><th>增量秒</th><th>增量句数</th><th>增量覆盖完整</th><th>错误</th>
</tr>{"".join(rows)}</table></div>
<p><a href="summary.json">汇总</a> · <a href="pairs-real.json">40 轮记录</a> ·
<a href="cohort.json">原始三稿清单</a> · <a href="execution-config.json">固定配置</a></p></html>""")
    return summary


async def run(selected):
    bench = Bench()
    sanity = load("protocol-sanity.json")
    assert sanity["mode_passed"][bench.settings.n5k_output_format], (
        "Selected protocol failed grammar sanity"
    )
    assert all(
        t["requested_model"] == bench.settings.n5k_model
        for r in sanity["results"]
        for t in r["traces"]
    )
    groups = []
    pairs = []
    config = {
        "started_at": datetime.now(UTC).isoformat(),
        "provider": "n5k",
        "model": bench.settings.n5k_model,
        "structured_output_mode": bench.provider.structured_output_mode,
        "endpoint_sha256": sha(bench.settings.n5k_base_url),
        "grammar_only": True,
        "groups": 20,
        "versions": [1, 2, 3],
        "expected_diagnoses": 100,
        "max_requests": 350,
        "token_ceiling": 1_200_000,
        "count_method": "utf8_byte_upper_bound",
        "input_budget": 8000,
        "output_budget": bench.settings.n5k_grammar_output_tokens,
        "concurrent_groups": 2,
        "timeout_seconds": bench.settings.n5k_timeout_seconds,
        "analyzer_version": ANALYZER_VERSION,
        "source_sha256": {
            str(p.relative_to(ROOT)): sha(p.read_bytes())
            for p in sorted((ROOT / "backend/app").rglob("*.py"))
        },
    }
    if (OUT / "execution-config.json").exists():
        old = load("execution-config.json")
        for key in ("provider", "model", "endpoint_sha256", "source_sha256"):
            assert old[key] == config[key]
        raw = [json.loads(x) for x in (OUT / "diagnosis-raw.jsonl").read_text().splitlines()]
        bench.used = sum(r["tokens_known_sum"] for r in raw)
        bench.requests = sum(r["model_calls"] for r in raw)
    else:
        save("execution-config.json", config)
    group_limit = asyncio.Semaphore(2)

    async def process_group(item):
        index, (entry, texts, prompt) = item
        async with group_limit:
            case = entry["case_id"]
            student = uuid5(NAMESPACE_URL, "wi-student:" + case)
            taskid = uuid5(NAMESPACE_URL, "wi-task:" + case)
            task = TaskSpec(id=taskid, prompt=prompt["prompt"], genre=prompt["genre"], grade=9)
            draft, changes = snapshot(
                draft_id=uuid5(taskid, "V1"),
                student_id=student,
                task_id=taskid,
                version=1,
                text=texts[0]["text"],
            )
            rec, prior = await bench.diagnose(case + ".V1", "prior", draft, changes, None, task)
            group = {"case_id": case, "initial": rec, "transitions": []}
            groups.append(group)
            groups.sort(key=lambda g: g["case_id"])
            for old_version in (1, 2):
                new_version = old_version + 1
                draft, changes = snapshot(
                    draft_id=uuid5(taskid, f"V{new_version}"),
                    student_id=student,
                    task_id=taskid,
                    version=new_version,
                    text=texts[new_version - 1]["text"],
                    previous=prior.draft,
                )
                pair = {
                    "case_id": f"{case}:{old_version}→{new_version}",
                    "transition": f"{old_version}→{new_version}",
                    "shared_prior_report_id": str(prior.id),
                    "old_text_sha256": sha(prior.draft.original_text),
                    "new_text_sha256": sha(draft.original_text),
                }
                order = (
                    ["full", "incremental"]
                    if (index + old_version) % 2
                    else ["incremental", "full"]
                )
                pair["arm_order"] = order
                for arm in order:
                    record, report = await bench.diagnose(
                        f"{case}.V{new_version}", arm, draft, changes, prior, task
                    )
                    pair[arm] = record
                    if arm == "incremental":
                        next_prior = report
                prior = next_prior
                pairs.append(pair)
                pairs.sort(key=lambda p: p["case_id"])
                group["transitions"].append(pair)
                save("pairs-real.json", pairs)
                save("groups-real.json", groups)
                render(pairs)
                print(
                    json.dumps(
                        {
                            "groups_completed": sum(len(g["transitions"]) == 2 for g in groups),
                            "pairs": len(pairs),
                            "known_budget_tokens": bench.used,
                        }
                    ),
                    flush=True,
                )

    try:
        await asyncio.gather(*(process_group(item) for item in enumerate(selected)))
    finally:
        save(
            "execution-final.json",
            {
                "finished_at": datetime.now(UTC).isoformat(),
                "http_requests": bench.requests,
                "budget_debited": bench.used,
                "missing_http_usage": bench.missing_http_usage,
            },
        )
        await bench.provider.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    selected = prepare()
    if args.run:
        asyncio.run(run(selected))
    else:
        print(
            json.dumps(
                {
                    "groups": len(selected),
                    "real_drafts": 60,
                    "paired_revisions": 40,
                    "model_calls": 0,
                }
            )
        )
