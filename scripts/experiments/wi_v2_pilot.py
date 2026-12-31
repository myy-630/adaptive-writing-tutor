"""Private W&I v2 pilot: exercise production alignment and capture routing before execution.

No provider, model, database, or network is used. This is NOT a diagnosis/latency benchmark.
Corpus and derived results stay in a git-ignored directory; source texts are not exported.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import html
import json
import random
from collections import Counter, defaultdict
from datetime import UTC, datetime
from difflib import SequenceMatcher
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from uuid import NAMESPACE_URL, uuid5

from app.tutor.alignment import snapshot
from app.tutor.diagnosis_graph import DiagnosisWorkflow
from app.tutor.diagnostics import payload
from app.tutor.model_gateway import TokenCounter
from app.tutor.schemas import DiagnosisReport, DiagnosisResult, DiagnosticKind, TaskSpec
from langgraph.graph import StateGraph

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261123
DEFAULT_SOURCE = ROOT / "data/raw/write_improve_2024/whole-corpus"
DEFAULT_OUT = ROOT / "data/processed/wi-v2-pilot-2026-11-23"
QUOTAS = {"light": 10, "medium": 6, "heavy": 4}
LABELS = {"light": "轻微", "medium": "中等", "heavy": "较大"}


def sha(value: str | bytes) -> str:
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def identity(value: str):
    return uuid5(NAMESPACE_URL, f"wi-v2-private-pilot:{value}")


def save(out: Path, name: str, value):
    (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def read_rows(path: Path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def candidates(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["user_prompt"]].append(row)
    eligible, split_groups = [], Counter()
    for values in groups.values():
        splits = {row["split"] for row in values} - {"NA", ""}
        if len(splits) != 1:
            raise ValueError("A revision sequence does not have exactly one official split")
        split = next(iter(splits))
        split_groups[split] += 1
        if split != "dev":
            continue
        values.sort(key=lambda row: int(row["essay_version_num"]))
        versions = [int(row["essay_version_num"]) for row in values]
        if len(set(versions)) != len(versions):
            raise ValueError("Duplicate version within a sequence")
        if len({row["public_user_id"] for row in values}) != 1:
            raise ValueError("Multiple learners in one sequence")
        for old, new in zip(values, values[1:], strict=False):
            if int(new["essay_version_num"]) != int(old["essay_version_num"]) + 1:
                continue
            if old["text"] == new["text"]:
                continue
            match = SequenceMatcher(None, old["text"].split(), new["text"].split(), autojunk=False)
            difference = 1 - match.ratio()
            band = "light" if difference <= 0.05 else "medium" if difference <= 0.15 else "heavy"
            eligible.append({"old": old, "new": new, "band": band, "word_difference": difference})
    return eligible, split_groups


def select(eligible):
    rng = random.Random(SEED)
    bins = {band: [value for value in eligible if value["band"] == band] for band in QUOTAS}
    for values in bins.values():
        rng.shuffle(values)
    chosen, learners, sequences = [], set(), set()
    # Allocate the scarcest, largest edits first. Never select a learner twice.
    for band in ("heavy", "medium", "light"):
        count = 0
        for value in bins[band]:
            old = value["old"]
            if old["public_user_id"] in learners or old["user_prompt"] in sequences:
                continue
            chosen.append(value)
            learners.add(old["public_user_id"])
            sequences.add(old["user_prompt"])
            count += 1
            if count == QUOTAS[band]:
                break
        if count != QUOTAS[band]:
            raise ValueError(f"Insufficient distinct learners in {band}")
    return sorted(
        chosen, key=lambda value: (list(QUOTAS).index(value["band"]), value["word_difference"])
    )


class RouteCaptured(Exception):
    def __init__(self, tasks):
        super().__init__("Stopped before graph execution; no diagnostic worker or model ran")
        self.tasks = tasks


class RoutingStore:
    """In-memory routing inputs, not fabricated diagnostic observations.

    A complete empty prior report is an explicit ideal-reuse control. For full_review=True,
    the production route rechecks every block regardless of prior findings or completion.
    """

    def __init__(self, old, current, changes, task):
        self.old, self.current, self.changes, self.task_spec = old, current, changes, task
        self.prior = DiagnosisReport(
            request_id=identity(f"prior:{old.id}"),
            draft=old,
            changes=changes.model_copy(update={"full_review": True}),
            selected_jobs=[],
            results=[
                DiagnosisResult(
                    job_id=f"prior:{old.id}:{kind}",
                    kind=kind,
                    draft_id=old.id,
                    draft_version=old.version,
                    analyzed_block_ids=[block.id for block in old.blocks],
                    status="complete",
                )
                for kind in DiagnosticKind
            ],
            findings=[],
            status="complete",
        )

    def report_for_request(self, request_id):
        return None

    def prepare(self, *args, **kwargs):
        return self.current, self.changes, self.old, self.prior

    def task(self, task_id):
        return self.task_spec


async def capture_route(store, arm):
    # Capture the production routing callback once it has built actual DiagnosisTask objects.
    # No replacement diagnostic results are returned, and the graph never executes workers.
    def stop(self, source, path, *args, **kwargs):
        if source != "route":
            raise ValueError("Unexpected routing boundary")
        sends = path({"results": []})
        if sends == "merge":
            raise RouteCaptured([])
        if not isinstance(sends, list):
            raise ValueError(f"Expected parallel dispatch, got {type(sends).__name__}: {sends!r}")
        from app.tutor.schemas import DiagnosisTask

        raise RouteCaptured([DiagnosisTask.model_validate(send.arg["task"]) for send in sends])

    workflow = DiagnosisWorkflow(store, provider=None, analyzer=None)
    with patch.object(StateGraph, "add_conditional_edges", stop):
        try:
            await workflow.run(
                identity(f"request:{store.current.id}:{arm}"),
                store.current.id,
                store.current.student_id,
                force_full_review=arm == "full",
            )
        except RouteCaptured as captured:
            return captured.tasks
    raise AssertionError("Did not capture the production routing boundary")


def route_evidence(tasks, counter):
    values = []
    for task in tasks:
        scoped = "\n\n".join(
            block.text for block in task.draft.blocks if block.id in task.analyzed_block_ids
        )
        data = payload(task, [])
        values.append(
            {
                "kind": task.kind.value,
                "full_review": task.full_review,
                "final_review": task.final_review,
                "analyzed_block_ids": task.analyzed_block_ids,
                "scope_characters": len(scoped),
                "scope_text_tokens_offline": counter.count(scoped),
                "payload_sha256_empty_prior_control": sha(json.dumps(data, sort_keys=True)),
            }
        )
    return values


def render(out, summary, records):
    rows = []
    for value in records:
        control = value["rstrip_control"]
        raw_state = "无有效分块" if value["invalid_raw_snapshot"] else "全量"
        rows.append(
            "<tr>"
            f"<td>{html.escape(value['case_id'])}</td>"
            f"<td>{LABELS[value['edit_band']]}</td>"
            f"<td>{value['old_version']} → {value['new_version']}</td>"
            f"<td>{value['old_words']} → {value['new_words']}</td>"
            f"<td>{value['word_difference_fraction']:.2%}</td>"
            f"<td>{value['old_block_count']} → {value['new_block_count']}</td>"
            f"<td>{raw_state}</td>"
            f"<td>{control['old_block_count']} → {control['new_block_count']}</td>"
            f"<td>{control['changes']['ratio']:.0%}</td><td>全量</td>"
            "<td>3 / 3</td><td>100% / 100%</td></tr>"
        )
    document = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>W&amp;I v2 · 20 组修订路由检查</title>
<style>body{font:16px/1.65 system-ui,sans-serif;margin:40px auto;max-width:1200px;padding:0 24px;
color:#172033;background:#f7f9fc}h1{font-size:29px}section{background:white;padding:22px;
border:1px solid #dae1eb;border-radius:12px;margin:20px 0}
.cards{display:flex;gap:12px;flex-wrap:wrap}
.card{flex:1;min-width:170px;padding:16px;background:#eef4fc;border-radius:9px}
.card b{display:block;
font-size:27px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px 10px;
border-bottom:1px solid #e1e6ee;text-align:left;white-space:nowrap}.scroll{overflow:auto}
.note{color:#535e71}.warn{background:#fff4de}a{color:#2157b4}code{font-size:13px}</style>
<h1>Write &amp; Improve 2024 v2：20 组真实修订的路由趋势</h1>
<p class="note">本地私有研究结果 · TutorAgent v0.38 现有代码 · 原文与去尾空白对照</p>
<section class="warn"><b>已完成：真实版本配对、生产分块与路由检查。</b>
<p>尚未执行模型诊断。DeepSeek API 专用隐私政策第七章允许在无另行书面约定时使用输入和输出训练。
本页没有实测 API token、诊断耗时、问题一致率或准确率。</p></section>
<div class="cards"><div class="card"><b>INVALID / 20</b>原文至少一版被解析成 0 块</div>
<div class="card"><b>20 / 20</b>去尾空白后触发全量</div>
<div class="card"><b>0 / 20</b>对照中进入局部增量</div>
<div class="card"><b>0</b>外部模型调用</div></div>
<section><h2>先暴露了分块缺陷，再看到全量回退</h2>
<p>20 组原文中，有 INVALID 组的至少一版末尾含空白。当前分块正则要求块末尾是非空白字符，
其后立刻是空行或文本终点，因此这些单段文本被解析成 0 块。这是无效快照，不能算成有效增量或节省。</p>
<p>为了单独确认路由趋势，另做仅去掉末尾空白的对照，未改正文、未人工加段落、未改业务代码。
该对照 20 组均可解析成一个块。</p>
<h2>为什么小修改也没有缩小检查范围</h2>
<p>发布文件中的作文没有段落换行。现有代码以空行分段，每篇因此只有一个块。
只要这个块发生变化，块变化比例就是 1 / 1 = 100%，超过全量阈值 30%。
去尾空白的 20 组对照中，增量入口与强制全量入口都派发 grammar、content、structure 三个任务，
正文范围和空历史对照的载荷哈希相同。</p>
<p>这是路由层证据：当前组合无法展示“只重检局部”的工作量收益。实际 token 与延迟仍需模型实测；
两次全量运行之间的波动不能归因于增量机制。</p></section>
<section><h2>20 组逐项记录</h2><div class="scroll"><table><thead><tr>
<th>组</th><th>修改档</th><th>真实版本</th><th>词数</th><th>词级差异</th><th>原文块数</th>
<th>原文状态</th><th>对照块数</th><th>对照块变化比</th><th>对照增量入口</th>
<th>对照全量 / 增量任务</th><th>对照全量 / 增量正文覆盖</th>
</tr></thead><tbody>ROWS</tbody></table></div></section>
<section><h2>抽样和实验边界</h2>
<p>仅从官方 dev 集的真实相邻版本中抽样，中间版本从同一 user_prompt 的首末版本继承 split。
固定种子 20261123，20 位不同学习者；轻微修改 10 组、中等 6 组、较大 4 组。
这属于分层诊断样本，不能把 20 组比例当作真实线上流量比例。</p>
<p>词级差异 = 1 − SequenceMatcher 对齐相似度，按空白分词；轻微 ≤ 5%，中等 ≤ 15%，较大 &gt; 15%。
块变化比是生产代码的独立指标，不等同于词级差异。</p>
<p>路由探针使用完成且无问题的上一版报告作为理想复用控制；这不是实测诊断，也不是人工标注。
去尾空白对照的 changes.full_review 均为 true，旧问题的数量或状态不会改变全量检查范围。
未将 CEFR 换算成年级，接口必填年级 9 仅是工程夹具，题目未标记为教师审核。</p>
<p>原文结果与去尾空白对照分别保存；未修改业务代码、阈值或分块算法。未把数据加入 RAG。
本页和机器结果保存在 git 忽略目录，公开使用须按数据集条款处理。</p></section>
<section><h2>复核材料</h2><p><a href="summary.json">汇总 JSON</a> ·
<a href="pairs.json">20 组与路由证据</a> · <a href="manifest.json">来源及代码校验</a></p>
<p><a href="https://researchdatasets.cambridge.org/datasets/write-and-improve-corpus-2024"
>数据集与使用条件</a> ·
<a href="https://cdn.deepseek.com/policies/zh-CN/deepseek-open-platform-privacy-policy.html"
>DeepSeek API 专用隐私政策</a></p>
</section></html>""".replace("ROWS", "\n".join(rows)).replace(
        "INVALID", str(summary["raw_pairs_with_invalid_empty_snapshot"])
    )
    (out / "report.html").write_text(document)


async def run(args):
    out = args.out.resolve()
    private_root = (ROOT / "data/processed").resolve()
    if not out.is_relative_to(private_root):
        raise ValueError("Derived results must stay within git-ignored data/processed")
    if out.exists():
        raise ValueError("Output already exists; preserve the previous run")
    corpus = args.source / "en-writeandimprove2024-corpus.tsv"
    prompts_path = args.source / "en-writeandimprove2024-prompts-info.tsv"
    rows = read_rows(corpus)
    prompts = {row["public_prompt_id"]: row for row in read_rows(prompts_path)}
    eligible, splits = candidates(rows)
    selected = select(eligible)
    counter = TokenCounter(ROOT / "data/raw/v038-first-pass/generation-tokenizer.json")
    records = []
    started = datetime.now(UTC).isoformat()
    for index, pair in enumerate(selected, start=1):
        old, new = pair["old"], pair["new"]
        user_id, task_id = identity(old["public_user_id"]), identity(old["user_prompt"])
        before, _ = snapshot(
            draft_id=identity(old["public_essay_id"]),
            student_id=user_id,
            task_id=task_id,
            version=int(old["essay_version_num"]),
            text=old["text"],
        )
        start = perf_counter()
        current, changes = snapshot(
            draft_id=identity(new["public_essay_id"]),
            student_id=user_id,
            task_id=task_id,
            version=int(new["essay_version_num"]),
            text=new["text"],
            previous=before,
        )
        alignment_ms = (perf_counter() - start) * 1000
        prompt = prompts[old["public_prompt_id"]]
        spec = TaskSpec(
            id=task_id,
            prompt=prompt["prompt"],
            genre=prompt["genre"] or "unspecified",
            grade=9,
            teacher_reviewed=False,
        )
        store = RoutingStore(before, current, changes, spec)
        full = route_evidence(await capture_route(store, "full"), counter)
        incremental = route_evidence(await capture_route(store, "incremental"), counter)
        trimmed_before, _ = snapshot(
            draft_id=before.id,
            student_id=user_id,
            task_id=task_id,
            version=before.version,
            text=old["text"].rstrip(),
        )
        trimmed_current, trimmed_changes = snapshot(
            draft_id=current.id,
            student_id=user_id,
            task_id=task_id,
            version=current.version,
            text=new["text"].rstrip(),
            previous=trimmed_before,
        )
        trimmed_store = RoutingStore(trimmed_before, trimmed_current, trimmed_changes, spec)
        control_full = route_evidence(await capture_route(trimmed_store, "full"), counter)
        control_incremental = route_evidence(
            await capture_route(trimmed_store, "incremental"), counter
        )
        if control_full != control_incremental:
            raise AssertionError("Unexpected difference between control routes")
        if (
            not trimmed_changes.full_review
            or len(trimmed_before.blocks) != 1
            or len(trimmed_current.blocks) != 1
            or len(control_full) != 3
        ):
            raise AssertionError("Unexpected control evidence; inspect before rendering report")
        record = {
            "case_id": f"WI-{index:02d}",
            "split": "dev",
            "edit_band": pair["band"],
            "public_user_id": old["public_user_id"],
            "user_prompt": old["user_prompt"],
            "old_public_essay_id": old["public_essay_id"],
            "new_public_essay_id": new["public_essay_id"],
            "old_version": int(old["essay_version_num"]),
            "new_version": int(new["essay_version_num"]),
            "old_created_timestamp": old["created_timestamp"],
            "new_created_timestamp": new["created_timestamp"],
            "old_text_sha256": sha(old["text"]),
            "new_text_sha256": sha(new["text"]),
            "old_words": len(old["text"].split()),
            "new_words": len(new["text"].split()),
            "word_difference_fraction": pair["word_difference"],
            "old_block_count": len(before.blocks),
            "new_block_count": len(current.blocks),
            "old_trailing_whitespace_characters": len(old["text"]) - len(old["text"].rstrip()),
            "new_trailing_whitespace_characters": len(new["text"]) - len(new["text"].rstrip()),
            "invalid_raw_snapshot": not before.blocks or not current.blocks,
            "changes": changes.model_dump(mode="json"),
            "alignment_ms": alignment_ms,
            "routes": {"full": full, "incremental": incremental},
            "rstrip_control": {
                "old_block_count": len(trimmed_before.blocks),
                "new_block_count": len(trimmed_current.blocks),
                "changes": trimmed_changes.model_dump(mode="json"),
                "routes": {"full": control_full, "incremental": control_incremental},
                "preprocessing": "rstrip only; no new paragraph breaks; production code unchanged",
            },
            "model_calls": 0,
            "actual_api_total_tokens": None,
            "actual_diagnostic_elapsed_ms": None,
            "diagnostic_quality": None,
        }
        records.append(record)
        print(
            json.dumps(
                {
                    key: record[key]
                    for key in (
                        "case_id",
                        "edit_band",
                        "word_difference_fraction",
                        "old_words",
                        "new_words",
                    )
                }
            ),
            flush=True,
        )
    code_paths = sorted((ROOT / "backend/app").rglob("*.py"))
    manifest = {
        "started_at": started,
        "finished_at": datetime.now(UTC).isoformat(),
        "source": str(corpus),
        "source_sha256": sha(corpus.read_bytes()),
        "prompts_sha256": sha(prompts_path.read_bytes()),
        "source_rows": len(rows),
        "rows_with_newline": sum("\n" in row["text"] or "\r" in row["text"] for row in rows),
        "rows_with_trailing_whitespace": sum(
            bool(row["text"]) and row["text"][-1].isspace() for row in rows
        ),
        "official_sequence_counts": dict(splits),
        "eligible_dev_changed_adjacent_pairs": len(eligible),
        "candidate_edit_bands": dict(Counter(pair["band"] for pair in eligible)),
        "seed": SEED,
        "requested_band_counts": QUOTAS,
        "sampling": "dev; adjacent distinct versions; stratified; 20 unique public_user_id",
        "prior_report": "ideal-reuse routing fixture: complete empty branches, NOT a diagnosis",
        "model_calls": 0,
        "provider_constructed": False,
        "network_requests": 0,
        "production_code_modified": False,
        "backend_source_tree_sha256": sha("".join(path.read_text() for path in code_paths)),
        "script_sha256": sha(Path(__file__).read_bytes()),
        "tokenizer_sha256": sha(
            (ROOT / "data/raw/v038-first-pass/generation-tokenizer.json").read_bytes()
        ),
        "license": "private noncommercial research; do not redistribute corpus or derived results",
        "model_benchmark_blocker": (
            "DeepSeek API privacy policy section 7.2 permits training unless otherwise agreed "
            "in writing; no OpenAI key or local LLM configured"
        ),
        "api_privacy_policy": {
            "url": "https://cdn.deepseek.com/policies/zh-CN/deepseek-open-platform-privacy-policy.html",
            "effective_date": "2026-11-11",
            "section": "7.2",
            "checked_at": started,
        },
    }
    summary = {
        "stage": "alignment_and_routing_only",
        "model_benchmark_status": "awaiting_compliant_provider",
        "pairs": len(records),
        "unique_learners": len({row["public_user_id"] for row in records}),
        "edit_bands": dict(Counter(row["edit_band"] for row in records)),
        "raw_pairs_with_invalid_empty_snapshot": sum(
            row["invalid_raw_snapshot"] for row in records
        ),
        "raw_pairs_with_both_snapshots_valid": sum(
            not row["invalid_raw_snapshot"] for row in records
        ),
        "rstrip_control_full_review_fallbacks": sum(
            row["rstrip_control"]["changes"]["full_review"] for row in records
        ),
        "rstrip_control_local_incremental_routes": sum(
            not row["rstrip_control"]["changes"]["full_review"] for row in records
        ),
        "rstrip_control_full_vs_incremental_payloads_identical": all(
            row["rstrip_control"]["routes"]["full"]
            == row["rstrip_control"]["routes"]["incremental"]
            for row in records
        ),
        "all_branches_cover_entire_current_draft": all(
            len(branch["analyzed_block_ids"]) == row["rstrip_control"]["new_block_count"]
            for row in records
            for arm in row["rstrip_control"]["routes"].values()
            for branch in arm
        ),
        "model_calls": 0,
        "actual_api_tokens": None,
        "actual_diagnostic_latency": None,
        "quality": None,
        "interpretation": (
            "Trailing whitespace causes empty raw snapshots. After explicit rstrip control, "
            "no local scope reduction under current paragraph routing; model savings unmeasured"
        ),
    }
    out.mkdir(parents=True)
    save(out, "pairs.json", records)
    save(out, "manifest.json", manifest)
    save(out, "summary.json", summary)
    render(out, summary, records)
    print(json.dumps({"summary": summary, "report": str(out / "report.html")}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    asyncio.run(run(parser.parse_args()))
