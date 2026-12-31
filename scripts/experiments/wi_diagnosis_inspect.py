"""Render a private, self-contained per-essay review sheet from a completed run."""

from html import escape as esc

from wi_diagnosis_bench import OUT, PUBLIC, digest, ids_for, load, path, verified_file
from wi_diagnosis_score import evaluate


def edits(block):
    result = {}
    for line in block.splitlines()[1:]:
        pos, kind, fix, *_ = line[2:].split("|||")
        a, b = map(int, pos.split())
        if a >= 0:
            result[a, b, fix] = kind
    return result


def pct(v):
    return "—" if v is None else f"{v:.1%}"


def render(args):
    name = args.run + "-" + args.group + ("-first" + str(args.limit) if args.limit else "")
    score = load(PUBLIC / (name + ".json"))
    judge_name = name if not args.limit else args.run + "-" + args.group
    judge_name += "-" + args.judge_provider + ("-first" + str(args.limit) if args.limit else "")
    review = PUBLIC / (judge_name + ".json")
    ids = ids_for(args.group, args.limit)
    if score["predictions"] != digest([digest(load(path(args.run, i))) for i in ids]):
        raise ValueError("stale scores")
    judged = {}
    if review.exists():
        meta = load(review)
        records = load(OUT / "judges" / digest(meta["config"]) / (judge_name + ".json"))
        if digest(records) != meta["records_sha256"]:
            raise ValueError("stale judge summary")
        judged = {r["report"]: r for r in records}
    inputs = verified_file("inputs")
    gold = verified_file("gold")
    parts = [
        """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>作文诊断逐篇复核</title><style>
body{max-width:960px;margin:3rem auto;padding:0 1rem;color:#163440;background:#f5f7f7;
font:16px/1.7 system-ui;overflow-wrap:anywhere}h1,h3{color:#115d57}small{color:#46616b}
details{background:white;border:1px solid #dbe3e5;border-radius:9px;margin:12px 0;padding:16px}
summary{cursor:pointer;font-weight:650}article{white-space:pre-wrap;font-family:Georgia,serif}
td,th{padding:6px 12px;text-align:left;border-bottom:1px solid #dbe3e5}table{width:100%}
blockquote{margin:10px 0;padding-left:12px;border-left:3px solid #6caea5}
</style><h1>作文诊断逐篇复核</h1>""",
        f"<p>{esc(name)} · {len(ids)} 篇 · 仅限本地研究</p>",
    ]
    m = score["m2"]
    parts.append(
        f"<h2>精确率 {pct(m['precision'])}　召回率 {pct(m['recall'])}　F₀.₅ {pct(m['f05'])}</h2>"
    )
    parts.append(
        "<p>按 M2 位置和修改严格匹配。未匹配项可能有其他合理改法。"
        "深层问题由模型独立提出，需结合题目复核。</p>"
    )
    for index, i in enumerate(ids, 1):
        c = inputs[i]
        d = load(path(args.run, i))
        g = gold[i]
        tokens = g["tokens"]
        row, h, r = evaluate(c["text"], g, d)
        pred = edits(h)
        ref = edits(r)
        hit, n, t = row["m2"]
        parts.append(
            f"<details><summary>{index:02}　{esc(c['genre'])} · {row['words']} 词"
            f"　命中 {hit} / {t}　建议 {n}</summary>"
        )
        parts.append(
            f"<small>{esc(i)} · {esc(str(d['branches']))}</small>"
            f"<h3>题目</h3><p>{esc(c['prompt'])}</p><article>{esc(c['text'])}</article>"
        )
        parts.append(
            "<h3>语法修改</h3><table><tr><th>结果</th><th>原文词位</th><th>原文</th><th>修改</th><th>参考类型</th></tr>"
        )
        for e in sorted(pred.keys() | ref.keys()):
            a, b, fix = e
            status = "命中" if e in pred and e in ref else ("仅系统" if e in pred else "仅参考")
            old = " ".join(tokens[a:b]) or "插入"
            parts.append(
                f"<tr><td>{status}</td><td>{a}–{b}</td><td>{esc(old)}</td>"
                f"<td>{esc(fix or '删除')}</td><td>{esc(ref.get(e, ''))}</td></tr>"
            )
        parts.append("</table>")
        j = judged.get(digest(d))
        if j and "results" in j:
            matched = {a["match"] for a in j["results"] if a["gate"] == "pass"}
            parts.append("<h3>评审模型先独立列出的重点问题</h3>")
            for k, x in enumerate(j["inventory"]["issues"]):
                label = "匹配并通过" if k in matched else "未匹配或未通过"
                quotes = " / ".join(x["prompt_quotes"] + x["essay_quotes"])
                parts.append(
                    f"<p>#{k} · {x['dimension']} · {label} · {esc(x['issue'])}</p>"
                    f"<blockquote>{esc(quotes)}</blockquote>{esc(x['reason'])}"
                )
            parts.append(f"<h3>系统诊断与评审 · {len(j['results'])} 条</h3>")
            for a in j["results"]:
                f = j["findings"][a["id"]]
                parts.append(
                    f"<p>{a['dimension']} · {a['gate']} · 有效性 {a['validity']}"
                    f" / 具体性 {a['specificity']} / 帮助性 {a['helpfulness']}</p>"
                    f"<blockquote>{esc(f['explanation'])}</blockquote>{esc(a['reason'])}"
                )
        elif review.exists():
            parts.append("<p>本篇评审不可用。</p>")
        parts.append("</details>")
    target = OUT / (name + ".html")
    target.write_text("\n".join(parts) + "</html>")
    print(target)
