"""Compare an offline specialist to saved Qwen outputs using identical source coordinates."""

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/processed/gector-local-20261202"
# The isolated inference environment also runs this file directly.
if str(ROOT / "backend") not in sys.path:
    sys.path.append(str(ROOT / "backend"))


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def cases():
    from long_diagnosis_audit import OUT, authored, library_controls

    return (
        [c for c in read(OUT / "cohort.json") if c["split"] == "holdout"]
        + read(OUT / "blind20.json")
        + library_controls()
        + authored()
    )


def sentences(case):
    from app.tutor.alignment import snapshot

    key = uuid5(NAMESPACE_URL, "long-diagnosis:" + case["id"])
    draft, _ = snapshot(
        draft_id=uuid5(key, "draft"),
        task_id=key,
        student_id=uuid5(key, "learner"),
        version=1,
        text=case["text"],
    )
    return draft.sentences


def identifier(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prepare():
    from app.tutor.grammar_proofread import TOKEN

    inputs = {identifier(s.text): TOKEN.findall(s.text) for c in cases() for s in sentences(c)}
    write(CACHE / "inputs.json", inputs)
    print("unique sentences", len(inputs))


def detokenize(source, original, revised):
    from app.tutor.grammar_specialist_score import detokenize as restore_whitespace

    return restore_whitespace(source, original, revised)


def load_specialist():
    from app.tutor.grammar_specialist_engine import load_specialist as load_checkpoint

    return load_checkpoint(CACHE / "model")


def predict(profile, output_dir=CACHE):
    from contextlib import redirect_stdout

    import torch
    from app.tutor.grammar_specialist_engine import chunks
    from gector import predict as run_model

    suffix = "-author" if profile == "author" else ""
    keep, threshold = (0.3, 0.6) if profile == "author" else (0.0, 0.0)
    model, tokenizer, encode, decode = load_specialist()
    cfg = model.config
    inputs = read(output_dir / "inputs.json")
    examples = ["This is a correct sentence .", "She have two books ."]
    with torch.inference_mode():
        checks = run_model(model, tokenizer, examples, encode, decode, batch_size=2)
    print("sanity", checks, flush=True)
    assert checks[0] == examples[0] and checks[1] != examples[1]
    outputs = {}
    count = 0
    keys = list(inputs)
    split_sentences = 0
    for start in range(0, len(keys), 48):
        batch = keys[start : start + 48]
        blocks = []
        sizes = []
        for key in batch:
            parts = list(chunks(inputs[key], tokenizer, cfg.max_length - 8))
            split_sentences += int(len(parts) > 1)
            sizes.append(len(parts))
            blocks.extend(" ".join(part) for part in parts)
        with open(os.devnull, "w") as quiet, redirect_stdout(quiet), torch.inference_mode():
            predictions = run_model(
                model,
                tokenizer,
                blocks,
                encode,
                decode,
                keep_confidence=keep,
                min_error_prob=threshold,
                n_iteration=5,
                batch_size=8,
            )
        assert len(predictions) == len(blocks)
        i = 0
        for key, n in zip(batch, sizes, strict=True):
            outputs[key] = " ".join(predictions[i : i + n]).split()
            i += n
        count += len(blocks)
        print(f"{len(outputs)}/{len(keys)} sentences", flush=True)
    write(output_dir / f"outputs{suffix}.json", outputs)
    write(
        output_dir / f"inference{suffix}.json",
        dict(sentences=len(keys), chunks=count, split_sentences=split_sentences, sanity=checks),
    )


def proof_sentences(record, count):
    from app.tutor.grammar_proofread import Revision

    revised = []
    for call in record["raw_calls"]:
        if call["actor"] != "grammar":
            continue
        choice = call["choices"][0]
        if choice["finish_reason"] != "stop":
            break
        data = json.loads(choice["text"])
        if "sentences" not in data:
            break
        group = Revision.model_validate(data).sentences
        assert set(group) == {f"s{i}" for i in range(len(group))}
        revised.extend(group[f"s{i}"] for i in range(len(group)))
        if len(revised) == count:
            return revised
    raise ValueError(f"Unreconstructable proof phase: {len(revised)} of {count} sentences")


def control_references(case):
    from app.tutor.grammar_proofread import minimal_edits
    from long_diagnosis_audit import CONTROL
    from long_diagnosis_second_pass_score import effect, references

    if case["id"] == "grammar":
        return {
            effect(case["text"], edit["start"], edit["end"], edit["replacement"]): ("injected",)
            for edit in minimal_edits(case["text"], CONTROL, 0)
        }
    if "gold" in case or case["id"].endswith(("-errors", "-dense", "-mixed")):
        return references(case)
    return {}


def is_function_edit(old, new):
    # Test a narrow, auditable admission rule. Inflected nouns/verbs and lexical rewrites
    # are deliberately outside this group. Allow insertion/deletion within each family.
    old, new = old.strip().casefold(), new.strip().casefold()
    prep = {
        "",
        "in",
        "on",
        "at",
        "by",
        "for",
        "of",
        "to",
        "from",
        "with",
        "about",
        "into",
        "over",
        "under",
        "between",
        "among",
        "through",
        "during",
        "without",
    }
    det = {"", "a", "an", "the", "this", "that", "these", "those"}
    return old != new and ({old, new} <= prep or {old, new} <= det)


def evaluate_case(case, inputs, outputs):
    from app.tutor.grammar_proofread import meaningful_edit, proofreading_edits
    from long_diagnosis_audit import OUT, compact
    from long_diagnosis_score import grammar_patches
    from long_diagnosis_second_pass_score import effect

    real = "gold" in case
    clean = case["id"] == "clean" or case["id"].endswith("-clean")
    group = case["split"] if real else ("clean" if clean else "other_control")
    stage = "strategy-final20" if real else "strategy-controls20"
    path = OUT / stage / (case["id"] + ".json")
    if not path.exists() and not real:
        path = OUT / "strategy-controls18" / path.name
    record = read(path)
    assert record["sha256"] == identifier(case["text"])
    refs = control_references(case)
    original = case["text"]
    spans = sentences(case)
    qwen_revisions = proof_sentences(record, len(spans))
    first, expert = set(), {}
    for sentence, qwen in zip(spans, qwen_revisions, strict=True):
        key = identifier(sentence.text)
        corrected = detokenize(sentence.text, inputs[key], outputs[key])
        assert compact(corrected) == compact(" ".join(outputs[key]))
        for method, text in (("first", qwen), ("expert", corrected)):
            for edit in proofreading_edits(sentence.text, text):
                a = sentence.start + edit["start"]
                b = sentence.start + edit["end"]
                fix = edit["replacement"]
                assert original[a:b] == edit["source"]
                target = effect(original, a, b, fix)
                if target == compact(original):
                    continue
                if method == "first":
                    first.add(target)
                else:
                    expert[target] = dict(
                        case=case["id"],
                        start=a,
                        end=b,
                        source=original[a:b],
                        replacement=fix,
                        original_sentence=sentence.text,
                        lexical=bool(
                            meaningful_edit(sentence, edit)
                            and re.findall(r"\w+", edit["source"].casefold())
                            != re.findall(r"\w+", fix.casefold())
                        ),
                        function_word=is_function_edit(edit["source"], fix),
                        applied_alone=original[sentence.start : a]
                        + fix
                        + original[b : sentence.start + len(sentence.text)],
                    )
    report = {compact(v) for v in grammar_patches(original, record["findings"])} - {
        compact(original)
    }
    specialist = set(expert)
    novel = specialist - first - report
    words = {target for target in novel if expert[target]["lexical"]}
    function_edits = {target for target in words if expert[target]["function_word"]}
    metrics = Counter(essays=1, refs=len(refs))
    lanes = {
        "first": first,
        "report": report,
        "gector": specialist,
        "agreed_first": first & specialist,
        "only_vs_first": specialist - first,
        "only_vs_report": specialist - report,
        "only_vs_both": specialist - first - report,
        "union_first": specialist | first,
        "union_report": specialist | report,
        "new_word_edits": words,
        "new_preps_determiners": function_edits,
    }
    for lane, changes in lanes.items():
        metrics[lane + "_edits"] = len(changes)
        metrics[lane + "_hits"] = len(refs.keys() & changes)
        metrics[lane + "_flagged_essays"] = int(bool(changes))
    details = []
    by_kind = Counter()
    for target, detail in expert.items():
        if target not in first:
            meta = dict(
                group=group,
                matched=target in refs,
                in_report=target in report,
                gold_type=refs[target][0] if target in refs else None,
                **detail,
            )
            details.append(meta)
            if target in refs:
                by_kind[refs[target][0]] += 1
    return (
        group,
        dict(case=case["id"], report_version=record["version"], **metrics),
        details,
        by_kind,
    )


def score(profile):
    suffix = "-author" if profile == "author" else ""
    inputs = read(CACHE / "inputs.json")
    outputs = read(CACHE / f"outputs{suffix}.json")
    assert inputs.keys() == outputs.keys()
    totals = defaultdict(Counter)
    kinds = defaultdict(Counter)
    rows = []
    details = []
    for case in cases():
        group, row, new, by_kind = evaluate_case(case, inputs, outputs)
        totals[group].update({k: v for k, v in row.items() if isinstance(v, int)})
        kinds[group].update(by_kind)
        rows.append(dict(group=group, **row))
        details.extend(new)
    write(CACHE / f"novel{suffix}.json", details)
    # Uniform sample from novel, non-reference-matching real edits, without publishing student text.
    unmatched = [d for d in details if d["group"] in ("holdout", "blind20") and not d["matched"]]
    matched = [d for d in details if d["group"] in ("holdout", "blind20") and d["matched"]]
    samples = []
    for label, stratum, size in [("unmatched", unmatched, 40), ("matched", matched, 12)]:
        selected = random.Random(20261202 + int(label == "matched")).sample(
            stratum, min(size, len(stratum))
        )
        for i, d in enumerate(selected, 1):
            samples.append(dict(sample=label[0] + str(i), **d))
    write(CACHE / f"review-sample{suffix}.json", samples)
    report = ROOT / "reports/experiments/gector-local-20261202"
    write(
        report / f"metrics{suffix}.json",
        dict(
            groups=dict(totals),
            new_hits_by_gold_type=dict(kinds),
            rows=rows,
            inference=read(CACHE / f"inference{suffix}.json"),
        ),
    )
    print(json.dumps(dict(totals), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "predict", "score"])
    parser.add_argument("--profile", choices=["wide", "author"], default="author")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    else:
        {"predict": predict, "score": score}[args.command](args.profile)
