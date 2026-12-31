"""Read one draft from stdin and return scored original-coordinate edits on stdout."""

import hashlib
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from app.tutor.grammar_proofread import TOKEN
from app.tutor.grammar_specialist_engine import chunks, infer_tags, load_specialist
from app.tutor.grammar_specialist_score import collect_edits, identifier, ranked
from app.tutor.learner_word_edits import load_model


def propose(bundle_path, bundle, doc, sentences):
    import torch
    from gector import predict

    root = bundle_path.parent
    if bundle["version"] != 1:
        raise ValueError("Unknown grammar model bundle")
    model, tok, encode, decode = load_specialist(root / bundle["checkpoint"])
    word_path = root / bundle["word_model"]
    if hashlib.sha256(word_path.read_bytes()).hexdigest() != bundle["word_sha256"]:
        raise ValueError("Word model differs from the calibrated bundle")
    words = load_model(word_path)
    inputs = {identifier(s.text): TOKEN.findall(s.text) for s in sentences}
    lattice = infer_tags(inputs, model, tok, encode, decode)
    parts = []
    owners = []
    for k, terms in inputs.items():
        for block in chunks(terms, tok, model.config.max_length - 8):
            owners.append(k)
            parts.append(" ".join(block))
    corrected = {k: [] for k in inputs}
    with redirect_stdout(sys.stderr), torch.inference_mode():
        output = predict(
            model,
            tok,
            parts,
            encode,
            decode,
            keep_confidence=0.3,
            min_error_prob=0.6,
            n_iteration=5,
            batch_size=8,
        )
    for k, revision in zip(owners, output, strict=True):
        corrected[k].extend(revision.split())
    edits = collect_edits(doc, sentences, inputs, lattice, corrected, words)
    ordered = ranked({"edits": edits}, bundle["coefficients"])
    return [
        [e["a"], e["b"], e["source"], e["fix"], e["prob"]]
        for e in ordered
        if e["prob"] >= bundle["cutoff"]
    ]


if __name__ == "__main__":
    request = json.load(sys.stdin)
    sentences = [SimpleNamespace(**s) for s in request["sentences"]]
    if not all(request["text"][s.start : s.end] == s.text for s in sentences):
        raise ValueError("Sentence alignment mismatch")
    path = Path(sys.argv[1])
    bundle = json.loads(path.read_text())
    with redirect_stdout(sys.stderr):
        corrections = propose(path, bundle, request["text"], sentences)
    json.dump(
        {
            "candidates": corrections,
            "calibration": bundle["calibration"],
            "review_limit": bundle.get("review_limit", 8),
        },
        sys.stdout,
    )
