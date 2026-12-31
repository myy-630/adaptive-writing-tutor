"""Apply the frozen English edit ranker to source text. No reference input is required."""

import hashlib
import math
import re
from difflib import SequenceMatcher

import numpy as np

from app.tutor.grammar_proofread import TOKEN, meaningful_edit, proofreading_edits
from app.tutor.learner_word_edits import ARTICLES, PREPOSITIONS, PRONOUNS


def compact(text):
    return "".join(text.split())


def identifier(text):
    return hashlib.sha256(text.encode()).hexdigest()


def detokenize(source, original, revised):
    """Preserve whitespace at aligned boundaries; ignore whitespace in the reference metric."""
    from app.tutor.grammar_proofread import TOKEN

    if original == revised:
        return source
    spans = list(TOKEN.finditer(source))
    assert [s.group() for s in spans] == original
    aligned = {}
    for tag, a, b, c, d in SequenceMatcher(None, original, revised, autojunk=False).get_opcodes():
        if tag == "equal" or (tag == "replace" and b - a == d - c):
            aligned.update(zip(range(c, d), range(a, b), strict=True))
    result = []
    for i, token in enumerate(revised):
        sep = ""
        if i:
            left, right = aligned.get(i - 1), aligned.get(i)
            if (
                left is not None
                and right == left + 1
                and bool(re.search(r"\w", original[left])) == bool(re.search(r"\w", revised[i - 1]))
                and bool(re.search(r"\w", original[right])) == bool(re.search(r"\w", token))
            ):
                sep = source[spans[left].end() : spans[right].start()]
            elif (
                token not in {".", ",", ";", ":", "!", "?", ")", "]", "%", "-"}
                and revised[i - 1] not in {"(", "[", "-"}
                and not token.startswith(("'", "’", "n't"))
            ):
                sep = " "
        result.extend((sep, token))
    return "".join(result)


def anchored(source, matches, a, b, fix):
    """Original coordinates and whitespace for a single sequence tag."""
    if a == b:
        start = matches[a - 1].end() if a else 0
        inserted = " ".join(fix)
        if a and inserted and inserted[0].isalnum():
            inserted = " " + inserted
        if start < len(source) and not source[start].isspace() and source[start].isalnum():
            inserted += " "
        return start, start, inserted
    start, end = matches[a].start(), matches[b - 1].end()
    result = " ".join(fix)
    if not result:
        if end < len(source) and source[end].isspace():
            end += 1
        elif start and source[start - 1].isspace():
            start -= 1
    return start, end, result


def edit_features(e):
    p, keep, det, rank = e["raw"]

    def log(x):
        return math.log(max(0.001, x))

    a, b = e["source"].strip().lower(), e["fix"].strip().lower()
    kinds = (
        not a,
        not b,
        not re.search(r"\w", a + b),
        a == b,
        bool({a, b} & ARTICLES),
        bool({a, b} & PREPOSITIONS),
        bool({a, b} & PRONOUNS),
        len(a.split()) + len(b.split()) > 2,
    )
    word = e["word"]
    return [
        1,
        p,
        keep,
        det,
        rank / 6,
        log(p),
        log(1 - p),
        log(keep),
        log(1 - keep),
        p - keep,
        int(e["author"]),
        int(e["neural"]),
        int(word > 0),
        word,
        log(max(0.001, word)),
        SequenceMatcher(None, a, b).ratio(),
        len(a) / 10,
        len(b) / 10,
        *map(int, kinds),
        *(p * int(v) for v in kinds),
        *(det * int(v) for v in kinds),
    ]


def collect_edits(doc, source_sentences, inputs, lattice, revisions, words):
    edits = {}
    for s in source_sentences:
        key = identifier(s.text)
        tokens = inputs[key]
        matches = list(TOKEN.finditer(s.text))
        assert tokens == [m.group() for m in matches]

        def add(s, a, b, fix):
            original = s.text[a:b]
            if compact(original) == compact(fix):
                return None
            if not meaningful_edit(s, dict(start=a, end=b, source=original, replacement=fix)):
                return None
            x, y = s.start + a, s.start + b
            k = identifier(compact(doc[:x] + fix + doc[y:]))
            if k not in edits:
                edits[k] = dict(
                    a=x,
                    b=y,
                    fix=fix,
                    source=original,
                    id=k,
                    raw=(0.001, 0.999, 0.001, 6),
                    author=False,
                    neural=False,
                    word=0,
                )
            return edits[k]

        revised = detokenize(s.text, tokens, revisions[key])
        for op in proofreading_edits(s.text, revised):
            e = add(s, op["start"], op["end"], op["replacement"])
            if e is not None:
                e["author"] = True
        for a, b, fix, _, p, keep, det, rank in lattice[key]:
            e = add(s, *anchored(s.text, matches, a, b, fix))
            if e is not None and (not e["neural"] or p > e["raw"][0]):
                e["neural"] = True
                e["raw"] = (p, keep, det, rank)
        for a, b, fix, p in words.predict(s.text, 0.08):
            e = add(s, a, b, fix)
            if e is not None:
                e["word"] = max(e["word"], p)
    return edits


def ranked(d, coef):
    candidates = list(d["edits"].values())
    if not candidates:
        return []
    scores = np.array([edit_features(e) for e in candidates]) @ coef
    for e, x in zip(candidates, scores, strict=True):
        e["prob"] = 1 / (1 + math.exp(-max(-50, min(50, x))))
    selected = []
    for e in sorted(candidates, key=lambda e: (-e["prob"], e["a"], e["b"], e["id"])):
        if any(overlaps(e, k) for k in selected):
            continue
        selected.append(e)
    return selected


def overlaps(e, k):
    a, b = e["a"], e["b"]
    x, y = k["a"], k["b"]
    if a == b and x == y:
        return a == x
    if a == b:
        return x < a < y
    if x == y:
        return a < x < b
    return max(a, x) < min(b, y)
