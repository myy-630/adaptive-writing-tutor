"""A local word-edit model for English learner writing. Scores replacements in context."""

import gzip
import json
import math
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

# Keep contractions, identifiers and hyphenated names intact.
TOKEN = re.compile(r"\w+(?:['’-]\w+)*|[^\w\s]")
WORD = re.compile(r"[a-z]{2,24}\Z")
BOUNDARY = "<s>"
PREPOSITIONS = set(
    "in on at by for of to from with about into over under between among "
    "through during without".split()
)
ARTICLES = {"a", "an", "the"}
PRONOUNS = set(
    "i me my mine he him his she her hers it its they them their theirs "
    "we us our ours you your yours".split()
)
NEGATION = {"no", "not", "never", "cannot", "without", "neither", "nor"}
FEATURE_VERSION = 1


def deletions(word):
    return {word[:i] + word[i + 1 :] for i in range(len(word))}


def family(word, replacement):
    if word in PREPOSITIONS and replacement in PREPOSITIONS:
        return 0
    if word in ARTICLES and replacement in ARTICLES:
        return 1
    if word in PRONOUNS and replacement in PRONOUNS:
        return 2
    if word[:3] == replacement[:3] and (
        word.startswith(replacement) or replacement.startswith(word)
    ):
        return 3
    return 4


def close_kind(a, b):
    """Distinguish a substitution, insertion/deletion, transposition, and more distant edits."""
    if len(a) == len(b):
        mismatches = [i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y]
        if len(mismatches) == 1:
            return 1
        if len(mismatches) == 2:
            i, j = mismatches
            if j == i + 1 and a[i] == b[j] and a[j] == b[i]:
                return 2
    elif abs(len(a) - len(b)) == 1:
        short, long = sorted((a, b), key=len)
        if short in deletions(long):
            return 3
    return 0


class WordEditModel:
    def __init__(self, data):
        if data["version"] != FEATURE_VERSION:
            raise ValueError("Unsupported learner edit model")
        self.source = data["source"]
        self.vocab = data["vocab"]
        self.pairs = data["pairs"]
        self.context = data["context"]
        self.bigrams = data["bigrams"]
        self.weights = data.get("weights", [])
        self.cutoff = data.get("cutoff", 1.0)
        self.index = defaultdict(list)
        for word, count in self.vocab.items():
            if count >= 4 and WORD.fullmatch(word):
                for key in deletions(word) | {word}:
                    self.index[key].append(word)

    def possible(self, word):
        learned = self.pairs.get(word, {})
        options = set(learned)
        if len(word) >= 4 and self.vocab.get(word, 0) <= 2:
            nearby = set(self.index.get(word, ()))
            for key in deletions(word):
                nearby.update(self.index.get(key, ()))
            nearby = [w for w in nearby if w != word and close_kind(w, word)]
            options.update(sorted(nearby, key=lambda w: (-self.vocab[w], w))[:16])
        return sorted(options - {word} - NEGATION)

    def features(self, word, fix, left, right):
        src, dst = self.vocab.get(word, 0), self.vocab.get(fix, 0)
        observed = self.pairs.get(word, {}).get(fix, 0)
        total = self.source.get(word, 0)
        prior = math.log((observed + 0.15) / (max(0, total - observed) + 1.0))
        left_src = self.bigrams.get(left + " " + word, 0)
        right_src = self.bigrams.get(word + " " + right, 0)
        left_fix = self.bigrams.get(left + " " + fix, 0)
        right_fix = self.bigrams.get(fix + " " + right, 0)
        ratio = math.log((dst + 1) / (src + 1))
        gain_l = math.log((left_fix + 0.3) / (left_src + 0.3))
        gain_r = math.log((right_fix + 0.3) / (right_src + 0.3))
        support = self.context.get(word + " " + fix, {})
        cat, distance = family(word, fix), close_kind(word, fix)
        return (
            1,
            prior,
            math.log1p(observed),
            math.log1p(total),
            math.log1p(src),
            math.log1p(dst),
            ratio,
            int(src == 0),
            int(observed == 0),
            gain_l,
            gain_r,
            min(gain_l, gain_r),
            max(gain_l, gain_r),
            math.log1p(support.get("L " + left, 0)),
            math.log1p(support.get("R " + right, 0)),
            int(left_src == right_src == 0),
            min(len(word), 12) / 8,
            *(int(distance == k) for k in range(4)),
            *(int(cat == k) for k in range(5)),
            gain_l * int(cat < 4),
            gain_r * int(cat < 4),
        )

    def options(self, text):
        tokens = list(TOKEN.finditer(text))
        words = [t.group().lower() for t in tokens]
        for i, token in enumerate(tokens):
            raw, word = token.group(), words[i]
            if not WORD.fullmatch(word) or not raw.islower() or word in NEGATION:
                continue
            left = words[i - 1] if i else BOUNDARY
            right = words[i + 1] if i + 1 < len(tokens) else BOUNDARY
            for fix in self.possible(word):
                yield token.start(), token.end(), fix, self.features(word, fix, left, right)

    def predict(self, text, cutoff=None):
        limit = self.cutoff if cutoff is None else cutoff
        best = {}
        for a, b, fix, features in self.options(text):
            score = sum(w * x for w, x in zip(self.weights, features, strict=True))
            prob = 1 / (1 + math.exp(-max(-60, min(60, score))))
            if prob >= limit and (a not in best or prob > best[a][3]):
                best[a] = (a, b, fix, prob)
        return list(best.values())


@lru_cache(maxsize=1)
def load_model(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return WordEditModel(json.load(f))
