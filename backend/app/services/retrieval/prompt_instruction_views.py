"""Unsupervised nearest neighbours using the wording and shape of English instructions."""

import html
import math
import re
from collections import Counter

import numpy as np

# Retain the grammatical scaffolding even when a topic or proper name occurs
# just once. Other vocabulary enters the lexical view through recurring phrases.
FUNCTION = set(
    """a an the this that these those and or but also both either as than so
    to for from of on in at with without by about into during between after before
    is are was were be have has had do does did can could will would should must may
    might you your yourself i my we our us they them their it its he she his her
    who whose what which how where when why if whether more most less some
    any each one other another all at least many much often usually""".split()
)
TASK = set(
    """write writing answer reply read respond complete describe explain discuss give say tell
    include decide compare contrast consider summarise summarize argue support recommend
    think believe agree disagree prefer imagine choose list persuade review report
    outline state suggest justify identify evaluate analyse analyze express
    example examples reason reasons opinion opinions choice details advantages disadvantages
    point points question questions paragraph paragraphs word words sentence sentences
    title topic text email letter note article essay story composition review report
    message speech proposal brochure blog post magazine newspaper website audience
    reader readers friend classmate teacher editor council manager application competition
    invitation instructions formal informal introduction conclusion""".split()
)
STARTS = set(
    """write answer read describe explain respond compare contrast analyse analyze give say
    tell include imagine discuss argue choose decide do does how what why when who which
    would could should is are have has please list summarise summarize""".split()
)
WORDS = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+")
UNICODE_ESCAPE = re.compile(r"<U\+([a-f\d]{4,6})>", re.I)
SENTENCES = re.compile(r"(?:[.!?]+\s+|\n+|\s[•●·*]\s+)")
WORD_COUNT = re.compile(r"\b(\d+)(?:\s*[-–—]\s*(\d+))?\s+words?\b", re.I)


def normalized_text(text):
    text = UNICODE_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), html.unescape(text))
    return text.lower().replace("’", "'").replace("e-mail", "email").replace("**", "")


def instruction_document(text):
    text = normalized_text(text)
    chunks = [WORDS.findall(line) for line in SENTENCES.split(text)]
    chunks = [chunk for chunk in chunks if chunk]
    vocabulary, shells, recurring = Counter(), Counter(), Counter()
    lengths = []
    directions = 0
    for chunk in chunks:
        is_instruction = chunk[0] in STARTS or "write" in chunk or "asked" in chunk
        directions += int(is_instruction)
        weight = 1.0 if is_instruction else 0.65
        lengths.append(len(chunk))
        tokens = ["#" if word.isdecimal() else word for word in chunk]
        for token in tokens:
            if token in TASK:
                vocabulary[token] += weight
        shell = []
        for token in tokens:
            slot = token if token in FUNCTION or token in TASK or token == "#" else "_"
            if slot != "_" or not shell or shell[-1] != "_":
                shell.append(slot)
        # Separate the sentence boundaries from an arbitrary internal phrase.
        shell = ["^", *shell, "$"]
        for n in (2, 3, 4):
            for i in range(len(shell) - n + 1):
                shells[tuple(shell[i : i + n])] += weight
        for n in (2, 3, 4, 5):
            for i in range(len(tokens) - n + 1):
                recurring[tuple(tokens[i : i + n])] += weight
    limits = WORD_COUNT.findall(text)
    limit = float(np.mean([int(n) for pair in limits for n in pair if n])) if limits else 0.0
    style = np.array(
        [
            math.log1p(sum(lengths)),
            math.log1p(len(lengths)),
            math.log1p(max(lengths, default=0)),
            math.log1p(text.count("?")),
            math.log1p(directions),
        ]
    )
    return vocabulary, shells, recurring, style, limit


def weighted_cosines(bags, rows, *, min_df=1, syntax=False):
    """Keep sparse n-grams and compare only the requested rows against the bank."""
    counts = Counter(key for bag in bags for key in bag)
    weights = {}
    for key, frequency in counts.items():
        if frequency < min_df:
            continue
        if syntax:
            weights[key] = 1 + math.log((1 + len(bags)) / (1 + frequency))
        else:
            weights[key] = 0.5 + math.log1p((len(bags) - frequency + 0.5) / (frequency + 0.5))
    normalized = []
    for bag in bags:
        vector = {k: math.log1p(v) * weights[k] for k, v in bag.items() if k in weights}
        norm = math.sqrt(sum(x * x for x in vector.values())) or 1
        normalized.append({k: v / norm for k, v in vector.items()})
    result = np.empty((len(rows), len(bags)))
    for i, index in enumerate(rows):
        query = normalized[index]
        for j, other in enumerate(normalized):
            result[i, j] = sum(value * other.get(k, 0) for k, value in query.items())
    return result


def scores(texts: list[str]) -> np.ndarray:
    return compare([instruction_document(text) for text in texts], slice(None))


def compare(docs, rows):
    if not docs:
        return np.empty((0, 0))
    selected = range(len(docs))[rows]
    words, shells, phrases, styles, limits = zip(*docs, strict=True)
    style = np.stack(styles)
    # These are fixed log-scale bandwidths, independent of evaluation outcomes.
    delta = np.abs(style[rows, None, :] - style[None, :, :])
    profile = np.exp(-delta / np.array([0.65, 0.55, 0.55, 0.60, 0.55])).mean(axis=2)
    limit = np.array(limits)
    have_limit = limit > 0
    relative = np.abs(np.log1p(limit[rows, None]) - np.log1p(limit[None, :]))
    extent = np.where(
        have_limit[rows, None] & have_limit[None, :],
        np.exp(-relative / 0.4),
        np.where(have_limit[rows, None] == have_limit[None, :], 0.5, 0.0),
    )
    return (
        0.33 * weighted_cosines(words, selected)
        + 0.30 * weighted_cosines(shells, selected)
        + 0.20 * weighted_cosines(phrases, selected, min_df=2)
        + 0.12 * profile
        + 0.05 * extent
    )
