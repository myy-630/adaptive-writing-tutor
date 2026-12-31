"""Compare assignment syntax with local English POS tags from Apple NaturalLanguage."""

import html
import json
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from app.services.retrieval.prompt_instruction_views import weighted_cosines

SWIFT = """
import Foundation
import NaturalLanguage

let data = FileHandle.standardInput.readDataToEndOfFile()
let documents = try JSONDecoder().decode([String].self, from: data)
let tagger = NLTagger(tagSchemes: [.lexicalClass])
var output: [[[String]]] = []
for document in documents {
    tagger.string = document
    var words: [[String]] = []
    if !document.isEmpty {
        let range = document.startIndex..<document.endIndex
        tagger.setLanguage(.english, range: range)
        tagger.enumerateTags(in: range, unit: .word, scheme: .lexicalClass,
                             options: [.omitWhitespace]) { tag, token in
            words.append([String(document[token]), tag?.rawValue ?? "Unknown"])
            return true
        }
    }
    output.append(words)
}
FileHandle.standardOutput.write(try JSONEncoder().encode(output))
"""

TASK_VERBS = set(
    """answer ask choose compare complete compose consider contrast decide describe discuss
    draft evaluate examine explain express give identify imagine include justify list outline
    persuade prepare propose read reason recommend reply respond say send state submit
    suggest summarise summarize support tell write""".split()
)
PRODUCT_VERBS = {"compose", "draft", "prepare", "send", "submit", "write"}
KEEP_WORDS = set(
    """when where why what who whom whose which how whether if because although that
    before after since unless than can could should would have has had must may
    might shall will be am is are was were do does did i we you he she they it my
    our your their not no to or and but""".split()
)
IGNORED = {"OpenQuote", "CloseQuote", "OpenParenthesis", "CloseParenthesis", "OtherPunctuation"}
HEAD_MODIFIERS = {"Determiner", "Adjective", "Number", "Pronoun", "Adverb"}


def pos_tags(texts):
    if shutil.which("swift") is None:
        raise RuntimeError("English POS analysis requires macOS NaturalLanguage and Swift")
    cleaned = []
    for text in texts:
        text = re.sub(r"<U\+([\da-f]{4,6})>", lambda m: chr(int(m[1], 16)), text, flags=re.I)
        text = html.unescape(text).replace("**", "").replace("__", "").replace("’", "'")
        cleaned.append(re.sub(r"(?:[\r\n]+|[•●·]|(?<!\w)\*(?=\s))", ". ", text))
    # An entirely unknown tag stream can pass silently on systems without POS assets.
    with tempfile.TemporaryDirectory(prefix="wi-pos-") as temp:
        script = Path(temp, "tag.swift")
        script.write_text(SWIFT)
        cache = Path(tempfile.gettempdir(), "wi-prompt-pos-swift-modules")
        result = subprocess.run(
            ["swift", "-module-cache-path", str(cache), str(script)],
            input=json.dumps(["Children build shelters.", *cleaned]),
            capture_output=True,
            text=True,
            timeout=180,
            check=True,
        )
    probe, *tagged = json.loads(result.stdout)
    if not {"Verb", "Noun"}.issubset({tag for _, tag in probe}):
        raise RuntimeError("English POS assets unavailable in Apple NaturalLanguage")
    return tagged


def verb_root(word):
    if word in {"wrote", "written"}:
        return "write"
    if word == "told":
        return "tell"
    for suffix in ("", "ing", "ed", "es", "s"):
        if suffix and not word.endswith(suffix):
            continue
        stem = word.removesuffix(suffix) if suffix else word
        for candidate in (stem, stem + "e"):
            if candidate in TASK_VERBS:
                return candidate
    return ""


def sentence_features(tokens, ending):
    sequence = []
    predicates = []
    seeking_object = False
    for raw, tag in tokens:
        word = raw.lower()
        root = verb_root(word) if tag == "Verb" else ""
        if root:
            symbol = "verb:" + root
        elif word in KEEP_WORDS:
            symbol = word
        elif seeking_object and tag == "Noun":
            symbol = "object:" + word
        else:
            symbol = tag
        sequence.append(symbol)
        if tag == "Verb":
            predicates.append(len(sequence) - 1)
        if root in PRODUCT_VERBS:
            seeking_object = True
        elif tag not in HEAD_MODIFIERS:
            seeking_object = False

    padded = ["START", *sequence, ending or "END"]
    syntax = Counter()
    for n in (2, 3, 4):
        syntax.update(tuple(padded[i : i + n]) for i in range(len(padded) - n + 1))
    # Track the one to three tokens following each verb as approximate argument frames.
    frames = Counter()
    for index in predicates:
        for width in (1, 2, 3):
            span = tuple(padded[index + 1 : index + 1 + width + 1])
            frames[span] += 1
    counts = np.log1p(
        [
            len(sequence),
            len(predicates),
            sum(tag == "Conjunction" for _, tag in tokens),
        ]
    )
    directive = bool(sequence and sequence[0].startswith("verb:"))
    weight = 1.0 + 0.5 * (directive or ending == "?")
    return syntax, frames, counts, weight


def documents(texts):
    if not texts:
        return []
    docs = []
    for tagged in pos_tags(texts):
        sentences = []
        tokens = []
        for raw, tag in [*tagged, (".", "SentenceTerminator")]:
            if tag == "SentenceTerminator" or raw in {":", ";"}:
                if tokens:
                    sentences.append(sentence_features(tokens, raw))
                    tokens = []
            elif tag not in IGNORED and any(char.isalnum() for char in raw):
                tokens.append((raw, tag))
        docs.append(sentences)
    return docs


def scores(texts: list[str]) -> np.ndarray:
    return compare(documents(texts), len(texts))


def compare(documents, query_count):
    docs, sentences = [], []
    for doc in documents:
        start = len(sentences)
        sentences.extend(doc)
        docs.append(slice(start, len(sentences)))
    result = np.zeros((query_count, len(docs)))
    if not sentences or not query_count:
        return result
    stop = docs[query_count - 1].stop
    rows = range(stop)
    syntax, frames, counts, weights = zip(*sentences, strict=True)
    profile = np.stack(counts)
    difference = np.abs(profile[:stop, None, :] - profile[None, :, :])
    shape = np.exp(-difference / np.array([0.6, 0.5, 0.5])).mean(axis=2)
    similarity = (
        0.62 * weighted_cosines(syntax, rows, syntax=True)
        + 0.26 * weighted_cosines(frames, rows, syntax=True)
        + 0.12 * shape
    )
    weights = np.array(weights)
    for i, left in enumerate(docs[:query_count]):
        if left.start == left.stop:
            continue
        for j, right in enumerate(docs):
            if right.start == right.stop:
                continue
            pairs = similarity[left, right]
            a = np.average(pairs.max(axis=1), weights=weights[left])
            b = np.average(pairs.max(axis=0), weights=weights[right])
            result[i, j] = 2 * a * b / (a + b)
    return result
