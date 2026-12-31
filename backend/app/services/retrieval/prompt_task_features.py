"""Compare the writing work explicitly requested by two English assignments.

Only the prompt strings enter this scorer. The vocabulary describes words and
constructions that can occur in instructions. It is independent of any corpus
annotation scheme. No fit step, label predictions, or query identifiers.
"""

from __future__ import annotations

import html
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

# A product mentioned as something to read receives no credit here. Prefer an
# explicit request to write it, then a reference to the writer's own product.
PRODUCT_GROUPS = {
    "correspondence": (
        "email",
        "letter",
        "note",
        "message",
        "memo",
        "invitation",
        "postcard",
        "reply",
    ),
    "publication": ("article", "column", "blog post", "editorial", "feature"),
    "sustained prose": ("essay", "composition", "paper"),
    "evaluation": ("review", "critique", "evaluation"),
    "account": ("report", "briefing", "summary", "proposal"),
    "creative": ("story", "poem", "script", "narrative", "dialogue"),
    "promotional": ("brochure", "leaflet", "advertisement", "poster", "flyer"),
    "personal record": ("journal entry", "diary entry"),
    "spoken": ("speech", "presentation", "talk"),
    "short response": ("paragraph",),
}
PRODUCT_FAMILY = {word: group for group, words in PRODUCT_GROUPS.items() for word in words}
PRODUCT_WORDS = "|".join(re.escape(word) for word in sorted(PRODUCT_FAMILY, key=len, reverse=True))
MAKE = (
    r"(?:writ(?:e|ing)|compos(?:e|ing)|draft(?:ing)?|prepar(?:e|ing)|"
    r"produc(?:e|ing)|submit|send|create|contribute)"
)
DETERMINER = r"(?:(?:a|an|the|your|my|one|two|three|some|another)\s+)?"
MODIFIERS = (
    r"(?:(?:short|long|brief|formal|informal|personal|professional|detailed|opinion|"
    r"argumentative|persuasive|descriptive|narrative|analytical|critical|reflective|"
    r"written|news|feature|school|magazine|newspaper|online|open|own|final|fictional)\s+){0,4}"
)
DIRECT_PRODUCT = re.compile(rf"\b{MAKE}\s+{DETERMINER}{MODIFIERS}(?P<product>{PRODUCT_WORDS})s?\b")
OWN_PRODUCT = re.compile(
    rf"\b(?:in|finish|sign|end|start|begin)\s+your\s+{MODIFIERS}(?P<product>{PRODUCT_WORDS})s?\b"
)

AUDIENCES = {
    "personal": r"friend|relative|parent|cousin|aunt|uncle|brother|sister|grandparent|host family",
    "school staff": r"teacher|professor|tutor|principal|headteacher|headmaster|instructor",
    "peers": r"classmate|schoolmate|fellow student|student|peer",
    "public readership": r"reader|newspaper|magazine|journal|blog audience",
    "organisation": r"employer|manager|company|authority|council|committee|director|customer",
}
TARGET = re.compile(
    r"\b(?:to|for|dear|tell|contact|advise|inform|persuade|email|address|invite|ask)\s+"
    r"(?:(?:an?|the|your|my|our|its|some|another|english|english.speaking|foreign|local|school|"
    r"pen|best|close|new|young|regular|other)\s+){0,5}"
    + "(?P<role>"
    + "|".join(AUDIENCES.values())
    + r")s?\b"
)

# Match only observable wording. The dimensions can co-occur in one task.
ACTION_PATTERNS = {
    "take a position": (
        r"\byour (?:own )?(?:opinion|view|position|stance)|\b(?:agree|disagree|justify|argue)\b|"
        r"\b(?:should|ought to|do you think|do you believe|which .{0,25} (?:better|best))\b"
    ),
    "weigh alternatives": (
        r"\b(?:compar(?:e|ison)|contrast|advantages?|disadvantages?|pros and cons|"
        r"on the other hand|others (?:believe|think|argue|feel)|whereas|rather than)\b"
    ),
    "give support": (
        r"\b(?:examples?|evidence|reasons?|arguments?|support(?:ing)? (?:your|the)|"
        r"defend|justify|explain why)\b"
    ),
    "recall events": (
        r"\b(?:last (?:time|week|month|year|weekend)|when you (?:were|went|saw|did|had)|"
        r"what happened|an? experience|(?:have|had) you ever|recount|retell)\b"
    ),
    "personal habits and preferences": (
        r"\b(?:how (?:often|frequently)|(?:your|you like) favou?rite|"
        r"do you (?:like|usually|prefer)|"
        r"what (?:kind|types?) of|what do you (?:like|usually|enjoy)|your (?:hobbies|interests))\b"
    ),
    "describe": r"\b(?:describ(?:e|ing)|description|tell .{0,25} about|introduce|give details)\b",
    "explain": r"\b(?:explain|why|because|causes?|consequences?|impacts?|effects?)\b",
    "respond": (
        r"\b(?:reply|respond|write back|answer (?:his|her|their|the following) questions?)\b"
    ),
    "plan": r"\b(?:plan(?:ning)?|intend|arrange|schedule|when .{0,12}(?:meet|visit)|goals?)\b",
    "social act": r"\b(?:apologi[sz]\w*|sorry|invite|invitation|thank|congratulat\w*|wish)\b",
    "evaluate": r"\b(?:evaluat\w*|review|assess|recommend\w*|suggest\w*|advi[cs]\w*)\b",
    "propose changes": r"\b(?:solutions?|solve[ds]?|improve(?:ment)?|propos\w*|change[ds]?)\b",
}
ACTIONS = {name: re.compile(pattern) for name, pattern in ACTION_PATTERNS.items()}

FUNCTION_WORDS = frozenset(
    """
a an the on in at from to for and or but as if when then with of by about
you your yours they them their i my we our he she it some others people
what who which how where why would could will can should do does did is are were was
have has had think believe prefer feel tell write read give explain support decide
include use include discuss say make describe answer reason reasons examples example
""".split()
)
WORD_NUMBER = {name: i for i, name in enumerate(("zero", "one", "two", "three", "four", "five"))}
EXTENT = re.compile(
    r"\b(?P<lower>\d{1,4}|one|two|three|four|five)"
    r"(?:\s*(?:-|to)\s*(?P<upper>\d{1,4}|one|two|three|four|five))?"
    r"[ -]+(?P<unit>words?|paragraphs?|pages?|sentences?)\b"
)


def clean(text: str) -> str:
    def decode(match):
        value = int(match[1], 16)
        return chr(value) if value <= 0x10FFFF else " "

    text = re.sub(r"<U\+([0-9a-fA-F]{2,6})>", decode, html.unescape(text))
    text = unicodedata.normalize("NFKC", text).casefold().replace("e-mail", "email")
    text = text.translate(str.maketrans("’–—", "'--", "_*"))
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class Features:
    product: str
    audience: set[str]
    actions: set[str]
    extent: dict[str, float]
    length: int
    questions: int
    skeleton: Counter = field(repr=False)


def features(raw: str) -> Features:
    text = clean(raw)
    direct = list(DIRECT_PRODUCT.finditer(text))
    owned = list(OWN_PRODUCT.finditer(text))
    matches = direct or owned
    product = ""
    if matches:
        # A word/paragraph count may qualify any longer product.
        specific = [match for match in matches if match["product"] != "paragraph"]
        product = (specific or matches)[-1]["product"]
    elif call := re.search(r"\b(articles?|stories|reviews?|letters?) (?:wanted|invited)\b", text):
        word = call[1]
        product = "story" if word == "stories" else word.rstrip("s")
    elif re.search(
        r"\b(?:write back|reply to|respond to|write to (?:a|an|your|the|him|her|them|us|me))\b",
        text,
    ):
        product = "reply"

    roles = {m["role"] for m in TARGET.finditer(text)}
    audience = {
        name
        for name, role_pattern in AUDIENCES.items()
        if any(re.fullmatch(role_pattern, role) for role in roles)
    }
    actions = {name for name, pattern in ACTIONS.items() if pattern.search(text)}
    extent = {}
    for match in EXTENT.finditer(text):
        low, high = match["lower"], match["upper"] or match["lower"]
        values = [int(value) if value.isdigit() else WORD_NUMBER[value] for value in (low, high)]
        extent[match["unit"].rstrip("s")] = sum(values) / 2

    tokens = re.findall(r"[a-z]+|[?!;:]", text)
    skeleton = [
        w if w in FUNCTION_WORDS or len(w) == 1 and not w.isalpha() else "~" for w in tokens
    ]
    compressed = [w for i, w in enumerate(skeleton) if i == 0 or w != "~" or skeleton[i - 1] != "~"]
    ngrams = Counter(tuple(compressed[i : i + 2]) for i in range(len(compressed) - 1))
    return Features(product, audience, actions, extent, len(tokens), text.count("?"), ngrams)


def overlap(left: set, right: set) -> float:
    return len(left & right) / math.sqrt(len(left) * len(right)) if left and right else 0.0


def skeleton_similarity(left: Counter, right: Counter) -> float:
    left_norm = sum(count**2 for count in left.values())
    right_norm = sum(count**2 for count in right.values())
    if not left_norm or not right_norm:
        return 0.0
    return sum(count * right[key] for key, count in left.items()) / math.sqrt(
        left_norm * right_norm
    )


def form_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0 if a else 0.76
    if not a or not b:
        return 0.22 if "paragraph" in (a, b) else 0.12
    if PRODUCT_FAMILY[a] == PRODUCT_FAMILY[b]:
        return 0.80 if "reply" in (a, b) else 0.72
    return 0.02


def similarity(a: Features, b: Features) -> float:
    form_weight = 0.48 if a.product or b.product else 0.26
    # Optional constraints add evidence only if at least one prompt mentions them.
    cues = [
        (form_weight, form_similarity(a.product, b.product)),
        (0.15, overlap(a.actions, b.actions)),
        (0.18, skeleton_similarity(a.skeleton, b.skeleton)),
        (0.04, math.exp(-abs(min(4, a.questions) - min(4, b.questions)) / 1.5)),
        (0.04, (min(a.length, b.length) + 1) / (max(a.length, b.length) + 1)),
    ]
    if a.audience or b.audience:
        cues.append((0.10, overlap(a.audience, b.audience)))
    if a.extent or b.extent:
        shared = a.extent.keys() & b.extent.keys()
        proximity = sum(
            (min(a.extent[k], b.extent[k]) + 1) / (max(a.extent[k], b.extent[k]) + 1)
            for k in shared
        )
        cues.append((0.10, proximity / len(a.extent.keys() | b.extent.keys())))
    return sum(weight * value for weight, value in cues) / sum(weight for weight, _ in cues)


def scores(texts: list[str]) -> np.ndarray:
    """Return a symmetric prompt-only score matrix with higher scores ranked first."""
    data = [features(text) for text in texts]
    matrix = np.eye(len(texts), dtype=float)
    for i, first in enumerate(data):
        for j in range(i):
            matrix[i, j] = matrix[j, i] = similarity(first, data[j])
    return matrix
