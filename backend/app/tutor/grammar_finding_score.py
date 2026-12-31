"""Estimate agreement with minimally edited references for already-reviewed findings."""

import hashlib
import math
import re
from difflib import SequenceMatcher

TYPES = (
    "spelling",
    "punctuation",
    "subject_verb_agreement",
    "past_tense",
    "incorrect_verb_form",
    "wrong_article",
    "missing_article",
    "preposition",
    "word_order",
    "pronoun_reference",
    "other_grammar",
)


def effect_id(text, a, b, fix):
    return hashlib.sha256("".join((text[:a] + fix + text[b:]).split()).encode()).hexdigest()


def finding_features(text, finding, support, extra):
    if (
        finding.kind != "grammar"
        or finding.verification_status != "verified"
        or len(finding.anchors) != 1
        or finding.expected_correction is None
    ):
        return None
    anchor = finding.anchors[0]
    old = anchor.exact
    fix = finding.expected_correction
    if text[anchor.start : anchor.end] != old:
        return None
    key = effect_id(text, anchor.start, anchor.end, fix)
    if "".join(old.split()) == "".join(fix.split()):
        return None
    score = support.get(key, 0)
    suffix = SequenceMatcher(None, old.lower(), fix.lower()).ratio()
    old_words = re.findall(r"\w+", old)
    new_words = re.findall(r"\w+", fix)
    return key, [
        1,
        int(extra),
        int(score > 0),
        score,
        int(extra) * score,
        suffix,
        min(len(old_words), 6),
        min(len(new_words), 6),
        int(bool(old_words) == bool(new_words)),
        *(int(finding.issue_type == kind) for kind in TYPES),
        *(int(finding.issue_type == kind and score > 0) for kind in TYPES),
    ]


def selected_finding(features, calibration):
    w = calibration["weights"]
    logit = sum(x * y for x, y in zip(features, w, strict=True))
    cutoff = calibration["cutoff"]
    return logit >= math.log(cutoff / (1 - cutoff))
