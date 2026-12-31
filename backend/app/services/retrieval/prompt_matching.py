"""Text-only E1 matching. Corpus features are immutable within each publication."""

import html
import logging
import re
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass

import numpy as np
from app.services.retrieval import prompt_instruction_views as templates
from app.services.retrieval import prompt_syntax as syntax
from app.services.retrieval import prompt_task_features as tasks

FEATURE_VERSION = "writing-e1-v1"


def clean(text):
    text = re.sub(r"<U\+([0-9a-fA-F]{4,6})>", lambda m: chr(int(m[1], 16)), text)
    return " ".join(html.unescape(text).replace("**", "").replace("_", "").split())


def search_text(text: str) -> str:
    """Project common Chinese assignment instructions into the English ranker's vocabulary."""
    if not re.search(r"[一-鿿]", text):
        return text
    genres = [
        ("电子邮件|邮件|回信", "Write an email"),
        ("书信|一封信|写信", "Write a letter"),
        ("经历|记叙|讲述|难忘|故事", "Tell the story of a time"),
        ("是否|议论文|正反|赞成|反对", "Write an opinion essay"),
        ("介绍|说明文|指南", "Write an article explaining"),
    ]
    concepts = [
        ("分享", "sharing something with others"),
        ("友谊|友情", "friendship friends"),
        ("同学|同桌", "classmate"),
        ("校园|学校", "school"),
        ("互助|帮助|助人", "help someone kindness"),
        ("合作|团队", "teamwork"),
        ("赠送|礼物", "giving a gift"),
        ("阅读|读书", "reading a book"),
        ("志愿|公益", "volunteering"),
        ("旅行|旅游", "trip"),
        ("挑战|困难", "challenge"),
        ("错误|失误", "mistake"),
        ("健康|习惯", "healthy habits"),
        ("邀请", "invite a friend"),
        ("感谢|感恩", "thank someone"),
        ("建议", "give advice"),
        ("经过|发生|经历", "Describe what happened."),
        ("感受|心情|情绪", "Explain how you felt."),
        ("收获|启示|学到", "Explain what you learned."),
    ]
    form = next((value for pattern, value in genres if re.search(pattern, text)), "")
    cues = [value for pattern, value in concepts if re.search(pattern, text)]
    if not form and not cues:
        return text
    words = re.search(r"(\d{2,3})\s*(?:个?词|字)", text)
    length = f"Write about {words[1]} words." if words else ""
    hints = re.findall(r"[a-zA-Z]{3,}", text)
    return " ".join([form or "Write about", *cues, *hints, length]).strip()


def topic_overlap(text, candidates):
    """Count distinct bilingual topic matches, ignoring generic assignment verbs."""
    topics = [
        (r"分享|\bsharing\b", r"shar(?:e[ds]?|ing)|giv(?:e|ing)|gave|exchange"),
        (r"友谊|友情|\bfriendship\b", r"friendship|closer friends"),
        (r"帮助|互助|助人", r"help(?:ed|ing)?|kindness"),
        (r"团队|合作", r"team(?:work)?|together"),
        (r"阅读|读书|\bread(?:ing)?\b", r"read(?:ing)?|books?"),
        (r"健康|习惯", r"healthy|habits?"),
        (r"挑战|困难", r"challenge|difficult"),
        (r"志愿|公益", r"volunteer(?:ing)?"),
        (r"感恩|感谢", r"thank|gratitude"),
        (r"错误|失误", r"mistake"),
        (r"邀请", r"invite|invitation|inviting"),
    ]
    patterns = [p for cue, p in topics if re.search(cue, text, re.I)]
    return np.array(
        [
            sum(bool(re.search(r"\b(?:" + p + r")\b", candidate, re.I)) for p in patterns)
            for candidate in candidates
        ],
        dtype=float,
    )


def identity(text):
    return clean(text).casefold().replace("’", "'")


def unpack_counts(items):
    return Counter({tuple(k) if isinstance(k, list) else k: v for k, v in items})


@dataclass
class PromptFeatures:
    task: tasks.Features
    template: tuple
    sentences: list | None

    def dump(self):
        task = self.task
        words, shells, phrases, style, limit = self.template
        return {
            "task": dict(
                product=task.product,
                audience=sorted(task.audience),
                actions=sorted(task.actions),
                extent=task.extent,
                length=task.length,
                questions=task.questions,
                skeleton=list(task.skeleton.items()),
            ),
            "template": [
                list(words.items()),
                list(shells.items()),
                list(phrases.items()),
                style.tolist(),
                limit,
            ],
            "sentences": None
            if self.sentences is None
            else [
                [list(s.items()), list(f.items()), counts.tolist(), weight]
                for s, f, counts, weight in self.sentences
            ],
        }

    @classmethod
    def load(cls, data):
        task = data["task"]
        words, shells, phrases, style, limit = data["template"]
        return cls(
            tasks.Features(
                **(
                    task
                    | dict(
                        audience=set(task["audience"]),
                        actions=set(task["actions"]),
                        skeleton=unpack_counts(task["skeleton"]),
                    )
                )
            ),
            (
                unpack_counts(words),
                unpack_counts(shells),
                unpack_counts(phrases),
                np.array(style),
                limit,
            ),
            None
            if data["sentences"] is None
            else [
                (unpack_counts(s), unpack_counts(f), np.array(counts), weight)
                for s, f, counts, weight in data["sentences"]
            ],
        )


def extract(texts, *, use_syntax=True):
    cleaned = [clean(t) for t in texts]
    tagged = [None] * len(cleaned)
    if cleaned and use_syntax and sys.platform == "darwin" and shutil.which("swift"):
        try:
            tagged = syntax.documents(cleaned)
        except (RuntimeError, OSError, subprocess.SubprocessError, ValueError):
            logging.getLogger(__name__).warning(
                "POS unavailable, using three-channel prompt ranking", exc_info=True
            )
    return [
        PromptFeatures(tasks.features(t), templates.instruction_document(t), sentences)
        for t, sentences in zip(cleaned, tagged, strict=True)
    ]


def rank_evidence(values):
    """Reciprocal rank with damping 5 and averaged ties, excluding missing results."""
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    ordered = np.sort(-values[valid])
    first = np.searchsorted(ordered, -values[valid], side="left")
    last = np.searchsorted(ordered, -values[valid], side="right")
    result = np.zeros_like(values)
    result[valid] = 6 / (5 + (first + last + 1) / 2)
    return result


def match(query, candidates, search_ranks):
    docs = [query, *candidates]
    task = [tasks.similarity(query.task, other.task) for other in candidates]
    template = templates.compare([doc.template for doc in docs], slice(0, 1))[0, 1:]
    light = (
        0.20 * rank_evidence(search_ranks)
        + 0.40 * rank_evidence(task)
        + 0.40 * rank_evidence(template)
    )
    reasons = ["bm25", "pgvector", "writing_task", "instruction_template", "weighted_rrf"]
    if any(doc.sentences is None for doc in docs):
        return light, reasons
    structure = syntax.compare([doc.sentences for doc in docs], 1)[0, 1:]
    return 0.75 * light + 0.25 * rank_evidence(structure), [*reasons, "syntax"]
