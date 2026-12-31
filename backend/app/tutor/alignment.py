"""Conservative version alignment; uncertain evidence is rechecked, never guessed."""

import hashlib
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from uuid import NAMESPACE_URL, UUID, uuid5

from app.tutor.schemas import (
    SNAPSHOT_VERSION,
    ChangeSet,
    DraftBlock,
    DraftSentence,
    DraftSnapshot,
    EvidenceAnchor,
    Finding,
)

PARAGRAPH_BREAK = re.compile(r"\r?\n[^\S\r\n]*\r?\n(?:[^\S\r\n]*\r?\n)*")
TERMINATORS = re.compile(r"[.!?。！？]+[\"'’”\)\]]*")
ABBREVIATIONS = {
    "mr",
    "mrs",
    "ms",
    "dr",
    "prof",
    "sr",
    "jr",
    "st",
    "vs",
    "etc",
    "e.g",
    "i.e",
    "no",
    "fig",
    "inc",
    "u.s",
    "u.k",
    "a.m",
    "p.m",
}


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def paragraph_spans(text: str) -> list[tuple[int, int]]:
    """Trim segment boundaries, never the source string or its offset coordinate system."""
    spans, start = [], 0
    for separator in [*PARAGRAPH_BREAK.finditer(text), None]:
        end = separator.start() if separator else len(text)
        left, right = start, end
        while left < right and text[left].isspace():
            left += 1
        while right > left and text[right - 1].isspace():
            right -= 1
        if left < right:
            spans.append((left, right))
        start = separator.end() if separator else end
    return spans


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Bounded English segmentation; uncertain abbreviations stay in the larger sentence.

    Keeping an uncertain boundary joined expands inspection rather than dropping evidence.
    Decimal points, initials, dotted abbreviations, quoted punctuation, and missing final
    punctuation retain exact offsets. No tokenizer/model download is needed.
    """
    spans, start = [], 0
    for match in TERMINATORS.finditer(text):
        stop = match.end()
        if match.group().startswith(".") and not match.group().startswith(".."):
            dot = match.start()
            if (
                dot > 0
                and dot + 1 < len(text)
                and text[dot - 1].isalnum()
                and text[dot + 1].isalnum()
            ):
                continue
            token = re.search(r"([A-Za-z][A-Za-z.]*)\.$", text[start : dot + 1])
            word = token.group(1).casefold() if token else ""
            if stop < len(text) and (
                word in ABBREVIATIONS or len(word) == 1 or re.fullmatch(r"(?:[a-z]\.)+[a-z]", word)
            ):
                continue
        left = start
        while left < stop and text[left].isspace():
            left += 1
        if left < stop:
            spans.append((left, stop))
        start = stop
    left, right = start, len(text)
    while left < right and text[left].isspace():
        left += 1
    while right > left and text[right - 1].isspace():
        right -= 1
    if left < right:
        spans.append((left, right))
    return spans


def _sentence_key(text: str) -> str:
    return " ".join(text.split())


def _sentences(draft_id, text, blocks, previous):
    raw = [
        (block.id, block.start + start, block.start + end)
        for block in blocks
        for start, end in sentence_spans(block.text)
    ]
    old = previous.sentences if previous else []
    old_keys = [_sentence_key(value.text) for value in old]
    new_keys = [_sentence_key(text[start:end]) for _, start, end in raw]
    matcher = SequenceMatcher(None, old_keys, new_keys, autojunk=False)
    opcodes = matcher.get_opcodes()
    old_counts, new_counts = Counter(old_keys), Counter(new_keys)
    mapping = {
        new_index: old_index
        for op, a, b, c, d in opcodes
        if op == "equal"
        for old_index, new_index in zip(range(a, b), range(c, d), strict=True)
    }
    unique_old = {key: index for index, key in enumerate(old_keys) if old_counts[key] == 1}
    for index, key in enumerate(new_keys):
        if key in unique_old and new_counts[key] == 1:
            mapping[index] = unique_old[key]
    sentences = [
        DraftSentence(
            id=old[mapping[index]].id
            if index in mapping
            else str(uuid5(NAMESPACE_URL, f"{draft_id}:sentence:{index}")),
            block_id=block_id,
            order=index,
            text=text[start:end],
            start=start,
            end=end,
            text_hash=text_hash(text[start:end]),
        )
        for index, (block_id, start, end) in enumerate(raw)
    ]
    current_ids = {value.id for value in sentences}
    changed = [value.id for index, value in enumerate(sentences) if index not in mapping]
    deleted = [value.id for value in old if value.id not in current_ids]
    affected, replacements = set(), {}
    for op, a, b, c, d in opcodes:
        if op == "equal":
            continue
        affected.update(range(max(0, c - 1), min(len(sentences), d + 1)))
        for value in old[a:b]:
            if value.id not in current_ids:
                # A deletion has no replacement evidence; adjacent text is inspection only.
                replacements[value.id] = [item.id for item in sentences[c:d]]
    indices = [mapping[index] for index in sorted(mapping)]
    if indices != sorted(indices):
        # Sentence moves can change neighbouring grammar. Inspect the matched context too.
        affected.update(range(len(sentences)))
    duplicate = old_keys != new_keys and any(
        old_counts[key] > 1 or new_counts[key] > 1 for key in set(old_keys) | set(new_keys)
    )
    return (
        sentences,
        changed,
        deleted,
        [sentences[i].id for i in sorted(affected)],
        replacements,
        duplicate,
    )


def upgrade_snapshot(value: DraftSnapshot) -> DraftSnapshot:
    if value.snapshot_version == SNAPSHOT_VERSION and (
        (value.blocks and value.sentences) or not value.text.strip()
    ):
        return value
    return snapshot(
        draft_id=value.id,
        student_id=value.student_id,
        task_id=value.task_id,
        version=value.version,
        text=value.original_text,
    )[0]


def snapshot(
    *,
    draft_id: UUID,
    student_id: UUID,
    task_id: UUID,
    version: int,
    text: str,
    previous: DraftSnapshot | None = None,
    final_review: bool = False,
) -> tuple[DraftSnapshot, ChangeSet]:
    normalized = unicodedata.normalize("NFC", text)
    if len(normalized.split()) > 1200:
        raise ValueError("draft exceeds the 1200-word limit")
    # Normalization can compose multiple code points. Retain exact boundary mapping.
    offsets = [0] * (len(normalized) + 1)
    if normalized == text:
        offsets = list(range(len(text) + 1))
    else:
        for original_end in range(1, len(text) + 1):
            offsets[len(unicodedata.normalize("NFC", text[:original_end]))] = original_end
    if previous:
        previous = upgrade_snapshot(previous)
    raw = paragraph_spans(normalized)
    if normalized.strip() and not raw:
        raise ValueError("nonempty draft has no analyzable blocks")
    old = previous.blocks if previous else []
    old_counts = Counter(block.text_hash for block in old)
    new_counts = Counter(text_hash(normalized[start:end]) for start, end in raw)
    used: set[str] = set()
    ambiguous = False
    blocks = []
    changed, moved = [], []
    for order, (start, end) in enumerate(raw):
        content = normalized[start:end]
        hashed = text_hash(content)
        identical = [block for block in old if block.text_hash == hashed and block.id not in used]
        selected = None
        if len(identical) == 1 and old_counts[hashed] == new_counts[hashed] == 1:
            selected = identical[0]
        elif identical:
            ambiguous = True
        else:
            candidates = sorted(
                (
                    (
                        SequenceMatcher(
                            None, block.text.split(), content.split(), autojunk=False
                        ).ratio(),
                        block.id,
                    )
                    for block in old
                    if block.id not in used
                ),
                reverse=True,
            )
            if candidates and candidates[0][0] >= 0.8:
                if len(candidates) == 1 or candidates[0][0] - candidates[1][0] >= 0.1:
                    selected = next(block for block in old if block.id == candidates[0][1])
                else:
                    ambiguous = True
        block_id = (
            selected.id if selected else str(uuid5(NAMESPACE_URL, f"{draft_id}:block:{order}"))
        )
        if selected:
            used.add(block_id)
            if selected.order != order:
                moved.append(block_id)
        if selected is None or selected.text_hash != hashed:
            changed.append(block_id)
        blocks.append(
            DraftBlock(
                id=block_id,
                order=order,
                text=content,
                start=start,
                end=end,
                text_hash=hashed,
            )
        )
    deleted = [block.id for block in old if block.id not in used]
    block_ratio = min(1.0, max(len(changed), len(deleted)) / max(len(old), len(blocks), 1))
    old_words = previous.text.split() if previous else []
    new_words = normalized.split()
    edits = SequenceMatcher(None, old_words, new_words, autojunk=False).get_opcodes()
    removed = sum(b - a for op, a, b, _, _ in edits if op != "equal")
    added = sum(d - c for op, _, _, c, d in edits if op != "equal")
    ratio = min(1.0, max(removed, added) / max(len(old_words), len(new_words), 1))
    sentences, changed_s, deleted_s, affected_s, replacements, sentence_ambiguity = _sentences(
        draft_id, normalized, blocks, previous
    )
    ambiguous = ambiguous or sentence_ambiguity
    reasons = []
    if previous is None:
        reasons.append("first_draft")
    if final_review:
        reasons.append("final_review")
    if ambiguous:
        reasons.append("ambiguous_alignment")
    if ratio >= 0.3:
        reasons.append("word_change_at_least_30_percent")
    same = previous is not None and previous.content_hash == text_hash(normalized)
    return DraftSnapshot(
        id=draft_id,
        student_id=student_id,
        task_id=task_id,
        version=version,
        text=normalized,
        original_text=text,
        content_hash=text_hash(normalized),
        original_offsets=offsets,
        blocks=blocks,
        sentences=sentences,
        snapshot_version=SNAPSHOT_VERSION,
    ), ChangeSet(
        changed_block_ids=changed,
        deleted_block_ids=deleted,
        moved_block_ids=moved,
        ambiguous=ambiguous,
        ratio=ratio,
        identical=same,
        full_review=bool(reasons),
        full_review_reasons=reasons,
        block_ratio=block_ratio,
        changed_sentence_ids=changed_s,
        deleted_sentence_ids=deleted_s,
        affected_sentence_ids=affected_s,
        sentence_replacements=replacements,
    )


def anchor(
    draft: DraftSnapshot,
    quote: str,
    block_ids: list[str] | None = None,
    *,
    sentence_ids: list[str] | None = None,
) -> EvidenceAnchor | None:
    if not quote:
        return None
    candidates = []
    for block in draft.blocks:
        if block_ids is not None and block.id not in block_ids:
            continue
        start = block.text.find(quote)
        while start >= 0:
            absolute = block.start + start
            if sentence_ids is None or any(
                value.id in sentence_ids
                and value.start <= absolute
                and absolute + len(quote) <= value.end
                for value in draft.sentences
            ):
                candidates.append((block, start))
            start = block.text.find(quote, start + 1)
    if len(candidates) > 1 and sentence_ids and quote.isalpha():
        # A whole-word grammar quote may also occur inside unrelated words.
        # Require one exact standalone occurrence within the original sentence scope.
        standalone = [
            (block, pos)
            for block, pos in candidates
            if (not pos or not block.text[pos - 1].isalnum())
            and (pos + len(quote) == len(block.text) or not block.text[pos + len(quote)].isalnum())
        ]
        if len(standalone) == 1:
            candidates = standalone
    if len(candidates) != 1:
        return None
    block, relative = candidates[0]
    start = block.start + relative
    return EvidenceAnchor(
        draft_id=draft.id,
        draft_version=draft.version,
        block_id=block.id,
        exact=quote,
        prefix=draft.text[max(block.start, start - 40) : start],
        suffix=draft.text[start + len(quote) : min(block.end, start + len(quote) + 40)],
        start=start,
        end=start + len(quote),
    )


def validate_anchor(draft: DraftSnapshot, value: EvidenceAnchor) -> bool:
    return (
        value.draft_id == draft.id
        and value.draft_version == draft.version
        and any(
            block.id == value.block_id and block.start <= value.start < value.end <= block.end
            for block in draft.blocks
        )
        and draft.text[value.start : value.end] == value.exact
    )


def relocate(
    finding: Finding,
    draft: DraftSnapshot,
    changes: ChangeSet,
    *,
    allow_pending: bool = False,
) -> Finding | None:
    if (finding.verification_status != "verified" and not allow_pending) or changes.full_review:
        return None
    if finding.kind == "grammar" and finding.sentence_ids:
        sentences = {value.id: value for value in draft.sentences}
        if (
            not set(finding.sentence_ids) <= sentences.keys()
            or set(finding.sentence_ids) & set(changes.affected_sentence_ids)
            or finding.scope not in {"expression", "sentence"}
        ):
            return None
        grammar_anchors = []
        for evidence in finding.anchors:
            located = None
            if (
                len(finding.sentence_ids) == len(finding.anchors) == 1
                and finding.context_text == sentences[finding.sentence_ids[0]].text
                and finding.context_offset is not None
            ):
                sentence = sentences[finding.sentence_ids[0]]
                start = sentence.start + finding.context_offset
                if draft.text[start : start + len(evidence.exact)] == evidence.exact:
                    located = evidence.model_copy(
                        update={
                            "draft_id": draft.id,
                            "draft_version": draft.version,
                            "block_id": sentence.block_id,
                            "start": start,
                            "end": start + len(evidence.exact),
                            "prefix": draft.text[max(sentence.start, start - 40) : start],
                            "suffix": draft.text[
                                start + len(evidence.exact) : min(
                                    sentence.end, start + len(evidence.exact) + 40
                                )
                            ],
                        }
                    )
            if located is None:
                located = anchor(draft, evidence.exact, sentence_ids=finding.sentence_ids)
            if located is None:
                return None
            grammar_anchors.append(located)
        if not grammar_anchors:
            return None
        return finding.model_copy(
            update={
                "id": uuid5(NAMESPACE_URL, f"{draft.id}:{finding.issue_id}"),
                "anchors": grammar_anchors,
                "origin_finding_id": finding.id,
                "dependencies": list(dict.fromkeys(value.block_id for value in grammar_anchors)),
            }
        )
    affected = set(changes.changed_block_ids + changes.deleted_block_ids + changes.moved_block_ids)
    if finding.context_text and finding.context_offset is not None and len(finding.anchors) == 1:
        block = next(
            (value for value in draft.blocks if value.id == finding.anchors[0].block_id), None
        )
        context_anchor = anchor(draft, finding.context_text, [block.id]) if block else None
        if context_anchor and block:
            old = finding.anchors[0]
            start = context_anchor.start + finding.context_offset
            if draft.text[start : start + len(old.exact)] == old.exact:
                relocated_anchor = old.model_copy(
                    update={
                        "draft_id": draft.id,
                        "draft_version": draft.version,
                        "start": start,
                        "end": start + len(old.exact),
                        "prefix": draft.text[max(block.start, start - 40) : start],
                        "suffix": draft.text[
                            start + len(old.exact) : min(block.end, start + len(old.exact) + 40)
                        ],
                    }
                )
                return finding.model_copy(
                    update={"anchors": [relocated_anchor], "origin_finding_id": finding.id}
                )
    if affected.intersection(finding.dependencies):
        return None
    if finding.scope == "whole_draft" and not changes.identical:
        return None
    relocated = [anchor(draft, item.exact, [item.block_id]) for item in finding.anchors]
    if any(item is None for item in relocated):
        return None
    if not relocated and finding.absence_evidence is None:
        return None
    return finding.model_copy(
        update={
            "id": uuid5(NAMESPACE_URL, f"{draft.id}:{finding.issue_id}"),
            "anchors": relocated,
            "origin_finding_id": finding.id,
        }
    )


def changed_sentences(text: str, previous_text: str | None) -> list[tuple[int, int]]:
    current = sentence_spans(text)
    if previous_text is None:
        return current
    old = [_sentence_key(previous_text[start:end]) for start, end in sentence_spans(previous_text)]
    new = [_sentence_key(text[start:end]) for start, end in current]
    affected: set[int] = set()
    for op, _a, _b, start, end in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if op != "equal":
            affected.update(range(max(0, start - 1), min(len(new), end + 1)))
    return [current[index] for index in sorted(affected)]


def utf16_span(draft: DraftSnapshot, value: EvidenceAnchor) -> tuple[int, int]:
    if not validate_anchor(draft, value):
        raise ValueError("anchor does not belong to this draft")
    return (
        len(draft.original_text[: draft.original_offsets[value.start]].encode("utf-16-le")) // 2,
        len(draft.original_text[: draft.original_offsets[value.end]].encode("utf-16-le")) // 2,
    )
