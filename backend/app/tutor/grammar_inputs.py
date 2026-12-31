"""One sentence selection for deterministic rules and optional model auditing."""

import re

from app.core.errors import DomainError
from app.tutor.schemas import DiagnosisTask, DraftSentence, Finding, WorkerJudgement


def grammar_sentences(task: DiagnosisTask) -> list[DraftSentence]:
    ids = set(task.analyzed_sentence_ids)
    # Historic/direct callers without sentence coverage get the entire declared block scope.
    return [
        value
        for value in task.draft.sentences
        if value.block_id in task.analyzed_block_ids and (not ids or value.id in ids)
    ]


def needs_grammar_model(task: DiagnosisTask) -> bool:
    selected = {value.id for value in grammar_sentences(task)}
    pending_issue = any(
        selected.intersection(ids) for ids in task.grammar_issue_sentence_ids.values()
    )
    return (
        task.full_review
        or pending_issue
        or any(
            len(value.text.split()) > 35
            or len(re.findall(r"\b(?:because|although|which|who|when|if|that)\b", value.text, re.I))
            >= 2
            or re.search(r"\b(?:yesterday|last week)\b", value.text, re.I)
            for value in grammar_sentences(task)
        )
    )


def grammar_batches(task: DiagnosisTask) -> tuple[list[list[dict]], list[str]]:
    batches: list[list[dict]] = []
    current: list[dict] = []
    size, oversized = 0, []
    for value in grammar_sentences(task):
        count = len(value.text.split())
        if count > 400:
            oversized.append(value.id)
            continue
        if size + count > 400 and current:
            batches.append(current)
            current, size = [], 0
        current.append(
            {
                "block_id": value.block_id,
                "sentence_id": value.id,
                "text": value.text,
                "start": value.start,
                "end": value.end,
            }
        )
        size += count
    if current:
        batches.append(current)
    # Leave a retry slot on shorter full drafts. Reviewing several hundred words
    # in one response made the model overlook independent edits in dense prose.
    if task.full_review and len(batches) == 1 and len(current) > 1 and size >= 225:
        lengths = [len(sentence["text"].split()) for sentence in current]
        midpoint = size / 2
        left = 0
        for i, words in enumerate(lengths[:-1], start=1):
            left += words
            if left >= midpoint or left + lengths[i] / 2 >= midpoint:
                return [current[:i], current[i:]], oversized
    return batches, oversized


def grammar_payload(task: DiagnosisTask, prior: list[Finding], batch: list[dict]) -> dict:
    ids = {value["sentence_id"] for value in batch}
    sentence_alias = {value["sentence_id"]: f"s{i}" for i, value in enumerate(batch)}
    block_alias = {
        value: f"b{i}" for i, value in enumerate(dict.fromkeys(v["block_id"] for v in batch))
    }
    scoped_prior = [
        value
        for value in prior
        if value.kind == "grammar"
        and ids.intersection(task.grammar_issue_sentence_ids.get(str(value.issue_id), []))
    ]
    return {
        "task": {"genre": task.task.genre},
        "kind": "grammar",
        "blocks": [
            {
                **value,
                "sentence_id": sentence_alias[value["sentence_id"]],
                "block_id": block_alias[value["block_id"]],
            }
            for value in batch
        ],
        "previous_findings": [
            {
                "issue_id": str(value.issue_id),
                "issue_type": value.issue_type,
                "quotes": [a.exact for a in value.anchors],
                "correction": value.expected_correction,
                "sentence_ids": [
                    sentence_alias[s]
                    for s in task.grammar_issue_sentence_ids.get(str(value.issue_id), [])
                    if s in ids
                ],
                "status": value.verification_status,
                **({"reason": value.explanation} if not value.expected_correction else {}),
            }
            for value in scoped_prior
        ],
    }


def restore_grammar_references(judged: WorkerJudgement, batch: list[dict]) -> WorkerJudgement:
    """Resolve request-local aliases before the ordinary evidence/coverage checks."""
    sentences = {f"s{i}": value["sentence_id"] for i, value in enumerate(batch)}
    blocks = {f"b{i}": value for i, value in enumerate(dict.fromkeys(v["block_id"] for v in batch))}
    if (
        not set(judged.checked_sentence_ids) <= sentences.keys()
        or not set(judged.checked_block_ids) <= blocks.keys()
        or any(not set(f.block_ids) <= blocks.keys() for f in judged.findings)
        or any(
            f.grammar_sentence_id is not None and f.grammar_sentence_id not in sentences
            for f in judged.findings
        )
    ):
        raise DomainError("grammar_reference_out_of_scope", "Invalid grammar reference", 502)
    return judged.model_copy(
        update={
            "checked_sentence_ids": [sentences[s] for s in judged.checked_sentence_ids],
            "checked_block_ids": [blocks[b] for b in judged.checked_block_ids],
            "findings": [
                f.model_copy(
                    update={
                        "block_ids": [blocks[b] for b in f.block_ids],
                        "grammar_sentence_id": sentences.get(f.grammar_sentence_id)
                        if f.grammar_sentence_id is not None
                        else None,
                    }
                )
                for f in judged.findings
            ],
        }
    )
