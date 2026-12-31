"""Sentence-scoped grammar routing and validated coverage reuse."""

from dataclasses import dataclass, field

from app.tutor.alignment import relocate
from app.tutor.schemas import ANALYZER_VERSION, SNAPSHOT_VERSION, DiagnosticKind, Finding


@dataclass
class GrammarScope:
    selected: list[str]
    reused: list[str]
    full_review: bool
    reasons: list[str]
    findings: list[Finding] = field(default_factory=list)
    issue_sentences: dict[str, list[str]] = field(default_factory=dict)


def grammar_scope(draft, changes, previous, prior) -> GrammarScope:
    ordered = [value.id for value in draft.sentences]
    current = set(ordered)
    result = (
        next((value for value in prior.results if value.kind == DiagnosticKind.GRAMMAR), None)
        if prior
        else None
    )
    compatible = (
        result is not None
        and result.analyzer_version == ANALYZER_VERSION
        and previous is not None
        and prior.draft.id == previous.id
        and prior.draft.snapshot_version == SNAPSHOT_VERSION
    )
    reasons = list(changes.full_review_reasons)
    full = changes.full_review or not compatible
    if not compatible:
        reasons.append("previous_grammar_coverage_unavailable")
    covered = (
        set(result.checked_sentence_ids + result.reused_sentence_ids)
        if compatible and result
        else set()
    )
    # Stable IDs are necessary but evidence text must still match the previous coverage.
    old_sentences = {value.id: value for value in previous.sentences} if previous else {}
    covered = {
        value.id
        for value in draft.sentences
        if value.id in covered
        and value.id in old_sentences
        and value.text == old_sentences[value.id].text
    }
    selected = current if full else set(changes.affected_sentence_ids) | (current - covered)
    issue_sentences, retained = {}, []
    for finding in prior.findings if prior else []:
        if finding.kind != DiagnosticKind.GRAMMAR:
            continue
        targets = set()
        for sentence_id in finding.sentence_ids:
            if sentence_id in current:
                targets.add(sentence_id)
            else:
                targets.update(changes.sentence_replacements.get(sentence_id, []))
        local_issue = finding.scope in {"expression", "sentence"}
        if not local_issue:
            if finding.scope == "whole_draft":
                targets = current
            else:
                blocks = {s.block_id for s in draft.sentences if s.id in targets}
                if not blocks and finding.verification_status == "verified":
                    full = True
                    reasons.append("previous_grammar_dependency_unmapped")
                targets.update(s.id for s in draft.sentences if s.block_id in blocks)
        issue_sentences[str(finding.issue_id)] = [value for value in ordered if value in targets]
        # Pending is an issue state, not missing sentence coverage. An ungrounded
        # candidate is carried forward by the merge without forcing a full scan.
        if (
            not finding.sentence_ids
            and finding.verification_status == "pending_review"
            and not full
        ):
            continue
        candidate = (
            relocate(finding, draft, changes, allow_pending=True)
            if compatible and not full and local_issue and targets <= covered
            else None
        )
        if (
            candidate is None
            and local_issue
            and finding.verification_status == "pending_review"
            and targets
            and targets == set(finding.sentence_ids)
            and targets <= covered
            and not targets.intersection(selected)
            and not full
        ):
            # No reliable quote to relocate: retain the uncertainty and scope,
            # never promote it to verified or resolved merely because text stayed.
            candidate = finding.model_copy(
                update={
                    "anchors": [],
                    "origin_finding_id": finding.id,
                    "dependencies": list(
                        dict.fromkeys(s.block_id for s in draft.sentences if s.id in targets)
                    ),
                }
            )
        if candidate and not selected.intersection(candidate.sentence_ids):
            retained.append(candidate)
        else:
            selected.update(targets)
            if not finding.sentence_ids:
                full = True
                reasons.append("previous_grammar_issue_without_sentence_scope")
    if full:
        selected = current
    else:
        extra = selected - set(changes.affected_sentence_ids)
        for index, value in enumerate(ordered):
            if value in extra:
                selected.update(ordered[max(0, index - 1) : index + 2])
    if selected == current and current:
        full = True
        if not reasons:
            reasons.append("context_covers_entire_draft")
    words = sum(len(value.text.split()) for value in draft.sentences if value.id in selected)
    if not full and words > 400:
        full, selected = True, current
        reasons.append("local_grammar_scope_over_400_words")
    if full:
        retained = []
    else:
        retained = [value for value in retained if not selected.intersection(value.sentence_ids)]
    return GrammarScope(
        selected=[value for value in ordered if value in selected],
        reused=[value for value in ordered if value in covered - selected],
        full_review=full,
        reasons=list(dict.fromkeys(reasons)),
        findings=retained,
        issue_sentences=issue_sentences,
    )
