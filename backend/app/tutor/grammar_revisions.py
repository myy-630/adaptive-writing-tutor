"""Check which anchored grammar edits the learner actually applied between drafts."""

from collections import defaultdict
from uuid import UUID

from app.tutor.alignment import validate_anchor
from app.tutor.schemas import DiagnosisTask, DraftSentence, DraftSnapshot, Finding


def _applied_edits(
    source: DraftSentence, current: DraftSentence, issues: list[Finding]
) -> list[tuple[int, bool]] | None:
    """Match the entire sentence using only original text and the known replacements."""
    if source.text == current.text:
        return [(f.anchors[0].start - source.start, False) for f in issues]
    # Each offset in the new text has at most one unambiguous way to reach it.
    # This also supports deletion and replacements which share the original prefix.
    paths: dict[int, list[tuple[int, bool]] | None] = {0: []}
    cursor = 0
    for issue in issues:
        a = issue.anchors[0]
        begin, end = a.start - source.start, a.end - source.start
        if begin < cursor:
            return None
        gap = source.text[cursor:begin]
        next_paths: dict[int, list[tuple[int, bool]] | None] = {}
        for offset, path in paths.items():
            if not current.text.startswith(gap, offset):
                continue
            start = offset + len(gap)
            for applied, word in [(False, a.exact), (True, issue.expected_correction)]:
                if word is not None and current.text.startswith(word, start):
                    stop = start + len(word)
                    next_paths[stop] = (
                        [*path, (start, applied)]
                        if path is not None and stop not in next_paths
                        else None
                    )
        paths, cursor = next_paths, end
    tail = source.text[cursor:]
    if not current.text.endswith(tail):
        return None
    return paths.get(len(current.text) - len(tail))


def reconcile_known_grammar(
    task: DiagnosisTask, prior: list[Finding], previous: DraftSnapshot | None, checked: set[str]
) -> tuple[list[Finding], set[UUID]]:
    previous = previous or task.draft
    groups: dict[str, list[Finding]] = defaultdict(list)
    sources = {s.id: s for s in previous.sentences}
    for issue in prior:
        if (
            issue.kind == "grammar"
            and issue.verification_status == "verified"
            and len(issue.anchors) == 1
            and issue.expected_correction is not None
            and issue.expected_correction != issue.anchors[0].exact
            and validate_anchor(previous, issue.anchors[0])
        ):
            a = issue.anchors[0]
            source = next(
                (s for s in sources.values() if s.start <= a.start < a.end <= s.end), None
            )
            if source:
                groups[source.id].append(issue)
    unresolved, resolved = [], set()
    for sid, issues in groups.items():
        source = sources[sid]
        issues.sort(key=lambda f: f.anchors[0].start)
        targets = {sid} | {
            s
            for issue in issues
            for s in task.grammar_issue_sentence_ids.get(str(issue.issue_id), [])
        }
        matches = [
            (sentence, edits)
            for sentence in task.draft.sentences
            if sentence.id in targets
            and sentence.id in task.analyzed_sentence_ids
            and (edits := _applied_edits(source, sentence, issues)) is not None
        ]
        if len(matches) != 1:
            continue
        current, edits = matches[0]
        for issue, (offset, applied) in zip(issues, edits, strict=True):
            if applied:
                if current.id in checked:
                    resolved.add(issue.issue_id)
                continue
            old = issue.anchors[0]
            start, end = current.start + offset, current.start + offset + len(old.exact)
            evidence = old.model_copy(
                update={
                    "draft_id": task.draft.id,
                    "draft_version": task.draft.version,
                    "block_id": current.block_id,
                    "start": start,
                    "end": end,
                    "prefix": task.draft.text[max(current.start, start - 40) : start],
                    "suffix": task.draft.text[end : min(current.end, end + 40)],
                }
            )
            if validate_anchor(task.draft, evidence):
                unresolved.append(
                    issue.model_copy(
                        update={
                            "anchors": [evidence],
                            "origin_finding_id": issue.id,
                            "sentence_ids": [current.id],
                            "dependencies": [current.block_id],
                            "context_text": current.text,
                            "context_offset": offset,
                        }
                    )
                )
    return unresolved, resolved
