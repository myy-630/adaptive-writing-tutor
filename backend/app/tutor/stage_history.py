"""Resolve visited stages and their last saved submissions from workflow events."""

from app.domain.enums import STAGE_ORDER, TeachingStage


def visited_stages(events, current_stage: TeachingStage) -> list[TeachingStage]:
    visited = {current_stage}
    for event in events:
        if not event.completed:
            continue
        for value in (event.stage_before, (event.result or {}).get("stage")):
            if value is None:
                continue
            try:
                visited.add(TeachingStage(value))
            except (ValueError, TypeError):
                continue
    return [stage for stage in STAGE_ORDER if stage in visited]


def stage_snapshot_event(events, stage: TeachingStage):
    """Prefer the last completed submission, or the latest saved attempt if unfinished."""
    if stage == TeachingStage.FINAL_EVALUATION:
        # A newly submitted rewrite supersedes the evaluation of the previous version.
        return next(
            (
                e
                for e in reversed(events)
                if e.completed and (e.result or {}).get("stage") == stage.value
            ),
            None,
        )
    # A second-draft diagnosis can revisit a stage completed much earlier. Its
    # incoming draft and hints are the relevant snapshot until the learner edits it.
    latest = next(
        (
            e
            for e in reversed(events)
            if e.completed and stage.value in (e.stage_before, (e.result or {}).get("stage"))
        ),
        None,
    )
    if latest and (latest.context_snapshot or {}).get("redraft_review"):
        return latest
    candidates = [
        event
        for event in events
        if event.completed
        and event.stage_before == stage.value
        and (event.payload or {}).get("kind") in {"response", "finalize", "continue_content"}
    ]
    if candidates and stage == TeachingStage.SECOND_DRAFT:
        return candidates[-1]
    passed = [event for event in candidates if (event.result or {}).get("stage_passed")]
    if passed or candidates:
        return (passed or candidates)[-1]
    entries = [
        event
        for event in events
        if event.completed and (event.result or {}).get("stage") == stage.value
    ]
    return entries[-1] if entries else None


def event_draft_id(event) -> str | None:
    return (event.context_snapshot or {}).get("draft_id") or (event.result or {}).get("draft_id")


def redraft_review_for(event, stage: TeachingStage, draft_id):
    if not event or not draft_id or not (event.context_snapshot or {}).get("redraft_review"):
        return None
    result = event.result or {}
    if result.get("stage") != stage.value or event_draft_id(event) != str(draft_id):
        return None
    if stage == TeachingStage.FINAL_EVALUATION or result.get("completed"):
        return None
    return {"stage": stage.value, "feedback": result.get("feedback", "")}


def stage_submission_event(events, stage: TeachingStage, draft_id=None):
    """Return the latest saved answers for this stage and draft, if available."""
    for event in reversed(events):
        if (
            event.completed
            and event.stage_before == stage.value
            and (event.payload or {}).get("kind") == "response"
            and (
                stage == TeachingStage.PROMPT_ANALYSIS
                or event_draft_id(event) == (str(draft_id) if draft_id else None)
            )
        ):
            return event
    return None


def second_draft_feedback(submission_event) -> str | None:
    stage = TeachingStage.SECOND_DRAFT.value
    if submission_event is None or submission_event.stage_before != stage:
        return None
    result = submission_event.result or {}
    if result.get("stage") != stage or result.get("stage_passed"):
        return None
    feedback = result.get("feedback")
    if feedback == "Write Draft 2 independently from the revision checklist.":
        return "请重新审题，完成第二稿后再提交。"
    return feedback
