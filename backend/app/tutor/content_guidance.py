"""Show content suggestions and safely recover an already-saved blocked revision."""

from sqlalchemy import select

from app.domain.enums import TeachingMode, TeachingStage
from app.models import WorkflowEventRecord
from app.tutor.stage_history import redraft_review_for
from app.workflows.schemas import ContentPlan

MESSAGES = {
    "off_topic": (
        "与主题的联系",
        "看看相关内容是否与题目中的经历或主题有关；如有需要，可以补充两者的联系。",
    ),
    "unsupported_claim": (
        "观点与依据",
        "找出支持这个观点的事实或经历，检查它们是否足以支持你的结论。",
    ),
    "example_not_explained": ("例子与想法的联系", "看看是否需要说明这个例子怎样支持自己的想法。"),
    "missing_required_point": ("题目要求", "对照原题，检查是否已经写到要求的要点。"),
    "contradictory_claims": ("内容是否一致", "回读相关内容，看看前后的表达是否一致。"),
}


def content_suggestions(report, draft):
    if not report or not draft or report.draft_version != draft.version:
        return []
    hints = []
    for finding in report.payload.get("findings", []):
        if finding.get("kind") != "content":
            continue
        category, advice = MESSAGES.get(
            finding.get("issue_type"), ("内容表达", "对照题目，检查这一处表达是否清楚。")
        )
        quotes = [
            a.get("exact")
            for a in finding.get("anchors", [])
            if a.get("exact") and a["exact"] in draft.content
        ]
        hints.append(
            {
                "category": category,
                "advice": advice,
                "pending": finding.get("verification_status") != "verified",
                "quote": quotes[0][:240] if quotes else None,
            }
        )
    return hints


def can_continue_content(db, session, draft, report):
    if (
        session.stage != TeachingStage.CONTENT_EXPANSION
        or session.mode == TeachingMode.INDEPENDENT
        or not draft
        or not report
        or report.draft_id != draft.id
        or report.draft_version != draft.version
    ):
        return False
    results = [item for item in report.payload.get("results", []) if item.get("kind") == "content"]
    if not results or any(item.get("status") != "complete" for item in results):
        return False
    findings = [
        item for item in report.payload.get("findings", []) if item.get("kind") == "content"
    ]
    if not findings or any(item.get("verification_status") == "verified" for item in findings):
        return False
    events = db.scalars(
        select(WorkflowEventRecord)
        .where(
            WorkflowEventRecord.session_id == session.id,
            WorkflowEventRecord.result["stage"].as_string() == session.stage.value,
            WorkflowEventRecord.result["draft_version"].as_integer() == draft.version,
            WorkflowEventRecord.completed.is_(True),
        )
        .order_by(WorkflowEventRecord.created_at.desc())
        .limit(100)
    ).all()
    if events and redraft_review_for(events[0], session.stage, draft.id):
        return False
    for event in events:
        payload = event.payload or {}
        before = payload.get("based_on_version")
        if (
            event.stage_before != TeachingStage.CONTENT_EXPANSION.value
            or (event.context_snapshot or {}).get("draft_id") != str(draft.id)
            or payload.get("kind") != "response"
            or not isinstance(before, int)
            or before >= draft.version
            or payload.get("text") != draft.content
            or (event.result or {}).get("feedback")
            != "当前版本仍有需要检查的问题，请查看对应提示。"
        ):
            continue
        try:
            ContentPlan.model_validate(payload.get("content_plan"))
        except ValueError:
            continue
        return True
    return False


def point_checks(report, draft):
    if not report or not draft or report.draft_version != draft.version:
        return []
    return [
        point
        for branch in report.payload.get("results", [])
        if branch.get("kind") == "content" and branch.get("status") != "failed"
        for point in branch.get("point_checks", [])
    ]


def structure_suggestions(report, draft):
    if not report or not draft or report.draft_version != draft.version:
        return []
    result = []
    for f in report.payload.get("findings", []):
        if f.get("kind") != "structure" or f.get("issue_type") != "sentence_link":
            continue
        quotes = [a["exact"] for a in f.get("anchors", []) if a.get("exact")]
        if len(quotes) == 2 and f.get("verification_status") == "verified":
            result.append(
                dict(
                    category="句间衔接",
                    advice=f["explanation"],
                    pending=False,
                    quote="” 和 “".join(quotes),
                )
            )
    return result
