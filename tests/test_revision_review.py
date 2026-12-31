import asyncio
from types import SimpleNamespace
from uuid import uuid4

from app.tutor.alignment import anchor, snapshot
from app.tutor.revision_review import review_previous
from app.tutor.schemas import DiagnosisResult, Finding, RevisionReview


def drafts(before, after):
    ids = dict(student_id=uuid4(), task_id=uuid4())
    old, _ = snapshot(**ids, draft_id=uuid4(), version=1, text=before)
    new, _ = snapshot(**ids, draft_id=uuid4(), version=2, text=after, previous=old)
    return old, new


def issue(old, quote, fix=None):
    return Finding(
        kind="grammar" if fix else "structure",
        issue_type="preposition" if fix else "language_collocation",
        scope="expression",
        anchors=[anchor(old, quote)],
        dependencies=[],
        explanation="Check wording",
        verification_status="verified",
        expected_correction=fix,
    )


def run(old, new, issues, gateway, current=None):
    prior = SimpleNamespace(draft=old, findings=issues, issue_reviews=[])
    results = [
        DiagnosisResult(
            job_id=kind,
            kind=kind,
            draft_id=new.id,
            draft_version=2,
            analyzed_block_ids=[],
            status="complete",
            language_status="complete",
        )
        for kind in ("grammar", "structure")
    ]
    return asyncio.run(review_previous(prior, new, results, current or [], gateway))


def test_local_edits_survive_other_rewrites_and_repeated_percent():
    old, new = drafts(
        "90 percents agreed. 75 percent adults agreed.",
        "In total, 90 percent agreed. About 75 percent of adults agreed.",
    )
    rows = run(
        old, new, [issue(old, "percents", "percent"), issue(old, "adults", "of adults")], None
    )
    assert [(r.status, r.quote) for r in rows] == [
        ("resolved", "percent"),
        ("resolved", "of adults"),
    ]


class Answers:
    def __init__(self, batches):
        self.batches = iter(batches)
        self.requests = []

    async def call(self, **kwargs):
        self.requests.append([i["issue_id"] for i in kwargs["payload"]["issues"]])
        return RevisionReview(decisions=next(self.batches))


def decision(item, quote, status="resolved"):
    return dict(issue_id=item.issue_id, status=status, quote=quote, reason="checked")


def test_retry_only_missing_and_reject_unrelated_quote():
    old, new = drafts(
        "We made restrictions. I am informed. We agree.",
        "We imposed restrictions. As far as I know. We agree.",
    )
    a, b = issue(old, "made"), issue(old, "I am informed")
    gateway = Answers([[decision(a, "imposed restrictions")], [decision(b, "We agree")]])
    rows = run(old, new, [a, b], gateway)
    assert gateway.requests == [[str(a.issue_id), str(b.issue_id)], [str(b.issue_id)]]
    assert [r.status for r in rows] == ["resolved", "uncertain"]


def test_duplicate_and_omission_never_close_issue():
    old, new = drafts("We made restrictions.", "We imposed restrictions.")
    a = issue(old, "made")
    gateway = Answers([[decision(a, "imposed")] * 2, []])
    rows = run(old, new, [a], gateway)
    assert len(rows) == 1 and rows[0].status == "uncertain"
    assert "遗漏" in rows[0].reason


def test_persistent_requires_current_diagnosis_and_links_identity():
    old, new = drafts("We made restrictions.", "We did restrictions.")
    a = issue(old, "made")
    current = issue(new, "did")
    answer = decision(a, "did restrictions", "persistent")
    rows = run(old, new, [a], Answers([[answer]]), [current])
    assert rows[0].status == "persistent" and current.issue_id == a.issue_id
    assert run(old, new, [a], Answers([[answer], [answer]]))[0].status == "uncertain"
