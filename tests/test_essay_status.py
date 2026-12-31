import asyncio
from types import SimpleNamespace
from uuid import UUID, uuid4

from app.domain.enums import TeachingMode, TeachingStage
from app.models import DraftRecord, TeachingSessionRecord, WorkflowEventRecord
from app.tutor.alignment import snapshot
from app.tutor.diagnostics import language_worker
from app.tutor.essay_status import estimate_essay_status, finding_dimension
from app.tutor.models import DiagnosisReportRecord
from app.tutor.schemas import CandidateFinding, DiagnosisTask, TaskSpec, WorkerJudgement
from test_v038 import client, workspace  # noqa: F401


def report(results, findings, version=4):
    return SimpleNamespace(
        draft_version=version, payload={"results": results, "findings": findings}
    )


def test_estimates_each_dimension_from_current_report_and_labels_pending():
    value = report(
        [{"kind": "content", "status": "complete"}, {"kind": "structure", "status": "complete"}],
        [
            {
                "id": "1",
                "kind": "content",
                "severity": "moderate",
                "verification_status": "pending_review",
            },
            {
                "id": "2",
                "kind": "content",
                "severity": "minor",
                "verification_status": "pending_review",
            },
            {
                "id": "3",
                "kind": "structure",
                "severity": "moderate",
                "verification_status": "verified",
            },
            {
                "id": "4",
                "kind": "grammar",
                "severity": "blocking",
                "verification_status": "verified",
            },
        ],
    )
    result = estimate_essay_status(value, 4)
    assert result is not None
    content, structure = result.dimensions[:2]
    assert (content.score, content.verified_count, content.pending_count) == (None, 0, 2)
    assert (structure.score, structure.verified_count, structure.pending_count) == (None, 1, 0)
    assert estimate_essay_status(value, 5) is None
    assert estimate_essay_status(None, 4) is None


def test_pending_details_keep_old_advice_but_only_quote_current_evidence():
    from app.api.workflow import _diagnosis_summary
    from app.tutor.alignment import anchor

    draft, _ = snapshot(
        draft_id=uuid4(), task_id=uuid4(), student_id=uuid4(), version=4, text="My town."
    )
    quote = anchor(draft, "My town").model_dump(mode="json")
    item = dict(
        kind="structure",
        issue_type="language_clarity",
        verification_status="pending_review",
        explanation="检查表达",
        anchors=[quote],
        issue_id="current",
    )
    old = dict(
        item, issue_id="old", origin_finding_id="prior", anchors=[dict(quote, draft_version=3)]
    )
    value = report([], [item, old, old, dict(item, verification_status="verified")])
    value.status = "partial"
    value.payload["draft"] = draft.model_dump(mode="json")
    details = _diagnosis_summary(value, TeachingMode.GUIDED)["pending"]
    assert len(details) == 2
    assert details[0]["dimension"] == "language"
    assert details[0]["quotes"] == ["My town"]
    assert details[1]["from_previous"] and not details[1]["quotes"]
    assert _diagnosis_summary(value, TeachingMode.INDEPENDENT)["pending"] == []


def test_incomplete_or_missing_branches_never_receive_a_score():
    value = report([{"kind": "content", "status": "partial"}], [])
    result = estimate_essay_status(value, 4)
    assert result is not None
    assert [(item.status, item.score) for item in result.dimensions] == [
        ("partial", None),
        ("unavailable", None),
        ("unavailable", None),
        ("unavailable", None),
    ]
    del value.payload["findings"]
    value.payload["results"][0]["status"] = "complete"
    result = estimate_essay_status(value, 4)
    assert result is not None and all(item.score is None for item in result.dimensions)


def test_four_scores_distinguish_expression_from_grammar_and_optional_polish():
    branches = [
        {"kind": "grammar", "status": "complete"},
        {"kind": "content", "status": "complete"},
        {"kind": "structure", "status": "partial", "language_status": "complete"},
    ]
    findings = [
        {
            "kind": "grammar",
            "issue_type": "past_tense",
            "severity": "minor",
            "verification_status": "verified",
        },
        {"kind": "grammar", "issue_type": "preposition", "explanation": "More idiomatic here."},
        {
            "kind": "structure",
            "issue_type": "language_word_choice",
            "severity": "moderate",
            "verification_status": "verified",
        },
    ]
    status = estimate_essay_status(report(branches, findings), 4)
    assert status is not None
    assert {row.dimension: row.score for row in status.dimensions} == {
        "grammar": None,
        "language": None,
        "structure": None,
        "content": None,
    }
    historic = estimate_essay_status(report([{"kind": "structure", "status": "complete"}], []), 4)
    assert historic and historic.dimensions[3].status == "unavailable"


def test_language_review_has_its_own_paragraph_coverage_and_quoted_evidence():
    draft, _ = snapshot(
        draft_id=uuid4(),
        task_id=uuid4(),
        student_id=uuid4(),
        version=1,
        text="I returned to my settlement.\n\nMy parents were waiting.",
    )
    task = DiagnosisTask(
        job_id="test",
        request_id=uuid4(),
        kind="language",
        draft=draft,
        task=TaskSpec(
            id=draft.task_id, prompt="Write about your hometown.", genre="narrative", grade=9
        ),
        analyzed_block_ids=[b.id for b in draft.blocks],
    )
    finding = CandidateFinding(
        issue_type="language_word_choice",
        scope="expression",
        quotes=["my settlement"],
        block_ids=["p0"],
        explanation="这里要表达家乡，settlement 没有说清这层关系。",
    )

    class Gateway:
        calls = 1

        def __init__(self, coverage, candidate):
            self.coverage = coverage
            self.candidate = candidate

        async def call(self, **kwargs):
            return WorkerJudgement(
                checked_block_ids=self.coverage,
                complete=True,
                findings=[self.candidate],
            )

    def check(coverage, candidate=finding):
        return asyncio.run(language_worker(task, Gateway(coverage, candidate), []))

    full = check(["p0", "p1"])
    assert full.status == "complete"
    assert full.analyzed_block_ids == task.analyzed_block_ids
    assert finding_dimension(full.findings[0]) == "language"
    assert full.findings[0].verification_status == "verified"
    assert full.findings[0].anchors[0].exact == "my settlement"
    partial = check(["p1", "unassigned"])
    assert partial.status == "partial"
    assert partial.findings[0].verification_status == "pending_review"
    invented = check(["p0", "p1"], finding.model_copy(update={"quotes": ["invented wording"]}))
    assert invented.findings[0].verification_status == "pending_review"


def test_same_issue_is_not_counted_twice_and_scores_are_bounded():
    repeated = [{"issue_id": "same", "kind": "content", "severity": "blocking"}] * 2
    others = [{"issue_id": str(i), "kind": "content", "severity": "blocking"} for i in range(8)]
    for item in repeated + others:
        item["verification_status"] = "verified"
    result = estimate_essay_status(report([{"kind": "content", "status": "complete"}], repeated), 4)
    assert result is not None and result.dimensions[0].verified_count == 1
    result = estimate_essay_status(report([{"kind": "content", "status": "complete"}], others), 4)
    assert result is not None and result.dimensions[0].verified_count == 8


def test_workspace_returns_scores_only_for_the_current_draft(client):  # noqa: F811
    student, session_id, headers = workspace(client)
    draft_id, event_id = uuid4(), uuid4()
    with client.app.state.sessions.begin() as db:
        session = db.get(TeachingSessionRecord, UUID(session_id))
        draft = DraftRecord(
            id=draft_id,
            student_id=UUID(student),
            task_id=session.task_id,
            version=1,
            content="A test essay.",
        )
        db.add(draft)
        db.add(
            WorkflowEventRecord(
                id=event_id,
                session_id=session.id,
                student_id=UUID(student),
                payload={"kind": "response"},
                stage_before="content_expansion",
            )
        )
        db.flush()
        session.stage = TeachingStage.CONTENT_EXPANSION
        session.current_draft_id = draft_id
        db.add(
            DiagnosisReportRecord(
                request_id=event_id,
                draft_id=draft_id,
                student_id=UUID(student),
                task_id=session.task_id,
                draft_version=1,
                status="partial",
                payload={
                    "results": [
                        {"kind": "content", "status": "complete"},
                        {"kind": "structure", "status": "partial"},
                    ],
                    "findings": [
                        {
                            "id": "issue",
                            "kind": "content",
                            "severity": "minor",
                            "verification_status": "pending_review",
                        }
                    ],
                },
            )
        )
    response = client.get(
        f"/sessions/{session_id}", headers=headers, params={"student_id": student}
    )
    assert response.status_code == 200, response.text
    score = response.json()["essay_status"]
    assert score["draft_version"] == 1
    assert score["dimensions"][0]["score"] is None
    assert score["dimensions"][0]["pending_count"] == 1
    assert score["dimensions"][1]["score"] is None
    with client.app.state.sessions.begin() as db:
        db.get(TeachingSessionRecord, UUID(session_id)).mode = TeachingMode.INDEPENDENT
    response = client.get(
        f"/sessions/{session_id}", headers=headers, params={"student_id": student}
    )
    assert response.json()["essay_status"] is None


def test_quality_requires_complete_current_evidence_and_uses_server_weights():
    from app.tutor.writing_rubric import CRITERIA, VERSION

    assert all(sum(row[1] for row in group.values()) == 100 for group in CRITERIA.values())
    branch = dict(
        kind="language", status="complete", draft_id="d", draft_version=4, rubric_version=VERSION
    )
    saved = report([branch], [])
    saved.payload["draft"] = dict(id="d", version=4, text="Dear Council, I disagree.")
    rows = [
        dict(code=code, level=5, reason="符合写信目的。", quote="Dear Council")
        for code in CRITERIA["language"]
    ]

    def score(items):
        branch["ratings"] = items
        return estimate_essay_status(saved, 4).dimensions[3].score

    assert score(rows) == 100
    assert score(rows[:-1] + [dict(rows[-1], level=2)]) == 88
    assert score(rows[:-1]) is None
    assert score(rows + rows[:1]) is None
    for invalid in (dict(level=6), dict(level=True), dict(reason=" "), dict(quote="invented")):
        assert score([dict(rows[0], **invalid), *rows[1:]]) is None
    saved.payload["findings"] = [dict(kind="language", verification_status="pending_review")]
    assert score(rows) == 100
    saved.payload["findings"][0]["verification_status"] = "verified"
    assert score(rows) is None
    saved.payload["findings"] = []
    branch["draft_version"] = 3
    assert score(rows) is None
