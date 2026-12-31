import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest
from app.tutor.alignment import snapshot
from app.tutor.content_guidance import point_checks, structure_suggestions
from app.tutor.diagnostics import candidate_finding
from app.tutor.discourse import (
    checked_points,
    consolidate,
    inspect_links,
    merge_related,
    recover_points,
)
from app.tutor.schemas import CandidateFinding, DiagnosisResult, DiagnosisTask, PointCheck, TaskSpec


def task(text="I support a trial. However, I also like the idea.", kind="structure"):
    key = uuid4()
    draft, _ = snapshot(draft_id=uuid4(), student_id=uuid4(), task_id=key, version=1, text=text)
    return DiagnosisTask(
        job_id="test",
        request_id=uuid4(),
        kind=kind,
        draft=draft,
        task=TaskSpec(
            id=key, prompt="Describe a trip. Explain what you learned.", genre="essay", grade=9
        ),
        analyzed_block_ids=[b.id for b in draft.blocks],
    )


def finding(t, kind, issue, quotes):
    return candidate_finding(
        t.model_copy(update={"kind": kind}),
        CandidateFinding(
            issue_type=issue,
            scope="paragraph",
            quotes=quotes,
            block_ids=t.analyzed_block_ids,
            explanation="Check the relation.",
        ),
    )


class Gate:
    calls = 0
    max_calls = 2

    def __init__(self, reply):
        self.reply = reply

    async def call(self, *, response_type, **kwargs):
        self.calls += 1
        if self.reply is None:
            raise TimeoutError()
        return response_type.model_validate(self.reply)


def test_advisory_absence_and_grounding():
    t = task(kind="content")
    p = PointCheck(
        prompt_quote="Explain what you learned.",
        requirement="学习收获",
        status="missing",
        reason="未找到收获",
    )
    assert checked_points(t, [p], True) == ([p], "complete")
    assert checked_points(t, [p], False)[0][0].status == "uncertain"
    assert checked_points(t, [p.model_copy(update={"prompt_quote": "Invented"})], True) == (
        [],
        "partial",
    )
    assert (
        checked_points(
            t, [p.model_copy(update={"status": "covered", "quotes": ["invented"]})], True
        )[0][0].status
        == "uncertain"
    )
    assert not t.task.teacher_reviewed and not t.task.required_points
    assert checked_points(t, None, True) == ([], "unavailable")


def test_recover_from_numbered_sources_only():
    t = task(kind="content")
    row = dict(
        prompt_ids=[1], requirement="学习收获", status="missing", sentence_ids=[], reason="未提及"
    )
    checks, status = asyncio.run(recover_points(t, Gate(dict(points=[row])), [], "partial"))
    assert status == "complete" and checks[0].prompt_quote == "Explain what you learned."
    for invalid in [dict(prompt_ids=[-1]), dict(sentence_ids=[999])]:
        assert asyncio.run(
            recover_points(t, Gate(dict(points=[dict(row, **invalid)])), [], "partial")
        ) == ([], "partial")


def test_link_requires_two_distinct_nearby_sentences_in_one_block():
    t = task()
    f = finding(t, "structure", "sentence_link", ["support a trial", "also like"])
    assert f.verification_status == "verified" and len(f.sentence_ids) == 2
    assert (
        finding(t, "structure", "sentence_link", ["support", "trial"]).verification_status
        == "pending_review"
    )
    other = task("First sentence.\n\nSecond sentence.")
    assert (
        finding(other, "structure", "sentence_link", ["First", "Second"]).verification_status
        == "pending_review"
    )


@pytest.mark.parametrize(
    ("obstacle", "reason", "n"),
    [
        (True, "转折词与补充关系不符", 1),
        (False, "请检查", 0),
        (True, "指代关系清晰，无理解障碍", 0),
    ],
)
def test_focused_read(obstacle, reason, n):
    t = task()
    branch = DiagnosisResult(
        job_id="s",
        kind="structure",
        draft_id=t.draft.id,
        draft_version=1,
        analyzed_block_ids=t.analyzed_block_ids,
        status="complete",
    )
    link = dict(
        first=0,
        second=1,
        relation="connector",
        obstructs_understanding=obstacle,
        explanation=reason,
    )
    result = asyncio.run(
        inspect_links(t, branch, Gate(dict(links=[link, link, dict(link, second=9)])))
    )
    assert len(result.findings) == n
    assert asyncio.run(inspect_links(t, branch, Gate(None))) == branch


def test_merge_preserves_raw_and_independent_evidence():
    t = task("I support a trial.\n\nWe should collect data.\n\nI oppose a trial.")
    quotes = ["I support", "I oppose"]
    a = finding(t, "content", "contradictory_claims", quotes)
    b = finding(t, "structure", "intro_conclusion_mismatch", quotes)
    c = finding(t, "structure", "transition_break", ["collect data", "I oppose"])
    b.severity = "blocking"
    merged = consolidate(t.draft, [a, b, c])
    assert len(merged) == 2 and merged[0].severity == "blocking"
    assert merged[0].merged_issue_types == [b.issue_type] and not a.merged_issue_types
    assert asyncio.run(merge_related(t.draft, [a, b, c], Gate(None))) == merged

    def review(same):
        return Gate(
            dict(
                decisions=[
                    dict(pair=0, same_problem=True, same_revision=same, reason="same change")
                ]
            )
        )

    assert asyncio.run(merge_related(t.draft, [a, b, c], review(False))) == merged
    one = asyncio.run(merge_related(t.draft, [a, b, c], review(True)))
    assert len(one) == 1 and one[0].issue_id == a.issue_id
    assert set(one[0].merged_issue_types) == {b.issue_type, c.issue_type}


def test_session_helpers_only_expose_saved_version():
    t = task()
    f = finding(t, "structure", "sentence_link", ["support a trial", "also like"])
    r = SimpleNamespace(
        draft_version=1,
        payload=dict(
            results=[dict(kind="content", status="complete", point_checks=[{"status": "covered"}])],
            findings=[f.model_dump(mode="json")],
        ),
    )
    assert len(point_checks(r, SimpleNamespace(version=1))) == 1
    assert len(structure_suggestions(r, SimpleNamespace(version=1))) == 1
    assert not point_checks(r, SimpleNamespace(version=2))
    assert not structure_suggestions(r, SimpleNamespace(version=2))


def test_full_report_combines_without_losing_branch_evidence():
    from app.services.grammar.analyzer import GrammarAnalyzer
    from app.tutor.diagnosis_graph import DiagnosisWorkflow
    from app.tutor.schemas import ContentStep, WorkerJudgement
    from test_v038 import Provider, RuleGraph

    t = task("I support a trial.\n\nI oppose a trial.")
    draft, changes = snapshot(
        draft_id=t.draft.id,
        student_id=t.draft.student_id,
        task_id=t.task.id,
        version=1,
        text=t.draft.text,
    )

    class Model(Provider):
        async def generate_structured(self, *, system_prompt, user_prompt, response_type):
            if response_type in (ContentStep, WorkerJudgement):
                content = response_type is ContentStep
                return response_type(
                    **(
                        {"action": "finish"}
                        if content
                        else {"checked_language_block_ids": ["p0", "p1"]}
                    ),
                    complete=True,
                    checked_block_ids=["p0", "p1"],
                    findings=[
                        dict(
                            issue_type="contradictory_claims"
                            if content
                            else "intro_conclusion_mismatch",
                            scope="whole_draft",
                            quotes=["I support a trial.", "I oppose a trial."],
                            block_ids=["p0", "p1"],
                            explanation="Inconsistent position",
                        )
                    ],
                )
            return await super().generate_structured(
                system_prompt=system_prompt, user_prompt=user_prompt, response_type=response_type
            )

    class Store:
        def prepare(self, *args, **kwargs):
            return draft, changes, None, None

        def task(self, key):
            return t.task

        def report_for_request(self, key):
            return None

        def branch(self, key):
            return None

        def save_branch(self, r):
            return r

        def save_report(self, r, prior):
            return r

    graph = DiagnosisWorkflow(Store(), Model(), GrammarAnalyzer(RuleGraph()))
    report = asyncio.run(graph.run(uuid4(), draft.id, draft.student_id))
    deep = [f for f in report.findings if f.kind != "grammar"]
    assert len(deep) == 1 and deep[0].merged_issue_types == ["intro_conclusion_mismatch"]
    assert sum(len(r.findings) for r in report.results if r.kind != "grammar") == 2
