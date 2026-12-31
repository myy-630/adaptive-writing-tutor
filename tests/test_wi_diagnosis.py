"""Offline invariants. No licensed corpus or model endpoint needed."""

import importlib
from pathlib import Path

import pytest
from app.services.evaluation.discourse_judge import Inventory, Review, candidates, grade


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/experiments"))
    return tuple(
        importlib.import_module("wi_diagnosis_" + part) for part in ("bench", "score", "judge")
    )


def test_source_alignment(bench):
    b, _, _ = bench
    assert b.align("It’s\n\n'fine'", r'It\u2019s "fine"') == 'It’s\n\n"fine"'
    assert b.align("bad text", "good text") is None


@pytest.mark.parametrize(
    ("text", "a", "b", "fix", "expected"),
    [
        ("She go home.", 0, 6, "She goes", (1, 2, "goes")),
        ("She runs.", 4, 8, "ran", (1, 2, "ran.")),
        ("I like cats", 2, 11, "like the cats", (2, 2, "the")),
        ("I like the cats", 7, 11, "", (2, 3, "")),
        ("I like like cats", 7, 11, "love", (2, 3, "love")),
    ],
)
def test_projection(bench, text, a, b, fix, expected):
    assert bench[1].project(text, text.split(), a, b, fix) == expected


def test_duplicate_pending_and_partial(bench):
    _, s, _ = bench
    f = dict(
        kind="grammar",
        verification_status="verified",
        expected_correction="goes",
        anchors=[dict(start=4, end=6, exact="go")],
    )
    d = dict(
        branches={"grammar": "partial"},
        findings=[f, f, dict(f, verification_status="pending_review")],
    )
    g = dict(
        tokens=["She", "go"],
        edits=[[1, 2, "goes", "R:VERB:SVA"], [2, 2, ".", "M:PUNCT"]],
        author="a",
    )
    row, _, _ = s.evaluate("She go", g, d)
    assert row["m2"] == [1, 1, 2] and row["pending"] == 1 and row["status"] == "partial"
    assert s.metrics(0, 0, 2)["precision"] is None
    assert s.metrics(0, 0, 2)["f05"] == 0
    assert s.interval([row, row]) is None
    f["anchors"][0]["exact"] = "wrong"
    with pytest.raises(ValueError, match="invalid anchor"):
        s.evaluate("She go", g, d)


CASE = dict(text="I agree.", prompt="Explain why.", genre="opinion")
EVIDENCE = dict(reason="No reason given", essay_quotes=["I agree."], prompt_quotes=["Explain why."])
INV = Inventory(issues=[dict(**EVIDENCE, dimension="content", issue="Missing reason")])
ITEM = dict(dimension="content", anchors=[], absence={"rationale": "Whole draft checked"})
RATING = dict(
    **EVIDENCE,
    id=0,
    match=0,
    necessary="yes",
    evidence="yes",
    duplicate=False,
    validity=5,
    specificity=4,
    helpfulness=3,
)


@pytest.mark.parametrize(
    ("patch", "gate"),
    [
        ({}, "pass"),
        ({"validity": 2}, "fail"),
        ({"duplicate": True}, "fail"),
        ({"necessary": "no"}, "fail"),
        ({"evidence": "unknown"}, "uncertain"),
        ({"essay_quotes": ["Explain why."]}, "uncertain"),
    ],
)
def test_review_gate(patch, gate):
    r = Review(assessments=[dict(RATING, **patch)])
    assert grade(CASE, [ITEM], INV, r)[0]["gate"] == gate


def test_matching_and_evidence():
    with pytest.raises(ValueError, match="duplicate assessment"):
        grade(CASE, [ITEM], INV, Review(assessments=[]))
    with pytest.raises(ValueError, match="invalid shortlist"):
        grade(CASE, [ITEM, ITEM], INV, Review(assessments=[RATING, dict(RATING, id=1)]))
    with pytest.raises(ValueError, match="invalid shortlist"):
        grade(CASE, [dict(ITEM, dimension="structure")], INV, Review(assessments=[RATING]))
    bad = INV.model_copy(deep=True)
    bad.issues[0].essay_quotes = ["invented"]
    with pytest.raises(ValueError, match="unsupported"):
        grade(CASE, [], bad, Review(assessments=[]))


def test_excludes_expression_and_pending():
    f = dict(kind="structure", issue_type="language_clarity", verification_status="verified")
    assert not candidates(
        CASE,
        dict(
            branches={"structure": "complete"},
            findings=[f, dict(f, issue_type="order_break", verification_status="pending_review")],
        ),
    )


def test_empty_vs_failed(bench):
    j = bench[2]
    record = dict(branches={"content": "complete"}, inventory=INV.model_dump(), results=[])
    failed = dict(record, branches={"content": "failed"})
    result = j.summary([record, failed], "content")
    assert result["assessed_essays"] == 1
    assert result["model_priority_coverage"] == 0
    assert result["model_pass_fraction"] is None
    assert result["means"]["validity"] is None


def test_numbered_retry_keeps_original_evidence(bench):
    import asyncio

    j = bench[2]

    class Fake:
        async def generate_structured(self, *, system_prompt, user_prompt, response_type):
            assert "findings" not in user_prompt
            return response_type(
                issues=[
                    dict(dimension="content", issue="reason", reason="missing", evidence_ids=[0, 1])
                ]
            )

    inv = asyncio.run(j.locate(Fake(), CASE))
    assert inv.issues[0].essay_quotes == ["I agree."]
    assert inv.issues[0].prompt_quotes == ["Explain why."]


def test_dimension_retry_preserves_global_ids(bench):
    import asyncio
    import json

    j = bench[2]

    class Fake:
        async def generate_structured(self, *, system_prompt, user_prompt, response_type):
            payload = json.loads(user_prompt)
            f = payload["findings"][0]
            match = 0 if f["dimension"] == "content" else None
            assert match in payload["eligible_matches"]
            return response_type(assessments=[dict(RATING, id=f["id"], match=match)])

    items = [dict(ITEM, id=0, dimension="structure"), dict(ITEM, id=1)]
    review = asyncio.run(j.review_by_dimension(Fake(), CASE, items, INV))
    assert [a["match"] for a in grade(CASE, items, INV, review)] == [None, 0]


def test_pairs_keep_paragraphs_and_prompt(bench):
    b = bench[0]
    cases = b.inputs_for("pairs")
    assert len(cases) == 8
    for key in ("library", "garden"):
        base = cases[key + "-base"]
        order = cases[key + "-order"]
        assert order["prompt"] == base["prompt"]
        blocks = base["text"].split("\n\n")
        assert order["text"].split("\n\n") == [blocks[i] for i in (0, 2, 1, 3)]


def test_projection_preserves_attached_punctuation_across_anchor_boundary(bench):
    project = bench[1].project
    text = "honest the answer"
    assert project(text, text.split(), 6, 10, ", the") == (0, 1, "honest,")
    assert project(text, text.split(), 0, 6, "honest,") == (0, 1, "honest,")
    assert project("ice cream", ["ice", "cream"], 3, 4, "") == (0, 2, "icecream")
