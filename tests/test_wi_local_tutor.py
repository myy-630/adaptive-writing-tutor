import importlib
from pathlib import Path

import pytest


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/experiments"))
    return tuple(
        importlib.import_module("wi_" + m)
        for m in ("local_tutor", "local_tutor_score", "teaching_bench")
    )


def item(**kwargs):
    row = dict(
        gold="DET",
        category="DET",
        node="article",
        advice="teach",
        attribution="yes",
        need="necessary",
        correctness=5,
        specificity=4,
        clarity=4,
        actionability=4,
        transfer=4,
    )
    return row | kwargs


def test_correction_and_teaching_denominators(modules):
    _, score, _ = modules
    d, t = score.summarize(
        [item(), item(category="OTHER", advice="hold"), item(gold=None, need="optional")], 4
    )
    assert d["correction"]["hit"] == 2
    assert d["joint_category"]["hit"] == 1
    assert d["joint_category"]["predicted"] == 3
    assert d["joint_category"]["reference"] == 4
    assert d["attribution_on_hits"]["accuracy"] == 0.5
    assert t["fixed_reference_hits"]["n"] == 2
    assert t["delivered_pass_rate_on_fixed"] == 0.5
    assert t["released_unmatched"]["passed"] == 0
    assert t["released_unmatched"]["explanation_passed"] == 1
    assert t["released_all"]["n"] == 2


def test_pass_and_empty_groups(modules):
    _, s, _ = modules
    assert s.passed(item())
    assert not s.passed(item(correctness=3, clarity=5, transfer=5))
    assert not s.passed(item(need="wrong"))
    assert not s.passed(item(transfer=2, clarity=5, actionability=5))
    assert s.teaching([])["pass_rate"] is None
    assert s.attribution([item(node="none")])["node_review"] == {"unmapped": 1}


def test_reject_changed_ids_or_unmapped_identifier(modules):
    m, _, _ = modules
    t = m.Tip(id=1, category="DET", node="article", advice="teach", explanation="说明")
    with pytest.raises(ValueError):
        m.validate([t, t], [{"id": 1}, {"id": 2}])
    with pytest.raises(ValueError):
        m.validate([t.model_copy(update={"node": "invented"})], [{"id": 1}])


def test_fixed_inputs_without_reference_labels(modules, tmp_path, monkeypatch):
    m, s, b = modules
    for mod in (s, b):
        monkeypatch.setattr(mod, "REPORT", tmp_path / "public")
        monkeypatch.setattr(mod, "ROOT", tmp_path / "private")
    data = {
        "i": dict(
            text="He go",
            edits=[
                dict(id=0, start=3, end=5, replacement="goes"),
                dict(id=1, start=0, end=2, replacement="We"),
            ],
        )
    }
    monkeypatch.setattr(s, "cases", lambda _: data)
    monkeypatch.setattr(
        s,
        "verified_file",
        lambda _: {"i": dict(tokens=["He", "go"], edits=[[1, 2, "goes", "R:VERB:SVA"]])},
    )
    manifest, rows = s.freeze("g")
    assert manifest["fixed_hits"] == [["i", 0]]
    assert rows[0]["gold"] == "VERB:SVA"
    fixed, _, _ = b.prepare("g", {"i/0": {"explanation": "主谓一致"}})
    assert fixed["i"]["edits"] == data["i"]["edits"][:1]
    with pytest.raises(ValueError):
        b.prepare("g", {})
    m.save(b.ROOT / "g" / "teaching-inputs.json", {})
    with pytest.raises(ValueError):
        b.prepare("g", {"i/0": {"explanation": "主谓一致"}})


def test_diagnosis_only_counts_abstentions_and_missing_essays(modules, tmp_path, monkeypatch):
    _, s, _ = modules
    monkeypatch.setattr(s, "REPORT", tmp_path)
    monkeypatch.setattr(s, "ids_for", lambda _: ["i", "j"])
    gold = dict(tokens=["He", "go"], edits=[[1, 2, "goes", "R:VERB:SVA"]])
    monkeypatch.setattr(
        s,
        "verified_file",
        lambda k: dict.fromkeys(("i", "j"), gold if k == "gold" else dict(text="He go")),
    )
    edit = dict(start=3, end=5, original="go", replacement="goes")
    with pytest.raises(ValueError):
        s.diagnosis_only("g", "test", {"i": [edit]})
    result = s.diagnosis_only("g", "test", {"i": [edit, edit], "j": []})
    assert result["correction"]["hit"] == result["correction"]["predicted"] == 1
    assert result["correction"]["reference"] == 2
    assert result["joint_category"]["hit"] == 0
    edit["category"] = "VERB:SVA"
    assert s.diagnosis_only("g", "test", {"i": [edit], "j": []})["joint_category"]["hit"] == 1


def test_duplicate_submission_key_rejected(modules, tmp_path):
    _, s, _ = modules
    path = tmp_path / "tips.json"
    path.write_text('{"i/0":{},"i/0":{}}')
    with pytest.raises(ValueError, match="duplicate"):
        s.submission(path)


def test_invalid_batch_splits_and_reuses_cache(modules, tmp_path, monkeypatch):
    import asyncio

    m, _, _ = modules
    monkeypatch.setattr(m, "ROOT", tmp_path)
    calls = []

    class Provider:
        model = "stub"

        async def generate_structured(self, **kwargs):
            items = m.json.loads(kwargs["user_prompt"])["items"]
            calls.append(len(items))
            if len(items) > 1:
                raise ValueError("bad batch")
            return m.Tips(
                rows=[
                    m.Tip(
                        id=items[0]["id"],
                        category="DET",
                        node="article",
                        advice="teach",
                        explanation="检查冠词",
                    )
                ]
            )

    async def trial():
        for _ in range(2):
            rows = await m.request(
                Provider(),
                asyncio.Semaphore(1),
                m.GEN,
                m.Tips,
                dict(items=[dict(id=1), dict(id=2)]),
            )
            assert [x.id for x in rows] == [1, 2]

    asyncio.run(trial())
    assert calls == [2, 1, 1]
