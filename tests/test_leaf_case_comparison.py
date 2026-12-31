"""Guard the exploratory lexical gate against obviously insufficient evidence."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/experiments"))
from leaf_case_comparison import content_tokens, gate, ranked_distinct  # noqa: E402


def test_gate_requires_two_distinct_sources_with_lexical_support():
    good = {"score": 1.0, "content_overlap": 2, "source_line": 1}
    assert not gate([])
    assert not gate([good])
    assert not gate([good, {**good}])
    assert not gate([good, {**good, "source_line": 2, "content_overlap": 1}])
    assert not gate([good, {**good, "source_line": 2, "score": 0}])
    assert gate([good, {**good, "source_line": 2}])
    assert not gate(
        [good, {**good, "source_line": 2, "content_overlap": 1}, {**good, "source_line": 3}]
    )


def test_distinct_source_selection_and_content_tokens():
    cases = {
        "a": {"source_id": "one"},
        "b": {"source_id": "one"},
        "c": {"source_id": "two"},
        "d": {"source_id": "three"},
    }
    assert ranked_distinct(["a", "b", "c", "d"], cases) == ["a", "c"]
    assert "paragraph" in content_tokens("The paragraph and the transition")
    assert "the" not in content_tokens("The paragraph and the transition")
