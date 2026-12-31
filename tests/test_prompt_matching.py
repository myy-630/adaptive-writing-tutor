import json

import numpy as np
from app.services.retrieval.prompt_matching import (
    PromptFeatures,
    extract,
    identity,
    match,
    rank_evidence,
)


def test_prompt_features_roundtrip_and_fallback():
    texts = [
        "Write an email to your friend about a visit.",
        "Write a short email to a friend describing your trip.",
        "Discuss the effects of pollution in an essay.",
    ]
    docs = [
        PromptFeatures.load(json.loads(json.dumps(d.dump())))
        for d in extract(texts, use_syntax=False)
    ]
    scores, reasons = match(docs[0], docs[1:], [-1, -2])
    assert scores[0] > scores[1]
    assert "syntax" not in reasons
    assert identity("  **Write** an EMAIL ") == identity("Write an email")


def test_ties_and_missing_candidates():
    np.testing.assert_allclose(rank_evidence([2, 2, 1, -np.inf]), [6 / 6.5, 6 / 6.5, 6 / 8, 0])


def test_chinese_prompt_uses_task_and_topic_without_changing_english():
    from app.services.retrieval.prompt_matching import search_text, topic_overlap

    prompt = "讲述一次分享的经历，并谈谈你的收获。提示词：friendship。80词"
    projected = search_text(prompt)
    assert "story" in projected and "learned" in projected and "80 words" in projected
    assert search_text(projected) == projected
    assert topic_overlap(
        prompt, ["A friendship that grew through sharing", "A school day"]
    ).tolist() == [2, 0]
