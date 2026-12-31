"""Synthetic vectors exercise SQL/cascade contracts, not retrieval quality benchmarks."""

import hashlib
import json
from uuid import uuid4

import fakeredis
import pytest
from app.tutor.case_cache import PublicCaseCache
from app.tutor.corpus import import_leaf, publish_leaf_cases
from app.tutor.leaf_preview import install_leaf_preview
from app.tutor.models import CorpusPublicationRecord, FeedbackCaseRecord, LeafSourceRecord
from app.tutor.retrieval import MODEL, PublishedRetriever
from sqlalchemy import update
from sqlalchemy.orm import sessionmaker
from test_v038 import client as v038_client  # noqa: F401


@pytest.fixture
def client(request):
    return request.getfixturevalue("v038_client")


class Encoder:
    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return iter([[1.0] + [0.0] * 767 for _ in texts])


def test_leaf_import_preserves_splits_and_requires_source_review(client, tmp_path):
    rows = [
        {
            "source_url": "https://example.invalid/synthetic-leaf",
            "split": split,
            "essay_text": "The cat sleep.",
            "human_feedback_text": "Check the verb in 'The cat sleep.'",
            "AI-augmented_feedback_text": "Not human annotation",
        }
        for split in ["train", "dev", "test"]
    ]
    source = tmp_path / "synthetic-leaf.jsonl"
    rows.append({**rows[-1], "essay_text": None})
    source.write_text("\n".join(json.dumps(row) for row in rows))
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    revision = f"test-{uuid4()}"
    sessions = client.app.state.sessions
    manifest = import_leaf(sessions, source, revision=revision, expected_sha256=checksum)
    assert manifest["counts"] == {"train": 1, "dev": 1, "test": 1}
    assert manifest["excluded_rows"] == [{"line": 4, "split": "test", "reason": "missing_text"}]
    with pytest.raises(ValueError, match="SHA-256"):
        import_leaf(sessions, source, revision=revision, expected_sha256="0" * 64)
    card = {
        "case_id": "synthetic-case",
        "source_row_id": f"leaf:{revision}:2",
        "issue_type": "grammar",
        "issue_subtype": "subject_verb_agreement",
        "problem_description": "Subject and verb do not agree.",
        "evidence_excerpt": "The cat sleep.",
        "feedback_excerpt": "Check the verb",
        "feedback_strategy": "Ask the learner to identify the subject.",
        "reviewer": "Synthetic test reviewer",
        "privacy_reviewed": True,
        "alignment_status": "verified",
        "case_quality": 1.0,
    }
    review = tmp_path / "reviewed.jsonl"
    review.write_text(json.dumps(card))
    encoder = Encoder()
    with pytest.raises(ValueError, match="train"):
        publish_leaf_cases(
            sessions,
            review,
            version=f"test-{uuid4()}",
            encoder=encoder,
            deployment_scope="noncommercial_research",
        )
    assert encoder.calls == 0
    card["source_row_id"] = f"leaf:{revision}:1"
    card["evidence_excerpt"] = "Invented quote"
    review.write_text(json.dumps(card))
    with pytest.raises(ValueError, match="quotations"):
        publish_leaf_cases(
            sessions,
            review,
            version=f"test-{uuid4()}",
            encoder=encoder,
            deployment_scope="noncommercial_research",
        )
    card["evidence_excerpt"] = "The cat sleep."
    review.write_text(json.dumps(card))
    version = f"test-leaf-{uuid4()}"
    assert (
        publish_leaf_cases(
            sessions,
            review,
            version=version,
            encoder=encoder,
            deployment_scope="noncommercial_research",
        )["count"]
        == 1
    )
    with pytest.raises(ValueError, match="noncommercial"):
        publish_leaf_cases(
            sessions,
            review,
            version=f"test-{uuid4()}",
            encoder=encoder,
            deployment_scope="commercial",
        )


def populate(client, *, kind, size, keyword_count, target_index=None):
    sessions = client.app.state.sessions
    version = f"synthetic-{uuid4()}"
    ids = []
    with sessions.begin() as db:
        db.execute(
            update(CorpusPublicationRecord)
            .where(CorpusPublicationRecord.manifest["kind"].as_string() == "leaf")
            .values(active=False)
        )
        db.add(
            CorpusPublicationRecord(
                version=version,
                model_version=MODEL,
                active=True,
                manifest={"kind": "leaf", "fixture": "synthetic-vectors-not-benchmark"},
            )
        )
        db.flush()
        for index in range(size):
            source_id, case_id = f"leaf:{version}:{index}", uuid4()
            ids.append(case_id)
            db.add(
                LeafSourceRecord(
                    id=source_id,
                    split="train",
                    raw_essay="needle example" if index < keyword_count else "Synthetic evidence.",
                    raw_feedback="Synthetic feedback.",
                    source_hash="0" * 64,
                    source_url="https://example.invalid/synthetic-fixture",
                )
            )
            db.flush()
            is_target = index == target_index
            subtype = (
                "subject_verb_agreement"
                if kind == "grammar" and index < keyword_count
                else ("unsupported_claim" if kind == "content" else "other_grammar")
            )
            retrieval_text = f"{kind} | {subtype} | " + (
                "needle example" if index < keyword_count else f"unrelated vocabulary{index}"
            )
            db.add(
                FeedbackCaseRecord(
                    id=case_id,
                    source_row_id=source_id,
                    split="train",
                    license_scope="noncommercial_research",
                    publication_status="published",
                    alignment_status="verified",
                    issue_type=kind,
                    issue_subtype=subtype,
                    problem_description="Synthetic writing issue.",
                    evidence_excerpt="needle example"
                    if index < keyword_count
                    else "Synthetic evidence.",
                    feedback_excerpt="Synthetic feedback.",
                    feedback_strategy=f"Synthetic strategy {index}",
                    case_quality=1.0 if kind == "grammar" or is_target else 0.5,
                    retrieval_text=retrieval_text,
                    source_metadata={"source_url": "https://example.invalid/synthetic-fixture"},
                    model_version=MODEL,
                    corpus_version=version,
                    embedding=([1.0, 0.0] if is_target else [0.0, 1.0]) + [0.0] * 766,
                )
            )
    return ids


def test_grammar_shortcut_skips_encoding_and_cache_hits_are_separate(client):
    populate(client, kind="grammar", size=20, keyword_count=5)
    encoder = Encoder()
    cache = PublicCaseCache(client.app.state.settings, client=fakeredis.FakeRedis())
    retriever = PublishedRetriever(
        client.app.state.sessions, client.app.state.settings, encoder=encoder, case_cache=cache
    )
    query = dict(
        kind="grammar",
        subtype="subject_verb_agreement",
        description="needle",
        evidence="needle example",
    )
    first = retriever.feedback_cases(**query)
    assert first["path"] == "grammar_lexical"
    assert first["query_embedding_calls"] == 0 and encoder.calls == 0
    assert len(first["cases"]) == 2
    assert len({item["source_row_id"] for item in first["cases"]}) == 2
    second = retriever.feedback_cases(**query)
    assert second["case_query_cache_hit"] is True
    assert second["query_embedding_calls"] == 0


def test_grammar_missing_subtype_skips_encoding_without_changing_empty_results(client):
    populate(client, kind="grammar", size=5, keyword_count=5)
    encoder = Encoder()
    cache = PublicCaseCache(client.app.state.settings, client=fakeredis.FakeRedis())
    retriever = PublishedRetriever(
        client.app.state.sessions, client.app.state.settings, encoder=encoder, case_cache=cache
    )
    query = dict(kind="grammar", subtype="a_an_choice", description="article", evidence="an dog")

    baseline = retriever.feedback_cases(**query, strategy="hybrid")
    assert baseline["cases"] == [] and baseline["query_embedding_calls"] == 1
    assert encoder.calls == 1
    optimized = retriever.feedback_cases(**query, strategy="adaptive")
    assert optimized["cases"] == baseline["cases"]
    assert optimized["path"] == "subtype_no_match"
    assert optimized["query_embedding_calls"] == 0 and encoder.calls == 1
    cached = retriever.feedback_cases(**query, strategy="adaptive")
    assert cached["path"] == "subtype_no_match" and cached["case_query_cache_hit"] is True


def test_untyped_grammar_cases_do_not_trigger_missing_subtype_shortcut(client):
    ids = populate(client, kind="grammar", size=5, keyword_count=5)
    with client.app.state.sessions.begin() as db:
        db.execute(
            update(FeedbackCaseRecord)
            .where(FeedbackCaseRecord.id == ids[0])
            .values(issue_subtype=None)
        )
    encoder = Encoder()
    retriever = PublishedRetriever(
        client.app.state.sessions, client.app.state.settings, encoder=encoder
    )
    result = retriever.feedback_cases(
        kind="grammar", subtype="a_an_choice", description="article", evidence="an dog"
    )
    assert result["path"] == "hybrid" and encoder.calls == 1
    assert str(ids[0]) in {case["case_id"] for case in result["cases"]}


def test_dense_recall_can_recover_a_case_outside_lexical_top40(client):
    ids = populate(client, kind="content", size=101, keyword_count=45, target_index=100)
    encoder = Encoder()
    retriever = PublishedRetriever(
        client.app.state.sessions, client.app.state.settings, encoder=encoder
    )
    result = retriever.feedback_cases(
        kind="content", subtype="unsupported_claim", description="needle", evidence="needle example"
    )
    assert result["path"] == "hybrid" and encoder.calls == 1
    assert result["candidate_counts"]["bm25"] == 40
    assert str(ids[100]) in {item["case_id"] for item in result["cases"]}
    assert result["candidate_counts"]["reranked"] <= 30


def test_preview_is_opt_in_matches_wording_and_never_overrides_reviewed_cases(client, tmp_path):
    sessions = client.app.state.sessions
    settings = client.app.state.settings.model_copy(update={"leaf_research_preview_enabled": True})
    encoder = Encoder()
    source = tmp_path / "source.jsonl"
    catalog = tmp_path / "preview.json"
    source.write_text(
        json.dumps(
            {
                "split": "train",
                "essay_text": "On other hand, we could walk.",
                "human_feedback_text": "Check the missing article in this expression.",
                "source_url": "https://example.invalid/synthetic-source",
            }
        )
    )
    preview = {
        "revision": hashlib.sha1(uuid4().bytes).hexdigest(),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "cards": [
            {
                "line": 1,
                "issue_type": "grammar",
                "issue_subtype": "missing_article",
                "evidence_excerpt": "On other hand",
                "feedback_excerpt": "Check the missing article",
                "problem_description": "Check the article.",
                "feedback_strategy": "Read the whole expression.",
                "required_evidence_phrases": ["on other hand"],
            }
        ],
    }
    catalog.write_text(json.dumps(preview))
    args = dict(encoder=encoder, deployment_scope="noncommercial_research")
    result = install_leaf_preview(sessions, source, catalog, **args)
    assert install_leaf_preview(sessions, source, catalog, **args) == result
    query = dict(
        kind="grammar",
        subtype="missing_article",
        description="article",
        evidence="ON other hand, try walking.",
    )
    retriever = PublishedRetriever(sessions, settings, encoder=encoder)
    # Select this test's preview independent of any earlier fixtures in the shared test DB.
    retriever.publication = lambda kind: (
        (result["version"], MODEL) if kind == "leaf_preview" else None
    )
    [hit] = retriever.feedback_cases(**query)["cases"]
    assert hit["review_status"] == "research_preview" and hit["quality"] == 0
    assert hit["corpus_version"] == result["version"]
    assert hit["feedback_excerpt"] == "Check the missing article"
    for mismatch in [
        {"evidence": "My cat found apple."},
        {"subtype": None},
        {"subtype": "wrong_article"},
    ]:
        assert retriever.feedback_cases(**{**query, **mismatch})["cases"] == []
    retriever.settings = settings.model_copy(update={"leaf_research_preview_enabled": False})
    assert retriever.feedback_cases(**query)["error_code"] == "leaf_corpus_unpublished"
    retriever.settings = settings.model_copy(update={"deployment_scope": "commercial"})
    assert retriever.feedback_cases(**query)["error_code"] == "leaf_noncommercial_only"
    retriever.settings = settings
    retriever.publication = lambda kind: (
        ("empty-reviewed-version", MODEL) if kind == "leaf" else (result["version"], MODEL)
    )
    assert retriever.feedback_cases(**query)["corpus_version"] == "empty-reviewed-version"
    assert retriever.feedback_cases(**query)["cases"] == []

    preview["cards"][0]["feedback_excerpt"] = "Invented annotation."
    catalog.write_text(json.dumps(preview))
    with pytest.raises(ValueError, match="quotations"):
        install_leaf_preview(sessions, source, catalog, **args)


@pytest.fixture
def practice_bank(client, monkeypatch):
    # Keep synthetic prompts and publication changes out of the indexed baseline.
    with client.app.state.engine.connect() as connection:
        transaction = connection.begin()
        try:
            sessions = sessionmaker(
                bind=connection, expire_on_commit=False, join_transaction_mode="create_savepoint"
            )
            retriever = client.app.state.retrieval_runtime.current()
            monkeypatch.setattr(retriever, "sessions", sessions)
            yield sessions
        finally:
            transaction.rollback()


def test_completed_practice_uses_original_prompt_and_published_bank(client, practice_bank):
    from datetime import UTC, datetime
    from uuid import UUID

    from app.domain.schemas import RetrievalResource
    from app.models.core import TeachingSessionRecord
    from app.services.retrieval.store import ResourceStore
    from app.tutor.corpus import publish_resources
    from test_v038 import workspace

    student, session, headers = workspace(client)
    url = f"/sessions/{session}/practice-prompts?student_id={student}"
    assert client.get(url, headers=headers).status_code == 409
    sessions = client.app.state.sessions
    with sessions.begin() as db:
        db.get(TeachingSessionRecord, UUID(session)).completed_at = datetime.now(UTC)
    assert client.get(url).status_code in (401, 403)
    encoder = Encoder()
    client.app.state.retrieval_runtime.current().encoder = encoder
    ResourceStore(practice_bank).add_resources(
        [
            RetrievalResource(
                content=text,
                resource_type="writing_prompt",
                origin=origin,
                dataset_id=str(uuid4()),
                source="https://example.org/tasks",
                attribution="Fixture",
                license="Test",
                processing_notes="Synthetic",
            )
            for text, origin in [
                ("Describe school", "public"),
                ("Describe your class", "public"),
                ("Unreviewed task", "generated"),
            ]
        ]
    )
    publish_resources(practice_bank, version=str(uuid4()), encoder=encoder)
    response = client.get(url, headers=headers)
    assert response.status_code == 200, response.text
    assert [row["prompt"] for row in response.json()] == ["Describe your class"]
