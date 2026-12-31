"""Install a versioned local research preview, separate from human-reviewed publications."""

import hashlib
from pathlib import Path
from typing import Literal
from uuid import NAMESPACE_URL, uuid5

from pydantic import Field
from sqlalchemy import text, update

from app.domain.schemas import DomainModel
from app.tutor.corpus import _publish, embedding_counter, import_leaf
from app.tutor.models import CorpusPublicationRecord, FeedbackCaseRecord, LeafSourceRecord
from app.tutor.retrieval import MODEL


class PreviewCard(DomainModel):
    line: int = Field(gt=0)
    issue_type: Literal["grammar", "structure", "content"]
    issue_subtype: str = Field(min_length=1, max_length=100)
    evidence_excerpt: str = Field(min_length=1, max_length=300)
    feedback_excerpt: str = Field(min_length=1, max_length=400)
    problem_description: str = Field(min_length=1, max_length=240)
    feedback_strategy: str = Field(min_length=1, max_length=300)
    required_evidence_phrases: list[str] = Field(default_factory=list)


class PreviewCatalog(DomainModel):
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    cards: list[PreviewCard] = Field(min_length=1)


def install_leaf_preview(sessions, source: Path, catalog: Path, *, encoder, deployment_scope: str):
    if deployment_scope != "noncommercial_research":
        raise ValueError("LEAF research previews require a noncommercial research deployment")
    catalog_bytes = catalog.read_bytes()
    spec = PreviewCatalog.model_validate_json(catalog_bytes)
    catalog_hash = hashlib.sha256(catalog_bytes).hexdigest()
    version = f"leaf-preview-{catalog_hash[:16]}"
    identifiers = [(card.line, card.issue_subtype) for card in spec.cards]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("duplicate preview case for the same source line and issue subtype")
    import_leaf(
        sessions,
        source,
        revision=spec.revision,
        expected_sha256=spec.source_sha256,
        line_numbers={card.line for card in spec.cards},
    )
    manifest = {
        "kind": "leaf_preview",
        "review_status": "research_preview",
        "source_revision": spec.revision,
        "source_sha256": spec.source_sha256,
        "catalog_sha256": catalog_hash,
        "model_version": MODEL,
        "license": "CC BY-NC 4.0",
        "split": "train",
        "count": len(spec.cards),
    }
    prepared = []
    with sessions() as db:
        for card in spec.cards:
            row = db.get(LeafSourceRecord, f"leaf:{spec.revision}:{card.line}")
            if row is None or row.split != "train":
                raise ValueError(f"preview source line {card.line} must exist in train")
            if (
                row.raw_essay.count(card.evidence_excerpt) != 1
                or card.feedback_excerpt not in row.raw_feedback
            ):
                raise ValueError(f"preview quotations at line {card.line} must match their sources")
            query_text = f"{card.issue_type} | {card.issue_subtype} | {card.evidence_excerpt}"
            prepared.append((card, row.id, row.source_url, query_text))
    texts = [entry[3] for entry in prepared]
    count = embedding_counter(encoder)
    if any(count(item) > 510 for item in texts):
        raise ValueError("preview retrieval text exceeds the encoder budget")
    vectors = list(encoder.embed(texts))
    if len(vectors) != len(prepared):
        raise ValueError("preview embedding result count mismatch")
    with sessions.begin() as db:
        db.execute(text("SELECT pg_advisory_xact_lock(381003)"))
        existing = db.get(CorpusPublicationRecord, version)
        if existing:
            if existing.manifest != manifest:
                raise ValueError("preview manifest differs from the installed version")
        else:
            _publish(db, version, manifest)
            for (card, source_id, source_url, query_text), vector in zip(
                prepared, vectors, strict=True
            ):
                db.add(
                    FeedbackCaseRecord(
                        id=uuid5(NAMESPACE_URL, f"{version}:{card.line}:{card.issue_subtype}"),
                        source_row_id=source_id,
                        split="train",
                        license_scope="noncommercial_research",
                        publication_status="research_preview",
                        alignment_status="pending_review",
                        issue_type=card.issue_type,
                        issue_subtype=card.issue_subtype,
                        problem_description=card.problem_description,
                        evidence_excerpt=card.evidence_excerpt,
                        feedback_excerpt=card.feedback_excerpt,
                        feedback_strategy=card.feedback_strategy,
                        case_quality=0,
                        retrieval_text=query_text,
                        model_version=MODEL,
                        corpus_version=version,
                        source_metadata={
                            "source_url": source_url,
                            "attribution": "LEAF / Behzad et al. (2024) / EssayForum",
                            "required_evidence_phrases": card.required_evidence_phrases,
                        },
                        embedding=list(vector),
                    )
                )
            db.flush()
        db.execute(
            update(CorpusPublicationRecord)
            .where(CorpusPublicationRecord.manifest["kind"].as_string() == "leaf_preview")
            .values(active=False)
        )
        db.get(CorpusPublicationRecord, version).active = True
    return {"version": version, **manifest}
