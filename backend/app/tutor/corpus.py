"""Offline preparation/publication. Human review is an explicit, provenance-bearing input."""

import hashlib
import json
import re
from pathlib import Path
from typing import Literal
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import Field, model_validator
from sqlalchemy import update
from sqlalchemy.dialects.postgresql import insert

from app.domain.schemas import DomainModel
from app.services.retrieval.store import ResourceStore
from app.tutor.models import (
    CorpusPublicationRecord,
    FeedbackCaseRecord,
    LeafSourceRecord,
    LeafTextUnitRecord,
    ResourceEmbeddingRecord,
)
from app.tutor.retrieval import MODEL


class ReviewedCase(DomainModel):
    case_id: str
    source_row_id: str
    issue_type: Literal["grammar", "content", "structure"]
    issue_subtype: str | None = None
    problem_description: str = Field(min_length=1, max_length=600)
    evidence_excerpt: str = Field(min_length=1, max_length=1500)
    feedback_excerpt: str = Field(min_length=1, max_length=1800)
    feedback_strategy: str = Field(min_length=1, max_length=600)
    reviewer: str = Field(min_length=1)
    privacy_reviewed: bool
    alignment_status: Literal["verified"]
    case_quality: float = Field(ge=0.5, le=1)
    source_hash: str | None = None
    license: Literal["CC BY-NC 4.0"] = "CC BY-NC 4.0"
    publication_status: Literal["reviewed"] = "reviewed"

    @model_validator(mode="after")
    def quality_category(self):
        if self.case_quality not in {0.5, 1.0}:
            raise ValueError("case quality must be a reviewed 0.5 or 1.0 category")
        return self


class ResourceReview(DomainModel):
    resource_id: UUID
    reviewer: str = Field(min_length=1)
    public_teaching_permission: Literal[True]
    knowledge_node_ids: list[str] = Field(default_factory=list)
    grade: int | None = Field(default=None, ge=7, le=12)
    genre: str | None = None


def embedding_counter(encoder):
    tokenizer = getattr(getattr(encoder, "model", None), "tokenizer", None)
    if tokenizer is None and getattr(encoder, "model", None) is not None:
        list(encoder.embed(["Initialize the teaching-material tokenizer."]))
        tokenizer = getattr(encoder.model, "tokenizer", None)
    if tokenizer is None:
        return lambda text: len(text.encode())
    from tokenizers import Tokenizer

    unbounded = Tokenizer.from_str(tokenizer.to_str())
    unbounded.no_truncation()
    return lambda text: len(unbounded.encode(text, add_special_tokens=False).ids)


def chunk_material(resource, count):
    if count(resource.content) <= 300:
        return [resource]
    text = resource.content
    sentences = list(re.finditer(r"\S.*?(?:[.!?](?=\s|$)|\Z)", text, re.DOTALL))
    ranges, start, end = [], 0, 0
    for sentence in sentences:
        if count(sentence.group()) > 300:
            raise ValueError(
                "a teaching-material sentence needs manual splitting before publication"
            )
        if end > start and count(text[start : sentence.end()]) > 300:
            ranges.append((start, end))
            tail = end
            while tail > start and count(text[tail - 1 : end]) <= 30:
                tail -= 1
            while tail < end and tail > 0 and not text[tail - 1].isspace():
                tail += 1
            start = tail if count(text[tail : sentence.end()]) <= 300 else sentence.start()
        end = sentence.end()
    if end > start:
        ranges.append((start, end))
    if not ranges:
        raise ValueError("teaching material could not be split safely")
    chunks = []
    for start, end in ranges:
        chunk_id = uuid5(
            NAMESPACE_URL,
            f"{resource.id}:{hashlib.sha256(text.encode()).hexdigest()}:{start}:{end}",
        )
        chunks.append(
            resource.model_copy(
                update={
                    "id": chunk_id,
                    "content": text[start:end],
                    "dataset_id": f"chunk:{chunk_id}",
                    "processing_notes": resource.processing_notes
                    + f"; v038_chunk_of={resource.id}; source_offsets={start}:{end}; model={MODEL}",
                }
            )
        )
    return chunks


def import_leaf(
    sessions,
    path: Path,
    *,
    revision: str,
    expected_sha256: str,
    line_numbers: set[int] | None = None,
) -> dict:
    content = path.read_bytes()
    hashed = hashlib.sha256(content).hexdigest()
    if hashed != expected_sha256:
        raise ValueError("LEAF file SHA-256 differs from the pinned manifest")
    if not revision or revision == "main":
        raise ValueError("pin an immutable upstream revision, not main")
    counts = {"train": 0, "dev": 0, "test": 0}
    excluded_rows = []
    with sessions.begin() as db:
        for line_number, line in enumerate(content.decode().splitlines(), 1):
            if (line_numbers is not None and line_number not in line_numbers) or not line.strip():
                continue
            row = json.loads(line)
            split = row["split"]
            if split not in counts:
                raise ValueError("unknown LEAF split")
            essay, feedback = row["essay_text"], row["human_feedback_text"]
            # The pinned upstream test split contains a null essay. Keep line-based
            # IDs stable and record the unusable source explicitly in the manifest.
            if essay is None or feedback is None:
                if line_numbers is not None:
                    raise ValueError(f"selected LEAF source line {line_number} has missing text")
                excluded_rows.append(
                    {"line": line_number, "split": split, "reason": "missing_text"}
                )
                continue
            if not isinstance(essay, str) or not isinstance(feedback, str):
                raise ValueError("LEAF essays and human feedback must be text")
            # AI-augmented feedback is deliberately not treated as human annotation.
            source_id = f"leaf:{revision}:{line_number}"
            source_hash = hashlib.sha256(line.encode()).hexdigest()
            prior = db.get(LeafSourceRecord, source_id)
            if prior and prior.source_hash != source_hash:
                raise ValueError("pinned LEAF source ID has changed content")
            db.execute(
                insert(LeafSourceRecord)
                .values(
                    id=source_id,
                    split=split,
                    raw_essay=essay,
                    raw_feedback=feedback,
                    source_hash=source_hash,
                    source_url=row["source_url"],
                    license="CC BY-NC 4.0",
                    access_scope="restricted_research",
                )
                .on_conflict_do_nothing(index_elements=["id"])
            )
            start = 0
            for index, paragraph in enumerate(essay.split("\n\n")):
                if paragraph.strip():
                    db.execute(
                        insert(LeafTextUnitRecord)
                        .values(
                            id=f"{source_id}:p{index}",
                            source_row_id=source_id,
                            start=start,
                            end=start + len(paragraph),
                            cleaned_text=paragraph,
                            scope="paragraph",
                        )
                        .on_conflict_do_nothing(index_elements=["id"])
                    )
                start += len(paragraph) + 2
            counts[split] += 1
        if line_numbers is not None and sum(counts.values()) != len(line_numbers):
            raise ValueError("one or more selected LEAF source lines do not exist")
    return {
        "sha256": hashed,
        "revision": revision,
        "counts": counts,
        "excluded_rows": excluded_rows,
        "license": "CC BY-NC 4.0",
        "source": "EducationalTestingService/LEAF + EssayForum",
        "publication_status": "raw_sources_only_not_published",
    }


def _publish(db, version: str, manifest: dict) -> None:
    existing = db.get(CorpusPublicationRecord, version)
    if existing is not None:
        raise ValueError("corpus versions are immutable; choose a new version")
    db.add(
        CorpusPublicationRecord(
            version=version, model_version=MODEL, active=False, manifest=manifest
        )
    )
    db.flush()


def publish_leaf_cases(
    sessions, path: Path, *, version: str, encoder, deployment_scope: str
) -> dict:
    if deployment_scope != "noncommercial_research":
        raise ValueError("LEAF publication is restricted to noncommercial research")
    cards = [
        ReviewedCase.model_validate_json(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    if not cards or len({card.case_id for card in cards}) != len(cards):
        raise ValueError("reviewed case IDs must be nonempty and unique")
    prepared = []
    with sessions() as db:
        for card in cards:
            source = db.get(LeafSourceRecord, card.source_row_id)
            if source is None or source.split != "train" or not card.privacy_reviewed:
                raise ValueError(
                    "only privacy-reviewed LEAF train sources may enter the retrieval corpus"
                )
            if card.source_hash and card.source_hash != source.source_hash:
                raise ValueError("reviewed case source hash is stale")
            if (
                card.evidence_excerpt not in source.raw_essay
                or card.feedback_excerpt not in source.raw_feedback
            ):
                raise ValueError(
                    "case quotations must be present in the original essay and human feedback"
                )
            text = (
                f"{card.issue_type} | {card.issue_subtype or card.problem_description} | "
                f"{card.evidence_excerpt}"
            )
            prepared.append((card, source.source_url, text))
    count = embedding_counter(encoder)
    if any(count(text) > 510 for _, _, text in prepared):
        raise ValueError("case retrieval text exceeds the BGE-base 512-token limit")
    vectors = list(encoder.embed([text for _, _, text in prepared]))
    if len(vectors) != len(cards):
        raise ValueError("embedding result count mismatch")
    manifest = {
        "kind": "leaf",
        "review_file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "model_version": MODEL,
        "split": "train",
        "license": "CC BY-NC 4.0",
        "count": len(cards),
    }
    with sessions.begin() as db:
        # Serialize active-version publication for this corpus kind.
        from sqlalchemy import text as sql_text

        db.execute(sql_text("SELECT pg_advisory_xact_lock(381001)"))
        _publish(db, version, manifest)
        for (card, source_url, text), vector in zip(prepared, vectors, strict=True):
            db.add(
                FeedbackCaseRecord(
                    id=uuid5(NAMESPACE_URL, f"{version}:{card.case_id}"),
                    source_row_id=card.source_row_id,
                    split="train",
                    license_scope="noncommercial_research",
                    publication_status="published",
                    alignment_status="verified",
                    issue_type=card.issue_type,
                    issue_subtype=card.issue_subtype,
                    problem_description=card.problem_description,
                    evidence_excerpt=card.evidence_excerpt,
                    feedback_excerpt=card.feedback_excerpt,
                    feedback_strategy=card.feedback_strategy,
                    case_quality=card.case_quality,
                    retrieval_text=text,
                    source_metadata={
                        "source_url": source_url,
                        "reviewer": card.reviewer,
                        "stable_case_id": card.case_id,
                        "attribution": "LEAF / Behzad et al. (2024) / EssayForum",
                    },
                    model_version=MODEL,
                    corpus_version=version,
                    embedding=list(vector),
                )
            )
        db.flush()
        db.execute(
            update(CorpusPublicationRecord)
            .where(CorpusPublicationRecord.manifest["kind"].as_string() == "leaf")
            .values(active=False)
        )
        db.get(CorpusPublicationRecord, version).active = True
    return manifest


def publish_resources(sessions, *, version: str, encoder, review_file: Path | None = None) -> dict:
    from app.domain.enums import ResourceOrigin, ResourceType

    # Public source sentences can be indexed; generated demos are not silently approved as rules.
    reviews = (
        [
            ResourceReview.model_validate_json(line)
            for line in review_file.read_text().splitlines()
            if line.strip()
        ]
        if review_file
        else []
    )
    approved = {review.resource_id: review for review in reviews}
    resources = [
        resource
        for resource in ResourceStore(sessions).list_resources()
        if (resource.origin == ResourceOrigin.PUBLIC or resource.id in approved)
        and "v038_chunk_of=" not in resource.processing_notes
        and resource.resource_type
        not in {ResourceType.STUDENT_ESSAY, ResourceType.HUMAN_CORRECTION}
    ]
    if not resources:
        raise ValueError("no eligible public resources")
    count = embedding_counter(encoder)
    original = resources
    resources = []
    publication_reviews = {}
    for resource in original:
        chunks = chunk_material(resource, count)
        resources.extend(chunks)
        if resource.id in approved:
            for chunk in chunks:
                publication_reviews[str(chunk.id)] = {
                    **approved[resource.id].model_dump(mode="json"),
                    "resource_id": str(chunk.id),
                    "source_resource_id": str(resource.id),
                }
    ResourceStore(sessions).add_resources(
        [resource for resource in resources if "v038_chunk_of=" in resource.processing_notes]
    )
    return index_resources(sessions, version, encoder, resources, publication_reviews)


def index_resources(
    sessions, version, encoder, resources, publication_reviews, *, practice_preview=False
):
    """Index the already selected corpus. Keep reusable features with its immutable version."""
    from app.domain.enums import ResourceType
    from app.services.retrieval.prompt_matching import FEATURE_VERSION, extract

    prompts = [
        r
        for r in resources
        if r.resource_type == ResourceType.WRITING_PROMPT
        and "v038_chunk_of=" not in r.processing_notes
    ]
    features = {
        str(r.id): f.dump()
        for r, f in zip(
            prompts, extract([r.content for r in prompts]) if prompts else [], strict=True
        )
    }
    vectors = list(encoder.embed([resource.content for resource in resources]))
    if len(vectors) != len(resources):
        raise ValueError("embedding result count mismatch")
    manifest = {
        "kind": "practice_preview" if practice_preview else "resources",
        "model_version": MODEL,
        "count": len(resources),
        "resource_reviews": publication_reviews,
        "source_sha256": hashlib.sha256(
            json.dumps(
                [resource.model_dump(mode="json") for resource in resources], sort_keys=True
            ).encode()
        ).hexdigest(),
    }
    with sessions.begin() as db:
        from sqlalchemy import text

        db.execute(text("SELECT pg_advisory_xact_lock(381002)"))
        _publish(db, version, {**manifest, FEATURE_VERSION: features})
        for resource, vector in zip(resources, vectors, strict=True):
            db.add(
                ResourceEmbeddingRecord(
                    resource_id=resource.id, corpus_version=version, embedding=list(vector)
                )
            )
        db.flush()
        db.execute(
            update(CorpusPublicationRecord)
            .where(CorpusPublicationRecord.manifest["kind"].as_string() == manifest["kind"])
            .values(active=False)
        )
        db.get(CorpusPublicationRecord, version).active = True
    return manifest
