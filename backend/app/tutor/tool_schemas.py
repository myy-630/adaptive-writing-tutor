"""Versioned output contracts for diagnostic and teaching read tools."""

from typing import Literal
from uuid import UUID

from pydantic import Field

from app.domain.schemas import DomainModel
from app.tutor.schemas import EvidenceAnchor


class RequirementMatch(DomainModel):
    id: str
    description: str
    possible_quotes: list[str] = Field(max_length=1200)
    semantic_coverage: Literal["requires_agent_review"]


class RequirementMatches(DomainModel):
    requirements: list[RequirementMatch] = Field(max_length=20)


class LocatedQuote(DomainModel):
    quote: str
    anchor: EvidenceAnchor | None


class LocatedQuotes(DomainModel):
    spans: list[LocatedQuote] = Field(max_length=20)


class CitedMaterial(DomainModel):
    id: str
    content: str
    source: str | None = None
    license: str | None = None


class RubricExamples(DomainModel):
    examples: list[CitedMaterial] = Field(max_length=3)


class TeachingMaterials(DomainModel):
    materials: list[CitedMaterial] = Field(max_length=2)


class PrerequisiteNode(DomainModel):
    id: str
    label: str
    description: str


class Prerequisites(DomainModel):
    nodes: list[PrerequisiteNode] = Field(max_length=60)


class FeedbackCase(DomainModel):
    case_id: UUID
    problem: str
    evidence_excerpt: str
    feedback_strategy: str
    feedback_excerpt: str | None = None
    source_row_id: str = Field(pattern=r"^leaf:")
    source: str | None
    attribution: str = "LEAF / Behzad et al. (2024) / EssayForum"
    review_status: Literal["verified", "research_preview"] = "verified"
    corpus_version: str | None = None
    license: Literal["CC BY-NC 4.0"]
    quality: float = Field(ge=0, le=1)
    score: float = Field(ge=0, le=1)
    match_reasons: list[str]


class FeedbackCases(DomainModel):
    status: Literal["ok", "unavailable"]
    cases: list[FeedbackCase] = Field(max_length=2)
    corpus_version: str | None = None
    model_version: str | None = None
    error_code: str | None = None
    query_embedding_calls: int = Field(default=0, ge=0, le=1)
    path: Literal["grammar_lexical", "hybrid", "bm25_only", "subtype_no_match"] | None = None
    candidate_counts: dict[str, int] = Field(default_factory=dict)
    case_query_cache_hit: bool = False
