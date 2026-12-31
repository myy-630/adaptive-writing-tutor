from enum import StrEnum
from typing import Literal
from uuid import UUID, uuid4

from pydantic import Field, field_validator, model_validator

from app.domain.schemas import DomainModel
from app.tutor.writing_rubric import RatedOutput, Rating

ANALYZER_VERSION = "v038.27"
SNAPSHOT_VERSION = "sentences-v1"


class DiagnosticKind(StrEnum):
    GRAMMAR = "grammar"
    CONTENT = "content"
    STRUCTURE = "structure"
    LANGUAGE = "language"


class RequiredPoint(DomainModel):
    id: str = Field(min_length=1, max_length=100)
    description: str = Field(min_length=1)
    acceptable_variants: list[str] = Field(default_factory=list)


class TaskSpec(DomainModel):
    id: UUID
    prompt: str = Field(min_length=1)
    genre: str
    grade: int = Field(ge=7, le=12)
    required_points: list[RequiredPoint] = Field(default_factory=list)
    rubric_version: str = "project-writing-v1"
    teacher_reviewed: bool = False
    required_sections: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def unique_requirements(self):
        if len({point.id for point in self.required_points}) != len(self.required_points):
            raise ValueError("required point IDs must be unique")
        return self


class DraftBlock(DomainModel):
    id: str
    order: int = Field(ge=0)
    text: str
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    text_hash: str


class DraftSentence(DomainModel):
    id: str
    block_id: str
    order: int = Field(ge=0)
    text: str
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    text_hash: str


class DraftSnapshot(DomainModel):
    id: UUID
    student_id: UUID
    task_id: UUID
    version: int = Field(ge=1)
    text: str
    original_text: str
    content_hash: str
    # Boundary i in NFC text maps to this boundary in the original submitted text.
    original_offsets: list[int]
    blocks: list[DraftBlock]
    # Missing in historic JSON payloads; these snapshots must be rebuilt before reuse.
    snapshot_version: str = "legacy"
    sentences: list[DraftSentence] = Field(default_factory=list)


class ChangeSet(DomainModel):
    changed_block_ids: list[str] = Field(default_factory=list)
    deleted_block_ids: list[str] = Field(default_factory=list)
    moved_block_ids: list[str] = Field(default_factory=list)
    ambiguous: bool = False
    ratio: float = Field(ge=0, le=1)
    identical: bool = False
    full_review: bool = False
    block_ratio: float = Field(default=0, ge=0, le=1)
    changed_sentence_ids: list[str] = Field(default_factory=list)
    deleted_sentence_ids: list[str] = Field(default_factory=list)
    affected_sentence_ids: list[str] = Field(default_factory=list)
    sentence_replacements: dict[str, list[str]] = Field(default_factory=dict)
    full_review_reasons: list[str] = Field(default_factory=list)


class EvidenceAnchor(DomainModel):
    draft_id: UUID
    draft_version: int
    block_id: str
    exact: str = Field(min_length=1)
    prefix: str = ""
    suffix: str = ""
    start: int = Field(ge=0)
    end: int = Field(gt=0)

    @model_validator(mode="after")
    def ordered_span(self) -> "EvidenceAnchor":
        if self.end <= self.start:
            raise ValueError("anchor end must be greater than start")
        return self


class AbsenceEvidence(DomainModel):
    required_point_id: str | None = None
    required_section: str | None = None
    checked_block_ids: list[str]
    rationale: str = Field(min_length=1)


class Finding(DomainModel):
    merged_issue_types: list[str] = Field(default_factory=list)
    id: UUID = Field(default_factory=uuid4)
    issue_id: UUID = Field(default_factory=uuid4)
    kind: DiagnosticKind
    issue_type: str
    scope: Literal["expression", "sentence", "paragraph", "adjacent_pair", "whole_draft"]
    anchors: list[EvidenceAnchor] = Field(default_factory=list)
    absence_evidence: AbsenceEvidence | None = None
    dependencies: list[str]
    explanation: str = Field(min_length=1)
    severity: Literal["minor", "moderate", "blocking"] = "moderate"
    verification_status: Literal["verified", "pending_review"] = "pending_review"
    knowledge_node_id: str | None = None
    expected_correction: str | None = None
    subtype: str | None = None
    origin_finding_id: UUID | None = None
    context_text: str | None = None
    context_offset: int | None = None
    sentence_ids: list[str] = Field(default_factory=list)


class DiagnosisTask(DomainModel):
    job_id: str
    request_id: UUID
    session_id: UUID | None = None
    kind: DiagnosticKind
    draft: DraftSnapshot
    task: TaskSpec
    analyzed_block_ids: list[str]
    prior_report_id: UUID | None = None
    full_review: bool = False
    final_review: bool = False
    grammar_full_block_ids: list[str] = Field(default_factory=list)
    analyzed_sentence_ids: list[str] = Field(default_factory=list)
    reused_sentence_ids: list[str] = Field(default_factory=list)
    grammar_issue_sentence_ids: dict[str, list[str]] = Field(default_factory=dict)
    routing_reasons: list[str] = Field(default_factory=list)


class PointCheck(DomainModel):
    prompt_quote: str = Field(min_length=1, max_length=600)
    requirement: str = Field(min_length=1, max_length=240)
    status: Literal["covered", "partial", "missing", "uncertain"]
    quotes: list[str] = Field(default_factory=list, max_length=4)
    reason: str = Field(min_length=1, max_length=360)


class DiagnosisResult(DomainModel):
    rubric_version: str | None = None
    ratings: list[Rating] = Field(default_factory=list)
    point_checks: list[PointCheck] = Field(default_factory=list)
    point_check_status: Literal["unavailable", "complete", "partial"] = "unavailable"
    id: UUID = Field(default_factory=uuid4)
    job_id: str
    kind: DiagnosticKind
    draft_id: UUID
    draft_version: int
    analyzer_version: str = ANALYZER_VERSION
    analyzed_block_ids: list[str]
    status: Literal["complete", "partial", "failed"]
    # Legacy reports stored language coverage on the structure branch.
    language_status: Literal["complete", "partial", "failed"] | None = None
    checked_language_block_ids: list[str] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    error_code: str | None = None
    model_calls: int = 0
    # Live worker wall time, including its rules, semaphore/model waits, validation
    # and retries. Historical results have no timing; never substitute report time.
    worker_elapsed_ms: float | None = Field(default=None, ge=0)
    resolved_issue_ids: list[UUID] = Field(default_factory=list)
    resolution_quotes: dict[str, str] = Field(default_factory=dict)
    analyzed_sentence_ids: list[str] = Field(default_factory=list)
    rule_checked_sentence_ids: list[str] = Field(default_factory=list)
    checked_sentence_ids: list[str] = Field(default_factory=list)
    reused_sentence_ids: list[str] = Field(default_factory=list)
    routing_reasons: list[str] = Field(default_factory=list)


class RevisionDecision(DomainModel):
    issue_id: UUID
    status: Literal["resolved", "persistent", "removed", "uncertain"]
    quote: str = ""
    reason: str = Field(min_length=1)


class RevisionReview(DomainModel):
    decisions: list[RevisionDecision]


class IssueReview(RevisionDecision):
    original: str = ""
    source: Literal["diagnosis", "rule", "review", "fallback"]


class DiagnosisReport(DomainModel):
    id: UUID = Field(default_factory=uuid4)
    request_id: UUID
    draft: DraftSnapshot
    changes: ChangeSet
    selected_jobs: list[str]
    issue_reviews: list[IssueReview] = Field(default_factory=list)
    results: list[DiagnosisResult]
    findings: list[Finding]
    status: Literal["complete", "partial", "failed"]


class CandidateFinding(DomainModel):
    """Untrusted model candidates; anchors are always constructed by server validation."""

    issue_type: str
    scope: Literal["expression", "sentence", "paragraph", "adjacent_pair", "whole_draft"]
    quotes: list[str] = Field(default_factory=list, max_length=8)
    block_ids: list[str] = Field(default_factory=list)
    required_point_id: str | None = None
    required_section: str | None = None
    explanation: str = Field(min_length=1)
    severity: Literal["minor", "moderate", "blocking"] = "moderate"
    uncertain: bool = False
    correction: str | None = None
    skill_id: str | None = None
    grammar_sentence_id: str | None = Field(default=None, exclude=True)


class WorkerJudgement(RatedOutput):
    findings: list[CandidateFinding] = Field(default_factory=list, max_length=40)
    checked_block_ids: list[str]
    checked_language_block_ids: list[str] = Field(default_factory=list)
    checked_sentence_ids: list[str] = Field(default_factory=list)
    complete: bool
    resolutions: list["ResolutionCandidate"] = Field(default_factory=list)


class GrammarWireFinding(DomainModel):
    t: str = Field(description="Grammar issue_type code")
    q: list[str] = Field(
        description="One-element array of exact text; reordering requires a FULL affected sentence",
        min_length=1,
        max_length=1,
    )
    b: list[str] = Field(description="Containing block aliases", min_length=1)
    sid: str | None = Field(default=None, description="Sentence alias containing the quoted edit")
    why: str = Field(min_length=1, description="One short explanation")
    s: Literal["expression", "sentence", "paragraph", "adjacent_pair", "whole_draft"] = "sentence"
    fix: str | None = Field(
        default=None,
        description="Exact literal replacement for q[0]; never abbreviate with ellipses",
    )
    u: bool = Field(default=False, description="True when the interpretation is uncertain")
    level: Literal["minor", "moderate", "blocking"] = "moderate"
    skill: str | None = None

    @field_validator("q", mode="before")
    @classmethod
    def normalize_single_quote(cls, value):
        # Some models emit the one required exact quote as a scalar. This only
        # converts its container; ordinary exact-anchor validation still applies.
        return [value] if isinstance(value, str) else value


class GrammarWireResolution(DomainModel):
    id: UUID = Field(description="Previous issue_id")
    quote: str = Field(min_length=1, description="Exact replacement evidence in current sentences")
    why: str = Field(min_length=1)


class GrammarWire(RatedOutput):
    issues: list[GrammarWireFinding] = Field(max_length=40)
    blocks: list[str] = Field(description="All checked block aliases")
    checked: list[str] = Field(description="All checked sentence aliases")
    done: bool = Field(description="True only when all supplied sentences were checked")
    resolved: list[GrammarWireResolution] = Field(default_factory=list)


class GrammarJudgement(WorkerJudgement):
    """Compact model wire format, restored to the unchanged business contract."""

    @classmethod
    def model_json_schema(cls, *args, **kwargs):
        return GrammarWire.model_json_schema(*args, **kwargs)

    @classmethod
    def model_validate_json(cls, json_data, **kwargs):
        wire = GrammarWire.model_validate_json(json_data, **kwargs)
        return cls(
            findings=[
                CandidateFinding(
                    issue_type=f.t,
                    scope=f.s,
                    quotes=f.q,
                    block_ids=f.b,
                    explanation=f.why,
                    correction=f.fix,
                    uncertain=f.u,
                    severity=f.level,
                    skill_id=f.skill,
                    grammar_sentence_id=f.sid,
                )
                for f in wire.issues
            ],
            checked_block_ids=wire.blocks,
            ratings=wire.ratings,
            checked_sentence_ids=wire.checked,
            complete=wire.done,
            resolutions=[
                ResolutionCandidate(issue_id=r.id, replacement_quote=r.quote, explanation=r.why)
                for r in wire.resolved
            ],
        )


class ContentStep(RatedOutput):
    point_checks: list[PointCheck] | None = Field(default=None, max_length=12)
    action: Literal[
        "match_required_points", "locate_evidence_spans", "find_rubric_examples", "finish"
    ]
    quotes: list[str] = Field(default_factory=list, max_length=20)
    rubric_query: str | None = None
    findings: list[CandidateFinding] = Field(default_factory=list, max_length=40)
    checked_block_ids: list[str] = Field(default_factory=list)
    complete: bool = False
    resolutions: list["ResolutionCandidate"] = Field(default_factory=list)


class ResolutionCandidate(DomainModel):
    issue_id: UUID
    replacement_quote: str = Field(min_length=1)
    explanation: str = Field(min_length=1)


class LeafCaseReference(DomainModel):
    """A versioned source and the exact part of a published teaching reply it informed."""

    case_id: UUID
    source_row_id: str = Field(pattern=r"^leaf:")
    corpus_version: str = Field(min_length=1)
    teaching_quote: str = Field(min_length=1)
    feedback_strategy: str = Field(min_length=1, max_length=600)
    review_status: Literal["verified", "research_preview"] = "verified"
    source: str | None = None
    attribution: str = "LEAF / Behzad et al. (2024) / EssayForum"
    license: Literal["CC BY-NC 4.0"] = "CC BY-NC 4.0"


class CaseApplication(DomainModel):
    case_id: UUID
    teaching_quote: str = Field(min_length=6, max_length=500)


class TeachingStep(DomainModel):
    action: Literal["find_teaching_material", "prerequisites", "finish"]
    query: str | None = None
    message: str | None = None
    student_action: str | None = None
    hint_level: int = Field(default=1, ge=0, le=4)
    target_issue_id: UUID | None = None
    draft_version: int | None = None
    evidence_quotes: list[str] = Field(default_factory=list)
    used_case_ids: list[UUID] = Field(default_factory=list)
    case_applications: list[CaseApplication] = Field(default_factory=list, max_length=2)


class GuidanceSentence(DomainModel):
    text: str = Field(min_length=1, max_length=500)
    case: int | None = None


class GuidanceReply(DomainModel):
    """Student-facing sentences, each optionally attributed to a local candidate number."""

    sentences: list[GuidanceSentence] = Field(default_factory=list, max_length=8)
    lookup: Literal["find_teaching_material", "prerequisites"] | None = None
    query: str | None = None
    evidence_quotes: list[str] = Field(default_factory=list)


class TutorReply(DomainModel):
    draft_id: UUID
    draft_version: int
    report_id: UUID
    report_status: Literal["complete", "partial", "failed"]
    target_issue_id: UUID | None = None
    hint_level: int = Field(ge=0, le=4)
    message: str | None
    student_action: str | None = None
    status: Literal["complete", "degraded", "independent", "pending_review"]
    used_case_ids: list[UUID] = Field(default_factory=list)
