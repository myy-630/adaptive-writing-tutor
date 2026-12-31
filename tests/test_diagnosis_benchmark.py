import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest
from app.agents.evaluator import article_answer_exposed
from app.services.evaluation.diagnosis import (
    DiagnosisCase,
    ReferenceIssue,
    evaluate_case,
    summarize,
)
from app.services.evaluation.diagnosis_judge import (
    DiagnosticJudgeInput,
    DiagnosticJudgement,
    StructuredDiagnosisJudge,
)
from app.services.grammar.analyzer import GrammarAnalyzer
from app.tutor.alignment import anchor, snapshot
from app.tutor.guided_revision import revision_action
from app.tutor.schemas import AbsenceEvidence, DiagnosisReport, DiagnosisResult, Finding
from pydantic import ValidationError


def example():
    draft, changes = snapshot(
        draft_id=uuid4(),
        student_id=uuid4(),
        task_id=uuid4(),
        version=1,
        text="She go to school.",
    )
    finding = Finding(
        kind="grammar",
        issue_type="subject_verb_agreement",
        scope="expression",
        anchors=[anchor(draft, "go")],
        dependencies=[draft.blocks[0].id],
        explanation="The verb should agree with the subject.",
        verification_status="verified",
        knowledge_node_id="subject_verb_agreement",
        expected_correction="goes",
    )
    branch = DiagnosisResult(
        job_id="grammar",
        kind="grammar",
        draft_id=draft.id,
        draft_version=1,
        analyzed_block_ids=[draft.blocks[0].id],
        status="complete",
        findings=[finding],
    )
    report = DiagnosisReport(
        request_id=uuid4(),
        draft=draft,
        changes=changes,
        selected_jobs=["grammar"],
        results=[branch],
        findings=[finding],
        status="partial",
    )
    case = DiagnosisCase.model_validate(
        {
            "id": "case-1",
            "text": draft.text,
            "prompt": "Describe school.",
            "source": {"type": "synthetic_control"},
            "split": "dev",
            "coverage": {"grammar": "complete"},
            "issues": [
                {
                    "id": "r1",
                    "kind": "grammar",
                    "issue_type": "subject_verb_agreement",
                    "spans": [{"start": 4, "end": 6, "text": "go"}],
                    "knowledge_node_id": "subject_verb_agreement",
                    "acceptable_corrections": ["goes"],
                }
            ],
        }
    )
    return case, report


def test_one_to_one_matching_and_conditional_metrics():
    case, report = example()
    report.findings.append(report.findings[0].model_copy(deep=True))
    result = summarize([evaluate_case(case, report)])["grammar"]
    assert result["exact_evidence_precision"] == 0.5
    assert result["exact_evidence_recall"] == 1
    assert result["type_accuracy_on_matched"] == 1
    assert result["knowledge_accuracy_on_matched"] == 1
    assert result["correction_match_on_matched"] == 1


def test_targeted_reference_does_not_treat_extra_findings_as_false_positives():
    case, report = example()
    case.coverage["grammar"] = "targeted"
    report.findings.append(report.findings[0].model_copy(deep=True))
    result = summarize([evaluate_case(case, report)])["grammar"]
    assert result["exact_evidence_precision"] is None
    assert result["exact_evidence_recall"] is None
    assert result["known_target_evidence_recall"] == 1
    assert "predicted_for_precision" not in result["targeted_reference_counts"]


def test_partial_branch_is_reported_but_not_counted_as_miss():
    case, report = example()
    report.results[0].status = "partial"
    report.findings.clear()
    result = summarize([evaluate_case(case, report)])["grammar"]
    assert result["branch_status"] == {"partial": 1}
    assert result["exact_evidence_recall"] is None


def test_invalid_anchor_is_not_matched_and_zero_scores_are_zero():
    case, report = example()
    report.findings[0].anchors[0].draft_version = 2
    result = summarize([evaluate_case(case, report)])["grammar"]
    assert result["invalid_evidence"] == 1
    assert result["exact_evidence_precision"] == 0
    assert result["exact_evidence_recall"] == result["exact_evidence_f0_5"] == 0


def test_reference_and_draft_mismatches_are_rejected():
    case, report = example()
    report.draft.text = "Another draft."
    with pytest.raises(ValueError, match="does not match"):
        evaluate_case(case, report)
    data = case.model_dump(mode="json")
    data["issues"][0]["spans"][0]["text"] = "goes"
    with pytest.raises(ValidationError, match="span does not match"):
        DiagnosisCase.model_validate(data)


def test_absent_requirement_can_match_without_inventing_a_quote():
    case, report = example()
    case.coverage["content"] = "targeted"
    case.issues = []
    case.issues.append(
        ReferenceIssue.model_validate(
            {
                "id": "missing",
                "kind": "content",
                "issue_type": "missing_required_point",
                "required_point_id": "reason",
            }
        )
    )
    finding = Finding(
        kind="content",
        issue_type="missing_required_point",
        scope="whole_draft",
        absence_evidence=AbsenceEvidence(
            required_point_id="reason",
            checked_block_ids=[report.draft.blocks[0].id],
            rationale="No reason given.",
        ),
        dependencies=[report.draft.blocks[0].id],
        explanation="Add a reason.",
        verification_status="verified",
    )
    report.findings.append(finding)
    report.results.append(
        DiagnosisResult(
            job_id="content",
            kind="content",
            draft_id=report.draft.id,
            draft_version=1,
            analyzed_block_ids=[report.draft.blocks[0].id],
            status="complete",
            findings=[finding],
        )
    )
    assert summarize([evaluate_case(case, report)])["content"]["known_target_evidence_recall"] == 1


def test_language_findings_are_not_scored_as_structure_false_positives():
    case, report = example()
    case.coverage["structure"] = "complete"
    language = report.findings[0].model_copy(
        update={"kind": "structure", "issue_type": "language_clarity"}, deep=True
    )
    report.findings.append(language)
    report.results.append(
        DiagnosisResult(
            job_id="structure",
            kind="structure",
            draft_id=report.draft.id,
            draft_version=1,
            analyzed_block_ids=[report.draft.blocks[0].id],
            status="complete",
            language_status="complete",
            findings=[language],
        )
    )
    row = evaluate_case(case, report)["branches"]["structure"]
    assert row["predictions"] == 0
    assert row["language_expression_excluded"] == 1
    assert row["counts"]["predicted_for_precision"] == 0


def test_article_hint_identifies_the_head_noun_and_specific_answer_leak():
    _, report = example()
    finding = report.findings[0]
    finding.issue_type = "missing_article"
    finding.anchors[0].exact = "Internet"
    finding.expected_correction = "the Internet"
    assert "中心名词" in revision_action(finding)
    assert article_answer_exposed(finding, "请检查这个名词前是否需要加定冠词 the。")
    assert not article_answer_exposed(finding, "请检查中心名词前是否需要冠词。")
    assert not article_answer_exposed(finding, "请读一遍「Internet」所在的句子。")
    finding.expected_correction = "an Internet"
    assert not article_answer_exposed(finding, "请检查定冠词 the。")


def test_compound_nouns_are_not_incorrectly_flagged_as_missing_articles():
    graph = SimpleNamespace(link_error=lambda _: SimpleNamespace(id="article_usage"))
    analyzer = GrammarAnalyzer(graph)
    for text in ("She saw dog food.", "She has cat food.", "I have book club on Monday."):
        assert not analyzer.analyze(text).errors
    assert analyzer.analyze("She saw dog.").errors[0].subtype == "missing_article"


def test_offline_judge_hard_gate_does_not_trade_correctness_for_other_scores():
    class Provider:
        def __init__(self, correctness, quotes):
            self.correctness = correctness
            self.quotes = quotes

        async def generate_structured(self, **kwargs):
            dims = {
                name: {"verdict": "pass", "rationale": "Scripted test judgment"}
                for name in DiagnosticJudgement.model_fields
                if name not in {"support_quotes", "error_types"}
            }
            dims["correctness"]["verdict"] = self.correctness
            return DiagnosticJudgement(**dims, support_quotes=self.quotes)

    item = DiagnosticJudgeInput(prompt="Describe school.", essay="She go.", finding={})
    fail = asyncio.run(StructuredDiagnosisJudge(Provider("fail", ["She go."])).judge(item))
    invented = asyncio.run(StructuredDiagnosisJudge(Provider("pass", ["invented"])).judge(item))
    missing = asyncio.run(StructuredDiagnosisJudge(Provider("pass", [])).judge(item))
    passed = asyncio.run(StructuredDiagnosisJudge(Provider("pass", ["She go."])).judge(item))
    assert fail["gate"] == "fail"
    assert invented["gate"] == missing["gate"] == "needs_review"
    assert passed["gate"] == "model_pass"
