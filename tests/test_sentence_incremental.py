"""Sentence coverage, anchored evidence, and local grammar execution regressions."""

import asyncio
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from app.core.errors import DomainError
from app.services.grammar.analyzer import GrammarAnalyzer
from app.tutor.alignment import anchor, sentence_spans, snapshot, upgrade_snapshot, validate_anchor
from app.tutor.diagnosis_graph import DiagnosisWorkflow
from app.tutor.diagnostics import candidate_finding, content_worker, grammar_worker
from app.tutor.grammar_inputs import (
    grammar_batches,
    grammar_payload,
    needs_grammar_model,
    restore_grammar_references,
)
from app.tutor.grammar_routing import grammar_scope
from app.tutor.model_gateway import ModelGateway
from app.tutor.schemas import (
    SNAPSHOT_VERSION,
    CandidateFinding,
    DiagnosisReport,
    DiagnosisResult,
    DiagnosisTask,
    DiagnosticKind,
    Finding,
    GrammarJudgement,
    TaskSpec,
    WorkerJudgement,
)
from test_v038 import Provider, workspace
from test_v038 import client as v038_client  # noqa: F401

TEXT = (
    "She go to school. The school has a library. Students read many books. "
    "The garden is beautiful. Birds sing in the trees. Teachers prepare their lessons. "
    "We enjoy our classes. He go home after lunch. Families meet in the evening. "
    "The children sleep well."
)


def drafts(before=TEXT, after=None):
    student, task = uuid4(), uuid4()
    old, _ = snapshot(draft_id=uuid4(), student_id=student, task_id=task, version=1, text=before)
    new, changes = snapshot(
        draft_id=uuid4(),
        student_id=student,
        task_id=task,
        version=2,
        text=after if after is not None else before.replace("She go", "She goes"),
        previous=old,
    )
    return old, new, changes


def prior_report(old):
    return DiagnosisReport(
        request_id=uuid4(),
        draft=old,
        changes=drafts()[2],
        selected_jobs=[],
        findings=[],
        results=[
            DiagnosisResult(
                job_id=str(uuid4()),
                kind=kind,
                draft_id=old.id,
                draft_version=old.version,
                analyzed_block_ids=[value.id for value in old.blocks],
                status="complete",
                analyzed_sentence_ids=[value.id for value in old.sentences]
                if kind == "grammar"
                else [],
                checked_sentence_ids=[value.id for value in old.sentences]
                if kind == "grammar"
                else [],
            )
            for kind in DiagnosticKind
        ],
        status="complete",
    )


def task_for(new, scope):
    return DiagnosisTask(
        job_id=str(uuid4()),
        request_id=uuid4(),
        kind=DiagnosticKind.GRAMMAR,
        draft=new,
        task=TaskSpec(id=new.task_id, prompt="Describe school", genre="narrative", grade=9),
        analyzed_block_ids=[value.id for value in new.blocks],
        analyzed_sentence_ids=scope.selected,
        reused_sentence_ids=scope.reused,
        grammar_issue_sentence_ids=scope.issue_sentences,
        full_review=scope.full_review,
    )


class Analyzer(GrammarAnalyzer):
    def __init__(self):
        super().__init__(SimpleNamespace(link_error=lambda code: SimpleNamespace(id=code)))
        self.inputs = []

    def analyze(self, text):
        self.inputs.append(text)
        return super().analyze(text)


class Store:
    def __init__(self, old, new, changes, prior):
        self.old, self.new, self.changes, self.prior = old, new, changes, prior
        self.branches, self.reports = {}, {}

    def report_for_request(self, request):
        return self.reports.get(request)

    def prepare(self, *args, **kwargs):
        return self.new, self.changes, self.old, self.prior

    def task(self, task_id):
        return TaskSpec(id=task_id, prompt="Describe school", genre="narrative", grade=9)

    def branch(self, job_id):
        return self.branches.get(job_id)

    def save_branch(self, value):
        self.branches[value.job_id] = value
        return value

    def save_report(self, value, prior):
        self.reports[value.request_id] = value
        return value


@pytest.mark.parametrize("suffix", [" ", "  \n", "\r\n\t", "\u00a0"])
def test_nonempty_text_with_trailing_space_keeps_blocks_and_offsets(suffix):
    text = "  Café.\n\n\tShe go home." + suffix
    old, _, _ = drafts(before=text, after=text)
    assert len(old.blocks) == 2 and len(old.sentences) == 2
    assert old.original_text == text
    for value in [*old.blocks, *old.sentences]:
        assert old.text[value.start : value.end] == value.text
    assert validate_anchor(old, anchor(old, "go"))


def test_abbreviation_decimal_quote_and_unterminated_sentence_boundaries():
    text = "Dr. Smith paid 3.14 dollars. He asked, “Really?” Yes! Last clause"
    assert [text[a:b] for a, b in sentence_spans(text)] == [
        "Dr. Smith paid 3.14 dollars.",
        "He asked, “Really?”",
        "Yes!",
        "Last clause",
    ]


def test_legacy_empty_snapshot_is_rebuilt_from_immutable_text():
    old, _, _ = drafts(before=TEXT + " ")
    legacy = old.model_copy(update={"snapshot_version": "legacy", "blocks": [], "sentences": []})
    upgraded = upgrade_snapshot(legacy)
    assert upgraded.id == legacy.id and upgraded.original_text == legacy.original_text
    assert upgraded.snapshot_version == SNAPSHOT_VERSION and upgraded.blocks and upgraded.sentences


def test_single_paragraph_small_edit_has_local_scope_and_stable_other_sentence_ids():
    old, new, changes = drafts()
    scope = grammar_scope(new, changes, old, prior_report(old))
    assert changes.block_ratio == 1 and 0 < changes.ratio < 0.3
    assert len(scope.selected) == 2 and not scope.full_review
    assert len(scope.reused) == 8
    assert new.sentences[1].id == old.sentences[1].id
    assert new.sentences[0].id != old.sentences[0].id


def test_rule_execution_and_prepared_model_input_use_the_same_selected_sentences():
    old, new, changes = drafts()
    prior = prior_report(old)
    scope = grammar_scope(new, changes, old, prior)
    task = task_for(new, scope)
    analyzer = Analyzer()
    result = asyncio.run(grammar_worker(task, ModelGateway(Provider()), [], analyzer, old))
    expected = [value.text for value in new.sentences if value.id in scope.selected]
    assert analyzer.inputs == expected
    assert set(result.checked_sentence_ids) == set(scope.selected)
    batches, oversized = grammar_batches(task)
    assert not oversized
    assert [value["text"] for batch in batches for value in batch] == expected
    assert all(
        value["text"] in expected
        for batch in batches
        for value in grammar_payload(task, [], batch)["blocks"]
    )


def test_partial_old_coverage_only_retries_missing_sentences_and_context():
    old, new, changes = drafts(after=TEXT)
    prior = prior_report(old)
    grammar = next(value for value in prior.results if value.kind == "grammar")
    grammar.status = "partial"
    grammar.checked_sentence_ids.remove(old.sentences[5].id)
    scope = grammar_scope(new, changes, old, prior)
    assert scope.selected == [value.id for value in new.sentences[4:7]]
    assert not scope.full_review


def test_trailing_whitespace_only_reuses_validated_grammar_coverage():
    old, new, changes = drafts(after=TEXT + " \n")
    scope = grammar_scope(new, changes, old, prior_report(old))
    assert not scope.selected and len(scope.reused) == len(new.sentences)


@pytest.mark.parametrize("case", ["first", "large", "final", "legacy"])
def test_full_grammar_review_conditions(case):
    old, new, changes = drafts(after="A completely different essay about another topic.")
    prior = prior_report(old)
    if case == "first":
        prior = None
    elif case == "final":
        new, changes = snapshot(
            draft_id=new.id,
            student_id=new.student_id,
            task_id=new.task_id,
            version=2,
            text=TEXT,
            previous=old,
            final_review=True,
        )
    elif case == "legacy":
        prior.results[0].analyzer_version = "v038.1"
    scope = grammar_scope(new, changes, old, prior)
    assert scope.full_review and scope.selected == [value.id for value in new.sentences]


def test_model_cannot_verify_a_quote_from_an_unselected_sentence_in_same_paragraph():
    old, new, changes = drafts()
    task = task_for(new, grammar_scope(new, changes, old, prior_report(old)))
    candidate = CandidateFinding(
        issue_type="subject_verb_agreement",
        scope="sentence",
        quotes=["He go"],
        block_ids=[new.blocks[0].id],
        explanation="Out of scope",
    )
    finding = candidate_finding(task, candidate)
    assert finding.verification_status == "pending_review" and finding.anchors == []


def test_real_graph_combines_local_grammar_with_full_content_and_structure():
    old, new, changes = drafts()
    prior = prior_report(old)
    store = Store(old, new, changes, prior)
    analyzer = Analyzer()
    report = asyncio.run(
        DiagnosisWorkflow(store, Provider(), analyzer).run(uuid4(), new.id, new.student_id)
    )
    grammar = next(value for value in report.results if value.kind == "grammar")
    assert len(grammar.analyzed_sentence_ids) == 2 and len(grammar.reused_sentence_ids) == 8
    assert set(grammar.checked_sentence_ids + grammar.reused_sentence_ids) == {
        value.id for value in new.sentences
    }
    assert len(analyzer.inputs) == 2
    assert all(
        set(value.analyzed_block_ids) == {block.id for block in new.blocks}
        for value in report.results
        if value.kind != "grammar"
    )


def test_invalid_grammar_output_is_retried_within_the_same_budget():
    from app.core.errors import StructuredOutputInvalid

    class FlakyProvider(Provider):
        grammar_calls = 0
        grammar_prompts = []

        async def generate_structured(self, *, system_prompt, user_prompt, response_type):
            if response_type is GrammarJudgement:
                self.grammar_calls += 1
                self.grammar_prompts.append(system_prompt)
                if self.grammar_calls == 1:
                    raise StructuredOutputInvalid([{"field": "issues.*.q", "type": "list_type"}])
            return await super().generate_structured(
                system_prompt=system_prompt, user_prompt=user_prompt, response_type=response_type
            )

    old, _, _ = drafts()
    _, changes = snapshot(
        draft_id=old.id, student_id=old.student_id, task_id=old.task_id, version=1, text=old.text
    )
    provider = FlakyProvider()
    report = asyncio.run(
        DiagnosisWorkflow(Store(None, old, changes, None), provider, Analyzer()).run(
            uuid4(), old.id, old.student_id
        )
    )
    grammar = next(value for value in report.results if value.kind == DiagnosticKind.GRAMMAR)
    assert provider.grammar_calls == 2
    assert "issues.*.q" not in provider.grammar_prompts[0]
    assert "issues.*.q" in provider.grammar_prompts[1]
    assert "list_type" in provider.grammar_prompts[1]
    assert grammar.status == "complete" and grammar.model_calls == 2
    assert set(grammar.checked_sentence_ids) == {value.id for value in old.sentences}


def test_grammar_splits_oversized_context_and_preserves_all_sentence_coverage():
    old, _, _ = drafts()
    task = DiagnosisTask(
        job_id="budget-test",
        request_id=uuid4(),
        kind=DiagnosticKind.GRAMMAR,
        draft=old,
        task=TaskSpec(id=old.task_id, prompt="Describe school", genre="narrative", grade=9),
        analyzed_block_ids=[value.id for value in old.blocks],
        analyzed_sentence_ids=[value.id for value in old.sentences],
        full_review=True,
    )
    prior = []
    for sentence in old.sentences[:6]:
        finding = Finding(
            kind="grammar",
            issue_type="other_grammar",
            scope="sentence",
            dependencies=[sentence.block_id],
            sentence_ids=[sentence.id],
            explanation="x" * 600,
            verification_status="verified",
        )
        prior.append(finding)
        task.grammar_issue_sentence_ids[str(finding.issue_id)] = [sentence.id]
    gateway = ModelGateway(Provider(), max_calls=3)
    result = asyncio.run(grammar_worker(task, gateway, prior, Analyzer()))
    assert result.status == "complete" and 1 < gateway.calls <= 3
    assert set(result.checked_sentence_ids) == {value.id for value in old.sentences}


def test_content_format_retry_keeps_the_existing_tool_observation():
    from app.core.errors import StructuredOutputInvalid
    from app.tutor.schemas import ContentStep

    class FlakyContent:
        calls = []

        async def generate_structured(self, *, system_prompt, user_prompt, response_type):
            data = json.loads(user_prompt)
            self.calls.append((system_prompt, data))
            if len(self.calls) == 1:
                return ContentStep(action="match_required_points")
            if len(self.calls) == 2:
                raise StructuredOutputInvalid([{"field": "<json>", "type": "json_invalid"}])
            return ContentStep(
                action="finish", checked_block_ids=[b["id"] for b in data["blocks"]], complete=True
            )

    old, _, _ = drafts()
    task = DiagnosisTask(
        job_id="content-retry",
        request_id=uuid4(),
        kind="content",
        draft=old,
        task=TaskSpec(id=old.task_id, prompt="Describe school", genre="narrative", grade=9),
        analyzed_block_ids=[b.id for b in old.blocks],
    )
    provider = FlakyContent()
    result = asyncio.run(content_worker(task, ModelGateway(provider, max_calls=3), []))
    assert result.status == "complete" and len(provider.calls) == 3
    assert len(provider.calls[2][1]["observations"]) == 1
    assert "json_invalid" in provider.calls[2][0]
    assert "final available model call" in provider.calls[2][0]


def test_workspace_shows_verified_grammar_anchor_without_a_knowledge_mapping(monkeypatch):
    from app.api.workflow import _grammar_workspace

    monkeypatch.setattr("app.api.workflow.GrammarKnowledgeGraph", lambda sessions: object())
    old, _, changes = drafts()
    evidence = anchor(old, "She go")
    finding = Finding(
        kind="grammar",
        issue_type="other_grammar",
        scope="sentence",
        anchors=[evidence],
        dependencies=[old.blocks[0].id],
        explanation="Review this phrase.",
        verification_status="verified",
        knowledge_node_id=None,
    )
    report = DiagnosisReport(
        request_id=uuid4(),
        draft=old,
        changes=changes,
        selected_jobs=[],
        findings=[finding],
        results=[
            DiagnosisResult(
                job_id="test",
                kind="grammar",
                draft_id=old.id,
                draft_version=1,
                analyzed_block_ids=[old.blocks[0].id],
                status="complete",
            )
        ],
        status="complete",
    )
    latest = SimpleNamespace(
        result={"draft_version": 1, "hint_level": 1, "target_issue_id": str(finding.issue_id)}
    )
    hints, paths = _grammar_workspace(
        None,
        old.student_id,
        SimpleNamespace(payload=report.model_dump(mode="json")),
        latest,
        SimpleNamespace(knowledge=[]),
    )
    assert hints[0].original_expression == "She go"
    assert hints[0].knowledge_node_id is None and paths == []


def test_grammar_highlights_include_only_verified_current_anchors():
    from app.api.workflow import _grammar_highlights

    old, _, changes = drafts(before="😀 She go home. He go home.")
    first = anchor(old, "She go")
    second = anchor(old, "He go")
    findings = [
        Finding(
            kind="grammar",
            issue_type="subject_verb_agreement",
            scope="sentence",
            anchors=[value],
            dependencies=[old.blocks[0].id],
            explanation="Check verb",
            verification_status=status,
        )
        for value, status in ((first, "verified"), (second, "verified"), (second, "pending_review"))
    ]
    result = DiagnosisResult(
        job_id="test",
        kind="grammar",
        draft_id=old.id,
        draft_version=1,
        analyzed_block_ids=[old.blocks[0].id],
        status="complete",
    )
    report = DiagnosisReport(
        request_id=uuid4(),
        draft=old,
        changes=changes,
        selected_jobs=[],
        findings=findings,
        results=[result],
        status="complete",
    )
    record = SimpleNamespace(payload=report.model_dump(mode="json"))
    latest = SimpleNamespace(result={"draft_version": 1, "hint_level": 1})
    highlights = _grammar_highlights(record, latest)
    assert [value.original_expression for value in highlights] == ["She go", "He go"]
    assert highlights[0].start_offset == 3  # UTF-16 offset after the emoji.
    assert all("correction" not in value.model_dump() for value in highlights)
    latest.result["hint_level"] = 0
    assert _grammar_highlights(record, latest) == []
    latest.result.update(hint_level=1, draft_version=2)
    assert _grammar_highlights(record, latest) == []
    latest.result["draft_version"] = 1
    result.status = "partial"
    record.payload = report.model_dump(mode="json")
    assert _grammar_highlights(record, latest) == []


def test_grammar_lesson_explains_agreement_and_offers_contextual_tenses():
    from app.api.workflow import _grammar_lesson

    text = "My deskmate like this book very much."
    draft, _ = snapshot(draft_id=uuid4(), student_id=uuid4(), task_id=uuid4(), version=1, text=text)
    evidence = anchor(draft, text)
    finding = Finding(
        kind="grammar",
        issue_type="subject_verb_agreement",
        scope="sentence",
        anchors=[evidence],
        dependencies=[draft.blocks[0].id],
        explanation="Check agreement",
        verification_status="verified",
        expected_correction="My deskmate likes this book very much.",
    )
    result = DiagnosisResult(
        job_id="lesson",
        kind="grammar",
        draft_id=draft.id,
        draft_version=1,
        analyzed_block_ids=[draft.blocks[0].id],
        status="complete",
    )
    report = DiagnosisReport(
        request_id=uuid4(),
        draft=draft,
        changes=drafts()[2],
        selected_jobs=[],
        findings=[finding],
        results=[result],
        status="complete",
    )
    record = SimpleNamespace(payload=report.model_dump(mode="json"))
    latest = SimpleNamespace(
        result={"draft_version": 1, "hint_level": 1, "target_issue_id": str(finding.issue_id)}
    )
    lesson = _grammar_lesson(record, latest)
    assert lesson.original_expression == text
    assert [item.text for item in lesson.options] == [
        "My deskmate liked this book very much.",
        "My deskmate likes this book very much.",
    ]
    assert "过去" in lesson.explanation and "第三人称单数" in lesson.explanation
    latest.result["draft_version"] = 2
    assert _grammar_lesson(record, latest) is None


def test_idiomatic_advice_is_explained_without_highlighting_it_as_a_grammar_error():
    from app.api.workflow import _grammar_highlights, _grammar_lesson

    text = "It was an experience about sharing."
    draft, _ = snapshot(draft_id=uuid4(), student_id=uuid4(), task_id=uuid4(), version=1, text=text)
    evidence = anchor(draft, "experience about sharing")
    finding = Finding(
        kind="grammar",
        issue_type="preposition",
        scope="expression",
        anchors=[evidence],
        dependencies=[draft.blocks[0].id],
        explanation="The alternative is more idiomatic.",
        verification_status="verified",
        expected_correction="experience in sharing",
    )
    result = DiagnosisResult(
        job_id="advice",
        kind="grammar",
        draft_id=draft.id,
        draft_version=1,
        analyzed_block_ids=[draft.blocks[0].id],
        status="complete",
    )
    report = DiagnosisReport(
        request_id=uuid4(),
        draft=draft,
        changes=drafts()[2],
        selected_jobs=[],
        findings=[finding],
        results=[result],
        status="complete",
    )
    record = SimpleNamespace(payload=report.model_dump(mode="json"))
    latest = SimpleNamespace(
        result={"draft_version": 1, "hint_level": 1, "target_issue_id": str(finding.issue_id)}
    )
    assert _grammar_highlights(record, latest) == []
    assert "不一定是语法错误" in _grammar_lesson(record, latest).explanation
    latest.result.update(draft_version=1, hint_level=0)
    assert _grammar_lesson(record, latest) is None


def test_worker_timing_is_per_branch_and_cached_reports_keep_original_times(monkeypatch):
    old, new, changes = drafts()
    store = Store(old, new, changes, prior_report(old))
    ticks = iter([10.0, 10.003, 11.0, 11.1, 12.0, 12.2, 13.0, 13.15])
    monkeypatch.setattr("app.tutor.diagnosis_graph.perf_counter", lambda: next(ticks))
    workflow = DiagnosisWorkflow(store, Provider(), Analyzer(), execution="serial")
    request_id = uuid4()
    report = asyncio.run(workflow.run(request_id, new.id, new.student_id))
    timings = {r.kind.value: r.worker_elapsed_ms for r in report.results}
    assert timings == pytest.approx(
        {"grammar": 3, "content": 100, "structure": 200, "language": 150}
    )
    # No new clock samples or model calls on an idempotent report lookup.
    assert asyncio.run(workflow.run(request_id, new.id, new.student_id)) == report
    legacy = report.model_dump(mode="json")
    for branch in legacy["results"]:
        branch.pop("worker_elapsed_ms")
    upgraded = DiagnosisReport.model_validate(legacy)
    assert all(r.worker_elapsed_ms is None for r in upgraded.results)


def test_grammar_issues_relocate_or_resolve_by_their_own_sentence_evidence():
    old, new, changes = drafts()
    _, first_changes = snapshot(
        draft_id=old.id, student_id=old.student_id, task_id=old.task_id, version=1, text=old.text
    )
    first_store = Store(None, old, first_changes, None)
    before = asyncio.run(
        DiagnosisWorkflow(first_store, Provider(), Analyzer()).run(uuid4(), old.id, old.student_id)
    )
    grammar_old = [value for value in before.findings if value.kind == "grammar"]
    assert len(grammar_old) == 2
    store = Store(old, new, changes, before)
    after = asyncio.run(
        DiagnosisWorkflow(store, Provider(), Analyzer()).run(uuid4(), new.id, new.student_id)
    )
    result = next(value for value in after.results if value.kind == "grammar")
    fixed = next(
        value
        for value in grammar_old
        if value.anchors[0].exact == "go" and value.anchors[0].start < 10
    )
    retained = next(value for value in grammar_old if value.issue_id != fixed.issue_id)
    assert fixed.issue_id in result.resolved_issue_ids
    current = next(value for value in after.findings if value.issue_id == retained.issue_id)
    assert current.origin_finding_id == retained.id and all(
        validate_anchor(new, value) for value in current.anchors
    )


def test_full_rereview_cannot_lose_verified_errors_or_resolve_a_substring_on_the_same_draft():
    from app.tutor.schemas import ResolutionCandidate

    draft, _, _ = drafts(before="They could swims. We will dancing.")
    prior = prior_report(draft)
    for sentence, (word, correction) in zip(
        draft.sentences, [("swims", "swim"), ("dancing", "dance")], strict=True
    ):
        prior.findings.append(
            Finding(
                kind="grammar",
                issue_type="incorrect_verb_form",
                scope="expression",
                sentence_ids=[sentence.id],
                anchors=[anchor(draft, word, sentence_ids=[sentence.id])],
                dependencies=[sentence.block_id],
                explanation="Use a base form after a modal.",
                expected_correction=correction,
                verification_status="verified",
            )
        )
    _, changes = snapshot(
        draft_id=draft.id,
        student_id=draft.student_id,
        task_id=draft.task_id,
        version=draft.version,
        text=draft.text,
        previous=draft,
        final_review=True,
    )

    class OmittedFindings(Provider):
        async def generate_structured(self, **kwargs):
            judged = await super().generate_structured(**kwargs)
            if kwargs["response_type"] is GrammarJudgement:
                judged.resolutions = [
                    ResolutionCandidate(
                        issue_id=prior.findings[0].issue_id,
                        replacement_quote="swim",
                        explanation="fixed",
                    )
                ]
            return judged

    after = asyncio.run(
        DiagnosisWorkflow(
            Store(draft, draft, changes, prior), OmittedFindings(), Analyzer(), grammar_only=True
        ).run(uuid4(), draft.id, draft.student_id, final_review=True)
    )
    branch = after.results[0]
    assert branch.checked_sentence_ids == [s.id for s in draft.sentences]
    assert branch.status == "complete" and not branch.resolved_issue_ids
    for findings in [after.findings, branch.findings]:
        assert {f.issue_id for f in findings} == {f.issue_id for f in prior.findings}
        assert all(
            f.verification_status == "verified" and validate_anchor(draft, f.anchors[0])
            for f in findings
        )


@pytest.mark.parametrize(
    ("new_sentence", "fixed"),
    [
        ("They could jump and should dancing.", {"jumps"}),
        ("They could jump and should dance.", {"jumps", "dancing"}),
        ("They could jumps and should dancing.", set()),
    ],
)
def test_multiple_legacy_edits_in_one_sentence_reconcile_independently(new_sentence, fixed):
    original = "They could jumps and should dancing."
    # Correct forms also occur elsewhere and cannot resolve unedited occurrences.
    suffix = " We jump and dance together."
    old, new, changes = drafts(before=original + suffix, after=new_sentence + suffix)
    prior = prior_report(old)
    sentence = old.sentences[0]
    for word, expected in [("jumps", "jump"), ("dancing", "dance")]:
        prior.findings.append(
            Finding(
                kind="grammar",
                issue_type="incorrect_verb_form",
                scope="expression",
                anchors=[anchor(old, word, sentence_ids=[sentence.id])],
                sentence_ids=[sentence.id],
                dependencies=[sentence.block_id],
                explanation="Modal takes the base form.",
                expected_correction=expected,
                verification_status="verified",
            )
        )
    _, changes = snapshot(
        draft_id=new.id,
        student_id=new.student_id,
        task_id=new.task_id,
        version=new.version,
        text=new.text,
        previous=old,
        final_review=True,
    )
    report = asyncio.run(
        DiagnosisWorkflow(
            Store(old, new, changes, prior), Provider(), Analyzer(), grammar_only=True
        ).run(uuid4(), new.id, new.student_id, final_review=True)
    )
    wanted = {f.issue_id for f in prior.findings if f.anchors[0].exact in fixed}
    assert set(report.results[0].resolved_issue_ids) == wanted
    assert {f.issue_id for f in report.findings} == {f.issue_id for f in prior.findings} - wanted
    for remaining in report.findings:
        evidence = remaining.anchors[0]
        assert remaining.verification_status == "verified" and validate_anchor(new, evidence)
        assert remaining.context_text == new_sentence
        assert remaining.context_offset == new_sentence.index(evidence.exact)


def test_grammar_resolution_needs_a_change_at_the_old_error():
    from app.tutor.diagnostics import validated_resolutions
    from app.tutor.schemas import ResolutionCandidate

    original = "They might walks in the park."
    old, _, _ = drafts(before=original)
    source = old.sentences[0]
    issue = Finding(
        kind="grammar",
        issue_type="incorrect_verb_form",
        scope="expression",
        anchors=[anchor(old, "walks")],
        sentence_ids=[source.id],
        dependencies=[source.block_id],
        explanation="Use a base form here.",
        expected_correction="walk",
        verification_status="verified",
    )
    prior = prior_report(old)
    prior.findings = [issue]
    for new_text, quote, expect_resolved in [
        ("They might walks in the woods.", "walk", False),
        ("They might walks in the woods.", "in the woods", False),
        ("They might walk in the park.", "walk", True),
    ]:
        new, changes = snapshot(
            draft_id=uuid4(),
            student_id=old.student_id,
            task_id=old.task_id,
            version=2,
            text=new_text,
            previous=old,
        )
        task = task_for(new, grammar_scope(new, changes, old, prior))
        resolved = validated_resolutions(
            task,
            [
                ResolutionCandidate(
                    issue_id=issue.issue_id, replacement_quote=quote, explanation="fixed"
                )
            ],
            [issue],
            old,
        )
        assert (issue.issue_id in resolved) == expect_resolved


def test_deletion_cannot_resolve_old_issue_using_a_correct_sentence_elsewhere():
    original = TEXT.replace("Families meet in the evening.", "She goes to school.")
    old, new, changes = drafts(before=original, after=original.replace("She go to school. ", ""))
    _, initial_changes = snapshot(
        draft_id=old.id, student_id=old.student_id, task_id=old.task_id, version=1, text=old.text
    )
    before = asyncio.run(
        DiagnosisWorkflow(Store(None, old, initial_changes, None), Provider(), Analyzer()).run(
            uuid4(), old.id, old.student_id
        )
    )
    target = next(value for value in before.findings if value.anchors[0].start < 10)
    after = asyncio.run(
        DiagnosisWorkflow(Store(old, new, changes, before), Provider(), Analyzer()).run(
            uuid4(), new.id, new.student_id
        )
    )
    assert not any(target.issue_id in value.resolved_issue_ids for value in after.results)
    assert all(value.issue_id != target.issue_id for value in after.findings)
    assert next(r for r in after.issue_reviews if r.issue_id == target.issue_id).status == "removed"


def test_incomplete_model_audit_never_counts_rule_only_scope_as_complete():
    old, new, changes = drafts()
    task = task_for(new, grammar_scope(new, changes, old, prior_report(old)))
    task.full_review = True
    result = asyncio.run(
        grammar_worker(task, ModelGateway(Provider()), [], Analyzer(), old, skip_model=True)
    )
    assert result.status == "partial" and result.rule_checked_sentence_ids
    assert result.checked_sentence_ids == [] and result.model_calls == 0


def test_optional_audit_receives_only_the_actual_local_sentence_scope():
    long = "Students explain " + " ".join(f"topic{i}" for i in range(38)) + "."
    original = TEXT.replace("Birds sing in the trees.", long)
    old, new, changes = drafts(before=original, after=original.replace("topic5", "subject5"))
    task = task_for(new, grammar_scope(new, changes, old, prior_report(old)))

    class RecordingProvider(Provider):
        async def generate_structured(self, **kwargs):
            self.input = json.loads(kwargs["user_prompt"])
            return await super().generate_structured(**kwargs)

    provider = RecordingProvider()
    # Only a test budget counter; this is not used in performance measurement.
    counter = SimpleNamespace(count=lambda text: len(text) // 4, method="test_budget")
    result = asyncio.run(
        grammar_worker(task, ModelGateway(provider, counter=counter), [], Analyzer(), old)
    )
    assert result.status == "complete" and result.model_calls == 1
    assert {value["sentence_id"] for value in provider.input["blocks"]} == {
        f"s{i}" for i in range(len(task.analyzed_sentence_ids))
    }
    assert set(result.checked_sentence_ids) == set(task.analyzed_sentence_ids)
    assert len(provider.input["blocks"]) < len(new.sentences)
    assert "She go to school." not in json.dumps(provider.input)


def test_model_must_confirm_exact_sentence_coverage():
    old, new, changes = drafts()
    task = task_for(new, grammar_scope(new, changes, old, prior_report(old)))
    task.full_review = True

    class MissingCoverage(Provider):
        async def generate_structured(self, **kwargs):
            result = await super().generate_structured(**kwargs)
            result.checked_sentence_ids = []
            return result

    result = asyncio.run(grammar_worker(task, ModelGateway(MissingCoverage()), [], Analyzer(), old))
    assert result.status == "partial" and result.checked_sentence_ids == []


def test_affected_previous_issue_triggers_model_recheck_even_for_simple_sentences():
    old, new, changes = drafts()
    task = task_for(new, grammar_scope(new, changes, old, prior_report(old)))
    assert not needs_grammar_model(task)
    task.grammar_issue_sentence_ids = {str(uuid4()): [new.sentences[0].id]}
    assert needs_grammar_model(task)


@pytest.mark.parametrize("has_anchor", [True, False])
def test_unchanged_pending_issue_does_not_expand_scope_or_become_verified(has_anchor):
    old, new, changes = drafts()
    before = prior_report(old)
    sentence = old.sentences[7]
    finding = Finding(
        kind="grammar",
        issue_type="other_grammar",
        scope="sentence",
        anchors=[anchor(old, "go", sentence_ids=[sentence.id])] if has_anchor else [],
        dependencies=[sentence.block_id],
        explanation="Needs confirmation",
        sentence_ids=[sentence.id],
        verification_status="pending_review",
    )
    before.findings = [finding]
    scope = grammar_scope(new, changes, old, before)
    assert scope.selected == changes.affected_sentence_ids
    assert sentence.id in scope.reused
    carried = next(f for f in scope.findings if f.issue_id == finding.issue_id)
    assert carried.verification_status == "pending_review"
    assert all(validate_anchor(new, a) for a in carried.anchors)
    after = asyncio.run(
        DiagnosisWorkflow(
            Store(old, new, changes, before), Provider(), Analyzer(), grammar_only=True
        ).run(uuid4(), new.id, new.student_id)
    )
    assert {r.kind.value for r in after.results} == {"grammar"}
    assert (
        next(f for f in after.findings if f.issue_id == finding.issue_id).verification_status
        == "pending_review"
    )
    assert not any(finding.issue_id in r.resolved_issue_ids for r in after.results)


def test_unscoped_pending_is_preserved_without_poisoning_valid_coverage():
    old, new, changes = drafts()
    before = prior_report(old)
    finding = Finding(
        kind="grammar",
        issue_type="other_grammar",
        scope="sentence",
        dependencies=[old.blocks[0].id],
        explanation="No grounded quote",
    )
    before.findings = [finding]
    scope = grammar_scope(new, changes, old, before)
    assert not scope.full_review and scope.selected == changes.affected_sentence_ids
    after = asyncio.run(
        DiagnosisWorkflow(
            Store(old, new, changes, before), Provider(), Analyzer(), grammar_only=True
        ).run(uuid4(), new.id, new.student_id)
    )
    assert any(
        f.issue_id == finding.issue_id and f.verification_status == "pending_review"
        for f in after.findings
    )
    finding.verification_status = "verified"
    assert grammar_scope(new, changes, old, before).full_review


def test_changed_pending_issue_and_missing_coverage_still_require_review():
    old, new, changes = drafts(after=TEXT.replace("He go", "He goes"))
    before = prior_report(old)
    sentence = old.sentences[7]
    finding = Finding(
        kind="grammar",
        issue_type="subject_verb_agreement",
        scope="sentence",
        dependencies=[sentence.block_id],
        explanation="Check agreement",
        sentence_ids=[sentence.id],
    )
    before.findings = [finding]
    scope = grammar_scope(new, changes, old, before)
    assert set(scope.issue_sentences[str(finding.issue_id)]) <= set(scope.selected)
    assert not scope.findings
    # Stable text with absent prior coverage is still rechecked.
    old, new, changes = drafts()
    before = prior_report(old)
    before.findings = [finding]
    grammar = next(r for r in before.results if r.kind == "grammar")
    target = old.sentences[7].id
    finding.sentence_ids = [target]
    grammar.checked_sentence_ids.remove(target)
    assert target in grammar_scope(new, changes, old, before).selected


def test_compact_grammar_payload_keeps_resolution_evidence_and_restores_aliases():
    old, new, changes = drafts()
    scope = grammar_scope(new, changes, old, prior_report(old))
    task = task_for(new, scope)
    batch = grammar_batches(task)[0][0]
    evidence = anchor(old, "go", sentence_ids=[old.sentences[0].id])
    finding = Finding(
        kind="grammar",
        issue_type="subject_verb_agreement",
        scope="sentence",
        anchors=[evidence],
        dependencies=[old.blocks[0].id],
        explanation="Agreement",
        expected_correction="goes",
        sentence_ids=[old.sentences[0].id],
    )
    task.grammar_issue_sentence_ids = {str(finding.issue_id): [new.sentences[0].id]}
    payload = grammar_payload(task, [finding], batch)
    history = payload["previous_findings"][0]
    assert history["issue_id"] == str(finding.issue_id) and history["quotes"] == ["go"]
    assert history["correction"] == "goes"
    assert "anchors" not in history and "context_text" not in history
    assert str(task.draft.id) not in json.dumps(payload)
    judged = WorkerJudgement(
        findings=[], checked_block_ids=["b0"], checked_sentence_ids=["s0", "s1"], complete=True
    )
    restored = restore_grammar_references(judged, batch)
    assert restored.checked_sentence_ids == [v["sentence_id"] for v in batch]
    judged.checked_sentence_ids = ["s999"]
    with pytest.raises(DomainError) as e:
        restore_grammar_references(judged, batch)
    assert e.value.code == "grammar_reference_out_of_scope"


def test_compact_wire_preserves_findings_uncertainty_and_resolution_evidence():
    issue = str(uuid4())
    wire = {
        "issues": [
            {
                "t": "subject_verb_agreement",
                "q": ["go"],
                "b": ["b0"],
                "why": "Singular subject",
                "fix": "goes",
                "u": True,
                "level": "minor",
            }
        ],
        "blocks": ["b0"],
        "checked": ["s0"],
        "done": True,
        "resolved": [{"id": issue, "quote": "She goes.", "why": "Verb corrected"}],
    }
    judged = GrammarJudgement.model_validate_json(json.dumps(wire))
    finding = judged.findings[0]
    assert finding.issue_type == "subject_verb_agreement" and finding.quotes == ["go"]
    assert finding.uncertain and finding.severity == "minor" and finding.correction == "goes"
    assert str(judged.resolutions[0].issue_id) == issue
    assert judged.resolutions[0].replacement_quote == "She goes."
    assert judged.checked_sentence_ids == ["s0"] and judged.complete
    from pydantic import ValidationError

    scalar_wire = {**wire, "issues": [{**wire["issues"][0], "q": "go"}]}
    normalized = GrammarJudgement.model_validate_json(json.dumps(scalar_wire))
    assert normalized.findings[0].quotes == ["go"]
    with pytest.raises(ValidationError):
        GrammarJudgement.model_validate_json(
            json.dumps({k: v for k, v in wire.items() if k != "issues"})
        )
    for invalid_quote in ([], ["go", "school"]):
        wire["issues"][0]["q"] = invalid_quote
        with pytest.raises(ValidationError):
            GrammarJudgement.model_validate_json(json.dumps(wire))


@pytest.fixture
def client(request):
    return request.getfixturevalue("v038_client")


def test_store_upgrades_legacy_snapshot_without_changing_submitted_text(client):
    from uuid import UUID

    from app.models import DraftRecord, TeachingSessionRecord
    from app.tutor.diagnosis_store import DiagnosisStore
    from app.tutor.models import DraftSnapshotRecord

    student, session_id, _ = workspace(client)
    sessions = client.app.state.sessions
    with sessions.begin() as db:
        session = db.get(TeachingSessionRecord, UUID(session_id))
        old, _ = snapshot(
            draft_id=uuid4(),
            student_id=UUID(student),
            task_id=session.task_id,
            version=1,
            text=TEXT + " ",
        )
        new_id = uuid4()
        db.add_all(
            [
                DraftRecord(
                    id=old.id,
                    student_id=old.student_id,
                    task_id=old.task_id,
                    version=1,
                    content=old.original_text,
                ),
                DraftRecord(
                    id=new_id,
                    student_id=old.student_id,
                    task_id=old.task_id,
                    version=2,
                    content=TEXT.replace("She go", "She goes") + " ",
                ),
            ]
        )
        db.flush()
        legacy = old.model_copy(
            update={"snapshot_version": "legacy", "blocks": [], "sentences": []}
        )
        db.add(
            DraftSnapshotRecord(
                draft_id=old.id,
                student_id=old.student_id,
                task_id=old.task_id,
                version=1,
                content_hash=old.content_hash,
                payload=legacy.model_dump(mode="json"),
            )
        )
        session.current_draft_id = new_id
    current, _, previous, _ = DiagnosisStore(sessions).prepare(new_id, old.student_id)
    assert previous.blocks and current.blocks and previous.sentences and current.sentences
    with sessions() as db:
        saved = db.get(DraftSnapshotRecord, old.id)
        assert saved.payload["snapshot_version"] == SNAPSHOT_VERSION
        assert saved.payload["blocks"] and saved.payload["sentences"]
        assert db.get(DraftRecord, old.id).content == TEXT + " "
