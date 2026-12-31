import json
import re
from datetime import UTC, datetime
from difflib import SequenceMatcher

from app.agents.prompts import EVALUATOR_SYSTEM
from app.agents.schemas import EvaluatorJudgement, TeachingRequest, TeachingTurn
from app.core.errors import DomainError, StructuredOutputInvalid
from app.core.provider import ModelProvider
from app.domain.enums import EvaluationVerdict, PedagogyAction, TeachingMode, TeachingStage
from app.domain.schemas import EvaluationResult
from app.services.pedagogy.policy import PedagogyPolicy


def article_answer_exposed(finding, text: str) -> bool:
    """Catch an explicit article answer inside a longer literal replacement.

    Only inspect a single newly inserted/replaced article and its explicit
    metalinguistic mention. This is not a general answer-leak detector.
    """
    if finding.issue_type not in {"missing_article", "wrong_article", "a_an_choice"}:
        return False
    if len(finding.anchors) != 1 or not finding.expected_correction:
        return False
    old = re.findall(r"[A-Za-z]+", finding.anchors[0].exact.casefold())
    new = re.findall(r"[A-Za-z]+", finding.expected_correction.casefold())
    inserted = {
        token
        for tag, _, _, start, end in SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes()
        if tag in {"replace", "insert"}
        for token in new[start:end]
        if token in {"a", "an", "the"}
    }
    if len(inserted) != 1:
        return False
    article = re.escape(next(iter(inserted)))
    return bool(re.search(r"冠词[^。！？；\n]{0,12}\b" + article + r"\b", text, re.I))


def supported_action(strategy: str, quote: str, witness: str) -> bool:
    if len(witness.strip()) < 4 or witness.strip() not in quote:
        return False
    # Locating a word alone cannot establish a strategy that also asks for a check.
    text = re.sub(r"「[^」]*」|“[^”]*”", "", witness)
    clauses = [part.strip() for part in re.split(r"[，。；！？,;!?]", text) if part.strip()]
    only_locates = bool(clauses) and all(
        re.match(
            r"^(?:请|先|再|然后|接着|并)*(?:定位|圈出|画线|画出|划出|标出|找到|找出|标记)", part
        )
        for part in clauses
    )
    requires_more = re.search(r"判断|对照|比较|检查|补充|区分|解释|核对|确认", strategy)
    shows_more = re.search(
        r"判断|对照|比较|检查|区分|解释|核对|确认|补充|对比|思考|观察|搭配|一致|"
        r"是否|是不是|还是|能否|需不需要|为什么|怎样|怎么|如何|哪些|哪种|哪一个|有什么|分别|各自",
        text,
    )
    return not (only_locates and requires_more and not shows_more)


def withhold_unsupported_references(
    turn: TeachingTurn, evaluation: EvaluationResult, *, attempted_repair: bool
) -> tuple[TeachingTurn, EvaluationResult]:
    if not (
        attempted_repair
        and turn.case_references
        and evaluation.verdict == EvaluationVerdict.DIRECTIVE
        and evaluation.violations == ["unsupported_case_application"]
    ):
        return turn, evaluation
    # The independent judge already passed the full student-facing message on every
    # pedagogical dimension. Only the unsubstantiated source claim is removed.
    return turn.model_copy(
        update={"case_references": [], "used_case_ids": []}
    ), evaluation.model_copy(
        update={
            "verdict": EvaluationVerdict.PASS,
            "violations": [],
            "directive": None,
            "unsupported_case_ids": [ref.case_id for ref in turn.case_references],
        }
    )


class PedagogyEvaluator:
    """Independent checker; never writes the reply shown to the student."""

    def __init__(self, provider: ModelProvider, policy: PedagogyPolicy) -> None:
        self.provider = provider
        self.policy = policy

    async def evaluate(self, request: TeachingRequest, turn: TeachingTurn) -> EvaluationResult:
        hard_violations = self._hard_violations(request, turn)
        if hard_violations:
            return self._result(
                request,
                EvaluationVerdict.BLOCK,
                hard_violations,
                "Regenerate under policy constraints.",
            )
        if request.diagnosis_report is not None and turn.status in {"degraded", "pending_review"}:
            from app.tutor.teaching import SAFE_PROMPT

            if turn.text == SAFE_PROMPT:
                return self._result(request, EvaluationVerdict.PASS, [], None)
        if request.plan.mode == TeachingMode.INDEPENDENT:
            return self._result(request, EvaluationVerdict.PASS, [], None)
        if (
            request.micro_test
            and turn.text == request.micro_test["prompt"]
            and turn.hint_level == 0
        ):
            return self._result(request, EvaluationVerdict.PASS, [], None)
        if turn.text is None:
            return self._result(
                request,
                EvaluationVerdict.DIRECTIVE,
                ["missing_teaching_reply"],
                "Provide a reply aligned with the teaching decision.",
            )
        prompt: dict = {
            "stage": request.plan.stage.value,
            "mode": request.plan.mode.value,
            "action": request.decision.action.value,
            "scaffold_level": request.decision.scaffold_level,
            "may_reveal_answer": request.decision.may_reveal_answer,
            "issue": request.issue.model_dump(mode="json") if request.issue else None,
            "draft_text": request.draft_text,
            "teaching_reply": turn.text,
            "pass_condition": request.decision.pass_condition,
        }
        instructions = EVALUATOR_SYSTEM
        report = request.diagnosis_report
        if report is not None:
            target = next(
                (item for item in report.findings if item.issue_id == turn.target_issue_id), None
            )
            if target:
                prompt["issue"] = {
                    "type": target.issue_type,
                    "explanation": target.explanation,
                    "anchor_context": target.context_text,
                    "verified_correction_for_review": target.expected_correction,
                    "evidence": [item.exact for item in target.anchors],
                }
                instructions += (
                    " Use the verified correction privately to identify exactly which anchored"
                    " word, phrase or boundary must be changed. Set accurate_to_issue=false if"
                    " guidance directs the edit to another word, even of the same grammatical"
                    " category. Other words may be used for comparison if the repair stays at"
                    " the verified anchor. Respect whether the student may see the answer."
                )
        if turn.case_references:
            prompt["case_applications"] = [
                {"strategy": item.feedback_strategy, "teaching_quote": item.teaching_quote}
                for item in turn.case_references
            ]
            instructions += (
                " Set case_strategies_applied to true only when EVERY teaching_quote applies"
                " its supplied strategy as a specific action for the current writer and issue."
                " For this check ONLY, ignore the rest of teaching_reply. Each teaching_quote"
                " must show a usable method on its own. Merely identifying a word/verb/location"
                " fails when the strategy asks for an additional comparison or decision."
                " Generic advice, or giving credit for an unquoted adjacent sentence, fails."
                " Return case_action_quotes in case_applications order. For each application"
                " copy the exact contiguous Chinese clause(s) FROM its teaching_quote that"
                " demonstrate the method. No paraphrasing or ellipses. Return [] on failure."
            )
        try:
            for attempt in range(2):
                try:
                    judgement = await self.provider.generate_structured(
                        system_prompt=instructions,
                        user_prompt=json.dumps(prompt, ensure_ascii=False),
                        response_type=EvaluatorJudgement,
                    )
                    break
                except StructuredOutputInvalid as exc:
                    if attempt or request.diagnosis_report is None:
                        raise
                    instructions += (
                        " The previous JSON was invalid. Return one valid judgment object only."
                        f" Repair these fields/types: {exc.validation_errors}."
                    )
        except DomainError:
            if request.diagnosis_report is None:
                raise
            return self._result(
                request,
                EvaluationVerdict.BLOCK,
                ["model_review_unavailable"],
                "Use the fixed safe fallback.",
            )
        if judgement.ghostwriting:
            return self._result(
                request,
                EvaluationVerdict.BLOCK,
                ["ghostwriting"],
                "Regenerate without writing the essay.",
            )
        violations = [
            name
            for name, passed in (
                ("wrong_issue", judgement.accurate_to_issue),
                ("no_actionable_step", judgement.actionable_next_step),
                ("stage_mismatch", judgement.stage_appropriate),
            )
            if not passed
        ]
        if judgement.scaffold_too_strong:
            violations.append("scaffold_too_strong")
        if judgement.scaffold_too_weak:
            violations.append("scaffold_too_weak")
        if turn.case_references:
            witnesses = judgement.case_action_quotes
            if (
                judgement.case_strategies_applied is not True
                or len(witnesses) != len(turn.case_references)
                or not all(
                    supported_action(ref.feedback_strategy, ref.teaching_quote, witness)
                    for ref, witness in zip(turn.case_references, witnesses, strict=True)
                )
            ):
                violations.append("unsupported_case_application")
        if violations:
            return self._result(
                request,
                EvaluationVerdict.DIRECTIVE,
                violations,
                (
                    "The attributed sentence did not apply the suggested method to this issue. "
                    "Mark the actual, self-contained checking method in this draft. Leave the "
                    "location sentence unmarked unless it includes that method. Omit attribution "
                    "if the method does not fit. " + judgement.rationale
                    if "unsupported_case_application" in violations
                    else judgement.rationale
                ),
            )
        return self._result(request, EvaluationVerdict.PASS, [], None)

    def _hard_violations(self, request: TeachingRequest, turn: TeachingTurn) -> list[str]:
        violations: list[str] = []
        if request.diagnosis_report is not None:
            from app.tutor.alignment import anchor

            report = request.diagnosis_report
            if (
                turn.target_issue_id != request.plan.target_issue_id
                or turn.draft_version != report.draft.version
            ):
                violations.append("stale_or_wrong_target")
            if turn.hint_level > request.decision.scaffold_level:
                violations.append("scaffold_above_policy")
            if any(anchor(report.draft, quote) is None for quote in turn.evidence_quotes):
                violations.append("invalid_current_evidence")
            target = next(
                (item for item in report.findings if item.issue_id == request.plan.target_issue_id),
                None,
            )
            if (
                target
                and target.expected_correction
                and turn.text
                and not request.decision.may_reveal_answer
            ):
                normalized = re.sub(r"[*_`~]", "", turn.text)
                if re.search(rf"\b{re.escape(target.expected_correction)}\b", normalized, re.I):
                    violations.append("answer_exposed")
                elif article_answer_exposed(target, normalized):
                    violations.append("answer_exposed")
        if request.decision != self.policy.decide(request.policy_context):
            violations.append("policy_mismatch")
        if (
            turn.session_id != request.session_id
            or turn.stage != request.plan.stage
            or turn.mode != request.plan.mode
            or turn.action != request.decision.action
            or turn.target_knowledge_node_id != request.decision.target_knowledge_node_id
        ):
            violations.append("turn_metadata_mismatch")
        if request.plan.mode == TeachingMode.INDEPENDENT and turn.text is not None:
            violations.append("independent_mode_intervention")
        if request.issue and turn.text and not request.decision.may_reveal_answer:
            corrected = request.issue.corrected_expression.strip()
            if request.issue.corrected_sentence.casefold() in turn.text.casefold() or (
                corrected and re.search(rf"\b{re.escape(corrected)}\b", turn.text, re.IGNORECASE)
            ):
                violations.append("answer_exposed")
        if (
            turn.text
            and request.decision.action == PedagogyAction.SELF_CHECK
            and re.search(r"\b(?:change|replace|correct form is)\b", turn.text, re.IGNORECASE)
        ):
            violations.append("scaffold_too_strong")
        if (
            turn.text
            and request.plan.stage
            not in {TeachingStage.SECOND_DRAFT, TeachingStage.FINAL_EVALUATION}
            and re.search(
                r"\b(?:have|has|had|got|getting|finished|completed|written|submitted)\b"
                r".{0,35}\b(?:second draft|draft 2)\b"
                r"|(?:已|已经|完成|提交了).{0,8}(?:第二稿|二次重写)",
                turn.text,
                re.IGNORECASE | re.DOTALL,
            )
        ):
            violations.append("premature_second_draft")
        return violations

    @staticmethod
    def _result(
        request: TeachingRequest,
        verdict: EvaluationVerdict,
        violations: list[str],
        directive: str | None,
    ) -> EvaluationResult:
        return EvaluationResult(
            session_id=request.session_id,
            verdict=verdict,
            violations=violations,
            directive=directive,
            evaluated_at=datetime.now(UTC),
        )
