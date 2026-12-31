from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal
from uuid import UUID

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, StateGraph

from app.agents.evaluator import PedagogyEvaluator, withhold_unsupported_references
from app.agents.planner import PlannerAgent
from app.agents.schemas import PlannerPlan, TeachingRequest, TeachingTurn
from app.agents.teaching import TeachingAgent
from app.core.config import Settings
from app.domain.enums import EvaluationVerdict, TeachingMode, TeachingStage
from app.domain.schemas import EvaluationResult, TeachingDecision
from app.services.grammar.analyzer import GrammarAnalyzer
from app.services.grammar.schemas import GrammarAnalysis, GrammarError
from app.services.grammar.transfer import exercise_for
from app.services.pedagogy.intent import recognize_student_intent
from app.services.pedagogy.policy import PedagogyPolicy
from app.services.pedagogy.schemas import PolicyContext
from app.services.student_state.manager import StudentStateManager
from app.tutor.schemas import DiagnosisReport
from app.workflows.draft_comparison import DraftComparison
from app.workflows.redraft_review import review_destination
from app.workflows.schemas import SharedState, WorkflowResult, WorkflowSubmission
from app.workflows.store import WorkflowStore


class WritingWorkflow:
    """LangGraph orchestration; stage gates and persistent writes live in services."""

    def __init__(
        self,
        *,
        store: WorkflowStore,
        manager: StudentStateManager,
        planner: PlannerAgent,
        analyzer: GrammarAnalyzer,
        policy: PedagogyPolicy,
        teacher: TeachingAgent,
        evaluator: PedagogyEvaluator,
        checkpointer: AsyncPostgresSaver,
        max_regenerations: int = 2,
        diagnosis_workflow=None,
        memory=None,
    ) -> None:
        if max_regenerations < 0:
            raise ValueError("max_regenerations cannot be negative")
        self.store = store
        self.manager = manager
        self.planner = planner
        self.analyzer = analyzer
        self.policy = policy
        self.teacher = teacher
        self.evaluator = evaluator
        self.max_regenerations = max_regenerations
        self.diagnosis_workflow = diagnosis_workflow
        self.memory = memory
        builder = StateGraph(SharedState)
        builder.add_node("load", self._load)
        builder.add_node("apply_response", self._apply_response)
        builder.add_node("planner", self._plan)
        builder.add_node("diagnose", self._diagnose)
        builder.add_node("policy", self._policy)
        builder.add_node("teaching", self._teach)
        builder.add_node("evaluate", self._evaluate)
        builder.add_node("retry", self._retry)
        builder.add_node("finish", self._finish)
        builder.add_edge(START, "load")
        builder.add_edge("load", "apply_response")
        builder.add_conditional_edges("apply_response", self._after_response)
        builder.add_conditional_edges("diagnose", self._after_diagnosis)
        builder.add_edge("planner", "policy")
        builder.add_edge("policy", "teaching")
        builder.add_edge("teaching", "evaluate")
        builder.add_conditional_edges("evaluate", self._after_evaluation)
        builder.add_edge("retry", "teaching")
        builder.add_edge("finish", END)
        self.graph = builder.compile(checkpointer=checkpointer)

    @staticmethod
    @asynccontextmanager
    async def postgres_checkpointer(settings: Settings) -> AsyncIterator[AsyncPostgresSaver]:
        dsn = settings.database_url.replace("postgresql+psycopg://", "postgresql://", 1)
        async with AsyncPostgresSaver.from_conn_string(dsn) as saver:
            await saver.setup()
            yield saver

    async def run(
        self, *, session_id: UUID, student_id: UUID, submission: WorkflowSubmission
    ) -> WorkflowResult:
        with (
            self.store.task_lock(session_id, student_id),
            self.store.run_lock(submission.request_id),
        ):
            cached = self.store.register(session_id, student_id, submission)
            if cached is not None:
                return cached
            config: RunnableConfig = {
                "configurable": {"thread_id": str(submission.request_id)},
                "recursion_limit": 50,
            }
            checkpoint = await self.graph.aget_state(config)
            initial: SharedState | None = None
            if not checkpoint.values:
                initial = {
                    "request_id": str(submission.request_id),
                    "session_id": str(session_id),
                    "student_id": str(student_id),
                    "submission": submission.model_dump(mode="json"),
                    "retry_count": 0,
                }
            result_state = await self.graph.ainvoke(initial, config=config, durability="sync")
            return WorkflowResult.model_validate(result_state["result"])

    async def _load(self, state: SharedState) -> SharedState:
        return self.store.context(UUID(state["request_id"]))  # type: ignore[return-value]

    async def _apply_response(self, state: SharedState) -> SharedState:
        outcome = self.store.apply(
            UUID(state["request_id"]), diagnostic_routing=self.diagnosis_workflow is not None
        )
        context = self.store.context(UUID(state["request_id"]))
        if self.memory:
            submission = WorkflowSubmission.model_validate(state["submission"])
            content = (
                submission.message
                or submission.transfer_response
                or submission.relation_explanation
            )
            if content:
                self.memory.append(
                    student_id=UUID(state["student_id"]),
                    session_id=UUID(state["session_id"]),
                    request_id=UUID(state["request_id"]),
                    role="student",
                    content=content,
                    draft_version=context.get("draft_version") or None,
                )
        return {
            "stage": str(context["stage"]),
            "mode": str(context["mode"]),
            "current_draft": str(context["current_draft"]),
            "first_draft": str(context["first_draft"]),
            "stage_passed": outcome.passed,
            "completed": outcome.completed,
            "feedback": outcome.feedback,
            "final_comparison": outcome.comparison.model_dump(mode="json")
            if outcome.comparison
            else {},
            "draft_id": str(context.get("draft_id") or ""),
            "draft_version": int(str(context.get("draft_version") or 0)),
            "submitted_stage": str(context.get("submitted_stage") or state["stage"]),
            "redraft_review": bool(context.get("redraft_review")),
        }  # type: ignore[return-value]

    @staticmethod
    def _after_response(state: SharedState) -> Literal["finish", "diagnose"]:
        return (
            "diagnose"
            if state.get("redraft_review") or state.get("draft_id") or not state["completed"]
            else "finish"
        )

    @staticmethod
    def _after_diagnosis(state: SharedState) -> Literal["finish", "planner"]:
        return (
            "finish"
            if state["completed"]
            or state["stage"] == TeachingStage.FINAL_EVALUATION.value
            or (state.get("redraft_review") and state["stage"] == TeachingStage.SECOND_DRAFT.value)
            else "planner"
        )

    async def _plan(self, state: SharedState) -> SharedState:
        plan = await self.planner.plan(
            student_id=UUID(state["student_id"]),
            session_id=UUID(state["session_id"]),
            stage=TeachingStage(state["stage"]),
            mode=TeachingMode(state["mode"]),
            stage_passed=False,
        )
        if state.get("report"):
            report = DiagnosisReport.model_validate(state["report"])
            plan = await self.planner.incorporate_report(
                plan,
                report,
                student_id=UUID(state["student_id"]),
                session_id=UUID(state["session_id"]),
                recurrences=self.diagnosis_workflow.store.issue_failures(
                    [item.issue_id for item in report.findings]
                )
                if self.diagnosis_workflow
                else {},
                redraft_review=state.get("redraft_review", False),
            )
        elif state.get("diagnosis"):
            plan = await self.planner.incorporate_diagnosis(
                plan,
                GrammarAnalysis.model_validate(state["diagnosis"]),
                student_id=UUID(state["student_id"]),
                session_id=UUID(state["session_id"]),
            )
        micro_test = None
        probe = plan.learning_path.probe_node_id if plan.learning_path else None
        if not probe and plan.learning_path and plan.prerequisite_node_id:
            step = next(
                (
                    item
                    for item in plan.learning_path.steps
                    if item.node.id == plan.prerequisite_node_id
                ),
                None,
            )
            if step and step.mastery_state == "learn":
                # The reviewed grading explanation supplies the micro-lesson after failure;
                # offer a different item to verify the prerequisite before continuing.
                probe = step.node.id
        if probe and plan.mode != TeachingMode.INDEPENDENT:
            from app.tutor.evidence import EvidenceService

            micro_test = EvidenceService(self.store.sessions, self.manager.settings).offer(
                UUID(state["student_id"]),
                UUID(state["session_id"]),
                probe,
            )
        return {
            "plan": plan.model_dump(mode="json"),
            "mode": plan.mode.value,
            "micro_test": micro_test,
        }

    async def _diagnose(self, state: SharedState) -> SharedState:
        text = state.get("current_draft") or ""
        report = None
        if self.diagnosis_workflow is not None and state.get("draft_id"):
            report = await self.diagnosis_workflow.run(
                UUID(state["request_id"]),
                UUID(state["draft_id"]),
                UUID(state["student_id"]),
                final_review=state.get("redraft_review", False)
                or state["stage"] == TeachingStage.FINAL_EVALUATION.value,
                **(
                    {"force_full_review": True}
                    if state.get("submission", {}).get("kind") == "retry_analysis"
                    else {}
                ),
            )
        if (
            report is not None
            or state.get("redraft_review")
            or (
                self.diagnosis_workflow is not None
                and state["stage"] == TeachingStage.FINAL_EVALUATION.value
            )
        ):
            outcome = self.store.enforce_report(UUID(state["request_id"]), report)
            return {
                "report": report.model_dump(mode="json") if report else {},
                "diagnosis": GrammarAnalysis(input_text=text, errors=[]).model_dump(mode="json"),
                **outcome,
            }
        analysis = self.analyzer.analyze(text)
        return {"diagnosis": analysis.model_dump(mode="json")}

    async def _policy(self, state: SharedState) -> SharedState:
        plan = PlannerPlan.model_validate(state["plan"])
        analysis = GrammarAnalysis.model_validate(state["diagnosis"])
        issue = self._target_issue(analysis, plan)
        snapshot = self.manager.read_student_state(UUID(state["student_id"]))
        submission = WorkflowSubmission.model_validate(state["submission"])
        context = PolicyContext.from_student_state(
            snapshot,
            stage=plan.stage,
            mode=plan.mode,
            issue_type=issue.primary_category if issue else plan.stage.value,
            target_knowledge_node_id=plan.target_knowledge_node_id,
            intent=recognize_student_intent(submission.message),
            recent_error_recurrence=bool(
                issue
                and any(
                    item.knowledge_node_id == issue.knowledge_node_id and item.count >= 2
                    for item in snapshot.error_patterns
                )
            ),
        )
        if state.get("report"):
            report = DiagnosisReport.model_validate(state["report"])
            target = next(
                (item for item in report.findings if item.issue_id == plan.target_issue_id), None
            )
            failures = (
                self.diagnosis_workflow.store.issue_failures([plan.target_issue_id]).get(
                    plan.target_issue_id, 0
                )
                if self.diagnosis_workflow and plan.target_issue_id
                else 0
            )
            context = context.model_copy(
                update={
                    "versioned_evidence": True,
                    "verified_issue_failures": failures,
                    "issue_type": target.issue_type if target else plan.stage.value,
                }
            )
        decision = self.policy.decide(context)
        return {
            "policy_context": context.model_dump(mode="json"),
            "decision": decision.model_dump(mode="json"),
        }

    async def _teach(self, state: SharedState) -> SharedState:
        request = self._teaching_request(state)
        turn = await self.teacher.generate(request)
        return {"teaching_turn": turn.model_dump(mode="json")}

    async def _evaluate(self, state: SharedState) -> SharedState:
        request = self._teaching_request(state)
        turn = TeachingTurn.model_validate(state["teaching_turn"])
        evaluation = await self.evaluator.evaluate(request, turn)
        turn, evaluation = withhold_unsupported_references(
            turn,
            evaluation,
            attempted_repair=bool(state.get("retry_count", 0)) or self.max_regenerations == 0,
        )
        return {
            "teaching_turn": turn.model_dump(mode="json"),
            "evaluation": evaluation.model_dump(mode="json"),
        }

    def _after_evaluation(self, state: SharedState) -> Literal["retry", "finish"]:
        evaluation = EvaluationResult.model_validate(state["evaluation"])
        if evaluation.verdict == EvaluationVerdict.PASS:
            return "finish"
        return "retry" if state.get("retry_count", 0) < self.max_regenerations else "finish"

    async def _retry(self, state: SharedState) -> SharedState:
        return {"retry_count": state.get("retry_count", 0) + 1}

    async def _finish(self, state: SharedState) -> SharedState:
        report = DiagnosisReport.model_validate(state["report"]) if state.get("report") else None
        if (
            self.diagnosis_workflow is not None
            and state["stage"] == TeachingStage.FINAL_EVALUATION.value
            and review_destination(report)[0] != TeachingStage.FINAL_EVALUATION
        ):
            # A restored checkpoint may have admitted a partial or missing report under older rules.
            state = {**state, **self.store.enforce_report(UUID(state["request_id"]), report)}
        evaluation = (
            EvaluationResult.model_validate(state["evaluation"]) if "evaluation" in state else None
        )
        passed = evaluation is None or evaluation.verdict == EvaluationVerdict.PASS
        turn = (
            TeachingTurn.model_validate(state["teaching_turn"])
            if passed and "teaching_turn" in state
            else None
        )
        if not passed and report is not None:
            from app.tutor.teaching import SAFE_PROMPT

            decision = TeachingDecision.model_validate(state["decision"])
            plan = PlannerPlan.model_validate(state["plan"])
            turn = TeachingTurn(
                session_id=UUID(state["session_id"]),
                stage=plan.stage,
                mode=plan.mode,
                action=decision.action,
                target_knowledge_node_id=decision.target_knowledge_node_id,
                target_issue_id=plan.target_issue_id,
                draft_version=report.draft.version,
                hint_level=0,
                text=SAFE_PROMPT,
                status="degraded",
            )
            # Keep the rejected evaluation for audit while publishing only the fixed fallback.
        result = WorkflowResult(
            request_id=UUID(state["request_id"]),
            session_id=UUID(state["session_id"]),
            stage=TeachingStage(state["stage"]),
            mode=TeachingMode(state["mode"]),
            stage_passed=state.get("stage_passed", False),
            completed=state.get("completed", False),
            feedback=state.get("feedback", ""),
            teaching_text=turn.text if turn else None,
            case_references=turn.case_references if turn else [],
            evaluation_verdict=evaluation.verdict if evaluation else None,
            transfer_prompt=self._transfer_prompt(state) if passed else None,
            final_comparison=(
                DraftComparison.model_validate(state["final_comparison"])
                if state.get("final_comparison")
                else None
            ),
            action=(
                TeachingDecision.model_validate(state["decision"]).action
                if "decision" in state
                else None
            ),
            target_knowledge_node_id=(
                TeachingDecision.model_validate(state["decision"]).target_knowledge_node_id
                if "decision" in state
                else None
            ),
            retries=state.get("retry_count", 0),
            blocked=not passed and turn is None,
            draft_id=UUID(state["draft_id"]) if state.get("draft_id") else None,
            draft_version=state.get("draft_version") or None,
            report_id=UUID(str(state["report"]["id"])) if state.get("report") else None,
            report_status=report.status
            if report
            else "partial"
            if state.get("redraft_review")
            else None,
            target_issue_id=turn.target_issue_id if turn else None,
            teaching_status=turn.status if turn else None,
            micro_test=state.get("micro_test"),
            hint_level=turn.hint_level if turn else 0,
        )
        policy_decision = state.get("decision")
        stored = self.store.complete(UUID(state["request_id"]), result, policy_decision)
        if self.diagnosis_workflow is not None:
            from app.tutor.evidence import EvidenceService

            EvidenceService(self.store.sessions, self.manager.settings).observe_independent_rubric(
                UUID(state["request_id"])
            )
        if self.memory:
            if stored.teaching_text:
                self.memory.append(
                    student_id=UUID(state["student_id"]),
                    session_id=UUID(state["session_id"]),
                    request_id=UUID(state["request_id"]),
                    role="teaching",
                    content=stored.teaching_text,
                    draft_version=stored.draft_version,
                    issue_id=stored.target_issue_id,
                    hint_level=turn.hint_level if turn else 0,
                )
            self.memory.update_note(
                UUID(state["student_id"]),
                UUID(state["session_id"]),
                stored.target_issue_id,
                freeze=stored.completed,
            )
        return {"result": stored.model_dump(mode="json"), "blocked": stored.blocked}

    def _teaching_request(self, state: SharedState) -> TeachingRequest:
        plan = PlannerPlan.model_validate(state["plan"])
        analysis = GrammarAnalysis.model_validate(state["diagnosis"])
        evaluation = (
            EvaluationResult.model_validate(state["evaluation"])
            if state.get("retry_count", 0) and "evaluation" in state
            else None
        )
        return TeachingRequest(
            session_id=UUID(state["session_id"]),
            student_id=UUID(state["student_id"]),
            plan=plan,
            decision=TeachingDecision.model_validate(state["decision"]),
            policy_context=PolicyContext.model_validate(state["policy_context"]),
            draft_text=state.get("current_draft") or state["task_prompt"],
            issue=self._target_issue(analysis, plan),
            revision_directive=evaluation.directive if evaluation else None,
            transfer_prompt=self._transfer_prompt(state),
            diagnosis_report=DiagnosisReport.model_validate(state["report"])
            if state.get("report")
            else None,
            current_question=str(state.get("submission", {}).get("message") or ""),
            micro_test=state.get("micro_test"),
        )

    @staticmethod
    def _transfer_prompt(state: SharedState) -> str | None:
        if "decision" not in state:
            return None
        decision = TeachingDecision.model_validate(state["decision"])
        exercise = (
            exercise_for(decision.target_knowledge_node_id) if decision.needs_practice else None
        )
        return exercise.prompt if exercise else None

    @staticmethod
    def _target_issue(analysis: GrammarAnalysis, plan: PlannerPlan) -> GrammarError | None:
        return next(
            (
                issue
                for issue in analysis.errors
                if issue.knowledge_node_id == plan.target_knowledge_node_id
            ),
            None,
        )
