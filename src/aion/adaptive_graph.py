"""Bounded LangGraph orchestration for AION adaptive retrieval.

The graph owns only routing fields. :class:`AdaptiveRetrievalState` remains the
single owner of candidates, assessments, resources, action history and progress.
Runtime providers are captured by the controller and never enter graph state.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict

from aion.adaptive_execution import (
    ActionExecutionResult,
    AdaptiveRetrievalExecutor,
    apply_execution_result,
)
from aion.adaptive_retrieval import (
    AdaptiveDecisionTrace,
    AdaptivePolicyConfiguration,
    AdaptivePolicyDecision,
    AdaptiveRetrievalRequest,
    AdaptiveRetrievalState,
    RetrievalGap,
    TerminalOutcome,
    decide_next_action,
    make_initial_state,
)


class AdaptiveRetrievalGraphState(TypedDict, total=False):
    """Small LangGraph wrapper around the authoritative adaptive state."""

    request: AdaptiveRetrievalRequest
    canonical_state_identity: str
    adaptive_state: AdaptiveRetrievalState | None
    decision: AdaptivePolicyDecision | None
    execution_result: ActionExecutionResult | None
    decision_traces: tuple[AdaptiveDecisionTrace, ...]
    terminal_result: AdaptiveRetrievalTerminalResult | None
    failure: str | None


class AdaptiveRetrievalTerminalResult(BaseModel):
    """Terminal retrieval outcome; it contains no synthesized answer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    outcome: TerminalOutcome
    request: AdaptiveRetrievalRequest | None = None
    state: AdaptiveRetrievalState | None
    final_decision: AdaptivePolicyDecision | None
    decision_traces: tuple[AdaptiveDecisionTrace, ...] = ()
    last_execution_result: ActionExecutionResult | None = None
    failure: str | None = None

    @property
    def original_query_id(self) -> str | None:
        request = self.state.request if self.state else self.request
        return request.original_query.query_id if request else None

    @property
    def exact_input_id(self) -> str | None:
        request = self.state.request if self.state else self.request
        return request.original_query.exact_input_id if request else None

    @property
    def requirement_set_id(self) -> str | None:
        return (
            (
                self.state.request if self.state else self.request
            ).resolved_requirement_set.requirement_set_id
            if self.state or self.request
            else None
        )

    @property
    def requirement_completeness(self) -> str | None:
        return (
            (
                self.state.request if self.state else self.request
            ).resolved_requirement_set.completeness
            if self.state or self.request
            else None
        )

    @property
    def sufficiency(self):
        return self.state.sufficiency_assessment if self.state else None

    @property
    def candidates(self):
        return self.state.candidates if self.state else ()

    @property
    def selected_context(self):
        return self.state.context if self.state else None

    @property
    def coverage_assessment(self):
        return self.state.coverage_assessment if self.state else None

    @property
    def unresolved_requirement_ids(self) -> tuple[str, ...]:
        return self.state.unresolved_requirement_ids if self.state else ()

    @property
    def unresolved_constraint_ids(self) -> tuple[str, ...]:
        return self.state.unresolved_constraint_ids if self.state else ()

    @property
    def action_history(self):
        return self.state.action_history if self.state else ()

    @property
    def resource_state(self):
        return self.state.resource_state if self.state else None


class AdaptiveRetrievalController:
    """Callable, dependency-injected bounded adaptive retrieval graph."""

    def __init__(
        self,
        *,
        executor: AdaptiveRetrievalExecutor,
        policy: AdaptivePolicyConfiguration | None = None,
        gap_assessor: Callable[[AdaptiveRetrievalState], tuple[RetrievalGap, ...]]
        | None = None,
    ) -> None:
        self.executor = executor
        self.policy = policy or AdaptivePolicyConfiguration()
        self.gap_assessor = gap_assessor
        self.graph = self._compile()

    def invoke(
        self,
        request: AdaptiveRetrievalRequest,
        *,
        canonical_state_identity: str | None = None,
    ) -> AdaptiveRetrievalTerminalResult:
        """Run one synchronous invocation through a derived recursion bound."""
        try:
            live_identity = self.executor.authenticator.current_state_identity(
                request.collection_id
            )
        except Exception as error:  # noqa: BLE001 - no execution may follow this failure
            return AdaptiveRetrievalTerminalResult(
                outcome="invalid_or_incompatible_state",
                request=request,
                state=None,
                final_decision=None,
                failure=f"canonical_state_unavailable: {error}",
            )
        if (
            canonical_state_identity is not None
            and canonical_state_identity != live_identity
        ):
            state = None
            result = AdaptiveRetrievalTerminalResult(
                outcome="invalid_or_incompatible_state",
                request=request,
                state=state,
                final_decision=None,
                failure="Supplied canonical state identity differs from the live corpus.",
            )
            return result
        bound_identity = canonical_state_identity or live_identity
        initial: AdaptiveRetrievalGraphState = {
            "request": request,
            "canonical_state_identity": bound_identity,
            "adaptive_state": None,
            "decision": None,
            "execution_result": None,
            "decision_traces": (),
            "terminal_result": None,
            "failure": None,
        }
        # The domain policy limits corrective actions; each can trigger at most
        # one reassessment, followed by one final policy decision. This larger
        # graph recursion cap is only a defensive guard against routing defects.
        action_bound = 1 + request.resource_limits.corrective_iterations
        recursion_limit = max(32, 8 * action_bound + 12)
        final = self.graph.invoke(initial, config={"recursion_limit": recursion_limit})
        terminal = final.get("terminal_result")
        if terminal is None:
            raise RuntimeError("adaptive graph ended without a terminal result")
        return terminal

    def _compile(self):
        builder = StateGraph(AdaptiveRetrievalGraphState)
        builder.add_node("initialize", self._initialize)
        builder.add_node("decide", self._decide)
        builder.add_node("execute_and_apply", self._execute_and_apply)
        builder.add_node("finalize", self._finalize)
        builder.add_edge(START, "initialize")
        builder.add_edge("initialize", "decide")
        builder.add_conditional_edges(
            "decide",
            self._route_decision,
            {"execute": "execute_and_apply", "terminal": "finalize"},
        )
        builder.add_conditional_edges(
            "execute_and_apply",
            self._route_after_execution,
            {"decide": "decide", "terminal": "finalize"},
        )
        builder.add_edge("finalize", END)
        return builder.compile()

    def _initialize(self, state: AdaptiveRetrievalGraphState):
        request = state["request"]
        try:
            adaptive = make_initial_state(
                request,
                canonical_state_identity=state["canonical_state_identity"],
            )
            return {"adaptive_state": adaptive}
        except Exception as error:  # noqa: BLE001 - preserve a typed terminal failure
            return {"failure": f"state_initialization_failed: {error}"}

    def _decide(self, state: AdaptiveRetrievalGraphState):
        adaptive = state.get("adaptive_state")
        if adaptive is None:
            return {
                "decision": None,
                "failure": state.get("failure") or "adaptive state was not initialized",
            }
        try:
            decision = decide_next_action(adaptive, self.policy)
        except Exception as error:  # noqa: BLE001 - do not return an invented outcome
            return {"decision": None, "failure": f"policy_failed: {error}"}
        return {
            "decision": decision,
            "decision_traces": (*state.get("decision_traces", ()), decision.trace),
        }

    @staticmethod
    def _route_decision(state: AdaptiveRetrievalGraphState) -> str:
        decision = state.get("decision")
        return (
            "execute"
            if decision is not None and decision.kind == "action"
            else "terminal"
        )

    @staticmethod
    def _route_after_execution(state: AdaptiveRetrievalGraphState) -> str:
        return "terminal" if state.get("failure") else "decide"

    def _execute_and_apply(self, state: AdaptiveRetrievalGraphState):
        adaptive = state["adaptive_state"]
        decision = state["decision"]
        assert (
            adaptive is not None
            and decision is not None
            and decision.action is not None
        )
        result = self.executor.execute(adaptive, decision.action)
        try:
            next_state = apply_execution_result(adaptive, result)
        except Exception as error:  # noqa: BLE001 - retain the last valid state
            return {
                "execution_result": result,
                "failure": f"state_transition_failed: {error}",
            }
        if (
            self.gap_assessor is not None
            and decision.action.action_type == "reassess_evidence"
            and next_state.coverage_assessment is not None
            and not next_state.reassessment_required
        ):
            try:
                gaps = self.gap_assessor(next_state)
                scoped_evidence_ids = (
                    {
                        item.evidence_id
                        for item in next_state.assessment_scope.candidate_evidence
                    }
                    if next_state.assessment_scope is not None
                    else set()
                )
                if any(set(gap.evidence_ids) - scoped_evidence_ids for gap in gaps):
                    raise ValueError(
                        "gap assessment references evidence outside the current canonical scope"
                    )
                # A successful assessment may find no semantic gap, but it does
                # not erase a still-recoverable backend failure. Preserve that
                # operational gap until a retrieval action succeeds.
                preserved_failures = tuple(
                    item
                    for item in next_state.gaps
                    if item.category == "retrieval_failure"
                )
                merged_gaps = tuple(
                    {
                        (item.category, item.requirement_ids, item.evidence_ids): item
                        for item in (*preserved_failures, *gaps)
                    }.values()
                )
                next_state = AdaptiveRetrievalState.model_validate(
                    next_state.model_dump(mode="python") | {"gaps": merged_gaps}
                )
            except Exception as error:  # noqa: BLE001 - gap failure is not evidence absence
                return {
                    "execution_result": result,
                    "adaptive_state": next_state,
                    "failure": f"gap_assessment_failed: {error}",
                }
        return {"execution_result": result, "adaptive_state": next_state}

    def _finalize(self, state: AdaptiveRetrievalGraphState):
        adaptive = state.get("adaptive_state")
        decision = state.get("decision")
        failure = state.get("failure")
        if decision is None:
            outcome: TerminalOutcome = "invalid_or_incompatible_state"
        else:
            outcome = decision.terminal_outcome or "assessment_unavailable"
            if decision.terminal_outcome is None:
                failure = failure or "terminal route received a nonterminal decision"
                if failure.startswith("state_transition_failed:"):
                    outcome = "unrecoverable_retrieval_failure"
        if (
            adaptive is not None
            and decision is not None
            and decision.kind == "terminal"
        ):
            adaptive = adaptive.model_copy(
                update={"current_decision": decision, "terminal_outcome": outcome}
            )
        return {
            "adaptive_state": adaptive,
            "terminal_result": AdaptiveRetrievalTerminalResult(
                outcome=outcome,
                request=state["request"],
                state=adaptive,
                final_decision=decision,
                decision_traces=state.get("decision_traces", ()),
                last_execution_result=state.get("execution_result"),
                failure=failure,
            ),
        }
