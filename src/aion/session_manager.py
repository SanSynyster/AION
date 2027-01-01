"""Thin application-facing access to AION's persistent research graph."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Literal, Self
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict

from aion.operation_recovery import SQLiteOperationStore
from aion.research_run import ResearchDependencies, ResearchRunConfig
from aion.research_session_graph import (
    build_persistent_research_graph,
    resume_persisted_operation_recovery,
    resume_research_intervention,
)
from aion.sessions import (
    InteractionPolicy,
    InterventionRequest,
    ResearchSession,
)

SessionLifecycle = Literal[
    "created",
    "running_or_interrupted",
    "awaiting_clarification",
    "awaiting_proposal_approval",
    "awaiting_resource_approval",
    "recoverable_operation",
    "blocked_unresolved_operation",
    "awaiting_continuation",
    "completed",
    "partial",
    "rejected",
    "failed",
]


class ResearchSessionSummary(BaseModel):
    """Derived inspection view; ResearchSession remains the source of truth."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    session_id: str
    original_question: str
    interaction_profile: str
    lifecycle: SessionLifecycle
    current_stage: str
    termination_reason: str | None
    pending_intervention: InterventionRequest | None
    completed_investigation_units: int
    source_count: int
    evidence_count: int
    numerical_results: dict[str, float]
    requirement_count: int
    covered_requirement_count: int
    remaining_requirement_count: int
    remaining_budgets: dict[str, int]
    execution_record_count: int
    invocation_attempt_count: int
    known_input_tokens: int
    known_output_tokens: int
    token_usage_incomplete: bool
    physical_operation_attempt_count: int
    completed_operation_count: int
    reused_result_count: int
    synthesis_status: str
    verification_status: str
    rendered_result: str | None
    checkpoint_id: str | None


class ResearchSessionManager:
    """Own checkpoint/store connections and delegate work to the AION graph.

    ``dependencies_factory`` is called for graph operations. Runtime objects it
    returns remain caller-owned according to AION's existing dependency and
    graph ownership rules. The manager owns only its SQLite connections.
    """

    def __init__(
        self,
        *,
        checkpoint_path: str | Path,
        dependencies_factory: Callable[[], ResearchDependencies],
        operation_path: str | Path | None = None,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.operation_path = Path(operation_path) if operation_path else None
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        if self.operation_path:
            self.operation_path.parent.mkdir(parents=True, exist_ok=True)
        self._checkpoint_connection = sqlite3.connect(
            self.checkpoint_path, check_same_thread=False
        )
        self.checkpointer = SqliteSaver(self._checkpoint_connection)
        self.operation_store = (
            SQLiteOperationStore(self.operation_path) if self.operation_path else None
        )
        self.dependencies_factory = dependencies_factory
        self._closed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_):
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.operation_store is not None:
            self.operation_store.close()
        self._checkpoint_connection.close()

    def _config(self, session_id: str) -> dict:
        return {"configurable": {"thread_id": session_id}}

    def _execution_config(self, session_id: str, framework_config: dict | None) -> dict:
        """Merge optional framework metadata while keeping the owned thread ID."""
        base = self._config(session_id)
        if framework_config is None:
            return base
        supplied = dict(framework_config)
        configurable = dict(supplied.get("configurable", {}))
        configurable.update(base["configurable"])
        supplied["configurable"] = configurable
        return supplied

    def _graph(self):
        dependencies = self.dependencies_factory()
        if not isinstance(dependencies, ResearchDependencies):
            raise TypeError("dependencies_factory must return ResearchDependencies")
        if self.operation_store is not None:
            dependencies.operation_store = self.operation_store
        return build_persistent_research_graph(
            dependencies, checkpointer=self.checkpointer
        )

    def create_session(
        self,
        question: str,
        *,
        session_id: str | None = None,
        configuration: ResearchRunConfig | None = None,
        interaction_policy: InteractionPolicy | None = None,
        initial_progress: dict[str, object] | None = None,
    ) -> ResearchSession:
        """Persist an initial session without running interpretation or research."""
        identity = session_id or uuid4().hex
        graph = self._graph()
        config = self._config(identity)
        existing = graph.get_state(config)
        if existing.values:
            prior = ResearchSession.from_json(existing.values["session_json"])
            if prior.original_question != question:
                raise ValueError("session identity already belongs to another question")
            raise ValueError("session identity already exists")
        session = ResearchSession(
            session_id=identity,
            original_question=question,
            configuration=configuration,
            interaction_policy=interaction_policy or InteractionPolicy(),
            progress=initial_progress or {},
        )
        graph.update_state(config, {"session_json": session.to_json()})
        return session

    def execute(
        self, session_id: str, *, framework_config: dict | None = None
    ) -> ResearchSession:
        """Execute a newly created session through the existing research graph."""
        graph = self._graph()
        config = self._execution_config(session_id, framework_config)
        snapshot = graph.get_state(config)
        if not snapshot.values:
            raise KeyError(f"unknown research session: {session_id}")
        session = ResearchSession.from_json(snapshot.values["session_json"])
        if session.status != "created":
            raise ValueError("execute is only valid for a newly created session")
        result = graph.invoke(None, config)
        return ResearchSession.from_json(result["session_json"])

    def inspect(self, session_id: str) -> ResearchSessionSummary:
        """Return a derived typed summary without invoking research execution."""
        graph = self._graph()
        config = self._config(session_id)
        snapshot = graph.get_state(config)
        if not snapshot.values:
            raise KeyError(f"unknown research session: {session_id}")
        session = ResearchSession.from_json(snapshot.values["session_json"])
        lifecycle = self._lifecycle(session, snapshot)
        operation_records = (
            self.operation_store.investigation(session_id)
            if self.operation_store
            else []
        )
        input_tokens = output_tokens = 0
        incomplete = False
        for outcome in session.invocation_outcomes:
            if outcome.input_tokens is None:
                incomplete = True
            else:
                input_tokens += outcome.input_tokens
            if outcome.output_tokens is None:
                incomplete = True
            else:
                output_tokens += outcome.output_tokens
        step_resources = (
            session.plan_execution.resources if session.plan_execution else None
        )
        if step_resources is not None:
            if (
                step_resources.input_tokens is None
                or step_resources.output_tokens is None
            ):
                incomplete = True
            else:
                input_tokens += step_resources.input_tokens
                output_tokens += step_resources.output_tokens
        continuation = session.investigation_continuation
        invocation_count = len(session.invocation_outcomes)
        if not invocation_count:
            invocation_records = session.progress.get("model_invocation_records", ())
            invocation_count = (
                len(invocation_records)
                if isinstance(invocation_records, (list, tuple))
                else 0
            )
        if session.direct_invocation_outcome is not None:
            invocation_count += 1
        remaining_budgets: dict[str, int] = {}
        if continuation is not None:
            counters = continuation.graph_state
            remaining_budgets = {
                "model_invocations": max(
                    0,
                    continuation.budgets.model_invocations
                    - int(counters.get("model_invocations", 0)),
                ),
                "action_dispatches": max(
                    0,
                    continuation.budgets.production_actions
                    - int(counters.get("action_dispatches", 0)),
                ),
                "document_attempts": max(
                    0,
                    continuation.budgets.document_attempts
                    - int(counters.get("document_attempts", 0)),
                ),
                "followup_rounds": max(
                    0,
                    continuation.budgets.followup_rounds
                    - int(counters.get("round_number", 0)),
                ),
            }
        reused_results = sum(
            event.event == "completed_result_reused"
            for event in (
                session.plan_execution.history if session.plan_execution else ()
            )
        )
        # Progressive Phase 2 plans are persisted in the established progress
        # projection rather than ``session.plan_execution``. Count their
        # explicit executor recovery events here, without treating recovered
        # backend work as a newly incurred resource observation.
        phase2_executions = session.progress.get("phase2_executions", ())
        if isinstance(phase2_executions, (list, tuple)):
            reused_results += sum(
                isinstance(event, dict)
                and event.get("event") == "completed_result_reused"
                for execution in phase2_executions
                if isinstance(execution, dict)
                for event in execution.get("execution_history", ())
            )
        initial_execution = (
            session.investigation_result.initial_execution
            if session.investigation_result is not None
            else None
        )
        if isinstance(initial_execution, dict):
            initial_events = initial_execution.get("events", ())
            if isinstance(initial_events, (list, tuple)):
                reused_results += sum(
                    isinstance(event, dict)
                    and event.get("stage") == "production_action"
                    and event.get("status") == "reused"
                    for event in initial_events
                )
        actions = session.progress.get("action_history", ())
        reused_results += sum(
            isinstance(item, dict) and item.get("status") == "reused"
            for item in actions
        )
        return ResearchSessionSummary(
            session_id=session.session_id,
            original_question=session.original_question,
            interaction_profile=session.interaction_policy.profile,
            lifecycle=lifecycle,
            current_stage=str(session.progress.get("current_stage", session.status)),
            termination_reason=session.termination_reason,
            pending_intervention=session.pending_intervention,
            completed_investigation_units=(
                int(continuation.graph_state.get("round_number", 0))
                if continuation
                else 0
            ),
            source_count=(
                len(session.source_workspace.entries) if session.source_workspace else 0
            ),
            evidence_count=(
                len(session.evidence_ledger.evidence) if session.evidence_ledger else 0
            ),
            numerical_results={
                key: value.value for key, value in session.numerical_results.items()
            },
            requirement_count=len(session.requirements),
            covered_requirement_count=max(
                0, len(session.requirements) - len(session.remaining_work)
            ),
            remaining_requirement_count=len(session.remaining_work),
            remaining_budgets=remaining_budgets,
            execution_record_count=len(session.step_execution_records),
            invocation_attempt_count=invocation_count,
            known_input_tokens=input_tokens,
            known_output_tokens=output_tokens,
            token_usage_incomplete=incomplete,
            physical_operation_attempt_count=len(operation_records),
            completed_operation_count=sum(
                row["terminal_kind"] == "completed" for row in operation_records
            ),
            reused_result_count=reused_results,
            synthesis_status=("available" if session.synthesis else "unavailable"),
            verification_status=(
                "available"
                if session.deterministic_verification or session.semantic_verification
                else "unavailable"
            ),
            rendered_result=session.rendered_result,
            checkpoint_id=snapshot.config.get("configurable", {}).get("checkpoint_id"),
        )

    @staticmethod
    def _lifecycle(session: ResearchSession, snapshot) -> SessionLifecycle:
        if session.pending_intervention is not None:
            return {
                "clarification": "awaiting_clarification",
                "proposal_approval": "awaiting_proposal_approval",
                "resource_approval": "awaiting_resource_approval",
            }[session.pending_intervention.intervention_type]
        if session.progress.get("operation_recovery_pending"):
            return "recoverable_operation"
        if session.status == "blocked":
            failure = session.progress.get("investigation_failure")
            if (
                isinstance(failure, dict)
                and failure.get("type") == "OperationRecoveryBlocked"
            ):
                return "blocked_unresolved_operation"
            if failure:
                return "failed"
            if session.termination_reason == "required_information_unavailable":
                return "partial"
            return "blocked_unresolved_operation"
        if session.status == "created":
            return "created"
        if session.status in {"awaiting_continuation", "in_progress"} and snapshot.next:
            return "awaiting_continuation"
        if session.status in {"completed", "finalised"}:
            return (
                "completed"
                if session.termination_reason in {None, "completed"}
                else "partial"
            )
        if session.status == "stopped":
            return (
                "rejected"
                if "reject" in (session.termination_reason or "")
                else "partial"
            )
        if session.progress.get("investigation_failure"):
            return "failed"
        return "running_or_interrupted"

    def list_sessions(self) -> tuple[ResearchSessionSummary, ...]:
        """Discover sessions from public checkpoint listing; newest per thread wins."""
        summaries: dict[str, ResearchSessionSummary] = {}
        # Materialize first: SqliteSaver holds its connection lock while its
        # public iterator is active, and inspect() performs another public read.
        checkpoints = list(self.checkpointer.list(None))
        for item in checkpoints:
            values = item.checkpoint.get("channel_values", {})
            serialized = (
                values.get("session_json") if isinstance(values, dict) else None
            )
            if not isinstance(serialized, str):
                continue
            session = ResearchSession.from_json(serialized)
            if session.session_id not in summaries:
                summaries[session.session_id] = self.inspect(session.session_id)
        return tuple(summaries.values())

    def get_pending_intervention(self, session_id: str) -> InterventionRequest | None:
        return self.inspect(session_id).pending_intervention

    def respond(
        self, session_id: str, intervention_id: str, response: object
    ) -> ResearchSession:
        graph = self._graph()
        return resume_research_intervention(
            graph,
            config=self._config(session_id),
            request_id=intervention_id,
            response=response,
        )

    def resume(
        self, session_id: str, *, framework_config: dict | None = None
    ) -> ResearchSession:
        """Continue only a committed investigation boundary, never unresolved work."""
        graph = self._graph()
        config = self._execution_config(session_id, framework_config)
        snapshot = graph.get_state(config)
        if not snapshot.values:
            raise KeyError(f"unknown research session: {session_id}")
        session = ResearchSession.from_json(snapshot.values["session_json"])
        if session.pending_intervention is not None:
            raise ValueError("respond to the pending intervention instead of resuming")
        if session.progress.get("operation_recovery_pending"):
            raise ValueError(
                "use recover with the matching completed operation attempt"
            )
        if not session.investigation_continuation or not snapshot.next:
            raise ValueError(
                "session has no supported committed investigation boundary"
            )
        result = graph.invoke(Command(resume={"decision": "continue"}), config)
        return ResearchSession.from_json(result["session_json"])

    def recover(self, session_id: str) -> ResearchSession:
        graph = self._graph()
        config = self._config(session_id)
        snapshot = graph.get_state(config)
        if not snapshot.values:
            raise KeyError(f"unknown research session: {session_id}")
        session = ResearchSession.from_json(snapshot.values["session_json"])
        identity = session.progress.get("operation_recovery_identity", {})
        attempt_id = identity.get("attempt_id") if isinstance(identity, dict) else None
        if not session.progress.get("operation_recovery_pending") or not attempt_id:
            raise ValueError("session has no supported completed-operation recovery")
        return resume_persisted_operation_recovery(
            graph, config=config, attempt_id=attempt_id
        )

    def get_history(self, session_id: str) -> tuple[dict[str, object], ...]:
        """Return concise public checkpoint-history metadata for a session."""
        config = self._config(session_id)
        history = []
        for item in self.checkpointer.list(config):
            values = item.checkpoint.get("channel_values", {})
            serialized = (
                values.get("session_json") if isinstance(values, dict) else None
            )
            if not isinstance(serialized, str):
                continue
            session = ResearchSession.from_json(serialized)
            history.append(
                {
                    "checkpoint_id": item.config.get("configurable", {}).get(
                        "checkpoint_id"
                    ),
                    "status": session.status,
                    "termination_reason": session.termination_reason,
                    "pending_intervention_id": (
                        session.pending_intervention.request_id
                        if session.pending_intervention
                        else None
                    ),
                }
            )
        return tuple(history)

    def get_operation_history(self, session_id: str) -> tuple[dict[str, object], ...]:
        if self.operation_store is None:
            return ()
        return tuple(self.operation_store.investigation(session_id))
