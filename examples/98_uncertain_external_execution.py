"""Deterministic reconciliation of uncertain simulated external execution."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import operator
import os
import sqlite3
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, FiniteFloat, StrictBool

EXAMPLE_DIR = Path(__file__).resolve().parent
TRACK_SPEC = importlib.util.spec_from_file_location(
    "completed_action_tracking", EXAMPLE_DIR / "96_completed_action_tracking.py"
)
tracking = importlib.util.module_from_spec(TRACK_SPEC)
assert TRACK_SPEC and TRACK_SPEC.loader
TRACK_SPEC.loader.exec_module(tracking)
PREVENT_SPEC = importlib.util.spec_from_file_location(
    "duplicate_operation_prevention",
    EXAMPLE_DIR / "97_duplicate_operation_prevention.py",
)
prevention = importlib.util.module_from_spec(PREVENT_SPEC)
assert PREVENT_SPEC and PREVENT_SPEC.loader
PREVENT_SPEC.loader.exec_module(prevention)
base = tracking.base
OperationStore = tracking.OperationStore
StepExecutionResult = tracking.StepExecutionResult
StepResourceMeasurements = base.StepResourceMeasurements

from aion.claim_generation import ClaimGenerationInvocation
from aion.graphs import sum_optional_usage
from aion.plan_executor import NumericalResultOutput
from aion.tools import calculate_accuracy


class ExternalRecoveryBoundary(RuntimeError):
    """The graph cannot safely proceed while an external outcome is uncertain."""


class ExternalWorkflowState(TypedDict, total=False):
    investigation_id: str
    question: str
    accuracy_result: float
    external_result: dict[str, Any]
    external_attempt_id: str
    status: str
    execution_records: Annotated[list[dict[str, Any]], operator.add]
    completed_stages: Annotated[list[str], operator.add]


class CallerObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal[
        "response_received",
        "caller_wait_timeout",
        "transport_timeout",
        "invocation_failure",
    ]
    context_status: Literal["response_received", "delivery_unknown"]
    caller_wait_timed_out: StrictBool = False
    server_execution_status: Literal[
        "unknown", "not_reported", "completed", "running", "failed"
    ]
    error_type: str | None = None
    aion_invocation: dict[str, Any] | None = None


class SyntheticExternalResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["synthetic_analysis"]
    accuracy_percent: FiniteFloat
    summary: str
    source: Literal["deterministic_fixture"]
    client_request_id: str
    investigation_id: str
    representation_fingerprint: str


class ReconciliationObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal[
        "confirmed_not_executed",
        "running",
        "completed",
        "confirmed_failed",
        "unknown",
        "reconciliation_timeout",
        "unsupported",
    ]
    client_request_id: str | None = None
    investigation_id: str | None = None
    logical_operation_id: str | None = None
    representation_fingerprint: str | None = None
    external_execution_id: str | None = None
    non_execution_guaranteed: StrictBool = False
    result_available: StrictBool | None = None
    result: dict[str, Any] | None = None
    resource_measurements: dict[str, Any] | None = None
    detail: str | None = None


@dataclass
class ServiceFixture:
    """Hidden deterministic server-side ground truth for one dispatch."""

    execution: Literal["completed", "not_executed", "running", "failed"]
    caller: Literal["response_received", "caller_wait_timeout", "transport_timeout"]
    result_available: bool = True
    usage: dict[str, Any] | None = None
    reconciliation: tuple[str, ...] = ("completed",)
    supported: bool = True
    reached_service: bool = True
    result_accuracy: float = 80.0
    response_identity: dict[str, Any] = field(default_factory=dict)


class SimulatedExternalService:
    """SQLite-backed fixture service; its tables are not read by AION logic."""

    def __init__(self, path: str | Path, fixtures: list[ServiceFixture] | None = None):
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        self.fixtures = list(fixtures or [])
        self.calls = {
            "dispatch_requests": 0,
            "requests_received": 0,
            "executions": 0,
            "reconciliation_requests": 0,
        }
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS simulated_requests (
                client_request_id TEXT PRIMARY KEY,
                investigation_id TEXT NOT NULL,
                logical_operation_id TEXT NOT NULL,
                representation_fingerprint TEXT NOT NULL,
                external_execution_id TEXT,
                hidden_execution TEXT NOT NULL,
                hidden_result_json TEXT,
                hidden_usage_json TEXT,
                result_available INTEGER NOT NULL,
                reconcile_supported INTEGER NOT NULL,
                reconciliation_sequence_json TEXT NOT NULL,
                reconciliation_index INTEGER NOT NULL DEFAULT 0,
                response_identity_json TEXT NOT NULL
            )"""
        )
        self.connection.commit()

    def dispatch(
        self,
        client_request_id: str,
        investigation_id: str,
        logical_operation_id: str,
        representation_fingerprint: str,
        accuracy_percent: float,
    ) -> dict[str, Any]:
        self.calls["dispatch_requests"] += 1
        if not self.fixtures:
            raise RuntimeError("no deterministic service fixture configured")
        fixture = self.fixtures.pop(0)
        if not fixture.reached_service:
            return {
                "observation": CallerObservation(
                    status=fixture.caller,
                    context_status="delivery_unknown",
                    caller_wait_timed_out=fixture.caller == "caller_wait_timeout",
                    server_execution_status="unknown",
                    error_type="TimeoutError",
                    aion_invocation=(
                        asdict(
                            ClaimGenerationInvocation(
                                status="transport_timeout",
                                context_status="delivery_unknown",
                                output=None,
                                latency_ms=0.0,
                                error_type="TimeoutError",
                            )
                        )
                        if fixture.caller == "transport_timeout"
                        else None
                    ),
                ),
                "external_execution_id": None,
                "result": None,
                "resources": None,
            }
        external_id = (
            f"external-{client_request_id[:12]}"
            if fixture.execution != "not_executed"
            else None
        )
        result = SyntheticExternalResult(
            kind="synthetic_analysis",
            accuracy_percent=fixture.result_accuracy,
            summary=f"Synthetic analysis fixture received accuracy {fixture.result_accuracy:g}%.",
            source="deterministic_fixture",
            client_request_id=client_request_id,
            investigation_id=investigation_id,
            representation_fingerprint=representation_fingerprint,
        ).model_dump(mode="json")
        executes = fixture.execution in {"completed", "failed"}
        if fixture.execution in {"not_executed", "failed"}:
            result = None
        if not fixture.result_available:
            result = None
        with self.connection:
            self.connection.execute(
                """INSERT INTO simulated_requests (
                    client_request_id, investigation_id, logical_operation_id,
                    representation_fingerprint, external_execution_id, hidden_execution,
                    hidden_result_json, hidden_usage_json, result_available,
                    reconcile_supported, reconciliation_sequence_json,
                    response_identity_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    client_request_id,
                    investigation_id,
                    logical_operation_id,
                    representation_fingerprint,
                    external_id,
                    fixture.execution,
                    json.dumps(result) if result is not None else None,
                    json.dumps(fixture.usage) if fixture.usage is not None else None,
                    int(fixture.result_available),
                    int(fixture.supported),
                    json.dumps(fixture.reconciliation),
                    json.dumps(fixture.response_identity),
                ),
            )
        self.calls["requests_received"] += 1
        self.calls["executions"] += int(executes or fixture.execution == "running")
        if fixture.caller == "response_received" and fixture.execution == "completed":
            resources = fixture.usage
            return {
                "observation": CallerObservation(
                    status="response_received",
                    context_status="response_received",
                    server_execution_status="completed",
                    aion_invocation=asdict(
                        ClaimGenerationInvocation(
                            status="response_received",
                            context_status="response_received",
                            output=result,
                            latency_ms=0.0,
                        )
                    ),
                ),
                "external_execution_id": external_id,
                "result": result,
                "resources": resources,
            }
        return {
            "observation": CallerObservation(
                status=fixture.caller,
                context_status="delivery_unknown",
                caller_wait_timed_out=fixture.caller == "caller_wait_timeout",
                server_execution_status="unknown",
                error_type="TimeoutError",
                aion_invocation=(
                    asdict(
                        ClaimGenerationInvocation(
                            status="transport_timeout",
                            context_status="delivery_unknown",
                            output=None,
                            latency_ms=0.0,
                            error_type="TimeoutError",
                        )
                    )
                    if fixture.caller == "transport_timeout"
                    else None
                ),
            ),
            # The external ID exists in hidden service state but was not returned.
            "external_execution_id": None,
            "result": None,
            "resources": None,
        }

    def reconcile(
        self, client_request_id: str, known_external_execution_id: str | None
    ) -> ReconciliationObservation:
        self.calls["reconciliation_requests"] += 1
        row = self.connection.execute(
            "SELECT * FROM simulated_requests WHERE client_request_id=?",
            (client_request_id,),
        ).fetchone()
        if row is None:
            return ReconciliationObservation(
                status="unknown",
                client_request_id=client_request_id,
                detail="No authoritative record was returned; this does not prove non-execution.",
            )
        if not row["reconcile_supported"]:
            return ReconciliationObservation(
                status="unsupported", client_request_id=client_request_id
            )
        sequence = json.loads(row["reconciliation_sequence_json"])
        index = row["reconciliation_index"]
        status = sequence[min(index, len(sequence) - 1)]
        with self.connection:
            self.connection.execute(
                "UPDATE simulated_requests SET reconciliation_index=? WHERE client_request_id=?",
                (index + 1, client_request_id),
            )
        if status == "reconciliation_timeout":
            return ReconciliationObservation(
                status="reconciliation_timeout",
                client_request_id=client_request_id,
                detail="Reconciliation call timed out; original outcome remains unknown.",
            )
        identity = {
            "client_request_id": client_request_id,
            "investigation_id": row["investigation_id"],
            "logical_operation_id": row["logical_operation_id"],
            "representation_fingerprint": row["representation_fingerprint"],
            "external_execution_id": row["external_execution_id"],
        }
        identity.update(json.loads(row["response_identity_json"]))
        result_available = status == "completed" and bool(row["result_available"])
        return ReconciliationObservation(
            status=status,
            **identity,
            non_execution_guaranteed=status == "confirmed_not_executed",
            result_available=result_available if status == "completed" else None,
            result=(
                json.loads(row["hidden_result_json"]) if result_available else None
            ),
            resource_measurements=(
                json.loads(row["hidden_usage_json"])
                if row["hidden_usage_json"]
                else None
            ),
        )

    def audit_ground_truth(self, client_request_id: str) -> dict[str, Any] | None:
        """Harness-only view, never called by ExternalCoordinator."""
        row = self.connection.execute(
            "SELECT hidden_execution, hidden_result_json, hidden_usage_json FROM simulated_requests WHERE client_request_id=?",
            (client_request_id,),
        ).fetchone()
        return dict(row) if row else None

    def close(self) -> None:
        self.connection.close()


def operation_fingerprint(
    operation_type: str,
    planned_inputs: dict[str, Any],
    resolved_inputs: dict[str, Any],
    dependencies: list[dict[str, Any]],
) -> str:
    canonical = json.dumps(
        {
            "version": "v1",
            "operation_type": operation_type,
            "planned_inputs": planned_inputs,
            "resolved_inputs": resolved_inputs,
            "dependencies": dependencies,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


class ExternalCoordinator:
    """AION-facing dispatch/reconcile boundary; never reads service internals."""

    def __init__(
        self,
        store: OperationStore,
        service: SimulatedExternalService,
        metrics: dict[str, Any],
    ):
        self.store = store
        self.service = service
        self.metrics = metrics

    def execute_or_reconcile(
        self,
        investigation_id: str,
        accuracy_percent: float,
        *,
        retry_after_confirmed_non_execution: bool = False,
        retry_after_confirmed_failure: bool = False,
    ) -> dict[str, Any]:
        logical_id = self.store.logical_id(investigation_id, "simulated_analysis")
        planned = {"accuracy_percent": "numerical_result from calculate_accuracy"}
        resolved = {"accuracy_percent": accuracy_percent}
        dependencies = [
            {
                "step_id": "accuracy",
                "source_operation_id": self.store.logical_id(
                    investigation_id, "accuracy"
                ),
                "output_type": "numerical_result",
            }
        ]
        fingerprint = operation_fingerprint(
            "generate_structured_claims", planned, resolved, dependencies
        )
        attempts = self.store.list_operation_attempts(
            investigation_id, "simulated_analysis"
        )
        if not attempts:
            return self._dispatch(
                investigation_id,
                logical_id,
                fingerprint,
                planned,
                resolved,
                dependencies,
                accuracy_percent,
            )
        if any(
            row["investigation_id"] != investigation_id
            or row["logical_operation_id"] != logical_id
            or row["step_id"] != "simulated_analysis"
            or row["operation_type"] != "generate_structured_claims"
            or row["representation_version"] != fingerprint
            or row["planned_inputs"] != planned
            or row["resolved_inputs"] != resolved
            or row["dependency_references"] != dependencies
            for row in attempts
        ):
            self.metrics["blocked_recoveries"].append(
                "operation_representation_mismatch"
            )
            return {"status": "blocked_representation_mismatch", "result": None}
        for row in attempts:
            if row["invocation_observation"] is not None:
                self._reconstruct_caller_observation(row["invocation_observation"])
            for observation in row["reconciliation_observations"]:
                ReconciliationObservation.model_validate(observation)
        latest = attempts[-1]
        if latest["terminal_kind"] == "completed" and latest["result"]:
            return {
                "status": "reused_completed",
                "attempt_id": latest["attempt_id"],
                "result": latest["result"]["value"],
                "record": latest["execution_record"],
            }
        if latest["terminal_kind"] == "confirmed_failure":
            return self._maybe_retry(
                investigation_id,
                logical_id,
                fingerprint,
                planned,
                resolved,
                dependencies,
                accuracy_percent,
                retry_after_confirmed_failure,
                "confirmed_failure",
            )
        if latest["external_status"] == "not_executed":
            return self._maybe_retry(
                investigation_id,
                logical_id,
                fingerprint,
                planned,
                resolved,
                dependencies,
                accuracy_percent,
                retry_after_confirmed_non_execution,
                "confirmed_non_execution",
            )
        return self._reconcile(
            latest,
            fingerprint,
            retry_after_confirmed_non_execution,
            retry_after_confirmed_failure,
            investigation_id,
            accuracy_percent,
            planned,
            resolved,
            dependencies,
        )

    @staticmethod
    def _reconstruct_caller_observation(raw: dict[str, Any]) -> CallerObservation:
        observation = CallerObservation.model_validate(raw)
        if observation.aion_invocation is not None:
            ClaimGenerationInvocation(**observation.aion_invocation)
        return observation

    def reconcile_attempt(self, attempt_id: str) -> dict[str, Any]:
        """One explicit reconciliation request for an existing local attempt."""
        row = self.store.get_attempt(attempt_id)
        if row is None:
            return {"status": "unknown_local_attempt", "result": None}
        return self._reconcile(
            row,
            row["representation_version"],
            False,
            False,
            row["investigation_id"],
            row["resolved_inputs"].get("accuracy_percent", 0.0),
            row["planned_inputs"],
            row["resolved_inputs"],
            row["dependency_references"],
        )

    def _dispatch(
        self,
        investigation_id,
        logical_id,
        fingerprint,
        planned,
        resolved,
        dependencies,
        accuracy_percent,
    ):
        attempt_id = self.store.create_attempt(
            investigation_id,
            "simulated_analysis",
            "generate_structured_claims",
            planned,
            resolved,
            dependencies,
            representation_version=fingerprint,
        )
        self.metrics["local_attempt_records"] += 1
        self.metrics["dispatch_calls"] += 1
        reply = self.service.dispatch(
            attempt_id, investigation_id, logical_id, fingerprint, accuracy_percent
        )
        observation = reply["observation"].model_dump(mode="json")
        self.store.record_invocation_observation(
            attempt_id,
            observation,
            external_status=observation["server_execution_status"],
            external_execution_id=reply["external_execution_id"],
            resources=reply["resources"],
        )
        self.metrics["caller_observations"].append(observation["status"])
        if reply["result"] is None:
            self.metrics["unresolved_outcomes"] += 1
            return {
                "status": "outcome_unknown",
                "attempt_id": attempt_id,
                "result": None,
            }
        try:
            typed = SyntheticExternalResult.model_validate(reply["result"])
            if (
                typed.client_request_id != attempt_id
                or typed.investigation_id != investigation_id
                or typed.representation_fingerprint != fingerprint
                or typed.accuracy_percent != accuracy_percent
            ):
                return {
                    "status": "reconciliation_result_provenance_mismatch",
                    "attempt_id": attempt_id,
                    "result": None,
                }
        except ValueError:
            return {
                "status": "reconciliation_result_invalid",
                "attempt_id": attempt_id,
                "result": None,
            }
        return self._record_completed(
            attempt_id,
            typed.model_dump(mode="json"),
            reply["external_execution_id"],
            reply["resources"],
            "caller_response",
        )

    def _maybe_retry(
        self,
        investigation_id,
        logical_id,
        fingerprint,
        planned,
        resolved,
        dependencies,
        accuracy_percent,
        allowed,
        reason,
    ):
        if not allowed:
            return {"status": f"blocked_{reason}", "result": None}
        self.metrics["explicitly_permitted_retries"] += 1
        result = self._dispatch(
            investigation_id,
            logical_id,
            fingerprint,
            planned,
            resolved,
            dependencies,
            accuracy_percent,
        )
        result["retry_reason"] = reason
        return result

    def _reconcile(
        self,
        row,
        fingerprint,
        retry_nonexecution,
        retry_confirmed_failure,
        investigation_id,
        accuracy_percent,
        planned,
        resolved,
        dependencies,
    ):
        reply = self.service.reconcile(row["attempt_id"], row["external_execution_id"])
        self.metrics["reconciliation_requests"] += 1
        payload = reply.model_dump(mode="json")
        matches = (
            reply.client_request_id == row["attempt_id"]
            and reply.investigation_id == row["investigation_id"]
            and reply.logical_operation_id == row["logical_operation_id"]
            and reply.representation_fingerprint == row["representation_version"]
            and (
                row["external_execution_id"] is None
                or reply.external_execution_id == row["external_execution_id"]
            )
        )
        if (
            reply.status not in {"unsupported", "unknown", "reconciliation_timeout"}
            and not matches
        ):
            payload["consistency"] = "rejected_identity_or_representation_mismatch"
            self.store.record_reconciliation_observation(row["attempt_id"], payload)
            self.metrics["blocked_recoveries"].append(
                "reconciliation_identity_mismatch"
            )
            return {"status": "reconciliation_identity_mismatch", "result": None}
        existing = self.store.get_attempt(row["attempt_id"])
        if existing and existing["terminal_kind"] in {"completed", "confirmed_failure"}:
            contradiction = (
                existing["terminal_kind"] == "completed"
                and (
                    reply.status != "completed"
                    or (
                        reply.result_available
                        and reply.result != existing["result"]["value"]
                    )
                )
            ) or (
                existing["terminal_kind"] == "confirmed_failure"
                and reply.status != "confirmed_failed"
            )
            if contradiction:
                payload["consistency"] = "contradicts_established_terminal_outcome"
                self.store.record_reconciliation_observation(row["attempt_id"], payload)
                return {"status": "reconciliation_conflict", "result": None}
        self.store.record_reconciliation_observation(
            row["attempt_id"],
            payload,
            established_external_status=(
                "not_executed"
                if reply.status == "confirmed_not_executed"
                and reply.non_execution_guaranteed
                else "unknown"
                if reply.status == "confirmed_not_executed"
                else reply.status
            ),
            external_execution_id=reply.external_execution_id,
            result_available=reply.result_available,
            resources=reply.resource_measurements,
        )
        self.metrics["reconciliation_observations"].append(reply.status)
        if (
            reply.status == "completed"
            and reply.result_available
            and reply.result is not None
        ):
            try:
                typed = SyntheticExternalResult.model_validate(reply.result)
                if (
                    typed.accuracy_percent != row["resolved_inputs"]["accuracy_percent"]
                    or typed.source != "deterministic_fixture"
                    or typed.client_request_id != row["attempt_id"]
                    or typed.investigation_id != row["investigation_id"]
                    or typed.representation_fingerprint != fingerprint
                ):
                    return {
                        "status": "reconciliation_result_provenance_mismatch",
                        "result": None,
                    }
                return self._record_completed(
                    row["attempt_id"],
                    typed.model_dump(mode="json"),
                    reply.external_execution_id,
                    reply.resource_measurements,
                    "reconciliation",
                )
            except (ValueError, TypeError):
                return {"status": "reconciliation_result_invalid", "result": None}
        if reply.status == "confirmed_not_executed" and reply.non_execution_guaranteed:
            self.metrics["confirmed_non_executions"] += 1
            return self._maybe_retry(
                investigation_id,
                row["logical_operation_id"],
                fingerprint,
                planned,
                resolved,
                dependencies,
                accuracy_percent,
                retry_nonexecution,
                "confirmed_non_execution",
            )
        if reply.status == "confirmed_not_executed":
            return {"status": "outcome_unknown", "result": None}
        if reply.status == "confirmed_failed":
            fail_record = StepExecutionResult(
                step_id="simulated_analysis",
                action="generate_structured_claims",
                status="failed",
                failure_category="simulated_external_execution_failure",
                run_id="82e",
                resources=self._resources(reply.resource_measurements),
            )
            self.store.record_external_failure(
                row["attempt_id"],
                fail_record,
                external_execution_id=reply.external_execution_id,
                resources=reply.resource_measurements,
            )
            self.metrics["confirmed_failures"] += 1
            return self._maybe_retry(
                investigation_id,
                row["logical_operation_id"],
                fingerprint,
                planned,
                resolved,
                dependencies,
                accuracy_percent,
                retry_confirmed_failure,
                "confirmed_failure",
            )
        if reply.status == "completed" and not reply.result_available:
            return {"status": "completed_result_unavailable", "result": None}
        if reply.status == "running":
            return {"status": "running", "result": None}
        if reply.status == "unsupported":
            return {"status": "reconciliation_unsupported", "result": None}
        if reply.status == "reconciliation_timeout":
            return {"status": "reconciliation_timeout", "result": None}
        return {"status": "outcome_unknown", "result": None}

    @staticmethod
    def _resources(raw: dict[str, Any] | None) -> StepResourceMeasurements:
        return StepResourceMeasurements.model_validate(raw or {})

    def _record_completed(
        self, attempt_id, raw_result, external_execution_id, resources, source
    ):
        result = SyntheticExternalResult.model_validate(raw_result)
        measurement = self._resources(resources)
        record = StepExecutionResult(
            step_id="simulated_analysis",
            action="generate_structured_claims",
            status="completed",
            output_type="claim_generation_result",
            output_count=1,
            run_id="82e-simulated",
            resources=measurement,
        )
        if source == "reconciliation":
            self.store.record_reconciled_success(
                attempt_id,
                result.model_dump(mode="json"),
                record,
                external_execution_id=external_execution_id,
                resources=measurement.model_dump(mode="json"),
            )
            self.metrics["recovered_results"] += 1
        else:
            self.store.record_success(
                attempt_id, result.model_dump(mode="json"), record
            )
            with self.store.connection:
                self.store.connection.execute(
                    "UPDATE operation_attempts SET external_status='completed', external_result_available=1, external_resources_json=? WHERE attempt_id=?",
                    (json.dumps(measurement.model_dump(mode="json")), attempt_id),
                )
        self.metrics["completed_outcomes"] += 1
        return {
            "status": "completed",
            "attempt_id": attempt_id,
            "result": result.model_dump(mode="json"),
            "record": record,
            "recovered": source == "reconciliation",
        }


def _metrics() -> dict[str, Any]:
    return {
        "local_attempt_records": 0,
        "dispatch_calls": 0,
        "caller_observations": [],
        "reconciliation_requests": 0,
        "reconciliation_observations": [],
        "completed_outcomes": 0,
        "recovered_results": 0,
        "confirmed_non_executions": 0,
        "confirmed_failures": 0,
        "explicitly_permitted_retries": 0,
        "unresolved_outcomes": 0,
        "blocked_recoveries": [],
    }


def build_graph(checkpointer, store, service, observed, investigation_id):
    graph = StateGraph(ExternalWorkflowState)
    coordinator = ExternalCoordinator(store, service, observed)

    def prepare(state):
        return {"status": "running", "completed_stages": ["prepare_investigation"]}

    def numerical(state):
        step = "accuracy"
        attempt_id = store.create_attempt(
            investigation_id,
            step,
            "calculate_accuracy",
            {"correct_predictions": 80, "total_predictions": 100},
            {"correct_predictions": 80, "total_predictions": 100},
            [],
            representation_version="accuracy-v1",
        )
        value = calculate_accuracy.invoke(
            {"correct_predictions": 80, "total_predictions": 100}
        )
        typed_output = NumericalResultOutput(
            output_type="numerical_result", value=value
        )
        record = StepExecutionResult(
            step_id=step,
            action="calculate_accuracy",
            status="completed",
            output_type="numerical_result",
            output_count=1,
            run_id="82e-local",
            resources=StepResourceMeasurements(tool_requests=1),
        )
        store.record_success(attempt_id, value, record)
        return {
            "accuracy_result": typed_output.value,
            "status": "partial_external_outcome_unknown",
            "execution_records": [record.model_dump(mode="json")],
            "completed_stages": ["execute_local_numerical_operation"],
        }

    def external(state):
        outcome = coordinator.execute_or_reconcile(
            investigation_id, state["accuracy_result"]
        )
        if outcome["status"] in {
            "outcome_unknown",
            "running",
            "reconciliation_timeout",
            "reconciliation_unsupported",
        }:
            raise ExternalRecoveryBoundary(
                f"external recovery boundary: {outcome['status']}"
            )
        if outcome["result"] is None:
            return {
                "status": outcome["status"],
                "completed_stages": ["external_operation_blocked"],
            }
        record = outcome["record"]
        return {
            "external_result": outcome["result"],
            "external_attempt_id": outcome["attempt_id"],
            "execution_records": [record.model_dump(mode="json")],
            "completed_stages": ["execute_or_recover_external_operation"],
        }

    def finalise(state):
        if state.get("external_result") is not None:
            return {"status": "completed", "completed_stages": ["finalise_result"]}
        return {
            "status": state.get("status", "partial_external_outcome_unknown"),
            "completed_stages": ["finalise_partial_result"],
        }

    graph.add_node("prepare_investigation", prepare)
    graph.add_node("execute_local_numerical_operation", numerical)
    graph.add_node("execute_or_recover_external_operation", external)
    graph.add_node("finalise_result", finalise)
    graph.add_edge(START, "prepare_investigation")
    graph.add_edge("prepare_investigation", "execute_local_numerical_operation")
    graph.add_edge(
        "execute_local_numerical_operation", "execute_or_recover_external_operation"
    )
    graph.add_edge("execute_or_recover_external_operation", "finalise_result")
    graph.add_edge("finalise_result", END)
    return graph.compile(checkpointer=checkpointer)


def _usage(tokens: int = 340) -> dict[str, Any]:
    return StepResourceMeasurements(
        model_invocations=1,
        tool_requests=0,
        http_requests=1,
        input_tokens=tokens,
        output_tokens=90,
        elapsed_ms=18.0,
    ).model_dump(mode="json")


def aggregate_simulated_usage(records: list[dict[str, Any]]) -> dict[str, Any]:
    """None propagates for any dimension with an unknown contributing attempt."""
    dimensions = (
        "model_invocations",
        "tool_requests",
        "http_requests",
        "input_tokens",
        "output_tokens",
        "elapsed_ms",
    )
    per_attempt = [
        (
            StepResourceMeasurements.model_validate(
                row["external_resources"]
            ).model_dump(mode="json")
            if row.get("external_resources") is not None
            else None
        )
        for row in records
    ]
    totals = {}
    known_subtotals = {}
    for name in dimensions:
        known = [
            item[name]
            for item in per_attempt
            if item is not None and item.get(name) is not None
        ]
        known_subtotals[name] = sum(known) if known else None
        values = [item.get(name) if item is not None else None for item in per_attempt]
        if not values:
            totals[name] = None
        elif name == "elapsed_ms":
            totals[name] = (
                sum(values) if all(value is not None for value in values) else None
            )
        else:
            total = values[0]
            for value in values[1:]:
                total = sum_optional_usage(total, value)
            totals[name] = total
    return {
        "totals": totals,
        "known_subtotals": known_subtotals,
        "complete": all(v is not None for v in totals.values()),
    }


def _one_service_case(
    fixture_sequence: list[ServiceFixture],
    *,
    explicit_steps: tuple[dict[str, Any], ...] = (),
    retry_nonexecution: bool = False,
    retry_failure: bool = False,
    scenario_name: str,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"aion-82e-{scenario_name}-") as directory:
        operation_path = Path(directory) / "operations.sqlite"
        service_path = Path(directory) / "service.sqlite"
        store = OperationStore(operation_path)
        service = SimulatedExternalService(service_path, fixture_sequence)
        metrics = _metrics()
        coordinator = ExternalCoordinator(store, service, metrics)
        accuracy = NumericalResultOutput(
            output_type="numerical_result",
            value=calculate_accuracy.invoke(
                {"correct_predictions": 80, "total_predictions": 100}
            ),
        ).value
        first = coordinator.execute_or_reconcile("82e-case", accuracy)
        steps = []
        for options in explicit_steps:
            steps.append(
                coordinator.execute_or_reconcile(
                    "82e-case",
                    accuracy,
                    retry_after_confirmed_non_execution=retry_nonexecution,
                    retry_after_confirmed_failure=retry_failure,
                    **options,
                )
            )
        attempts = store.list_operation_attempts("82e-case", "simulated_analysis")
        audit = [service.audit_ground_truth(row["attempt_id"]) for row in attempts]
        outcome = {
            "scenario": scenario_name,
            "accuracy_result": accuracy,
            "initial": first,
            "explicit_reconciliations_or_continuations": steps,
            "attempts": attempts,
            "ground_truth_for_harness_only": audit,
            "service_calls": dict(service.calls),
            "coordinator_metrics": metrics,
            "resource_aggregate": aggregate_simulated_usage(attempts),
            "status": (steps[-1] if steps else first)["status"],
        }
        service.close()
        store.close()
        return outcome


def _case_matrix() -> dict[str, Any]:
    completed = _one_service_case(
        [
            ServiceFixture(
                "completed",
                "caller_wait_timeout",
                usage=_usage(),
                reconciliation=("completed",),
            )
        ],
        explicit_steps=({},),
        scenario_name="timeout_after_completion",
    )
    confirmed_not_executed = _one_service_case(
        [
            ServiceFixture(
                "not_executed",
                "caller_wait_timeout",
                usage={
                    "model_invocations": 0,
                    "tool_requests": 0,
                    "http_requests": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "elapsed_ms": 0.0,
                },
                reconciliation=("confirmed_not_executed",),
            )
        ],
        explicit_steps=({},),
        scenario_name="confirmed_non_execution_no_retry",
    )
    confirmed_not_executed_retry = _one_service_case(
        [
            ServiceFixture(
                "not_executed",
                "caller_wait_timeout",
                usage={
                    "model_invocations": 0,
                    "tool_requests": 0,
                    "http_requests": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "elapsed_ms": 0.0,
                },
                reconciliation=("confirmed_not_executed",),
            ),
            ServiceFixture(
                "completed",
                "response_received",
                usage=_usage(280),
                reconciliation=("completed",),
            ),
        ],
        explicit_steps=({},),
        retry_nonexecution=True,
        scenario_name="confirmed_non_execution_permitted_retry",
    )
    unconfirmed_absence = _one_service_case(
        [ServiceFixture("not_executed", "caller_wait_timeout", reached_service=False)],
        explicit_steps=({},),
        scenario_name="non_execution_unknown",
    )
    running = _one_service_case(
        [
            ServiceFixture(
                "running",
                "caller_wait_timeout",
                usage=None,
                reconciliation=("running", "completed"),
                result_available=True,
            )
        ],
        explicit_steps=({}, {}),
        scenario_name="running_then_completed",
    )
    failed = _one_service_case(
        [
            ServiceFixture(
                "failed",
                "caller_wait_timeout",
                usage=None,
                reconciliation=("confirmed_failed",),
            )
        ],
        explicit_steps=({},),
        scenario_name="confirmed_failure_no_retry",
    )
    failed_retry = _one_service_case(
        [
            ServiceFixture(
                "failed",
                "caller_wait_timeout",
                usage=None,
                reconciliation=("confirmed_failed",),
            ),
            ServiceFixture(
                "completed",
                "response_received",
                usage=_usage(300),
                reconciliation=("completed",),
            ),
        ],
        explicit_steps=({},),
        retry_failure=True,
        scenario_name="confirmed_failure_permitted_retry",
    )
    result_unavailable = _one_service_case(
        [
            ServiceFixture(
                "completed",
                "caller_wait_timeout",
                result_available=False,
                usage=None,
                reconciliation=("completed",),
            )
        ],
        explicit_steps=({},),
        scenario_name="completed_result_unavailable",
    )
    unsupported = _one_service_case(
        [ServiceFixture("completed", "caller_wait_timeout", supported=False)],
        explicit_steps=({},),
        scenario_name="reconciliation_unsupported",
    )
    unknown = _one_service_case(
        [
            ServiceFixture(
                "completed", "caller_wait_timeout", reconciliation=("unknown",)
            )
        ],
        explicit_steps=({},),
        scenario_name="reconciliation_unknown",
    )
    reconciliation_timeout = _one_service_case(
        [
            ServiceFixture(
                "completed",
                "caller_wait_timeout",
                reconciliation=("reconciliation_timeout",),
            )
        ],
        explicit_steps=({},),
        scenario_name="reconciliation_timeout",
    )
    transport_timeout = _one_service_case(
        [
            ServiceFixture(
                "completed",
                "transport_timeout",
                reconciliation=("completed",),
                usage=_usage(),
            )
        ],
        explicit_steps=({},),
        scenario_name="transport_timeout",
    )
    return {
        "timeout_after_completion": completed,
        "confirmed_non_execution": confirmed_not_executed,
        "permitted_retry_after_non_execution": confirmed_not_executed_retry,
        "non_execution_unconfirmed": unconfirmed_absence,
        "running_then_completed": running,
        "confirmed_failure": failed,
        "permitted_retry_after_failure": failed_retry,
        "completed_result_unavailable": result_unavailable,
        "reconciliation_unsupported": unsupported,
        "reconciliation_unknown": unknown,
        "reconciliation_timeout": reconciliation_timeout,
        "transport_timeout": transport_timeout,
    }


def _consistency_controls() -> dict[str, Any]:
    outcomes = {}
    fixtures = {
        "wrong_investigation": {"investigation_id": "other"},
        "wrong_operation": {"logical_operation_id": "other:simulated_analysis:v1"},
    }
    for name, override in fixtures.items():
        result = _one_service_case(
            [
                ServiceFixture(
                    "completed",
                    "caller_wait_timeout",
                    usage=_usage(),
                    reconciliation=("completed",),
                    response_identity=override,
                )
            ],
            explicit_steps=({},),
            scenario_name=name,
        )
        outcomes[name] = result["status"]
    with tempfile.TemporaryDirectory(prefix="aion-82e-wrong-external-id-") as directory:
        store = OperationStore(Path(directory) / "operations.sqlite")
        service = SimulatedExternalService(
            Path(directory) / "service.sqlite",
            [
                ServiceFixture(
                    "completed",
                    "response_received",
                    usage=_usage(),
                    reconciliation=("completed",),
                    response_identity={"external_execution_id": "external-wrong"},
                )
            ],
        )
        coordinator = ExternalCoordinator(store, service, _metrics())
        completed = coordinator.execute_or_reconcile("known-id", 80.0)
        outcome = coordinator.reconcile_attempt(completed["attempt_id"])
        outcomes["wrong_external_id"] = outcome["status"]
        row = store.get_attempt(completed["attempt_id"])
        outcomes["known_external_id_completion_preserved"] = (
            row["terminal_kind"] == "completed"
            and row["result"]["value"]["accuracy_percent"] == 80.0
        )
        service.close()
        store.close()
    wrong_result = _one_service_case(
        [
            ServiceFixture(
                "completed",
                "caller_wait_timeout",
                result_accuracy=79.0,
                reconciliation=("completed",),
                usage=_usage(),
            )
        ],
        explicit_steps=({},),
        scenario_name="wrong_result_input_provenance",
    )
    outcomes["wrong_result_provenance"] = wrong_result["status"]

    with tempfile.TemporaryDirectory(prefix="aion-82e-changed-input-") as directory:
        store = OperationStore(Path(directory) / "operations.sqlite")
        service = SimulatedExternalService(
            Path(directory) / "service.sqlite",
            [
                ServiceFixture(
                    "completed",
                    "caller_wait_timeout",
                    reconciliation=("completed",),
                    usage=_usage(),
                )
            ],
        )
        coordinator = ExternalCoordinator(store, service, _metrics())
        coordinator.execute_or_reconcile("changed-input", 80.0)
        changed = coordinator.execute_or_reconcile("changed-input", 81.0)
        outcomes["changed_operation_input"] = changed["status"]
        outcomes["changed_input_attempt_count"] = len(
            store.list_operation_attempts("changed-input", "simulated_analysis")
        )
        outcomes["changed_input_dispatch_requests"] = service.calls["dispatch_requests"]
        service.close()
        store.close()

    with tempfile.TemporaryDirectory(prefix="aion-82e-conflict-") as directory:
        store = OperationStore(Path(directory) / "operations.sqlite")
        service = SimulatedExternalService(
            Path(directory) / "service.sqlite",
            [
                ServiceFixture(
                    "completed",
                    "response_received",
                    reconciliation=("confirmed_failed",),
                    usage=_usage(),
                )
            ],
        )
        metrics = _metrics()
        coordinator = ExternalCoordinator(store, service, metrics)
        initial = coordinator.execute_or_reconcile("consistent", 80.0)
        attempt_id = initial["attempt_id"]
        conflict = coordinator.reconcile_attempt(attempt_id)
        outcomes["contradictory_terminal_observation"] = conflict["status"]
        row = store.get_attempt(attempt_id)
        outcomes["original_completed_outcome_preserved"] = (
            row["terminal_kind"] == "completed"
            and row["result"]["value"]["accuracy_percent"] == 80
        )
        outcomes["conflicting_reconciliation_preserved"] = (
            len(row["reconciliation_observations"]) == 1
        )
        service.close()
        store.close()
    return outcomes


def _durable_worker(
    role: str,
    checkpoint_path: str,
    operation_path: str,
    service_path: str,
    investigation_id: str,
):
    store = OperationStore(operation_path)
    fixture = (
        [
            ServiceFixture(
                "completed",
                "caller_wait_timeout",
                usage=_usage(),
                reconciliation=("completed",),
            )
        ]
        if role == "A"
        else []
    )
    service = SimulatedExternalService(service_path, fixture)
    metrics = _metrics()
    try:
        with SqliteSaver.from_conn_string(checkpoint_path) as saver:
            graph = build_graph(saver, store, service, metrics, investigation_id)
            config = {"configurable": {"thread_id": investigation_id}}
            before = None
            failure = None
            if role == "A":
                try:
                    graph.invoke(
                        {
                            "investigation_id": investigation_id,
                            "question": "A classifier correctly classified 80 out of 100 observations. Calculate its accuracy.",
                            "execution_records": [],
                            "completed_stages": [],
                        },
                        config,
                    )
                except ExternalRecoveryBoundary as exc:
                    failure = str(exc)
            elif role == "B":
                before_snapshot = graph.get_state(config)
                before = {
                    "snapshot": tracking.base.snapshot_view(before_snapshot),
                    "state": before_snapshot.values,
                    "attempts": store.list_operation_attempts(
                        investigation_id, "simulated_analysis"
                    ),
                }
                graph.invoke(None, config)
            final = graph.get_state(config)
            return {
                "role": role,
                "pid": os.getpid(),
                "failure": failure,
                "pre_resume": before,
                "state": final.values,
                "snapshot": tracking.base.snapshot_view(final),
                "metrics": metrics,
                "attempts": store.list_operation_attempts(
                    investigation_id, "simulated_analysis"
                ),
                "service_calls": service.calls,
            }
    finally:
        service.close()
        store.close()


def _launch_worker(role, checkpoint, operations, service, investigation):
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        role,
        checkpoint,
        operations,
        service,
        investigation,
    ]
    completed = subprocess.run(
        command, capture_output=True, text=True, timeout=30, check=False
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"worker {role} failed {completed.returncode}: {completed.stderr}"
        )
    line = next(
        (
            item[7:]
            for item in completed.stdout.splitlines()
            if item.startswith("RESULT:")
        ),
        None,
    )
    if line is None:
        raise RuntimeError(f"worker {role} returned no summary: {completed.stdout}")
    return json.loads(line)


def durable_reconciliation() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="aion-82e-durable-") as directory:
        paths = {
            name: str(Path(directory) / f"{name}.sqlite")
            for name in ("graph", "operations", "service")
        }
        workers = [
            _launch_worker(
                role,
                paths["graph"],
                paths["operations"],
                paths["service"],
                "82e-durable",
            )
            for role in ("A", "B", "C")
        ]
    return {
        "workers": workers,
        "checkpoint_restored_before_reconcile": workers[0]["snapshot"]["checkpoint_id"]
        == workers[1]["pre_resume"]["snapshot"]["checkpoint_id"],
        "cleanup": all(not Path(path).exists() for path in paths.values()),
    }


def partial_completion_control() -> dict[str, Any]:
    case = _one_service_case(
        [
            ServiceFixture(
                "completed",
                "caller_wait_timeout",
                reconciliation=("unknown",),
                usage=None,
                reached_service=False,
            )
        ],
        explicit_steps=({},),
        scenario_name="partial_unresolved",
    )
    attempt = case["attempts"][0]
    return {
        "status": "partial_external_outcome_unknown",
        "accuracy_result": case["accuracy_result"],
        "external_result": case["initial"].get("result"),
        "attempt_status": attempt["external_status"],
        "unresolved_attempt_preserved": attempt["terminal_kind"] is None,
        "resource_usage": case["resource_aggregate"]["totals"],
        "service_calls": case["service_calls"],
    }


def successful_graph_baseline() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="aion-82e-baseline-graph-") as directory:
        store = OperationStore(Path(directory) / "operations.sqlite")
        service = SimulatedExternalService(
            Path(directory) / "service.sqlite",
            [ServiceFixture("completed", "response_received", usage=_usage())],
        )
        metrics = _metrics()
        graph = build_graph(
            InMemorySaver(), store, service, metrics, "82e-graph-baseline"
        )
        config = {"configurable": {"thread_id": "82e-graph-baseline"}}
        graph.invoke(
            {
                "investigation_id": "82e-graph-baseline",
                "question": "A classifier correctly classified 80 out of 100 observations. Calculate its accuracy.",
                "execution_records": [],
                "completed_stages": [],
            },
            config,
        )
        snapshot = graph.get_state(config)
        result = {
            "state": snapshot.values,
            "snapshot": tracking.base.snapshot_view(snapshot),
            "service_calls": service.calls,
            "metrics": metrics,
            "attempt_count": len(store.list_investigation("82e-graph-baseline")),
        }
        service.close()
        store.close()
        return result


def run_experiment() -> dict[str, Any]:
    baseline = successful_graph_baseline()
    cases = _case_matrix()
    durable = durable_reconciliation()
    return {
        "baseline": baseline,
        "cases": cases,
        "consistency": _consistency_controls(),
        "durable": durable,
        "partial_completion": partial_completion_control(),
        "ground_truth_boundary": "The parent harness alone inspects hidden simulator ground truth through audit_ground_truth; ExternalCoordinator uses only dispatch and reconciliation responses.",
    }


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        print("RESULT:" + json.dumps(_durable_worker(*sys.argv[2:]), default=str))
    else:
        print(json.dumps(run_experiment(), indent=2, default=str))
