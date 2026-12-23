"""Small opt-in tracing boundary for existing AION execution entry points."""

from __future__ import annotations

import re
import threading
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from typing import Literal, Self

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tracers.context import tracing_v2_enabled
from langsmith import Client, tracing_context
from pydantic import BaseModel, ConfigDict

from aion.observability.configuration import (
    ObservabilityConfig,
    ResolvedObservabilityConfig,
    hosted_api_key_for_explicit_request,
    resolve_observability,
)
from aion.observability.metadata import (
    ResearchTraceMetadata,
    initial_research_metadata,
)
from aion.research_run import (
    ResearchDependencies,
    ResearchRunConfig,
    ResearchRunResult,
    run_research,
)
from aion.session_manager import ResearchSessionManager
from aion.sessions import ResearchSession

WorkflowState = Literal["not_started", "succeeded", "failed", "pending"]
ErrorPhase = Literal[
    "client_initialization", "context_exit", "submission", "client_close"
]
SubmissionState = Literal[
    "not_requested",
    "configuration_fallback",
    "processing_completed_no_error_observed",
    "submission_error_observed",
]


class TraceDeliveryError(BaseModel):
    """Compact tracing diagnostic without exception text or request payloads."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    phase: ErrorPhase
    error_type: str
    status_code: int | None = None


class ObservabilityReport(BaseModel):
    """Execution and optional tracing outcomes, without a remote-success claim."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    requested_mode: Literal["local_only", "hosted", "disabled"]
    effective_mode: Literal["local_only", "hosted", "disabled"]
    hosted_tracing_requested: bool
    configuration_fallback: str | None = None
    workflow_execution: WorkflowState = "not_started"
    submission_processing: SubmissionState = "not_requested"
    observed_errors: tuple[TraceDeliveryError, ...] = ()
    remote_delivery: Literal["not_requested", "unverified"] = "not_requested"


def _safe_error(error: BaseException, phase: ErrorPhase) -> TraceDeliveryError:
    status_code = getattr(error, "status_code", None)
    if status_code is None and getattr(error, "response", None) is not None:
        status_code = getattr(error.response, "status_code", None)
    if not isinstance(status_code, int):
        match = re.search(r"\b([45]\d\d)\b", str(error))
        status_code = int(match.group(1)) if match else None
    return TraceDeliveryError(
        phase=phase, error_type=type(error).__name__, status_code=status_code
    )


def _redact_trace_error(payload: dict) -> dict:
    """Preserve safe metadata, replace SDK error strings before serialization."""
    if "error" in payload:
        return {**payload, "error": "[redacted]"}
    return payload


class OptionalObservabilityExecution:
    """Context for one existing research call; tracing failures never retry work."""

    def __init__(
        self,
        config: ObservabilityConfig,
        *,
        initial_metadata: ResearchTraceMetadata | None = None,
        local_callbacks: Sequence[BaseCallbackHandler] = (),
        environment: Mapping[str, str] | None = None,
        client_factory=None,
        context_factory=None,
        langchain_context_factory=None,
    ) -> None:
        self.config = config
        self.initial_metadata = initial_metadata
        self.local_callbacks = tuple(local_callbacks)
        self.environment = environment
        self.client_factory = client_factory or Client
        self.context_factory = context_factory or tracing_context
        self.langchain_context_factory = langchain_context_factory or tracing_v2_enabled
        self.resolution: ResolvedObservabilityConfig | None = None
        self.framework_config: dict[str, object] = {}
        self.client = None
        self._contexts: ExitStack | None = None
        self._errors: list[TraceDeliveryError] = []
        self._lock = threading.Lock()
        self._workflow: WorkflowState = "not_started"
        self._entered = False

    def _record_error(self, error: BaseException, phase: ErrorPhase) -> None:
        item = _safe_error(error, phase)
        with self._lock:
            self._errors.append(item)

    def _tracing_error_callback(self, error: Exception) -> None:
        self._record_error(error, "submission")

    def mark_workflow(self, outcome: WorkflowState) -> None:
        self._workflow = outcome

    def __enter__(self) -> Self:
        if self._entered:
            raise RuntimeError("observability execution cannot be re-entered")
        self._entered = True
        self.resolution = resolve_observability(
            self.config, environment=self.environment
        )
        effective = self.resolution.effective_mode
        if (
            self.initial_metadata is not None
            and self.initial_metadata.lifecycle != "initial"
        ):
            raise ValueError("initial_metadata must be an initial lifecycle snapshot")

        if effective == "hosted":
            try:
                key = hosted_api_key_for_explicit_request(
                    self.config, self.resolution, environment=self.environment
                )
                self.client = self.client_factory(
                    api_url=self.resolution.api_endpoint,
                    api_key=key,
                    workspace_id=self.resolution.workspace_id,
                    hide_inputs=True,
                    hide_outputs=True,
                    hide_metadata=False,
                    omit_traced_runtime_info=True,
                    anonymizer=_redact_trace_error,
                    tracing_error_callback=self._tracing_error_callback,
                )
            except Exception as error:  # noqa: BLE001 - optional tracing startup only.
                self._record_error(error, "client_initialization")
                self.resolution = self.resolution.model_copy(
                    update={
                        "effective_mode": "local_only",
                        "configuration_fallback": "client_initialization_failed",
                    }
                )
                effective = "local_only"

        try:
            self._contexts = ExitStack()
            if effective == "hosted":
                self._contexts.enter_context(
                    self.context_factory(
                        enabled=True,
                        project_name=self.resolution.project_name,
                        client=self.client,
                    )
                )
                self._contexts.enter_context(
                    self.langchain_context_factory(
                        project_name=self.resolution.project_name,
                        client=self.client,
                    )
                )
            else:
                # Explicitly suppress ambient LANGSMITH_TRACING=true. Local callback
                # handlers still receive runs; LangSmith's exporter is not created.
                self._contexts.enter_context(self.context_factory(enabled=False))
        except Exception as error:
            if effective != "hosted":
                raise
            self._record_error(error, "client_initialization")
            if self._contexts is not None:
                try:
                    self._contexts.close()
                except Exception as close_error:  # noqa: BLE001 - cleanup is nonfatal.
                    self._record_error(close_error, "context_exit")
            self.resolution = self.resolution.model_copy(
                update={
                    "effective_mode": "local_only",
                    "configuration_fallback": "tracing_context_initialization_failed",
                }
            )
            effective = "local_only"
            if self.client is not None:
                try:
                    self.client.close()
                except Exception as close_error:  # noqa: BLE001 - cleanup is nonfatal.
                    self._record_error(close_error, "client_close")
                self.client = None
            self._contexts = ExitStack()
            self._contexts.enter_context(self.context_factory(enabled=False))

        if effective == "hosted":
            if self.initial_metadata is not None:
                self.framework_config["metadata"] = self.initial_metadata.model_dump(
                    mode="json", exclude_none=True
                )
            if self.config.tags:
                self.framework_config["tags"] = list(self.config.tags)
        else:
            if effective == "local_only":
                if self.initial_metadata is not None:
                    self.framework_config["metadata"] = (
                        self.initial_metadata.model_dump(mode="json", exclude_none=True)
                    )
                if self.config.tags:
                    self.framework_config["tags"] = list(self.config.tags)
                if self.local_callbacks:
                    self.framework_config["callbacks"] = list(self.local_callbacks)
        return self

    @property
    def report(self) -> ObservabilityReport:
        if self.resolution is None:
            raise RuntimeError("observability context has not been entered")
        requested = self.resolution.requested_mode
        if requested != "hosted":
            submission: SubmissionState = "not_requested"
        elif self.resolution.configuration_fallback is not None:
            submission = "configuration_fallback"
        elif self._errors:
            submission = "submission_error_observed"
        else:
            submission = "processing_completed_no_error_observed"
        return ObservabilityReport(
            requested_mode=requested,
            effective_mode=self.resolution.effective_mode,
            hosted_tracing_requested=requested == "hosted",
            configuration_fallback=self.resolution.configuration_fallback,
            workflow_execution=self._workflow,
            submission_processing=submission,
            observed_errors=tuple(self._errors),
            remote_delivery="unverified" if requested == "hosted" else "not_requested",
        )

    def __exit__(self, exc_type, exc, traceback) -> bool:
        if exc is not None and self._workflow == "not_started":
            self._workflow = "failed"
        elif exc is None and self._workflow == "not_started":
            self._workflow = "succeeded"
        try:
            if self._contexts is not None:
                try:
                    self._contexts.__exit__(exc_type, exc, traceback)
                except Exception as error:  # noqa: BLE001 - do not replace research outcome.
                    self._record_error(error, "context_exit")
            if self.client is not None:
                try:
                    self.client.flush()
                except Exception as error:  # noqa: BLE001 - optional submission only.
                    self._record_error(error, "submission")
                try:
                    self.client.close()
                except Exception as error:  # noqa: BLE001 - optional client cleanup only.
                    self._record_error(error, "client_close")
        finally:
            self._contexts = None
        return False


def run_research_observed(
    question: str,
    configuration: ResearchRunConfig,
    dependencies: ResearchDependencies,
    *,
    observability: ObservabilityConfig | None = None,
    local_callbacks: Sequence[BaseCallbackHandler] = (),
    environment: Mapping[str, str] | None = None,
) -> tuple[ResearchRunResult, ObservabilityReport]:
    """Run once through AION's existing entry point with optional trace lifecycle."""
    metadata = initial_research_metadata(configuration, execution_mode="nonpersistent")
    with OptionalObservabilityExecution(
        observability or ObservabilityConfig(),
        initial_metadata=metadata,
        local_callbacks=local_callbacks,
        environment=environment,
    ) as active:
        result = run_research(
            question,
            configuration,
            dependencies,
            framework_config=active.framework_config,
        )
        failed = bool(result.failure_diagnostics) or result.termination_information.get(
            "investigation"
        ) in {"investigation_failure", "expected_execution_failure"}
        active.mark_workflow("failed" if failed else "succeeded")
    return result, active.report


def execute_session_observed(
    manager: ResearchSessionManager,
    session_id: str,
    initial_metadata: ResearchTraceMetadata,
    *,
    observability: ObservabilityConfig | None = None,
    resume: bool = False,
    local_callbacks: Sequence[BaseCallbackHandler] = (),
    environment: Mapping[str, str] | None = None,
) -> tuple[ResearchSession, ObservabilityReport]:
    """Execute or resume one existing session, preserving manager semantics."""
    with OptionalObservabilityExecution(
        observability or ObservabilityConfig(),
        initial_metadata=initial_metadata,
        local_callbacks=local_callbacks,
        environment=environment,
    ) as active:
        session = (
            manager.resume(session_id, framework_config=active.framework_config)
            if resume
            else manager.execute(session_id, framework_config=active.framework_config)
        )
        active.mark_workflow(
            "succeeded"
            if session.status in {"completed", "finalised"}
            else "pending"
            if session.status in {"awaiting_continuation", "in_progress", "created"}
            else "failed"
        )
    return session, active.report
