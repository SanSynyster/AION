"""Versioned, non-authoritative execution and observability projections."""

from aion.observability.configuration import (
    ObservabilityConfig,
    ResolvedObservabilityConfig,
    resolve_observability,
)
from aion.observability.contracts import ExecutionEvent, ExecutionTrace, ResourceValue
from aion.observability.metadata import (
    ResearchTraceMetadata,
    final_research_metadata,
    framework_metadata_config,
    initial_research_metadata,
)
from aion.observability.metrics import (
    ResourceMetric,
    ResourceSummary,
    format_resource_summary,
    summarise_plan_execution,
    summarise_research_run,
    summarise_research_session,
)
from aion.observability.projection import (
    format_trace,
    project_plan_execution,
    project_research_run,
    project_research_session,
)
from aion.observability.runtime import (
    ObservabilityReport,
    OptionalObservabilityExecution,
    TraceDeliveryError,
    execute_session_observed,
    run_research_observed,
)
from aion.observability.serialization import deserialize_trace, serialize_trace
from aion.observability.timing import (
    LatencyMetric,
    LatencySummary,
    format_latency_summary,
    summarise_plan_latency,
    summarise_research_latency,
    summarise_session_latency,
)

__all__ = [
    "ExecutionEvent",
    "ExecutionTrace",
    "LatencyMetric",
    "LatencySummary",
    "ObservabilityConfig",
    "ObservabilityReport",
    "OptionalObservabilityExecution",
    "ResearchTraceMetadata",
    "ResolvedObservabilityConfig",
    "ResourceMetric",
    "ResourceSummary",
    "ResourceValue",
    "TraceDeliveryError",
    "deserialize_trace",
    "execute_session_observed",
    "final_research_metadata",
    "format_latency_summary",
    "format_resource_summary",
    "format_trace",
    "framework_metadata_config",
    "initial_research_metadata",
    "project_plan_execution",
    "project_research_run",
    "project_research_session",
    "resolve_observability",
    "run_research_observed",
    "serialize_trace",
    "summarise_plan_execution",
    "summarise_plan_latency",
    "summarise_research_latency",
    "summarise_research_run",
    "summarise_research_session",
    "summarise_session_latency",
]
