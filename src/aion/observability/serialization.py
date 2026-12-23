"""Versioned JSON serialization for local execution trace projections."""

from pydantic import ValidationError

from aion.observability.contracts import ExecutionTrace


def serialize_trace(trace: ExecutionTrace) -> str:
    """Serialize a validated trace using Pydantic's JSON representation."""
    return trace.model_dump_json(indent=2)


def deserialize_trace(value: str | bytes) -> ExecutionTrace:
    """Reconstruct a trace and give malformed/unsupported input a clear error."""
    try:
        return ExecutionTrace.model_validate_json(value)
    except ValidationError as error:
        raise ValueError(
            f"invalid or unsupported execution trace JSON: {error}"
        ) from error
