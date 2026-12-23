from collections.abc import Mapping

from langchain_core.messages import ToolCall, ToolMessage
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from aion.retrieval.errors import RetrievalError
from aion.tools import ToolDomainError


def validate_tool_call_request(call: ToolCall) -> None:
    """Reject malformed tool requests before any tool is executed."""

    if not isinstance(call, Mapping):
        raise TypeError("Tool request must be a mapping.")

    name = call.get("name")
    call_id = call.get("id")
    arguments = call.get("args")

    if not isinstance(name, str) or not name.strip():
        raise ValueError("Tool request must have a non-empty name.")
    if not isinstance(call_id, str) or not call_id.strip():
        raise ValueError("Tool request must have a non-empty ID.")
    if call.get("type") != "tool_call":
        raise ValueError("Tool request type must be 'tool_call'.")
    if not isinstance(arguments, Mapping):
        raise TypeError("Tool request arguments must be a mapping.")


def execute_tool_call(
    call: ToolCall,
    registry: Mapping[str, BaseTool],
) -> ToolMessage:
    """Execute a validated registered tool and return its associated result.

    Malformed requests raise before execution. Expected schema and domain errors
    become error-status messages; unexpected implementation errors propagate.
    """

    validate_tool_call_request(call)
    name = call["name"]
    call_id = call["id"]

    if name not in registry:
        return ToolMessage(
            content=f"Unknown tool: {name}",
            name=name,
            tool_call_id=call_id,
            status="error",
        )

    try:
        result = registry[name].invoke(call)

        if not isinstance(result, ToolMessage):
            raise TypeError("Expected a ToolMessage from tool execution.")
        if result.tool_call_id != call_id:
            raise RuntimeError(
                "Tool execution returned a ToolMessage with a mismatched call ID."
            )

        return result

    except (ValidationError, ToolDomainError) as error:
        message = (
            f"Invalid tool arguments: {error}"
            if isinstance(error, ValidationError)
            else f"Tool execution error: {error}"
        )
        return ToolMessage(
            content=message,
            name=name,
            tool_call_id=call_id,
            status="error",
        )
    except RetrievalError as error:
        details = [f"Retrieval {type(error).__name__} from {error.provider}."]
        if error.status_code is not None:
            details.append(f"HTTP status: {error.status_code}.")
        if getattr(error, "retry_after", None) is not None:
            details.append(f"Retry-After: {error.retry_after}.")
        return ToolMessage(
            content=" ".join(details),
            name=name,
            tool_call_id=call_id,
            status="error",
        )
