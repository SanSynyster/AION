from unittest.mock import Mock

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, StructuredTool

from aion.tool_execution import execute_tool_call
from aion.tools import ToolDomainError, calculate_accuracy, calculate_mean


def call(name="calculate_mean", args=None, call_id="call-001"):
    return {
        "name": name,
        "args": {"values": [1, 2, 3]} if args is None else args,
        "id": call_id,
        "type": "tool_call",
    }


REGISTRY = {
    calculate_mean.name: calculate_mean,
    calculate_accuracy.name: calculate_accuracy,
}


def test_successful_execution_returns_matching_tool_message():
    result = execute_tool_call(call(), REGISTRY)

    assert isinstance(result, ToolMessage)
    assert result.content == "2.0"
    assert result.status == "success"
    assert result.name == "calculate_mean"
    assert result.tool_call_id == "call-001"


def test_unknown_tool_returns_associated_error_message():
    result = execute_tool_call(call("missing_tool", {}), REGISTRY)

    assert result.status == "error"
    assert result.content == "Unknown tool: missing_tool"
    assert result.tool_call_id == "call-001"


def test_invalid_schema_arguments_return_error_message():
    result = execute_tool_call(
        call(args={"values": ["not numeric"]}),
        REGISTRY,
    )

    assert result.status == "error"
    assert result.content.startswith("Invalid tool arguments:")
    assert result.tool_call_id == "call-001"


def test_domain_error_returns_error_message():
    result = execute_tool_call(
        call("calculate_accuracy", {"correct_predictions": 2, "total_predictions": 0}),
        REGISTRY,
    )

    assert result.status == "error"
    assert "Total predictions must be positive" in result.content
    assert result.tool_call_id == "call-001"
    assert isinstance(ToolDomainError("domain"), ValueError)


@pytest.mark.parametrize(
    ("malformed_request", "error_type"),
    [
        (None, TypeError),
        ({}, ValueError),
        ({"name": "", "id": "id", "args": {}, "type": "tool_call"}, ValueError),
        ({"name": "tool", "id": "id", "args": [], "type": "tool_call"}, TypeError),
        ({"name": "tool", "id": "id", "args": {}}, ValueError),
    ],
)
def test_malformed_requests_are_rejected(malformed_request, error_type):
    with pytest.raises(error_type):
        execute_tool_call(malformed_request, REGISTRY)  # type: ignore[arg-type]


@pytest.mark.parametrize("call_id", [None, "", "   "])
def test_missing_or_empty_call_ids_are_rejected(call_id):
    with pytest.raises(ValueError, match="non-empty ID"):
        execute_tool_call(call(call_id=call_id), REGISTRY)  # type: ignore[arg-type]


@pytest.mark.parametrize("error", [RuntimeError("runtime defect"), ValueError("bug")])
def test_unexpected_tool_errors_are_not_disguised(error):
    def explode(values: list[int]) -> float:
        raise error

    tool = StructuredTool.from_function(
        explode,
        name="explode",
        description="Raises unexpectedly.",
    )

    with pytest.raises(type(error), match=str(error)):
        execute_tool_call(call("explode", {"values": [1]}), {"explode": tool})


def test_mismatched_tool_message_id_is_not_returned():
    tool = Mock(spec=BaseTool)
    tool.invoke.return_value = ToolMessage(
        content="wrong association",
        name="calculate_mean",
        tool_call_id="other-id",
    )

    with pytest.raises(RuntimeError, match="mismatched call ID"):
        execute_tool_call(call(), {"calculate_mean": tool})
