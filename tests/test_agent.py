from unittest.mock import Mock

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool

from aion.agent import run_agent
from aion.tools import calculate_accuracy, calculate_mean, calculate_percentage_change


def tool_call(name, arguments, call_id):
    return {
        "name": name,
        "args": arguments,
        "id": call_id,
        "type": "tool_call",
    }


def message(*calls, content="", usage=None, additional_kwargs=None):
    return AIMessage(
        content=content,
        tool_calls=list(calls),
        usage_metadata=usage,
        additional_kwargs=additional_kwargs or {},
    )


def fake_model(*responses):
    contexts = []
    response_iterator = iter(responses)

    def respond(context):
        contexts.append(context)
        return next(response_iterator)

    model = Mock(spec=BaseChatModel)
    model.bind_tools.return_value = RunnableLambda(respond)
    return model, contexts


def test_direct_conceptual_answer_completes_without_tool_calls():
    model, _ = fake_model(message(content="Overfitting harms generalisation."))

    result = run_agent(model, [], "Explain overfitting.")

    assert result.status == "completed"
    assert result.answer == "Overfitting harms generalisation."
    assert result.model_calls == 1
    assert result.tool_calls == 0
    assert result.trace_complete
    assert result.history_protocol_valid


def test_single_tool_call_is_followed_by_tool_result_and_final_answer():
    model, _ = fake_model(
        message(tool_call("calculate_mean", {"values": [1, 2, 3]}, "mean-1")),
        message(content="The mean is 2."),
    )

    result = run_agent(
        model,
        [calculate_mean],
        "Calculate the mean.",
        max_tool_calls=1,
    )

    assert result.status == "completed"
    assert result.tool_calls == 1
    assert result.tool_errors == 0
    assert result.messages[2].tool_calls[0]["id"] == "mean-1"
    assert isinstance(result.messages[3], ToolMessage)
    assert result.messages[3].content == "2.0"
    assert result.messages[3].tool_call_id == "mean-1"
    assert result.messages[4].text == "The mean is 2."


def test_multiple_independent_tool_requests_are_executed_and_associated():
    model, _ = fake_model(
        message(
            tool_call(
                "calculate_accuracy",
                {"correct_predictions": 72, "total_predictions": 90},
                "accuracy-1",
            ),
            tool_call("calculate_mean", {"values": [8, 12, 16]}, "mean-1"),
        ),
        message(content="Accuracy is 80%; mean response time is 12 seconds."),
    )

    result = run_agent(
        model,
        [calculate_accuracy, calculate_mean],
        "Calculate accuracy and mean.",
    )

    tool_results = [m for m in result.messages if isinstance(m, ToolMessage)]
    assert result.status == "completed"
    assert result.tool_calls == 2
    assert [(m.tool_call_id, m.content) for m in tool_results] == [
        ("accuracy-1", "80.0"),
        ("mean-1", "12.0"),
    ]


def test_dependent_tool_calls_execute_across_model_invocations():
    model, contexts = fake_model(
        message(tool_call("calculate_mean", {"values": [40, 60, 80]}, "mean-1")),
        message(
            tool_call(
                "calculate_percentage_change",
                {"old_value": 60, "new_value": 75},
                "change-1",
            )
        ),
        message(content="Mean 60; relative improvement 25%."),
    )

    result = run_agent(
        model,
        [calculate_mean, calculate_percentage_change],
        "Calculate the dependent results.",
    )

    assert result.status == "completed"
    assert result.model_calls == 3
    assert result.tool_calls == 2
    assert contexts[1][-1].tool_call_id == "mean-1"
    assert contexts[2][-1].tool_call_id == "change-1"
    assert result.trace_complete


def test_model_can_recover_after_tool_domain_error():
    model, contexts = fake_model(
        message(
            tool_call(
                "calculate_accuracy",
                {"correct_predictions": 100, "total_predictions": 85},
                "bad-accuracy",
            )
        ),
        message(
            tool_call(
                "calculate_accuracy",
                {"correct_predictions": 85, "total_predictions": 100},
                "good-accuracy",
            )
        ),
        message(content="Accuracy is 85%."),
    )

    result = run_agent(
        model,
        [calculate_accuracy],
        "Calculate the accuracy for 85 correct out of 100.",
    )

    assert result.status == "completed"
    assert result.tool_calls == 2
    assert result.tool_errors == 1
    assert contexts[1][-1].tool_call_id == "bad-accuracy"
    assert "Correct predictions must be between" in contexts[1][-1].content
    assert result.messages[-2].tool_call_id == "good-accuracy"


def test_model_invocation_limit_returns_complete_protocol_valid_history():
    model, _ = fake_model(
        message(tool_call("calculate_mean", {"values": [2, 4]}, "mean-1"))
    )

    result = run_agent(
        model,
        [calculate_mean],
        "Calculate the mean.",
        max_tool_calls=1,
        max_model_calls=1,
    )

    assert result.status == "model_limit"
    assert result.model_calls == 1
    assert result.tool_calls == 1
    assert result.trace_complete
    assert result.history_protocol_valid
    assert result.answer is None


def test_tool_budget_rejects_oversized_batch_atomically():
    model, _ = fake_model(
        message(
            tool_call("calculate_mean", {"values": [1, 2]}, "mean-1"),
            tool_call(
                "calculate_accuracy",
                {"correct_predictions": 1, "total_predictions": 2},
                "accuracy-1",
            ),
        )
    )

    result = run_agent(
        model,
        [calculate_mean, calculate_accuracy],
        "Calculate both.",
        max_tool_calls=1,
    )

    tool_results = [m for m in result.messages if isinstance(m, ToolMessage)]
    assert result.status == "tool_limit"
    assert result.tool_calls == 0
    assert result.tool_errors == 0
    assert result.rejected_tool_calls == 2
    assert [m.tool_call_id for m in tool_results] == ["mean-1", "accuracy-1"]
    assert all(
        m.status == "error" and "not executed" in m.content for m in tool_results
    )
    assert result.trace_complete
    assert result.history_protocol_valid


def test_batch_exceeding_remaining_budget_is_fully_rejected():
    model, _ = fake_model(
        message(tool_call("calculate_mean", {"values": [1, 2]}, "first")),
        message(
            tool_call("calculate_mean", {"values": [3, 4]}, "second-a"),
            tool_call(
                "calculate_accuracy",
                {"correct_predictions": 1, "total_predictions": 2},
                "second-b",
            ),
        ),
    )

    result = run_agent(
        model,
        [calculate_mean, calculate_accuracy],
        "Run a batch beyond the remaining budget.",
        max_tool_calls=2,
    )

    results = [m for m in result.messages if isinstance(m, ToolMessage)]
    assert result.status == "tool_limit"
    assert result.tool_calls == 1
    assert result.rejected_tool_calls == 2
    assert [m.tool_call_id for m in results] == ["first", "second-a", "second-b"]
    assert results[0].status == "success"
    assert all(m.status == "error" for m in results[1:])
    assert result.trace_complete and result.history_protocol_valid


@pytest.mark.parametrize(
    ("parameter", "value", "error_type"),
    [
        ("max_model_calls", 0, ValueError),
        ("max_model_calls", -1, ValueError),
        ("max_model_calls", 1.5, TypeError),
        ("max_model_calls", True, TypeError),
        ("max_tool_calls", 0, ValueError),
        ("max_tool_calls", -1, ValueError),
        ("max_tool_calls", 1.5, TypeError),
        ("max_tool_calls", False, TypeError),
    ],
)
def test_invalid_resource_limits_are_rejected(parameter, value, error_type):
    model, _ = fake_model(message(content="unused"))
    kwargs = {parameter: value}

    with pytest.raises(error_type, match="positive integer"):
        run_agent(model, [], "Question", **kwargs)


@pytest.mark.parametrize("invalid_id", ["", None])
def test_malformed_tool_batch_is_rejected_before_any_execution(invalid_id):
    model, _ = fake_model(
        message(
            tool_call("calculate_mean", {"values": [1, 2]}, "valid-first"),
            tool_call("calculate_mean", {"values": [3, 4]}, invalid_id),
        )
    )

    result = run_agent(model, [calculate_mean], "Malformed batch.")

    assert result.status == "invalid_tool_calls"
    assert result.tool_calls == 0
    assert not result.trace_complete
    assert not result.history_protocol_valid
    assert result.termination_reason
    assert not any(isinstance(m, ToolMessage) for m in result.messages)


def test_duplicate_ids_in_batch_are_rejected_before_any_execution():
    model, _ = fake_model(
        message(
            tool_call("calculate_mean", {"values": [1, 2]}, "duplicate"),
            tool_call("calculate_mean", {"values": [3, 4]}, "duplicate"),
        )
    )

    result = run_agent(model, [calculate_mean], "Duplicate ids.")

    assert result.status == "invalid_tool_calls"
    assert result.tool_calls == 0
    assert "Duplicate" in result.termination_reason
    assert not result.history_protocol_valid


def test_duplicate_id_from_prior_invocation_is_rejected():
    model, _ = fake_model(
        message(tool_call("calculate_mean", {"values": [1, 2]}, "duplicate")),
        message(tool_call("calculate_mean", {"values": [3, 4]}, "duplicate")),
    )

    result = run_agent(model, [calculate_mean], "Repeated id.")

    assert result.status == "invalid_tool_calls"
    assert result.tool_calls == 1
    assert result.rejected_tool_calls == 0
    assert not result.history_protocol_valid


def test_invalid_raw_tool_call_marks_terminal_history_incomplete():
    malformed = AIMessage(
        content="",
        invalid_tool_calls=[
            {
                "name": "calculate_mean",
                "args": "{bad json",
                "id": None,
                "error": "parse error",
                "type": "invalid_tool_call",
            }
        ],
    )
    model, _ = fake_model(malformed)

    result = run_agent(model, [calculate_mean], "Malformed arguments.")

    assert result.status == "invalid_tool_calls"
    assert not result.trace_complete
    assert not result.history_protocol_valid


def test_usage_aggregation_marks_missing_metadata_incomplete():
    model, _ = fake_model(
        message(
            tool_call("calculate_mean", {"values": [1, 2]}, "mean-1"),
            usage={"input_tokens": 7, "output_tokens": 3, "total_tokens": 10},
        ),
        message(content="Done."),
    )

    result = run_agent(model, [calculate_mean], "Calculate mean.")

    assert result.input_tokens is None
    assert result.output_tokens is None
    assert result.total_tokens is None
    assert not result.usage_complete


def test_complete_usage_aggregation():
    model, _ = fake_model(
        message(
            tool_call("calculate_mean", {"values": [1, 2]}, "mean-1"),
            usage={"input_tokens": 7, "output_tokens": 3, "total_tokens": 10},
        ),
        message(
            content="Done.",
            usage={"input_tokens": 11, "output_tokens": 5, "total_tokens": 16},
        ),
    )

    result = run_agent(model, [calculate_mean], "Calculate mean.")

    assert result.input_tokens == 18
    assert result.output_tokens == 8
    assert result.usage_complete


def test_default_history_keeps_reasoning_for_next_invocation():
    model, contexts = fake_model(
        message(
            tool_call("calculate_mean", {"values": [1, 2]}, "mean-1"),
            additional_kwargs={"reasoning_content": "prior trace"},
        ),
        message(content="Done."),
    )

    result = run_agent(model, [calculate_mean], "Calculate mean.")

    prior = next(m for m in contexts[1] if isinstance(m, AIMessage))
    assert result.status == "completed"
    assert prior.additional_kwargs["reasoning_content"] == "prior trace"
    assert result.messages[2].additional_kwargs["reasoning_content"] == "prior trace"


def test_empty_visible_answer_is_still_normal_termination():
    model, _ = fake_model(message(content=""))

    result = run_agent(model, [], "Respond with nothing.")

    assert result.status == "completed"
    assert result.answer == ""
    assert result.trace_complete
    assert result.history_protocol_valid


@pytest.mark.parametrize(
    ("call", "expected_error"),
    [
        (tool_call("unknown_tool", {}, "unknown-1"), "Unknown tool"),
        (
            tool_call("calculate_mean", {"values": ["invalid"]}, "schema-1"),
            "Invalid tool arguments",
        ),
    ],
)
def test_tool_errors_flow_through_agent_with_associated_messages(call, expected_error):
    model, _ = fake_model(message(call), message(content="The tool failed."))

    result = run_agent(model, [calculate_mean], "Calculate a mean.")

    tool_result = next(m for m in result.messages if isinstance(m, ToolMessage))
    assert result.status == "completed"
    assert result.tool_calls == 1
    assert result.tool_errors == 1
    assert tool_result.tool_call_id == call["id"]
    assert tool_result.status == "error"
    assert expected_error in tool_result.content


def test_malformed_request_batch_is_not_partially_executed():
    execution = Mock(wraps=calculate_mean.invoke)
    tracked_tool = calculate_mean.model_copy(update={"func": execution})
    response = AIMessage(
        content="",
        tool_calls=[tool_call("calculate_mean", {"values": [1, 2]}, "valid-1")],
        invalid_tool_calls=[
            {
                "name": "calculate_mean",
                "args": "{invalid json",
                "id": "invalid-1",
                "error": "parse error",
                "type": "invalid_tool_call",
            }
        ],
    )
    model, _ = fake_model(response)

    result = run_agent(model, [tracked_tool], "Calculate a mean.")

    assert result.status == "invalid_tool_calls"
    assert result.tool_calls == 0
    assert execution.call_count == 0
    assert not any(isinstance(m, ToolMessage) for m in result.messages)


def test_unexpected_tool_exception_propagates_from_agent():
    def fail(values: list[float]) -> float:
        raise RuntimeError("implementation defect")

    failing_tool = StructuredTool.from_function(
        fail,
        name="failing_tool",
        description="Raises an unexpected implementation error.",
    )
    model, _ = fake_model(
        message(tool_call("failing_tool", {"values": [1]}, "unexpected-1"))
    )

    with pytest.raises(RuntimeError, match="implementation defect"):
        run_agent(model, [failing_tool], "Run the tool.")
