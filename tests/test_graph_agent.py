from unittest.mock import Mock

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph

from aion.agent import run_agent
from aion.graph_agent import (
    AgentState,
    build_agent_graph,
    create_model_node,
    create_tool_node,
    initial_agent_state,
    route_model_response,
)
from aion.tools import calculate_accuracy, calculate_mean, calculate_percentage_change


def tool_call(call_id="mean-1"):
    return {
        "name": "calculate_mean",
        "args": {"values": [12, 18, 24, 30]},
        "id": call_id,
        "type": "tool_call",
    }


def fake_model(response):
    captured = {"contexts": []}

    def respond(messages):
        captured["contexts"].append(messages)
        return response

    model = Mock(spec=BaseChatModel)
    model.bind_tools.return_value = RunnableLambda(respond)
    return model, captured


def sequenced_model(*responses):
    captured = {"contexts": []}
    iterator = iter(responses)

    def respond(messages):
        captured["contexts"].append(list(messages))
        return next(iterator)

    model = Mock(spec=BaseChatModel)
    model.bind_tools.return_value = RunnableLambda(respond)
    return model, captured


def invoke_node(model, state):
    builder = StateGraph(AgentState)
    builder.add_node("invoke_model", create_model_node(model, [calculate_mean]))
    builder.add_edge(START, "invoke_model")
    builder.add_edge("invoke_model", END)
    return builder.compile().invoke(state)


def usage(input_tokens=10, output_tokens=4):
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


def tool_message_for(messages, call_id):
    return next(
        message
        for message in messages
        if isinstance(message, ToolMessage) and message.tool_call_id == call_id
    )


def test_fresh_agent_state_initialises_usage_and_mutable_history():
    first = initial_agent_state("First question")
    second = initial_agent_state("Second question")
    assert first["usage_complete"] is True
    assert first["model_calls"] == first["tool_calls"] == 0
    first["messages"].append(AIMessage(content="extra"))
    assert len(second["messages"]) == 2
    assert second["messages"][-1].text == "Second question"


def test_model_node_binds_once_and_returns_reducer_updates():
    response = AIMessage(
        content="",
        tool_calls=[tool_call()],
        usage_metadata=usage(),
    )
    model, _ = fake_model(response)
    tools = [calculate_mean]
    node = create_model_node(model, tools)
    model.bind_tools.assert_called_once_with(tools)
    state = initial_agent_state("Calculate the mean.")
    result = node(state)
    assert result["messages"] == [response]
    assert result["status"] == "running"
    assert result["model_calls"] == 1
    assert result["input_tokens"] == 10
    assert result["output_tokens"] == 4
    assert result["usage_complete"] is True
    accumulated = invoke_node(model, state)
    assert accumulated["model_calls"] == 1
    assert accumulated["messages"][:-1] == state["messages"]
    assert accumulated["messages"][-1] == response
    assert accumulated["tool_calls"] == 0
    assert accumulated["status"] == "running"


def test_model_node_missing_usage_is_unavailable_and_incomplete():
    model, _ = fake_model(AIMessage(content="No usage metadata."))
    result = invoke_node(model, initial_agent_state("Question"))
    assert result["input_tokens"] is None
    assert result["output_tokens"] is None
    assert result["usage_complete"] is False


def test_model_node_preserves_cumulative_usage_incompleteness():
    model, _ = fake_model(
        AIMessage(content="Measured response.", usage_metadata=usage(3, 2))
    )
    state = initial_agent_state("Question")
    state["usage_complete"] = False
    state["input_tokens"] = 9
    state["output_tokens"] = 5
    result = invoke_node(model, state)
    assert result["input_tokens"] == 12
    assert result["output_tokens"] == 7
    assert result["usage_complete"] is False


def test_direct_answer_agent_graph_finishes_in_one_model_call():
    model, _ = sequenced_model(
        AIMessage(content="Overfitting harms generalisation.", usage_metadata=usage())
    )
    result = build_agent_graph(model, [calculate_mean]).invoke(
        initial_agent_state("Explain overfitting.")
    )
    assert result["status"] == "completed"
    assert result["answer"] == "Overfitting harms generalisation."
    assert result["model_calls"] == 1
    assert result["tool_calls"] == 0
    assert result["trace_complete"] and result["history_protocol_valid"]


def test_single_tool_executes_and_result_returns_to_next_model_call():
    call_id = "mean-one"
    model, captured = sequenced_model(
        AIMessage(content="", tool_calls=[tool_call(call_id)], usage_metadata=usage()),
        AIMessage(content="The mean is 21.", usage_metadata=usage(12, 3)),
    )
    result = build_agent_graph(model, [calculate_mean]).invoke(
        initial_agent_state("Calculate the mean.")
    )
    tool_result = tool_message_for(result["messages"], call_id)
    assert result["status"] == "completed"
    assert result["answer"] == "The mean is 21."
    assert tool_result.content == "21.0"
    assert tool_result.tool_call_id == call_id
    assert result["model_calls"] == 2
    assert result["tool_calls"] == 1
    assert result["tool_errors"] == 0
    assert result["input_tokens"] == 22
    assert result["output_tokens"] == 7
    assert result["usage_complete"] is True
    assert captured["contexts"][1][-1].tool_call_id == call_id
    assert result["trace_complete"] and result["history_protocol_valid"]


def test_independent_tool_batch_executes_sequentially_with_associations():
    calls = [
        tool_call("mean-batch-1"),
        {
            "name": "calculate_percentage_change",
            "args": {"old_value": 120, "new_value": 150},
            "id": "change-batch-2",
            "type": "tool_call",
        },
    ]
    model, captured = sequenced_model(
        AIMessage(content="", tool_calls=calls, usage_metadata=usage()),
        AIMessage(content="Both calculations returned 21.", usage_metadata=usage()),
    )
    result = build_agent_graph(
        model, [calculate_mean, calculate_percentage_change]
    ).invoke(initial_agent_state("Calculate independent results."))
    assert result["status"] == "completed"
    assert result["tool_calls"] == 2
    assert [
        tool_message_for(result["messages"], call["id"]).tool_call_id for call in calls
    ] == ["mean-batch-1", "change-batch-2"]
    assert [
        tool_message_for(result["messages"], call["id"]).content for call in calls
    ] == ["21.0", "25.0"]
    assert (
        sum(isinstance(message, ToolMessage) for message in captured["contexts"][1])
        == 2
    )
    assert result["model_calls"] == 2
    assert result["usage_complete"] is True


def test_dependent_tool_request_occurs_after_prior_tool_message():
    first_id = "mean-dependent"
    second_id = "change-dependent"
    mean_call = {
        "name": "calculate_mean",
        "args": {"values": [70, 80, 90]},
        "id": first_id,
        "type": "tool_call",
    }
    model, captured = sequenced_model(
        AIMessage(
            content="",
            tool_calls=[mean_call],
            usage_metadata=usage(11, 4),
        ),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "calculate_percentage_change",
                    "args": {"old_value": 80, "new_value": 92},
                    "id": second_id,
                    "type": "tool_call",
                }
            ],
            usage_metadata=usage(15, 5),
        ),
        AIMessage(content="Mean 80%; increase 15%.", usage_metadata=usage(20, 6)),
    )
    result = build_agent_graph(
        model, [calculate_mean, calculate_percentage_change]
    ).invoke(initial_agent_state("Dependent calculation."))
    first_result = tool_message_for(result["messages"], first_id)
    second_result = tool_message_for(result["messages"], second_id)
    later_ai_index = next(
        index
        for index, message in enumerate(result["messages"])
        if isinstance(message, AIMessage)
        and any(call["id"] == second_id for call in message.tool_calls)
    )
    assert result["status"] == "completed"
    assert first_result.content == "80.0"
    assert float(second_result.content) == pytest.approx(15.0)
    assert result["messages"].index(first_result) < later_ai_index
    assert captured["contexts"][1][-1].tool_call_id == first_id
    assert result["model_calls"] == 3
    assert result["tool_calls"] == 2
    assert result["input_tokens"] == 46
    assert result["output_tokens"] == 15


def test_expected_tool_error_is_associated_and_protocol_remains_valid():
    call = {
        "name": "calculate_mean",
        "args": {"values": []},
        "id": "mean-error",
        "type": "tool_call",
    }
    model, _ = sequenced_model(
        AIMessage(content="", tool_calls=[call], usage_metadata=usage()),
        AIMessage(content="The mean could not be calculated.", usage_metadata=usage()),
    )
    result = build_agent_graph(model, [calculate_mean]).invoke(
        initial_agent_state("Calculate an empty mean.")
    )
    tool_result = tool_message_for(result["messages"], "mean-error")
    assert result["status"] == "completed"
    assert tool_result.status == "error"
    assert result["tool_calls"] == result["tool_errors"] == 1
    assert result["trace_complete"] and result["history_protocol_valid"]


def test_tool_node_rejects_duplicate_registration():
    with pytest.raises(ValueError, match="Tool names must be unique"):
        create_tool_node([calculate_mean, calculate_mean])


@pytest.mark.parametrize(
    "calls",
    [
        [tool_call("duplicate"), tool_call("duplicate")],
        [{**tool_call("missing"), "id": None}],
    ],
)
def test_invalid_tool_batch_is_rejected_before_any_execution(calls):
    executions = Mock(wraps=calculate_mean.invoke)
    tracked_tool = calculate_mean.model_copy(update={"func": executions})
    response = AIMessage(content="", tool_calls=[tool_call("valid")])
    object.__setattr__(response, "tool_calls", calls)
    model, _ = sequenced_model(response)
    result = build_agent_graph(model, [tracked_tool]).invoke(
        initial_agent_state("Malformed batch.")
    )
    assert result["status"] == "invalid_tool_calls"
    assert result["tool_calls"] == 0
    assert executions.call_count == 0
    assert not any(isinstance(message, ToolMessage) for message in result["messages"])
    assert not result["trace_complete"]
    assert not result["history_protocol_valid"]


def test_batch_with_valid_and_invalid_calls_never_executes_valid_member():
    executions = Mock(wraps=calculate_mean.invoke)
    tracked_tool = calculate_mean.model_copy(update={"func": executions})
    response = AIMessage(content="", tool_calls=[tool_call("valid-member")])
    object.__setattr__(
        response,
        "invalid_tool_calls",
        [
            {
                "name": "calculate_mean",
                "args": "{invalid json",
                "id": "invalid-member",
                "error": "parse error",
                "type": "invalid_tool_call",
            }
        ],
    )
    model, _ = sequenced_model(response)
    result = build_agent_graph(model, [tracked_tool]).invoke(
        initial_agent_state("Mixed valid and invalid batch.")
    )
    assert result["status"] == "invalid_tool_calls"
    assert result["tool_calls"] == 0
    assert executions.call_count == 0
    assert not any(isinstance(message, ToolMessage) for message in result["messages"])


def test_tool_node_requires_latest_ai_message_with_requests():
    node = create_tool_node([calculate_mean])
    state = initial_agent_state("No request.")
    with pytest.raises(ValueError, match="latest AIMessage"):
        node(state)


def test_model_limit_stops_before_another_model_invocation():
    model, captured = sequenced_model(
        AIMessage(
            content="", tool_calls=[tool_call("last-model")], usage_metadata=usage()
        )
    )
    state = initial_agent_state("One model call maximum.", max_model_calls=1)
    result = build_agent_graph(model, [calculate_mean]).invoke(state)
    assert result["status"] == "model_limit"
    assert result["model_calls"] == 1
    assert result["tool_calls"] == 1
    assert result["trace_complete"] and result["history_protocol_valid"]
    assert len(captured["contexts"]) == 1


def test_final_answer_on_last_permitted_model_call_is_completed():
    model, captured = sequenced_model(
        AIMessage(
            content="", tool_calls=[tool_call("boundary-mean")], usage_metadata=usage()
        ),
        AIMessage(content="The mean is 21.", usage_metadata=usage()),
    )
    result = build_agent_graph(model, [calculate_mean]).invoke(
        initial_agent_state("Complete on model-call boundary.", max_model_calls=2)
    )
    assert result["status"] == "completed"
    assert result["model_calls"] == 2
    assert result["tool_calls"] == 1
    assert result["answer"] == "The mean is 21."
    assert result["trace_complete"] and result["history_protocol_valid"]
    assert len(captured["contexts"]) == 2


def test_repeated_expected_errors_stop_at_model_budget():
    responses = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "calculate_accuracy",
                    "args": {"correct_predictions": 100, "total_predictions": 85},
                    "id": f"repeated-error-{index}",
                    "type": "tool_call",
                }
            ],
            usage_metadata=usage(),
        )
        for index in range(3)
    ]
    model, captured = sequenced_model(*responses)
    result = build_agent_graph(model, [calculate_accuracy]).invoke(
        initial_agent_state(
            "Repeat an invalid accuracy request.",
            max_model_calls=3,
            max_tool_calls=5,
        )
    )
    error_results = [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage) and message.status == "error"
    ]
    assert result["status"] == "model_limit"
    assert result["model_calls"] == result["tool_calls"] == 3
    assert result["tool_errors"] == 3
    assert result["rejected_tool_calls"] == 0
    assert len(error_results) == 3
    assert all(message.tool_call_id for message in error_results)
    assert result["trace_complete"] and result["history_protocol_valid"]
    assert len(captured["contexts"]) == 3


def test_partially_consumed_tool_budget_rejects_remaining_batch_atomically():
    mean_execution = Mock(wraps=calculate_mean.func)
    change_execution = Mock(wraps=calculate_percentage_change.func)
    mean_tool = calculate_mean.model_copy(update={"func": mean_execution})
    change_tool = calculate_percentage_change.model_copy(
        update={"func": change_execution}
    )
    next_batch = [
        tool_call("partial-budget-2"),
        {
            "name": "calculate_percentage_change",
            "args": {"old_value": 120, "new_value": 150},
            "id": "partial-budget-3",
            "type": "tool_call",
        },
    ]
    model, captured = sequenced_model(
        AIMessage(
            content="",
            tool_calls=[tool_call("partial-budget-1")],
            usage_metadata=usage(),
        ),
        AIMessage(content="", tool_calls=next_batch, usage_metadata=usage()),
    )
    result = build_agent_graph(model, [mean_tool, change_tool]).invoke(
        initial_agent_state(
            "One call admitted before a two-call batch.", max_tool_calls=2
        )
    )
    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert result["status"] == "tool_limit"
    assert result["tool_calls"] == 1
    assert result["rejected_tool_calls"] == 2
    assert result["tool_errors"] == 0
    assert mean_execution.call_count == 1
    assert change_execution.call_count == 0
    assert [message.tool_call_id for message in tool_messages] == [
        "partial-budget-1",
        "partial-budget-2",
        "partial-budget-3",
    ]
    assert [message.status for message in tool_messages] == [
        "success",
        "error",
        "error",
    ]
    assert result["trace_complete"] and result["history_protocol_valid"]
    assert len(captured["contexts"]) == 2


def test_unexpected_tool_exception_propagates_from_graph():
    from langchain_core.tools import StructuredTool

    def explode(value: int) -> int:
        raise RuntimeError("unexpected tool failure")

    failing_tool = StructuredTool.from_function(
        explode,
        name="explode",
        description="Raise an unexpected execution exception.",
    )
    model, _ = sequenced_model(
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "explode",
                    "args": {"value": 1},
                    "id": "explode-1",
                    "type": "tool_call",
                }
            ],
            usage_metadata=usage(),
        )
    )
    with pytest.raises(RuntimeError, match="unexpected tool failure"):
        build_agent_graph(model, [failing_tool]).invoke(
            initial_agent_state("Trigger an implementation exception.")
        )


def test_graph_and_manual_agent_agree_at_model_limit_boundary():
    response = AIMessage(
        content="",
        tool_calls=[tool_call("manual-graph-boundary")],
        usage_metadata=usage(),
    )
    graph_model, _ = sequenced_model(response)
    manual_model, _ = sequenced_model(response)
    graph_result = build_agent_graph(graph_model, [calculate_mean]).invoke(
        initial_agent_state("Boundary comparison.", max_model_calls=1)
    )
    manual_result = run_agent(
        manual_model,
        [calculate_mean],
        "Boundary comparison.",
        max_model_calls=1,
    )
    assert graph_result["status"] == manual_result.status == "model_limit"
    assert graph_result["model_calls"] == manual_result.model_calls == 1
    assert graph_result["tool_calls"] == manual_result.tool_calls == 1
    assert graph_result["tool_errors"] == manual_result.tool_errors == 0
    assert graph_result["rejected_tool_calls"] == manual_result.rejected_tool_calls == 0
    assert graph_result["trace_complete"] == manual_result.trace_complete
    assert (
        graph_result["history_protocol_valid"] == manual_result.history_protocol_valid
    )


def test_model_limit_is_checked_before_initial_invocation_too():
    model, captured = sequenced_model(
        AIMessage(content="Should never be invoked.", usage_metadata=usage())
    )
    state = initial_agent_state("Already at model limit.", max_model_calls=1)
    state["model_calls"] = 1
    result = build_agent_graph(model, [calculate_mean]).invoke(state)
    assert result["status"] == "model_limit"
    assert result["model_calls"] == 1
    assert captured["contexts"] == []


def test_tool_budget_rejects_entire_batch_with_associated_messages():
    calls = [tool_call("budget-1"), tool_call("budget-2")]
    executions = Mock(wraps=calculate_mean.invoke)
    tracked_tool = calculate_mean.model_copy(update={"func": executions})
    model, captured = sequenced_model(
        AIMessage(content="", tool_calls=calls, usage_metadata=usage())
    )
    result = build_agent_graph(model, [tracked_tool]).invoke(
        initial_agent_state("Tool budget one.", max_tool_calls=1)
    )
    rejected = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert result["status"] == "tool_limit"
    assert result["tool_calls"] == result["tool_errors"] == 0
    assert result["rejected_tool_calls"] == 2
    assert executions.call_count == 0
    assert [message.tool_call_id for message in rejected] == ["budget-1", "budget-2"]
    assert all(message.status == "error" for message in rejected)
    assert result["trace_complete"] and result["history_protocol_valid"]
    assert len(captured["contexts"]) == 1


def test_tool_node_rejects_duplicate_ids_from_prior_invocation():
    model, _ = sequenced_model(
        AIMessage(content="", tool_calls=[tool_call("reused")], usage_metadata=usage()),
        AIMessage(content="", tool_calls=[tool_call("reused")], usage_metadata=usage()),
    )
    result = build_agent_graph(model, [calculate_mean]).invoke(
        initial_agent_state("Duplicate across turns.")
    )
    assert result["status"] == "invalid_tool_calls"
    assert result["model_calls"] == 2
    assert result["tool_calls"] == 1
    assert not result["trace_complete"]
    assert not result["history_protocol_valid"]


@pytest.mark.parametrize(
    ("include_reasoning", "should_include"), [(True, True), (False, False)]
)
def test_model_node_respects_reasoning_history_setting(
    include_reasoning, should_include
):
    model, captured = fake_model(AIMessage(content="Done."))
    state = initial_agent_state("Question", include_reasoning_history=include_reasoning)
    prior = AIMessage(
        content="Prior visible message.",
        additional_kwargs={"reasoning_content": "private trace"},
    )
    state["messages"].append(prior)
    result = invoke_node(model, state)
    prior_in_context = next(
        message for message in captured["contexts"][0] if isinstance(message, AIMessage)
    )
    assert ("reasoning_content" in prior_in_context.additional_kwargs) is should_include
    assert (
        state["messages"][-1].additional_kwargs["reasoning_content"] == "private trace"
    )
    assert result["messages"][-1].text == "Done."


@pytest.mark.parametrize(
    ("include_reasoning", "reasoning_retained"), [(True, True), (False, False)]
)
def test_graph_filters_only_subsequent_inference_copy_and_preserves_full_trace(
    include_reasoning, reasoning_retained
):
    call_id = "reasoning-filter-mean"
    first = AIMessage(
        content="I will calculate the mean.",
        additional_kwargs={"reasoning_content": "private trace"},
        tool_calls=[tool_call(call_id)],
        usage_metadata=usage(11, 4),
    )
    second = AIMessage(
        content="The mean is 21.",
        usage_metadata=usage(13, 3),
    )
    model, captured = sequenced_model(first, second)
    result = build_agent_graph(model, [calculate_mean]).invoke(
        initial_agent_state(
            "Calculate the mean.", include_reasoning_history=include_reasoning
        )
    )

    second_context_ai = next(
        message for message in captured["contexts"][1] if isinstance(message, AIMessage)
    )
    stored_first = next(
        message
        for message in result["messages"]
        if isinstance(message, AIMessage)
        and call_id in [call["id"] for call in message.tool_calls]
    )
    tool_result = tool_message_for(result["messages"], call_id)

    assert (
        "reasoning_content" in second_context_ai.additional_kwargs
    ) is reasoning_retained
    assert stored_first.additional_kwargs["reasoning_content"] == "private trace"
    assert second_context_ai.text == stored_first.text
    assert second_context_ai.tool_calls == stored_first.tool_calls
    assert tool_result.tool_call_id == call_id
    assert any(message is tool_result for message in captured["contexts"][1])
    assert result["messages"].index(stored_first) < result["messages"].index(
        tool_result
    )
    assert result["model_calls"] == 2
    assert result["tool_calls"] == 1
    assert result["input_tokens"] == 24
    assert result["output_tokens"] == 7
    assert result["usage_complete"] is True
    assert result["trace_complete"] and result["history_protocol_valid"]


def test_model_node_requires_ai_message_response():
    model, _ = fake_model(HumanMessage(content="Unexpected"))
    with pytest.raises(TypeError, match="Expected an AIMessage"):
        invoke_node(model, initial_agent_state("Question"))


def test_route_direct_answer():
    state = initial_agent_state("Question")
    state["messages"].append(AIMessage(content="Answer"))
    assert route_model_response(state) == "answer"


def test_route_tool_request():
    state = initial_agent_state("Question")
    state["messages"].append(AIMessage(content="", tool_calls=[tool_call()]))
    assert route_model_response(state) == "tools"


def test_route_invalid_tool_call():
    malformed = {
        "name": "calculate_mean",
        "args": "{invalid json",
        "id": None,
        "error": "parse error",
        "type": "invalid_tool_call",
    }
    state = initial_agent_state("Question")
    state["messages"].append(AIMessage(content="", invalid_tool_calls=[malformed]))
    assert route_model_response(state) == "invalid"


def test_invalid_tool_calls_take_priority_over_valid_calls():
    malformed = {
        "name": "calculate_mean",
        "args": "{invalid json",
        "id": None,
        "error": "parse error",
        "type": "invalid_tool_call",
    }
    state = initial_agent_state("Question")
    state["messages"].append(
        AIMessage(content="", tool_calls=[tool_call()], invalid_tool_calls=[malformed])
    )
    assert route_model_response(state) == "invalid"


def test_route_requires_latest_message_to_be_ai_message():
    with pytest.raises(TypeError, match="latest conversation message"):
        route_model_response(initial_agent_state("Question"))
    state = initial_agent_state("Question")
    state["messages"] = []
    with pytest.raises(TypeError, match="latest conversation message"):
        route_model_response(state)


@pytest.mark.parametrize(
    ("response", "expected_route", "expected_status", "trace", "protocol"),
    [
        (
            AIMessage(content="", tool_calls=[tool_call()], usage_metadata=usage()),
            "tools",
            "tool_requested",
            False,
            False,
        ),
        (
            AIMessage(
                content="",
                invalid_tool_calls=[
                    {
                        "name": "calculate_mean",
                        "args": "{broken",
                        "id": None,
                        "error": "parse error",
                        "type": "invalid_tool_call",
                    }
                ],
                usage_metadata=usage(),
            ),
            "invalid",
            "invalid_tool_calls",
            False,
            False,
        ),
        (
            AIMessage(
                content="Overfitting is fitting noise, harming generalisation.",
                usage_metadata=usage(),
            ),
            "answer",
            "completed",
            True,
            True,
        ),
    ],
)
def test_experiment_terminal_branches_never_execute_tools(
    response, expected_route, expected_status, trace, protocol
):
    from langgraph.graph import END, START, StateGraph

    model, _ = fake_model(response)
    builder = StateGraph(AgentState)
    builder.add_node("invoke_model", create_model_node(model, [calculate_mean]))
    builder.add_node(
        "inspect_tool_request",
        lambda state: {
            "status": "tool_requested",
            "trace_complete": False,
            "history_protocol_valid": False,
        },
    )
    builder.add_node(
        "reject_invalid_calls",
        lambda state: {
            "status": "invalid_tool_calls",
            "trace_complete": False,
            "history_protocol_valid": False,
        },
    )
    builder.add_node(
        "finalise_answer",
        lambda state: {
            "answer": str(state["messages"][-1].text),
            "status": "completed",
        },
    )
    builder.add_edge(START, "invoke_model")
    builder.add_conditional_edges(
        "invoke_model",
        route_model_response,
        {
            "tools": "inspect_tool_request",
            "invalid": "reject_invalid_calls",
            "answer": "finalise_answer",
        },
    )
    for terminal in ("inspect_tool_request", "reject_invalid_calls", "finalise_answer"):
        builder.add_edge(terminal, END)
    result = builder.compile().invoke(initial_agent_state("Question"))

    assert route_model_response(result) == expected_route
    assert result["status"] == expected_status
    assert result["model_calls"] == 1
    assert result["tool_calls"] == 0
    assert not any(isinstance(message, ToolMessage) for message in result["messages"])
    assert result["trace_complete"] is trace
    assert result["history_protocol_valid"] is protocol
    if expected_route == "answer":
        assert result["answer"]
    if expected_route == "tools":
        assert result["messages"][-1].tool_calls[0]["id"]
