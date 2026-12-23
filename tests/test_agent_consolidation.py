from unittest.mock import Mock

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from aion.agent import run_agent
from aion.graph_agent import build_agent_graph, initial_agent_state


def model_for(*responses):
    iterator = iter(responses)
    model = Mock(spec=BaseChatModel)
    model.bind_tools.return_value = RunnableLambda(lambda _messages: next(iterator))
    return model


def invoke(architecture, *responses):
    model = model_for(*responses)
    if architecture == "manual":
        return run_agent(model, [], "Question")
    return build_agent_graph(model, []).invoke(
        initial_agent_state("Question"), config={"recursion_limit": 50}
    )


def response_with_usage(content, metadata):
    response = AIMessage(content=content)
    object.__setattr__(response, "usage_metadata", metadata)
    return response


@pytest.mark.parametrize("architecture", ["manual", "langgraph"])
def test_agent_usage_known_zero_is_distinct_from_missing(architecture):
    zero = invoke(
        architecture,
        response_with_usage(
            "zero", {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        ),
    )
    values = (
        (zero.input_tokens, zero.output_tokens, zero.total_tokens, zero.usage_complete)
        if architecture == "manual"
        else (
            zero["input_tokens"],
            zero["output_tokens"],
            zero["input_tokens"] + zero["output_tokens"],
            zero["usage_complete"],
        )
    )
    assert values == (0, 0, 0, True)

    missing = invoke(architecture, AIMessage(content="missing"))
    if architecture == "manual":
        assert (missing.input_tokens, missing.output_tokens, missing.total_tokens) == (
            None,
            None,
            None,
        )
        assert missing.usage_complete is False
    else:
        assert (missing["input_tokens"], missing["output_tokens"]) == (None, None)
        assert missing["input_tokens"] is None
        assert missing["usage_complete"] is False


@pytest.mark.parametrize("architecture", ["manual", "langgraph"])
@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({"input_tokens": 9}, (9, None, None, False)),
        ({"output_tokens": 4}, (None, 4, None, False)),
        (
            {"input_tokens": 9, "output_tokens": 4, "total_tokens": 13},
            (9, 4, 13, True),
        ),
    ],
)
def test_agent_usage_partial_counts_are_preserved_per_counter(
    architecture, metadata, expected
):
    result = invoke(architecture, response_with_usage("answer", metadata))
    if architecture == "manual":
        observed = (
            result.input_tokens,
            result.output_tokens,
            result.total_tokens,
            result.usage_complete,
        )
    else:
        total = (
            result["input_tokens"] + result["output_tokens"]
            if result["input_tokens"] is not None
            and result["output_tokens"] is not None
            else None
        )
        observed = (
            result["input_tokens"],
            result["output_tokens"],
            total,
            result["usage_complete"],
        )
    assert observed == expected


@pytest.mark.parametrize("architecture", ["manual", "langgraph"])
@pytest.mark.parametrize(
    "responses",
    [
        [
            AIMessage(content="missing"),
            AIMessage(
                content="measured",
                usage_metadata={
                    "input_tokens": 5,
                    "output_tokens": 2,
                    "total_tokens": 7,
                },
            ),
        ],
        [
            AIMessage(
                content="measured",
                usage_metadata={
                    "input_tokens": 5,
                    "output_tokens": 2,
                    "total_tokens": 7,
                },
            ),
            AIMessage(content="missing"),
        ],
    ],
)
def test_agent_usage_unknown_is_absorbing_across_invocations(architecture, responses):
    # A tool request forces the second response while keeping this test independent
    # of tool execution semantics.
    from langchain_core.messages import ToolCall

    first, second = responses
    if first.content == "missing":
        first = AIMessage(
            content="",
            tool_calls=[
                ToolCall(name="unknown", args={}, id="unknown-call", type="tool_call")
            ],
        )
    else:
        first = AIMessage(
            content="",
            tool_calls=[
                ToolCall(name="unknown", args={}, id="unknown-call", type="tool_call")
            ],
            usage_metadata=first.usage_metadata,
        )
    result = invoke(architecture, first, second)
    if architecture == "manual":
        assert result.input_tokens is None
        assert result.output_tokens is None
        assert result.total_tokens is None
        assert result.usage_complete is False
    else:
        assert result["input_tokens"] is None
        assert result["output_tokens"] is None
        assert result["usage_complete"] is False


@pytest.mark.parametrize("architecture", ["manual", "langgraph"])
@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("max_model_calls", 0, ValueError),
        ("max_model_calls", -1, ValueError),
        ("max_model_calls", True, TypeError),
        ("max_model_calls", 1.5, TypeError),
        ("max_model_calls", "2", TypeError),
        ("max_tool_calls", 0, ValueError),
        ("max_tool_calls", False, TypeError),
        ("max_tool_calls", 2.0, TypeError),
        ("max_tool_calls", "10", TypeError),
    ],
)
def test_budget_types_match_and_reject_before_model_invocation(
    architecture, field, value, error
):
    model = model_for(AIMessage(content="must not run"))
    with pytest.raises(error, match="positive integer"):
        if architecture == "manual":
            run_agent(model, [], "Question", **{field: value})
        else:
            initial_agent_state("Question", **{field: value})
    model.bind_tools.assert_not_called()


@pytest.mark.parametrize("field", ["max_model_calls", "max_tool_calls"])
@pytest.mark.parametrize("value", [False, 1.5, "3", 0, -1])
def test_raw_graph_invocation_rejects_invalid_budget_before_model_call(field, value):
    called = []
    model = Mock(spec=BaseChatModel)
    model.bind_tools.return_value = RunnableLambda(
        lambda _messages: called.append(True)
    )
    graph = build_agent_graph(model, [])
    state = initial_agent_state("Question")
    state[field] = value
    expected_error = TypeError if type(value) is not int else ValueError
    with pytest.raises(expected_error, match="positive integer"):
        graph.invoke(state, config={"recursion_limit": 50})
    assert called == []
