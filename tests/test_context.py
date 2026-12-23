from unittest.mock import Mock

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from aion.agent import run_agent
from aion.context import build_inference_context
from aion.tools import calculate_mean


def tool_request():
    return AIMessage(
        content="I will calculate the mean.",
        additional_kwargs={
            "reasoning_content": "Private reasoning trace.",
            "provider_metadata": {"marker": "preserve"},
        },
        tool_calls=[
            {
                "name": "calculate_mean",
                "args": {"values": [70, 80, 90]},
                "id": "mean-call-001",
                "type": "tool_call",
            }
        ],
    )


def test_full_history_preserves_reasoning_metadata():
    message = tool_request()

    context = build_inference_context([message])

    assert context[0].additional_kwargs["reasoning_content"] == (
        "Private reasoning trace."
    )


def test_filtered_context_removes_reasoning_without_mutating_history():
    message = tool_request()

    context = build_inference_context(
        [message],
        include_reasoning_history=False,
    )

    assert "reasoning_content" not in context[0].additional_kwargs
    assert message.additional_kwargs["reasoning_content"] == (
        "Private reasoning trace."
    )
    assert context[0] is not message


def test_filter_preserves_tool_call_details_content_and_other_metadata():
    message = tool_request()

    filtered = build_inference_context(
        [message],
        include_reasoning_history=False,
    )[0]

    assert filtered.text == message.text
    assert filtered.tool_calls == message.tool_calls
    assert filtered.additional_kwargs == {"provider_metadata": {"marker": "preserve"}}
    assert message.additional_kwargs["provider_metadata"] == {"marker": "preserve"}


def test_filter_preserves_order_and_tool_messages_and_call_ids():
    messages = [
        SystemMessage(content="system"),
        HumanMessage(content="question"),
        tool_request(),
        ToolMessage(
            content="80.0",
            name="calculate_mean",
            tool_call_id="mean-call-001",
            status="success",
        ),
    ]

    filtered = build_inference_context(
        messages,
        include_reasoning_history=False,
    )

    assert [type(message) for message in filtered] == [
        type(message) for message in messages
    ]
    assert [message.text for message in filtered] == [
        message.text for message in messages
    ]
    assert filtered[0] is messages[0]
    assert filtered[1] is messages[1]
    assert filtered[3] is messages[3]
    assert filtered[3].tool_call_id == "mean-call-001"
    assert filtered[2].tool_calls[0]["id"] == filtered[3].tool_call_id


def test_empty_history_is_supported():
    assert build_inference_context([]) == []
    assert build_inference_context([], include_reasoning_history=False) == []


def test_ai_message_without_reasoning_metadata_is_supported():
    message = AIMessage(content="Visible answer", id="answer-001")

    filtered = build_inference_context(
        [message],
        include_reasoning_history=False,
    )

    assert filtered[0].text == "Visible answer"
    assert filtered[0].id == "answer-001"
    assert filtered[0].additional_kwargs == {}


def test_agent_filters_only_inference_copy_and_retains_execution_history():
    first_response = tool_request()
    final_response = AIMessage(
        content="The mean is 80.",
        usage_metadata={
            "input_tokens": 10,
            "output_tokens": 2,
            "total_tokens": 12,
        },
    )
    captured_contexts = []
    responses = iter([first_response, final_response])

    def respond(messages):
        captured_contexts.append(messages)
        return next(responses)

    model = Mock(spec=BaseChatModel)
    model.bind_tools.return_value = RunnableLambda(respond)

    result = run_agent(
        model=model,
        tools=[calculate_mean],
        question="Calculate the mean.",
        include_reasoning_history=False,
    )

    assert result.status == "completed"
    assert result.messages[2] is first_response
    assert result.messages[2].additional_kwargs["reasoning_content"] == (
        "Private reasoning trace."
    )
    history_response = next(
        message for message in captured_contexts[1] if isinstance(message, AIMessage)
    )
    assert "reasoning_content" not in history_response.additional_kwargs
    assert captured_contexts[1][-1].tool_call_id == "mean-call-001"
