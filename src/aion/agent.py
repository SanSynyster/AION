from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool

from aion.budgets import validate_positive_integer
from aion.context import build_inference_context
from aion.graphs import extract_usage, sum_optional_usage
from aion.tool_execution import execute_tool_call, validate_tool_call_request

AGENT_POLICY = """
You are a precise research and data science assistant.

Use available tools for numerical calculations.

When a calculation depends on an earlier result,
obtain that result before requesting the dependent
calculation.

Request independent calculations together when possible.

If a tool returns an error, inspect the error and
correct the request if sufficient information is available.

Do not invent missing inputs or successful results.

When the task is complete, provide a concise final answer.
If the task cannot be completed, explain why.
"""


@dataclass
class AgentResult:
    """Agent output, including trace completeness and accounting quality.

    ``trace_complete`` means every normalized tool request has an outcome,
    including an explicit non-execution error when a whole batch exceeds its
    budget. ``history_protocol_valid`` means the message sequence has no
    unresolved or ambiguously associated tool-call IDs under the implemented
    validation rules. It does not guarantee provider compatibility or safe
    automatic resumption. Neither flag evaluates the semantic correctness of
    ``answer``.

    Input and output totals become unknown independently when any contributing
    measurement is unavailable. ``total_tokens`` is known only when both totals
    are known; ``usage_complete`` records completeness across model calls.
    """

    answer: str | None
    messages: list[BaseMessage]
    status: Literal[
        "completed",
        "model_limit",
        "tool_limit",
        "invalid_tool_calls",
    ]
    model_calls: int
    tool_calls: int
    tool_errors: int
    input_tokens: int | None
    output_tokens: int | None
    usage_complete: bool = True
    rejected_tool_calls: int = 0
    trace_complete: bool = True
    history_protocol_valid: bool = True
    termination_reason: str | None = None

    @property
    def total_tokens(self) -> int | None:
        """Return total tokens only when both cumulative counters are known."""
        if self.input_tokens is None or self.output_tokens is None:
            return None
        return self.input_tokens + self.output_tokens


def run_agent(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    question: str,
    *,
    max_model_calls: int = 6,
    max_tool_calls: int = 10,
    verbose: bool = False,
    include_reasoning_history: bool = True,
) -> AgentResult:
    """Run a bounded model-directed tool execution loop.

    ``max_model_calls`` bounds model invocations. ``max_tool_calls`` bounds
    requests admitted to tool execution, including validation and domain-error
    outcomes. Over-budget batches are rejected atomically with associated error
    messages. These limits do not impose time or token budgets. A ``completed``
    status describes loop termination only; it does not certify answer quality.
    """

    validate_positive_integer("max_model_calls", max_model_calls)
    validate_positive_integer("max_tool_calls", max_tool_calls)

    registry = {tool.name: tool for tool in tools}

    if len(registry) != len(tools):
        raise ValueError("Tool names must be unique.")

    model_with_tools = model.bind_tools(list(tools))

    messages: list[BaseMessage] = [
        SystemMessage(content=AGENT_POLICY),
        HumanMessage(content=question),
    ]

    model_calls = 0
    tool_calls = 0
    tool_errors = 0
    rejected_tool_calls = 0
    input_tokens: int | None = 0
    output_tokens: int | None = 0
    usage_complete = True
    trace_complete = True
    history_protocol_valid = True

    def finish(
        status: Literal[
            "completed",
            "model_limit",
            "tool_limit",
            "invalid_tool_calls",
        ],
        answer: str | None = None,
        termination_reason: str | None = None,
    ) -> AgentResult:
        return AgentResult(
            answer=answer,
            messages=messages,
            status=status,
            model_calls=model_calls,
            tool_calls=tool_calls,
            tool_errors=tool_errors,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            usage_complete=usage_complete,
            rejected_tool_calls=rejected_tool_calls,
            trace_complete=trace_complete,
            history_protocol_valid=history_protocol_valid,
            termination_reason=termination_reason,
        )

    while model_calls < max_model_calls:
        if verbose:
            print(
                f"\n--- MODEL INVOCATION {model_calls + 1} ---",
                flush=True,
            )

        inference_context = build_inference_context(
            messages,
            include_reasoning_history=include_reasoning_history,
        )

        response = model_with_tools.invoke(inference_context)

        if not isinstance(response, AIMessage):
            raise TypeError("Expected an AIMessage.")

        model_calls += 1
        messages.append(response)

        measured_input, measured_output, current_usage_complete = extract_usage(
            response
        )
        input_tokens = sum_optional_usage(input_tokens, measured_input)
        output_tokens = sum_optional_usage(output_tokens, measured_output)
        usage_complete = usage_complete and current_usage_complete

        if verbose:
            print("Visible content:", repr(response.text))
            print("Requested tools:", response.tool_calls)

        if response.invalid_tool_calls:
            trace_complete = False
            history_protocol_valid = False
            return finish(
                "invalid_tool_calls",
                termination_reason="The model returned malformed tool requests.",
            )

        if not response.tool_calls:
            return finish(
                "completed",
                answer=str(response.text),
            )

        seen_call_ids = {
            call.get("id")
            for message in messages[:-1]
            if isinstance(message, AIMessage)
            for call in message.tool_calls
        }
        batch_ids: set[str] = set()
        try:
            for call in response.tool_calls:
                validate_tool_call_request(call)
                call_id = call["id"]
                if call_id in seen_call_ids or call_id in batch_ids:
                    raise ValueError(f"Duplicate tool-call ID: {call_id}")
                batch_ids.add(call_id)
        except (TypeError, ValueError) as error:
            trace_complete = False
            history_protocol_valid = False
            return finish("invalid_tool_calls", termination_reason=str(error))

        remaining_tool_calls = max_tool_calls - tool_calls
        if len(response.tool_calls) > remaining_tool_calls:
            rejected_tool_calls += len(response.tool_calls)
            for call in response.tool_calls:
                result = ToolMessage(
                    content=(
                        "Tool was not executed because the remaining tool-call "
                        f"budget ({remaining_tool_calls}) could not fit the "
                        f"requested batch of {len(response.tool_calls)}."
                    ),
                    name=call["name"],
                    tool_call_id=call["id"],
                    status="error",
                )
                messages.append(result)
                if verbose:
                    print("\nTool not executed:", call["name"])
                    print("Reason:", result.content)
                    print("Call ID:", result.tool_call_id)
            return finish(
                "tool_limit",
                termination_reason="The requested batch exceeded the remaining tool budget.",
            )

        for call in response.tool_calls:
            result = execute_tool_call(call, registry)

            tool_calls += 1

            if result.status == "error":
                tool_errors += 1

            messages.append(result)

            if verbose:
                print("\nTool:", call["name"])
                print("Arguments:", call["args"])
                print("Result:", result.content)
                print("Status:", result.status)
                print("Call ID:", result.tool_call_id)

    return finish("model_limit")
