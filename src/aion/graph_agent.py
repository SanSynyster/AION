"""LangGraph-based autonomous agent foundations."""

import operator
from collections.abc import Callable, Sequence
from time import perf_counter
from typing import Annotated, Literal, NotRequired, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from aion.agent import AGENT_POLICY
from aion.budgets import validate_positive_integer
from aion.context import build_inference_context
from aion.graphs import extract_usage, sum_optional_usage
from aion.tool_execution import execute_tool_call, validate_tool_call_request

AgentStatus = Literal[
    "pending",
    "running",
    "tool_requested",
    "completed",
    "model_limit",
    "tool_limit",
    "invalid_tool_calls",
]


class AgentQuestionInput(BaseModel):
    """Small public input schema suitable for Studio conversations."""

    model_config = ConfigDict(extra="forbid", strict=True)

    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    max_model_calls: int = Field(default=6, ge=1)
    max_tool_calls: int = Field(default=10, ge=1)
    include_reasoning_history: bool = True


class AgentState(TypedDict):
    question: NotRequired[str]
    messages: Annotated[list[AnyMessage], add_messages]

    answer: str | None
    status: AgentStatus

    model_calls: Annotated[int, operator.add]
    tool_calls: Annotated[int, operator.add]
    tool_errors: Annotated[int, operator.add]
    rejected_tool_calls: Annotated[int, operator.add]

    input_tokens: Annotated[int | None, sum_optional_usage]
    output_tokens: Annotated[int | None, sum_optional_usage]

    max_model_calls: int
    max_tool_calls: int

    include_reasoning_history: bool

    trace_complete: bool
    history_protocol_valid: bool
    usage_complete: bool


def initial_agent_state(
    question: str,
    *,
    max_model_calls: int = 6,
    max_tool_calls: int = 10,
    include_reasoning_history: bool = True,
    system_policy: str = AGENT_POLICY,
) -> AgentState:
    """Create fresh in-memory state for one independent agent execution.

    Calling this helper does not reset a checkpointed Studio thread; independent
    Studio questions should use fresh threads until thread lifecycle semantics
    are defined.
    """

    validate_positive_integer("max_model_calls", max_model_calls)
    validate_positive_integer("max_tool_calls", max_tool_calls)

    return {
        "messages": [
            SystemMessage(content=system_policy),
            HumanMessage(content=question),
        ],
        "answer": None,
        "status": "pending",
        "model_calls": 0,
        "tool_calls": 0,
        "tool_errors": 0,
        "rejected_tool_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "max_model_calls": max_model_calls,
        "max_tool_calls": max_tool_calls,
        "include_reasoning_history": include_reasoning_history,
        "trace_complete": True,
        "history_protocol_valid": True,
        "usage_complete": True,
    }


def initialize_agent_question(
    state: AgentQuestionInput | dict,
    *,
    system_policy: str = AGENT_POLICY,
) -> AgentState:
    """Expand public question input into fresh internal execution state."""
    if isinstance(state, AgentQuestionInput):
        values = state.model_dump()
    else:
        values = {
            key: state[key]
            for key in (
                "question",
                "max_model_calls",
                "max_tool_calls",
                "include_reasoning_history",
            )
            if key in state
        }
    validated = AgentQuestionInput.model_validate(values)
    return initial_agent_state(
        validated.question,
        max_model_calls=validated.max_model_calls,
        max_tool_calls=validated.max_tool_calls,
        include_reasoning_history=validated.include_reasoning_history,
        system_policy=system_policy,
    )


def create_model_node(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    *,
    on_response: Callable[[Sequence[AnyMessage], AIMessage, float], None] | None = None,
) -> Callable[[AgentState], dict]:
    """Create a graph node that invokes an injected tool-bound model once."""
    model_with_tools = model.bind_tools(list(tools))

    def invoke_model(state: AgentState) -> dict:
        context = build_inference_context(
            state["messages"],
            include_reasoning_history=state["include_reasoning_history"],
        )
        started = perf_counter()
        response = model_with_tools.invoke(context)
        if not isinstance(response, AIMessage):
            raise TypeError("Expected an AIMessage.")
        if on_response is not None:
            on_response(context, response, (perf_counter() - started) * 1000)

        input_tokens, output_tokens, current_usage_complete = extract_usage(response)
        return {
            "messages": [response],
            "status": "running",
            "model_calls": 1,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "usage_complete": (state["usage_complete"] and current_usage_complete),
        }

    return invoke_model


def route_model_response(
    state: AgentState,
) -> Literal["invalid", "tools", "answer"]:
    """Select a terminal branch from the latest assistant response."""
    if not state["messages"] or not isinstance(state["messages"][-1], AIMessage):
        raise TypeError("The latest conversation message must be an AIMessage.")
    latest = state["messages"][-1]
    if latest.invalid_tool_calls:
        return "invalid"
    if latest.tool_calls:
        return "tools"
    return "answer"


def create_tool_node(
    tools: Sequence[BaseTool],
    *,
    after_tool_call: Callable[[ToolCall, ToolMessage], None] | None = None,
) -> Callable[[AgentState], dict]:
    """Create a bounded, sequential tool execution node."""
    registry = {tool.name: tool for tool in tools}
    if len(registry) != len(tools):
        raise ValueError("Tool names must be unique.")

    def execute_tools(state: AgentState) -> dict:
        latest = state["messages"][-1] if state["messages"] else None
        if not isinstance(latest, AIMessage) or not latest.tool_calls:
            raise ValueError("The latest AIMessage must contain tool requests.")

        seen_call_ids = {
            call.get("id")
            for message in state["messages"][:-1]
            if isinstance(message, AIMessage)
            for call in message.tool_calls
        }
        batch_ids: set[str] = set()
        try:
            for call in latest.tool_calls:
                validate_tool_call_request(call)
                call_id = call["id"]
                if call_id in seen_call_ids or call_id in batch_ids:
                    raise ValueError(f"Duplicate tool-call ID: {call_id}")
                batch_ids.add(call_id)
        except (TypeError, ValueError):
            return {
                "status": "invalid_tool_calls",
                "trace_complete": False,
                "history_protocol_valid": False,
            }

        remaining = state["max_tool_calls"] - state["tool_calls"]
        if len(latest.tool_calls) > remaining:
            rejected_messages = [
                ToolMessage(
                    content=(
                        "Tool was not executed because the remaining tool-call "
                        f"budget ({remaining}) could not fit the requested batch "
                        f"of {len(latest.tool_calls)}."
                    ),
                    name=call["name"],
                    tool_call_id=call["id"],
                    status="error",
                )
                for call in latest.tool_calls
            ]
            return {
                "messages": rejected_messages,
                "status": "tool_limit",
                "rejected_tool_calls": len(latest.tool_calls),
            }

        results = []
        for call in latest.tool_calls:
            result = execute_tool_call(call, registry)
            if after_tool_call is not None:
                after_tool_call(call, result)
            results.append(result)
        return {
            "messages": results,
            "status": "running",
            "tool_calls": len(results),
            "tool_errors": sum(result.status == "error" for result in results),
        }

    return execute_tools


def build_agent_graph(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    *,
    input_schema: type[BaseModel] | None = None,
    input_initializer: Callable[[dict], AgentState] | None = None,
    after_tool_call: Callable[[ToolCall, ToolMessage], None] | None = None,
    on_model_response: Callable[[Sequence[AnyMessage], AIMessage, float], None]
    | None = None,
):
    """Build the agent loop, optionally accepting a public input schema."""
    if (input_schema is None) != (input_initializer is None):
        raise ValueError(
            "input_schema and input_initializer must be supplied together."
        )
    builder = StateGraph(AgentState, input_schema=input_schema)
    if input_initializer is not None:
        builder.add_node("initialize_agent_state", input_initializer)
        builder.add_edge(START, "initialize_agent_state")
        initial_node = "initialize_agent_state"
    else:
        initial_node = START
    builder.add_node(
        "invoke_model", create_model_node(model, tools, on_response=on_model_response)
    )
    builder.add_node(
        "execute_tools", create_tool_node(tools, after_tool_call=after_tool_call)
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
        "finish_model_limit",
        lambda state: {"status": "model_limit"},
    )
    builder.add_node(
        "finish_tool_limit",
        lambda state: {"status": "tool_limit"},
    )

    def finalise_answer(state: AgentState) -> dict:
        latest = state["messages"][-1]
        if not isinstance(latest, AIMessage):
            raise TypeError("The latest conversation message must be an AIMessage.")
        return {"answer": str(latest.text), "status": "completed"}

    builder.add_node("finalise_answer", finalise_answer)

    def route_after_tools(
        state: AgentState,
    ) -> Literal["invalid", "tool_limit", "model_limit", "invoke_model"]:
        if state["status"] == "invalid_tool_calls":
            return "invalid"
        if state["status"] == "tool_limit":
            return "tool_limit"
        if state["model_calls"] >= state["max_model_calls"]:
            return "model_limit"
        return "invoke_model"

    def route_initial_state(state: AgentState):
        validate_positive_integer("max_model_calls", state["max_model_calls"])
        validate_positive_integer("max_tool_calls", state["max_tool_calls"])
        return (
            "model_limit"
            if state["model_calls"] >= state["max_model_calls"]
            else "invoke_model"
        )

    builder.add_conditional_edges(
        initial_node,
        route_initial_state,
        {"invoke_model": "invoke_model", "model_limit": "finish_model_limit"},
    )
    builder.add_conditional_edges(
        "invoke_model",
        route_model_response,
        {
            "tools": "execute_tools",
            "invalid": "reject_invalid_calls",
            "answer": "finalise_answer",
        },
    )
    builder.add_conditional_edges(
        "execute_tools",
        route_after_tools,
        {
            "invalid": "reject_invalid_calls",
            "tool_limit": "finish_tool_limit",
            "model_limit": "finish_model_limit",
            "invoke_model": "invoke_model",
        },
    )
    for terminal in (
        "reject_invalid_calls",
        "finish_model_limit",
        "finish_tool_limit",
        "finalise_answer",
    ):
        builder.add_edge(terminal, END)
    return builder.compile()
