"""Framework-generated LangChain/LangGraph traces over synthetic workflows."""

from __future__ import annotations

import operator
import os
import re
import threading
from time import perf_counter
from typing import Annotated, Any, TypedDict
from unittest.mock import Mock
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.graph import END, START, StateGraph
from langsmith import Client, tracing_context
from langsmith.utils import LangSmithError

from aion.graph_agent import build_agent_graph, initial_agent_state
from aion.tools import calculate_mean, calculate_percentage_change

DEMO_PROJECT = "aion-008c-112b-development"
HOSTED_OPT_IN = "AION_LANGSMITH_HOSTED_DEMO"
BASE_TAGS = ["aion-008c", "112B", "deterministic", "synthetic"]
BASE_METADATA = {"experiment": "112B", "fixture": "dependent-numerical-v1"}


class InMemoryRunCollector(BaseCallbackHandler):
    """Collect callback run headers and local durations, without payloads."""

    def __init__(self) -> None:
        self.runs: list[dict[str, Any]] = []
        self._started: dict[UUID, float] = {}
        self._lock = threading.Lock()

    def _start(
        self,
        run_type: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None,
        tags: list[str] | None,
        metadata: dict[str, Any] | None,
        name: str | None,
    ) -> None:
        with self._lock:
            self._started[run_id] = perf_counter()
            self.runs.append(
                {
                    "id": str(run_id),
                    "parent_run_id": str(parent_run_id) if parent_run_id else None,
                    "name": name or run_type,
                    "run_type": run_type,
                    "tags": list(tags or []),
                    "metadata": dict(metadata or {}),
                    "duration_seconds": None,
                    "status": "running",
                }
            )

    def _end(self, run_id: UUID, *, status: str = "completed") -> None:
        with self._lock:
            started = self._started.pop(run_id, None)
            match = next((run for run in self.runs if run["id"] == str(run_id)), None)
            if match is not None:
                match["status"] = status
                if started is not None:
                    match["duration_seconds"] = perf_counter() - started

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        name: str | None = None,
        **kwargs: Any,
    ) -> None:
        del serialized, inputs, kwargs
        self._start(
            "chain",
            run_id=run_id,
            parent_run_id=parent_run_id,
            tags=tags,
            metadata=metadata,
            name=name,
        )

    def on_chain_end(self, outputs: Any, *, run_id: UUID, **kwargs: Any) -> None:
        del outputs, kwargs
        self._end(run_id)

    def on_chain_error(
        self, error: BaseException, *, run_id: UUID, **kwargs: Any
    ) -> None:
        del error, kwargs
        self._end(run_id, status="failed")

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        name: str | None = None,
        **kwargs: Any,
    ) -> None:
        tool_name = name or serialized.get("name")
        if not tool_name and isinstance(serialized.get("id"), (list, tuple)):
            tool_name = serialized["id"][-1]
        del input_str, kwargs
        self._start(
            "tool",
            run_id=run_id,
            parent_run_id=parent_run_id,
            tags=tags,
            metadata=metadata,
            name=tool_name,
        )

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        del output, kwargs
        self._end(run_id)

    def on_tool_error(
        self, error: BaseException, *, run_id: UUID, **kwargs: Any
    ) -> None:
        del error, kwargs
        self._end(run_id, status="failed")

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        name: str | None = None,
        **kwargs: Any,
    ) -> None:
        del serialized, messages, kwargs
        self._start(
            "chat_model",
            run_id=run_id,
            parent_run_id=parent_run_id,
            tags=tags,
            metadata=metadata,
            name=name,
        )

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        del response, kwargs
        self._end(run_id)

    def on_llm_error(
        self, error: BaseException, *, run_id: UUID, **kwargs: Any
    ) -> None:
        del error, kwargs
        self._end(run_id, status="failed")


class DeliveryStatus:
    """Small callback target for asynchronous LangSmith ingestion errors."""

    def __init__(self) -> None:
        self.errors: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def record_error(self, error: BaseException) -> None:
        status_code = getattr(error, "status_code", None)
        if status_code is None and getattr(error, "response", None) is not None:
            status_code = getattr(error.response, "status_code", None)
        if status_code is None:
            match = re.search(r"\b([45]\d\d)\b", str(error))
            status_code = int(match.group(1)) if match else None
        with self._lock:
            self.errors.append(
                {"type": type(error).__name__, "status_code": status_code}
            )

    def as_dict(self, *, requested: bool) -> dict[str, Any]:
        if not requested:
            processing = "not_requested"
        elif self.errors:
            processing = "submission_error_observed"
        else:
            processing = "processing_completed_no_error_observed"
        return {
            "hosted_tracing_requested": requested,
            "submission_processing": processing,
            "observed_errors": list(self.errors),
            "remote_delivery": "unverified",
        }


def _run_config(
    collector: InMemoryRunCollector, *, hosted: bool = False
) -> dict[str, Any]:
    config: dict[str, Any] = {"callbacks": [collector]}
    if not hosted:
        config.update(tags=list(BASE_TAGS), metadata=dict(BASE_METADATA))
    return config


def _execution_context(hosted: bool):
    # Local mode explicitly overrides ambient global tracing settings. Hosted
    # mode inherits the caller's opt-in tracing_context.
    return tracing_context(enabled=False) if not hosted else _hosted_context()


def _hosted_context():
    """No-op context used to preserve an enclosing hosted tracing context."""
    from contextlib import nullcontext

    return nullcontext()


def scenario_a_lcel(
    *, hosted: bool = False
) -> tuple[str, list[dict[str, Any]], InMemoryRunCollector]:
    collector = InMemoryRunCollector()
    pipeline = (
        RunnableLambda(lambda text: text.strip()).with_config(
            {"run_name": "trim_question"}
        )
        | RunnableLambda(lambda text: text.upper()).with_config(
            {"run_name": "normalise_question"}
        )
    ).with_config({"run_name": "aion_lcel_question_pipeline"})
    with _execution_context(hosted):
        result = pipeline.invoke(
            "  synthetic numerical question  ",
            config=_run_config(collector, hosted=hosted),
        )
    return result, collector.runs, collector


def _nested_numerical_workflow(
    _input: dict[str, Any], config: RunnableConfig
) -> dict[str, float]:
    mean = calculate_mean.invoke({"values": [70, 80, 90]}, config=config)
    change = calculate_percentage_change.invoke(
        {"old_value": mean, "new_value": 92}, config=config
    )
    return {"mean": mean, "relative_change_percent": change}


def scenario_b_tools(
    *, hosted: bool = False
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    collector = InMemoryRunCollector()
    workflow = RunnableLambda(_nested_numerical_workflow).with_config(
        {"run_name": "aion_numerical_tool_workflow"}
    )
    with _execution_context(hosted):
        result = workflow.invoke({}, config=_run_config(collector, hosted=hosted))
    return result, collector.runs


class RouteState(TypedDict, total=False):
    question: str
    selected_route: str
    execution_path: Annotated[list[str], operator.add]
    result: str
    mean: float
    relative_change_percent: float


def build_conditional_graph():
    def route_decision(state: RouteState) -> dict[str, Any]:
        selected = (
            "calculate"
            if state["question"].lower().startswith("calculate")
            else "direct"
        )
        return {"selected_route": selected, "execution_path": ["route_decision"]}

    def choose_route(state: RouteState) -> str:
        return state["selected_route"]

    def calculate(state: RouteState, config: RunnableConfig) -> dict[str, Any]:
        mean = calculate_mean.invoke({"values": [70, 80, 90]}, config=config)
        change = calculate_percentage_change.invoke(
            {"old_value": mean, "new_value": 92}, config=config
        )
        return {
            "execution_path": ["calculate"],
            "mean": mean,
            "relative_change_percent": change,
            "result": "Synthetic calculation completed.",
        }

    def direct(_state: RouteState) -> dict[str, Any]:
        return {
            "execution_path": ["direct"],
            "result": "Synthetic direct route selected.",
        }

    def finalise(_state: RouteState) -> dict[str, Any]:
        return {"execution_path": ["finalise"]}

    builder = StateGraph(RouteState)
    builder.add_node("route_decision", route_decision)
    builder.add_node("calculate", calculate)
    builder.add_node("direct", direct)
    builder.add_node("finalise", finalise)
    builder.add_edge(START, "route_decision")
    builder.add_conditional_edges(
        "route_decision", choose_route, {"calculate": "calculate", "direct": "direct"}
    )
    builder.add_edge("calculate", "finalise")
    builder.add_edge("direct", "finalise")
    builder.add_edge("finalise", END)
    return builder.compile()


def scenario_c_graph(
    question: str, *, hosted: bool = False
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    collector = InMemoryRunCollector()
    graph = build_conditional_graph()
    with _execution_context(hosted):
        result = graph.invoke(
            {"question": question, "execution_path": []},
            config={
                **_run_config(collector, hosted=hosted),
                "run_name": "aion_conditional_research_graph",
            },
        )
    return result, collector.runs


def _scripted_graph_agent() -> tuple[Any, dict[str, int]]:
    responses = iter(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "mean-70-80-90",
                        "name": "calculate_mean",
                        "args": {"values": [70, 80, 90]},
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "change-80-92",
                        "name": "calculate_percentage_change",
                        "args": {"old_value": 80, "new_value": 92},
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="The mean is 80 and the relative percentage change is 15%."
            ),
        ]
    )
    counter = {"simulated_model_invocations": 0}

    def respond(_messages: Any) -> AIMessage:
        counter["simulated_model_invocations"] += 1
        return next(responses)

    model = Mock(spec=BaseChatModel)
    model.bind_tools.return_value = RunnableLambda(respond)
    return model, counter


def scenario_d_agent(
    *, hosted: bool = False
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, int]]:
    collector = InMemoryRunCollector()
    model, counter = _scripted_graph_agent()
    graph = build_agent_graph(model, [calculate_mean, calculate_percentage_change])
    with _execution_context(hosted):
        result = graph.invoke(
            initial_agent_state(
                "Find the mean of 70, 80, and 90, then calculate its relative change to 92."
            ),
            config={
                **_run_config(collector, hosted=hosted),
                "run_name": "aion_scripted_graph_agent",
            },
        )
    return result, collector.runs, counter


def run_local_demo() -> dict[str, Any]:
    """Use explicit non-LangSmith callbacks; never create an SDK trace client."""
    a_result, a_runs, _ = scenario_a_lcel()
    b_result, b_runs = scenario_b_tools()
    c_direct, c_direct_runs = scenario_c_graph("Explain a synthetic route.")
    c_calculation, c_calculation_runs = scenario_c_graph("Calculate the fixture.")
    d_result, d_runs, d_counter = scenario_d_agent()
    return {
        "workflow_execution": "completed",
        "scenarios": {
            "a_lcel": {"result": a_result, "runs": a_runs},
            "b_tools": {"result": b_result, "runs": b_runs},
            "c_direct": {"result": c_direct, "runs": c_direct_runs},
            "c_calculation": {"result": c_calculation, "runs": c_calculation_runs},
            "d_agent": {"result": d_result, "runs": d_runs, "counter": d_counter},
        },
        "delivery": DeliveryStatus().as_dict(requested=False),
    }


def run_hosted_demo() -> dict[str, Any]:
    if os.environ.get(HOSTED_OPT_IN) != "1":
        raise RuntimeError(
            f"Set {HOSTED_OPT_IN}=1 to explicitly enable hosted tracing."
        )
    if not os.environ.get("LANGSMITH_API_KEY"):
        raise RuntimeError("LANGSMITH_API_KEY is required for hosted tracing.")

    delivery = DeliveryStatus()
    client = Client(
        hide_inputs=True,
        hide_outputs=False,
        hide_metadata=False,
        omit_traced_runtime_info=True,
        tracing_error_callback=delivery.record_error,
    )
    try:
        with tracing_context(
            enabled=True,
            client=client,
            project_name=DEMO_PROJECT,
            tags=list(BASE_TAGS),
            metadata=dict(BASE_METADATA),
        ):
            # Use only the small deterministic demonstrations in the named
            # development project; do not include AION research data.
            hosted_results = {
                "lcel": scenario_a_lcel(hosted=True)[0],
                "tools": scenario_b_tools(hosted=True)[0],
                "direct_route": scenario_c_graph(
                    "Explain a synthetic route.", hosted=True
                )[0],
                "calculation_route": scenario_c_graph(
                    "Calculate the fixture.", hosted=True
                )[0],
                "scripted_agent": scenario_d_agent(hosted=True)[0]["answer"],
            }
        try:
            client.flush()
        except LangSmithError as error:
            # Tracing is optional: keep the completed synthetic workflow result
            # and report delivery-processing failure separately.
            delivery.record_error(error)
    finally:
        try:
            client.close()
        except LangSmithError as error:
            delivery.record_error(error)
    return {
        "workflow_execution": "completed",
        "results": hosted_results,
        "delivery": delivery.as_dict(requested=True),
    }


def _brief_runs(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {run["id"]: run for run in runs}
    return [
        {
            "name": run["name"],
            "type": run["run_type"],
            "parent": by_id.get(run["parent_run_id"], {}).get("name"),
            "seconds": (
                round(run["duration_seconds"], 6)
                if run["duration_seconds"] is not None
                else None
            ),
            "status": run["status"],
        }
        for run in runs
    ]


def main() -> None:
    if os.environ.get(HOSTED_OPT_IN) == "1":
        output = run_hosted_demo()
        print("Mode: explicit hosted mode")
        print("Workflow execution:", output["workflow_execution"])
        print("Delivery:", output["delivery"])
        print("Synthetic results:", output["results"])
        return

    output = run_local_demo()
    print("Workflow execution:", output["workflow_execution"])
    print("Mode: local in-memory callback mode; no LangSmith client or upload")
    for name, scenario in output["scenarios"].items():
        result = scenario["result"]
        if isinstance(result, dict) and "messages" in result:
            display_result = {
                key: result[key]
                for key in (
                    "status",
                    "answer",
                    "model_calls",
                    "tool_calls",
                    "input_tokens",
                    "output_tokens",
                    "usage_complete",
                )
            }
            display_result["tool_results"] = [
                {"name": message.name, "result": message.content}
                for message in result["messages"]
                if isinstance(message, ToolMessage)
            ]
        elif isinstance(result, dict) and "question" in result:
            display_result = {
                key: result[key]
                for key in (
                    "selected_route",
                    "execution_path",
                    "result",
                    "mean",
                    "relative_change_percent",
                )
                if key in result
            }
        else:
            display_result = result
        print(f"\n{name}: {display_result}")
        print("Runs:", _brief_runs(scenario["runs"]))
        if "counter" in scenario:
            print(
                "Authoritative agent counters:",
                {
                    "status": result["status"],
                    "model_calls": result["model_calls"],
                    "tool_calls": result["tool_calls"],
                    **scenario["counter"],
                },
            )
    print("Delivery:", output["delivery"])


if __name__ == "__main__":
    main()
