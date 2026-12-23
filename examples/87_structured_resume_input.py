"""Explore structured external input and validation on graph resume."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class ResearchClarification(BaseModel):
    """Educational external-input contract, not a production AION schema."""

    model_config = ConfigDict(extra="forbid", strict=True)

    research_scope: Annotated[str, Field(min_length=1, max_length=500)]
    strategy: Literal["focused", "comparative"]
    comparison_metrics: list[Annotated[str, Field(min_length=1, strict=True)]] = Field(
        max_length=5
    )
    publication_year_from: Annotated[int, Field(ge=1900, le=2026, strict=True)] | None
    peer_reviewed_only: bool
    maximum_sources: Annotated[int, Field(ge=1, le=20, strict=True)]

    @model_validator(mode="after")
    def comparative_requires_metric(self) -> ResearchClarification:
        if not self.research_scope.strip():
            raise ValueError("research scope must contain non-whitespace text")
        if any(not metric.strip() for metric in self.comparison_metrics):
            raise ValueError("comparison metric names must contain non-whitespace text")
        if self.strategy == "comparative" and not self.comparison_metrics:
            raise ValueError(
                "comparative strategy requires at least one comparison metric"
            )
        return self


QUESTION = (
    "How do multi-agent AI systems compare with single-agent systems in research "
    "accuracy and computational efficiency?"
)
MAX_INVALID_ATTEMPTS = 3
APPLICATION_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "research_scope": {"type": "string", "minLength": 1, "maxLength": 500},
        "strategy": {"type": "string", "enum": ["focused", "comparative"]},
        "comparison_metrics": {
            "type": "array",
            "maxItems": 5,
            "items": {"type": "string", "minLength": 1},
        },
        "publication_year_from": {
            "type": ["integer", "null"],
            "minimum": 1900,
            "maximum": 2026,
        },
        "peer_reviewed_only": {"type": "boolean"},
        "maximum_sources": {"type": "integer", "minimum": 1, "maximum": 20},
    },
    "required": [
        "research_scope",
        "strategy",
        "comparison_metrics",
        "publication_year_from",
        "peer_reviewed_only",
        "maximum_sources",
    ],
    "additionalProperties": False,
}


class ClarificationState(TypedDict, total=False):
    question: str
    objective: str
    clarification: dict[str, Any]
    clarification_errors: list[dict[str, str]]
    clarification_attempts: int
    last_rejected_response: dict[str, Any]
    input_origin: str
    selected_strategy: str
    research_plan: dict[str, Any]
    status: str
    completed_stages: Annotated[list[str], operator.add]
    execution_count: Annotated[int, operator.add]


def valid_comparative() -> dict[str, Any]:
    return {
        "research_scope": "Scientific research applications",
        "strategy": "comparative",
        "comparison_metrics": ["accuracy", "computational efficiency"],
        "publication_year_from": 2020,
        "peer_reviewed_only": True,
        "maximum_sources": 15,
    }


def valid_focused() -> dict[str, Any]:
    return {
        "research_scope": "Foundations of autonomous research agents",
        "strategy": "focused",
        "comparison_metrics": [],
        "publication_year_from": None,
        "peer_reviewed_only": False,
        "maximum_sources": 5,
    }


def concise_validation_errors(raw: Any) -> list[dict[str, str]]:
    try:
        ResearchClarification.model_validate(raw)
    except (ValidationError, TypeError, ValueError) as exc:
        if isinstance(exc, ValidationError):
            return [
                {
                    "field": ".".join(str(part) for part in item["loc"]),
                    "code": str(item["type"]),
                    "message": str(item["msg"]),
                }
                for item in exc.errors()
            ]
        return [{"field": "<root>", "code": type(exc).__name__, "message": str(exc)}]
    return []


def make_plan(clarification: ResearchClarification) -> dict[str, Any]:
    constraints = {
        "research_scope": clarification.research_scope,
        "publication_year_from": clarification.publication_year_from,
        "peer_reviewed_only": clarification.peer_reviewed_only,
        "maximum_sources": clarification.maximum_sources,
    }
    if clarification.strategy == "comparative":
        stages = [
            "Retrieve evidence for the requested comparison metrics.",
            "Compare reported results.",
            "Identify methodological limitations.",
            "Prepare comparative synthesis.",
        ]
    else:
        stages = [
            "Retrieve introductory literature.",
            "Identify central concepts.",
            "Summarise findings.",
        ]
    return {
        "plan_kind": clarification.strategy,
        "constraints": constraints,
        "steps": stages,
        "metrics": list(clarification.comparison_metrics),
        "fixture_only": True,
        "retrieval_performed": False,
    }


def build_clarification_graph(
    saver: InMemorySaver,
    counters: dict[str, int],
    *,
    max_attempts: int = MAX_INVALID_ATTEMPTS,
):
    def prepare_research(state: ClarificationState) -> dict[str, Any]:
        counters["prepare_entries"] += 1
        return {
            "objective": f"Clarify the scope and strategy for: {state['question']}",
            "clarification_attempts": 0,
            "clarification_errors": [],
            "status": "awaiting_clarification",
            "completed_stages": ["prepare_research"],
            "execution_count": 1,
        }

    def request_clarification(state: ClarificationState) -> dict[str, Any]:
        counters["clarification_entries"] += 1
        attempt = state.get("clarification_attempts", 0) + 1
        payload = {
            "kind": "research_clarification",
            "prompt": "Specify scope, strategy, comparison metrics and source constraints.",
            "research_question": state["question"],
            "prepared_objective": state["objective"],
            "required_fields": list(APPLICATION_RESPONSE_SCHEMA["required"]),
            "constraints": {
                "scope_characters": "1..500",
                "comparison_metrics": "at most 5 nonempty names; at least 1 for comparative strategy",
                "publication_year_from": "null or 1900..2026",
                "maximum_sources": "integer 1..20",
            },
            "validation_errors": state.get("clarification_errors", []),
            "attempt": attempt,
            "attempt_limit": max_attempts,
        }
        counters["interrupt_calls"] += 1
        raw = interrupt(payload, response_schema=APPLICATION_RESPONSE_SCHEMA)
        counters["responses_after_interrupt"] += 1
        counters["validation_attempts"] += 1
        errors = concise_validation_errors(raw)
        if errors:
            counters["rejected_validations"] += 1
            return {
                "clarification_errors": errors,
                "clarification_attempts": attempt,
                "last_rejected_response": raw
                if isinstance(raw, dict)
                else {"value": str(raw)},
                "status": "awaiting_clarification"
                if attempt < max_attempts
                else "clarification_limit",
                "execution_count": 1,
            }
        counters["successful_validations"] += 1
        clarification = ResearchClarification.model_validate(raw)
        return {
            "clarification": clarification.model_dump(mode="json"),
            "clarification_errors": [],
            "clarification_attempts": attempt,
            "last_rejected_response": {},
            "input_origin": "user_supplied",
            "selected_strategy": clarification.strategy,
            "status": "clarification_accepted",
            "completed_stages": ["request_clarification"],
            "execution_count": 1,
        }

    def route_after_clarification(state: ClarificationState) -> str:
        if state["status"] == "clarification_limit":
            return "clarification_limit"
        if state.get("clarification"):
            return f"{state['selected_strategy']}_plan"
        return "request_clarification"

    def focused_plan(state: ClarificationState) -> dict[str, Any]:
        counters["focused_plan_entries"] += 1
        clarification = ResearchClarification.model_validate(state["clarification"])
        return {
            "research_plan": make_plan(clarification),
            "status": "completed",
            "completed_stages": ["focused_plan"],
            "execution_count": 1,
        }

    def comparative_plan(state: ClarificationState) -> dict[str, Any]:
        counters["comparative_plan_entries"] += 1
        clarification = ResearchClarification.model_validate(state["clarification"])
        return {
            "research_plan": make_plan(clarification),
            "status": "completed",
            "completed_stages": ["comparative_plan"],
            "execution_count": 1,
        }

    def clarification_limit(state: ClarificationState) -> dict[str, Any]:
        counters["limit_entries"] += 1
        return {
            "status": "clarification_limit",
            "completed_stages": ["clarification_limit"],
            "execution_count": 1,
        }

    builder = StateGraph(ClarificationState)
    builder.add_node("prepare_research", prepare_research)
    builder.add_node("request_clarification", request_clarification)
    builder.add_node("focused_plan", focused_plan)
    builder.add_node("comparative_plan", comparative_plan)
    builder.add_node("clarification_limit", clarification_limit)
    builder.add_edge(START, "prepare_research")
    builder.add_edge("prepare_research", "request_clarification")
    builder.add_conditional_edges(
        "request_clarification",
        route_after_clarification,
        {
            "request_clarification": "request_clarification",
            "clarification_limit": "clarification_limit",
            "focused_plan": "focused_plan",
            "comparative_plan": "comparative_plan",
        },
    )
    builder.add_edge("focused_plan", END)
    builder.add_edge("comparative_plan", END)
    builder.add_edge("clarification_limit", END)
    return builder.compile(checkpointer=saver)


def build_schema_probe(saver: InMemorySaver, counters: dict[str, int]):
    class State(TypedDict, total=False):
        received: dict[str, Any]

    def collect(_: State) -> dict[str, Any]:
        counters["entries"] += 1
        value = interrupt(
            {"kind": "schema_probe", "prompt": "Supply a clarification."},
            response_schema=ResearchClarification,
        )
        counters["after_interrupt"] += 1
        return {
            "received": value.model_dump(mode="json")
            if isinstance(value, ResearchClarification)
            else value
        }

    builder = StateGraph(State)
    builder.add_node("collect", collect)
    builder.add_edge(START, "collect")
    builder.add_edge("collect", END)
    return builder.compile(checkpointer=saver)


def fresh_counters() -> dict[str, int]:
    return {
        "prepare_entries": 0,
        "clarification_entries": 0,
        "interrupt_calls": 0,
        "responses_after_interrupt": 0,
        "validation_attempts": 0,
        "successful_validations": 0,
        "rejected_validations": 0,
        "focused_plan_entries": 0,
        "comparative_plan_entries": 0,
        "limit_entries": 0,
    }


def snapshot_summary(snapshot) -> dict[str, Any]:
    relevant_fields = (
        "clarification",
        "clarification_errors",
        "clarification_attempts",
        "last_rejected_response",
        "input_origin",
        "selected_strategy",
        "research_plan",
        "status",
        "completed_stages",
        "execution_count",
    )
    return {
        "checkpoint_id": snapshot.config["configurable"].get("checkpoint_id"),
        "parent_checkpoint_id": (
            snapshot.parent_config["configurable"].get("checkpoint_id")
            if snapshot.parent_config
            else None
        ),
        "metadata": snapshot.metadata,
        "values": {
            key: snapshot.values[key]
            for key in relevant_fields
            if key in snapshot.values
        },
        "next": snapshot.next,
        "interrupts": [
            {
                "id": item.id,
                "kind": item.value.get("kind")
                if isinstance(item.value, dict)
                else None,
                "attempt": item.value.get("attempt")
                if isinstance(item.value, dict)
                else None,
                "validation_errors": (
                    item.value.get("validation_errors", [])
                    if isinstance(item.value, dict)
                    else []
                ),
                "response_schema_required": (
                    item.response_schema.get("required", [])
                    if isinstance(item.response_schema, dict)
                    else None
                ),
            }
            for task in snapshot.tasks
            for item in task.interrupts
        ],
    }


def result_summary(result: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "clarification",
        "clarification_errors",
        "clarification_attempts",
        "input_origin",
        "selected_strategy",
        "research_plan",
        "status",
        "completed_stages",
        "execution_count",
    )
    return {key: result[key] for key in fields if key in result}


def run_valid_case(
    thread_id: str, response: dict[str, Any], graph, counters: dict[str, int]
):
    config = {"configurable": {"thread_id": thread_id}}
    suspended = graph.invoke({"question": QUESTION}, config)
    pending = graph.get_state(config)
    interrupt_id = suspended["__interrupt__"][0].id
    final = graph.invoke(Command(resume={interrupt_id: response}), config)
    return {
        "suspended": snapshot_summary(pending),
        "interrupt_id": interrupt_id,
        "final": final,
        "final_snapshot": snapshot_summary(graph.get_state(config)),
        "counters": dict(counters),
        "config": config,
    }


def main() -> None:
    saver = InMemorySaver()
    shared_counters = fresh_counters()
    graph = build_clarification_graph(saver, shared_counters)
    comparative = run_valid_case(
        "clarification-comparative", valid_comparative(), graph, shared_counters
    )
    print("=== Valid comparative clarification ===")
    print(
        {
            "interrupt_id": comparative["interrupt_id"],
            "suspended": {
                "next": comparative["suspended"]["next"],
                "interrupts": comparative["suspended"]["interrupts"],
                "status": comparative["suspended"]["values"]["status"],
            },
            "final": result_summary(comparative["final"]),
            "counters": comparative["counters"],
        }
    )

    focused_counters = fresh_counters()
    focused_graph = build_clarification_graph(saver, focused_counters)
    focused = run_valid_case(
        "clarification-focused", valid_focused(), focused_graph, focused_counters
    )
    print("=== Valid focused clarification ===")
    print(
        {
            "interrupt_id": focused["interrupt_id"],
            "final": result_summary(focused["final"]),
            "counters": focused["counters"],
        }
    )
    print(
        "Comparative thread unchanged:",
        graph.get_state(comparative["config"]).values == comparative["final"],
    )

    schema_counts = {"entries": 0, "after_interrupt": 0}
    schema_graph = build_schema_probe(saver, schema_counts)
    schema_config = {"configurable": {"thread_id": "clarification-schema-probe"}}
    schema_first = schema_graph.invoke({}, schema_config)
    schema_interrupt = schema_first["__interrupt__"][0]
    schema_pending = schema_graph.get_state(schema_config)
    try:
        schema_graph.invoke(
            Command(resume={schema_interrupt.id: {"bad": "shape"}}), schema_config
        )
    except (ValidationError, TypeError, ValueError) as exc:
        schema_invalid = {"exception_type": type(exc).__name__, "message": str(exc)}
    else:
        schema_invalid = {"exception": None}
    schema_after_invalid = schema_graph.get_state(schema_config)
    schema_valid = schema_graph.invoke(
        Command(resume={schema_interrupt.id: valid_focused()}), schema_config
    )
    print("=== Pydantic response_schema framework control ===")
    print(
        {
            "interrupt_response_schema_required": schema_interrupt.response_schema[
                "required"
            ],
            "task_response_schema_matches": schema_pending.tasks[0]
            .interrupts[0]
            .response_schema
            == schema_interrupt.response_schema,
            "invalid_resume": schema_invalid,
            "still_interrupted_after_invalid": bool(
                schema_after_invalid.tasks[0].interrupts
            ),
            "valid_resume_result": schema_valid,
            "counters": schema_counts,
        }
    )

    missing_scope = valid_focused()
    del missing_scope["research_scope"]
    invalid_cases = {
        "missing_scope": missing_scope,
        "empty_scope": {**valid_focused(), "research_scope": ""},
        "unknown_strategy": {**valid_focused(), "strategy": "broad"},
        "comparative_without_metrics": {**valid_focused(), "strategy": "comparative"},
        "sources_over_max": {**valid_focused(), "maximum_sources": 21},
        "sources_as_string": {**valid_focused(), "maximum_sources": "5"},
        "peer_reviewed_as_string": {**valid_focused(), "peer_reviewed_only": "false"},
        "unexpected_field": {**valid_focused(), "extra": "no"},
        "non_dictionary": "not a dictionary",
    }
    invalid_outcomes = {
        name: concise_validation_errors(value) for name, value in invalid_cases.items()
    }
    print("=== Explicit application validation controls ===")
    print(invalid_outcomes)

    correction_counters = fresh_counters()
    correction_graph = build_clarification_graph(saver, correction_counters)
    correction_config = {"configurable": {"thread_id": "clarification-corrected"}}
    correction_graph.invoke({"question": QUESTION}, correction_config)
    first_interrupt = (
        correction_graph.get_state(correction_config).tasks[0].interrupts[0]
    )
    rejected_result = correction_graph.invoke(
        Command(
            resume={first_interrupt.id: {**valid_comparative(), "maximum_sources": 100}}
        ),
        correction_config,
    )
    rejected_snapshot = correction_graph.get_state(correction_config)
    second_interrupt = rejected_snapshot.tasks[0].interrupts[0]
    corrected_result = correction_graph.invoke(
        Command(resume={second_interrupt.id: valid_comparative()}), correction_config
    )
    correction_history = list(correction_graph.get_state_history(correction_config))
    correction_latest = correction_graph.get_state(correction_config)
    print("=== Invalid input followed by correction ===")
    print(
        {
            "first_interrupt_id": first_interrupt.id,
            "second_interrupt_id": second_interrupt.id,
            "interrupt_ids_differ": first_interrupt.id != second_interrupt.id,
            "rejected_return_status": rejected_result["status"],
            "rejected_state": result_summary(rejected_snapshot.values),
            "retry_payload": second_interrupt.value,
            "corrected_result": result_summary(corrected_result),
            "counters": correction_counters,
            "historical_snapshot_count": len(correction_history),
            "latest_after_inspection": result_summary(correction_latest.values),
        }
    )

    limit_counters = fresh_counters()
    limit_graph = build_clarification_graph(saver, limit_counters)
    limit_config = {"configurable": {"thread_id": "clarification-limit"}}
    limit_graph.invoke({"question": QUESTION}, limit_config)
    limit_attempts = []
    for _ in range(MAX_INVALID_ATTEMPTS):
        pending = limit_graph.get_state(limit_config)
        pending_interrupt = pending.tasks[0].interrupts[0]
        result = limit_graph.invoke(
            Command(
                resume={
                    pending_interrupt.id: {
                        **valid_focused(),
                        "maximum_sources": 99,
                    }
                }
            ),
            limit_config,
        )
        limit_attempts.append(result["status"])
        if not limit_graph.get_state(limit_config).next:
            break
    print("=== Bounded invalid attempts ===")
    print(
        {
            "attempt_results": limit_attempts,
            "final": snapshot_summary(limit_graph.get_state(limit_config)),
            "counters": limit_counters,
        }
    )


if __name__ == "__main__":
    main()
