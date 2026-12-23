"""Small reusable LangGraph foundations composed from AION components.

The research graph expects a complete ``ResearchGraphState`` input. Use
``initial_research_state`` to create a fresh state with its reducers and
accounting fields initialised.
"""

import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph

from aion.classification import create_classification_chain
from aion.config import ModelConfig
from aion.models import create_chat_model
from aion.planning import (
    create_planning_chain,
    is_evidence_routing_consistent,
)
from aion.schemas import QuestionAnalysis, ResearchPlan


def sum_optional_usage(left: int | None, right: int | None) -> int | None:
    return None if left is None or right is None else left + right


class ResearchGraphState(TypedDict):
    question: str
    analysis: QuestionAnalysis | None
    plan: ResearchPlan | None
    status: str
    result: str
    execution_path: Annotated[list[str], operator.add]
    model_calls: Annotated[int, operator.add]
    input_tokens: Annotated[int | None, sum_optional_usage]
    output_tokens: Annotated[int | None, sum_optional_usage]
    usage_complete: bool


class CyclicState(TypedDict):
    question: str
    findings: Annotated[list[str], operator.add]
    iterations: Annotated[int, operator.add]
    target_findings: int
    max_iterations: int
    sufficient_evidence: bool
    status: str
    summary: str
    execution_path: Annotated[list[str], operator.add]


def initial_research_state(question: str) -> ResearchGraphState:
    """Create a complete fresh initial state for the research graph."""
    return {
        "question": question,
        "analysis": None,
        "plan": None,
        "status": "pending",
        "result": "",
        "execution_path": [],
        "model_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "usage_complete": True,
    }


def extract_usage(response: AIMessage) -> tuple[int | None, int | None, bool]:
    """Return valid counters; unavailable measurements remain None."""
    usage = response.usage_metadata or {}

    def valid(value: object) -> bool:
        return type(value) is int and value >= 0

    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    complete = valid(input_tokens) and valid(output_tokens)
    return (
        input_tokens if valid(input_tokens) else None,
        output_tokens if valid(output_tokens) else None,
        complete,
    )


def route_analysis(
    analysis: QuestionAnalysis | None,
) -> Literal["calculate", "research", "direct", "failed"]:
    if analysis is None:
        return "failed"
    if analysis.requires_external_evidence:
        return "research"
    if analysis.intent == "calculation":
        return "calculate"
    return "direct"


def build_research_graph(*, model=None, classification_chain=None, planning_chain=None):
    """Build the Experiment 29 flow with injectable structured chains."""
    if classification_chain is None and planning_chain is None:
        model = model or create_chat_model(ModelConfig())
        classification_chain = create_classification_chain(model)
        planning_chain = create_planning_chain(model)
    elif classification_chain is None or planning_chain is None:
        raise ValueError("Inject both chains or neither.")

    def classify(state: ResearchGraphState) -> dict:
        response = classification_chain.invoke({"question": state["question"]})
        analysis = response.get("parsed")
        raw = response.get("raw")
        inputs, outputs, complete = (
            extract_usage(raw) if isinstance(raw, AIMessage) else (None, None, False)
        )
        update = {
            "execution_path": ["classify"],
            "model_calls": 1,
            "input_tokens": inputs,
            "output_tokens": outputs,
            "usage_complete": state["usage_complete"] and complete,
        }
        if not isinstance(analysis, QuestionAnalysis):
            return {
                **update,
                "status": "classification_failed",
                "result": str(response.get("parsing_error")),
            }
        return {**update, "analysis": analysis, "status": "classified"}

    def route(state: ResearchGraphState):
        return route_analysis(state["analysis"])

    def research(state: ResearchGraphState) -> dict:
        analysis = state["analysis"]
        assert analysis is not None
        response = planning_chain.invoke(
            {"question": state["question"], "analysis": analysis.model_dump_json()}
        )
        plan = response.get("parsed")
        raw = response.get("raw")
        inputs, outputs, complete = (
            extract_usage(raw) if isinstance(raw, AIMessage) else (None, None, False)
        )
        update = {
            "execution_path": ["research"],
            "model_calls": 1,
            "input_tokens": inputs,
            "output_tokens": outputs,
            "usage_complete": state["usage_complete"] and complete,
        }
        if not isinstance(plan, ResearchPlan):
            return {
                **update,
                "status": "planning_failed",
                "result": str(response.get("parsing_error")),
            }
        if not is_evidence_routing_consistent(analysis, plan):
            return {
                **update,
                "plan": plan,
                "status": "inconsistent_plan",
                "result": "Required retrieval step is missing.",
            }
        return {
            **update,
            "plan": plan,
            "status": "planned",
            "result": "Research plan generated.",
        }

    def calculate(state):
        return {
            "execution_path": ["calculate"],
            "status": "calculation_selected",
            "result": "Calculation workflow selected. Tool execution is not implemented here.",
        }

    def direct(state):
        return {
            "execution_path": ["direct"],
            "status": "direct_selected",
            "result": "Direct-answer workflow selected. Answer generation is not implemented here.",
        }

    builder = StateGraph(ResearchGraphState)
    for name, fn in (
        ("classify", classify),
        ("research", research),
        ("calculate", calculate),
        ("direct", direct),
    ):
        builder.add_node(name, fn)
    builder.add_node("finalise", lambda state: {"execution_path": ["finalise"]})
    builder.add_edge(START, "classify")
    builder.add_conditional_edges(
        "classify",
        route,
        {
            "calculate": "calculate",
            "research": "research",
            "direct": "direct",
            "failed": "finalise",
        },
    )
    for name in ("research", "calculate", "direct"):
        builder.add_edge(name, "finalise")
    builder.add_edge("finalise", END)
    return builder.compile()


def build_cyclic_graph(
    evidence_pool: tuple[str, ...] = (
        "AI agents can invoke external tools.",
        "Applications control tool execution.",
        "Tool results can inform subsequent decisions.",
        "Execution budgets constrain agent loops.",
    ),
):
    """Build a bounded retrieval demonstration using a predefined evidence pool."""

    def retrieve(state: CyclicState) -> dict:
        validate_cyclic_input(state["target_findings"], state["max_iterations"])
        index = state["iterations"]
        return {
            "findings": [evidence_pool[index]] if index < len(evidence_pool) else [],
            "iterations": 1,
            "execution_path": ["retrieve"],
        }

    def assess(state: CyclicState) -> dict:
        return {
            "sufficient_evidence": len(state["findings"]) >= state["target_findings"],
            "execution_path": ["assess"],
        }

    def route(state: CyclicState) -> Literal["continue", "complete", "limit"]:
        if state["sufficient_evidence"]:
            return "complete"
        return "limit" if state["iterations"] >= state["max_iterations"] else "continue"

    builder = StateGraph(CyclicState)
    builder.add_node("retrieve", retrieve)
    builder.add_node("assess", assess)
    builder.add_node(
        "synthesise",
        lambda state: {
            "status": "completed",
            "summary": " ".join(state["findings"]),
            "execution_path": ["synthesise"],
        },
    )
    builder.add_node(
        "stop_at_limit",
        lambda state: {
            "status": "iteration_limit",
            "summary": "Insufficient evidence within the retrieval budget.",
            "execution_path": ["stop_at_limit"],
        },
    )
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "assess")
    builder.add_conditional_edges(
        "assess",
        route,
        {"continue": "retrieve", "complete": "synthesise", "limit": "stop_at_limit"},
    )
    builder.add_edge("synthesise", END)
    builder.add_edge("stop_at_limit", END)
    return builder.compile()


def validate_cyclic_input(target_findings: int, max_iterations: int) -> None:
    for name, value in (
        ("target_findings", target_findings),
        ("max_iterations", max_iterations),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
