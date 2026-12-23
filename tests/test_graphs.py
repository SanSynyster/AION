from copy import deepcopy
from operator import add
from typing import Annotated, TypedDict

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from aion.graphs import (
    build_cyclic_graph,
    build_research_graph,
    extract_usage,
    initial_research_state,
    sum_optional_usage,
)
from aion.schemas import QuestionAnalysis, ResearchPlan


def analysis(intent="explanation", evidence=False):
    return QuestionAnalysis(
        topic="subject",
        intent=intent,
        complexity="low",
        requires_external_evidence=evidence,
        rationale="Test rationale.",
    )


def plan(retrieval=True):
    steps = (
        [
            {
                "action": "retrieve",
                "description": "Find sources.",
                "expected_output": "Sources.",
            }
        ]
        if retrieval
        else []
    )
    if not steps:
        steps = [
            {
                "action": "analyse",
                "description": "Analyse the question.",
                "expected_output": "Analysis.",
            }
        ]
    return ResearchPlan(
        objective="Test objective",
        research_questions=["Question?"],
        steps=steps,
        evidence_requirements=[],
        limitations=[],
    )


class FakeChain:
    def __init__(self, *results):
        self.results = iter(results)
        self.calls = []

    def invoke(self, payload):
        self.calls.append(payload)
        return next(self.results)


def response(parsed, input_tokens=10, output_tokens=5, malformed_usage=None):
    usage = {}
    if input_tokens is not None:
        usage["input_tokens"] = input_tokens
    if output_tokens is not None:
        usage["output_tokens"] = output_tokens
    raw = (
        AIMessage(
            content="{}",
            usage_metadata={
                **usage,
                "total_tokens": usage.get("input_tokens", 0)
                + usage.get("output_tokens", 0),
            },
        )
        if input_tokens is not None and output_tokens is not None
        else AIMessage(content="{}")
    )
    if malformed_usage is not None:
        object.__setattr__(raw, "usage_metadata", malformed_usage)
    return {
        "parsed": parsed,
        "raw": raw,
        "parsing_error": None,
    }


def initial(question="Question?"):
    return initial_research_state(question)


def test_initial_research_state_is_complete_and_fresh():
    first = initial_research_state("First")
    second = initial_research_state("Second")
    assert first == {
        "question": "First",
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
    first["execution_path"].append("classify")
    assert second["execution_path"] == []


def test_optional_usage_sum_preserves_only_complete_aggregates():
    assert sum_optional_usage(5, 7) == 12
    assert sum_optional_usage(5, None) is None
    assert sum_optional_usage(None, 7) is None


def run(analysis_result, plan_result=None):
    classifier = FakeChain(response(analysis_result))
    planner = FakeChain(*([response(plan_result)] if plan_result is not None else []))
    graph = build_research_graph(
        classification_chain=classifier, planning_chain=planner
    )
    return graph.invoke(initial()), classifier, planner


@pytest.mark.parametrize(
    ("analysed", "planned", "route", "status", "calls"),
    [
        (analysis(), None, "direct", "direct_selected", 1),
        (analysis("calculation"), None, "calculate", "calculation_selected", 1),
        (analysis("comparison", True), plan(), "research", "planned", 2),
        (analysis("calculation", True), plan(), "research", "planned", 2),
    ],
)
def test_conditional_routes_and_no_unnecessary_planning(
    analysed, planned, route, status, calls
):
    result, classifier, planner = run(analysed, planned)
    assert result["execution_path"] == ["classify", route, "finalise"]
    assert result["status"] == status
    assert result["model_calls"] == calls
    assert len(classifier.calls) == 1
    assert len(planner.calls) == calls - 1
    if route == "research":
        assert result["input_tokens"] == 20
        assert result["output_tokens"] == 10
        assert result["usage_complete"] is True


def test_classification_parse_failure_routes_to_finalise():
    classifier = FakeChain(response(None))
    planner = FakeChain()
    result = build_research_graph(
        classification_chain=classifier, planning_chain=planner
    ).invoke(initial())
    assert result["execution_path"] == ["classify", "finalise"]
    assert result["status"] == "classification_failed"
    assert planner.calls == []


def test_planning_parse_failure_is_reported():
    classifier = FakeChain(response(analysis("comparison", True)))
    planner = FakeChain(response(None))
    result = build_research_graph(
        classification_chain=classifier, planning_chain=planner
    ).invoke(initial())
    assert result["status"] == "planning_failed"
    assert result["execution_path"] == ["classify", "research", "finalise"]


def test_evidence_required_plan_without_retrieval_is_rejected():
    classifier = FakeChain(response(analysis("comparison", True)))
    planner = FakeChain(response(plan(False)))
    result = build_research_graph(
        classification_chain=classifier, planning_chain=planner
    ).invoke(initial())
    assert result["status"] == "inconsistent_plan"


def test_usage_accounting_and_missing_metadata_are_explicit():
    classifier = FakeChain(response(analysis(), 7, 3))
    planner = FakeChain()
    result = build_research_graph(
        classification_chain=classifier, planning_chain=planner
    ).invoke(initial())
    assert (result["model_calls"], result["input_tokens"], result["output_tokens"]) == (
        1,
        7,
        3,
    )
    assert result["usage_complete"] is True
    classifier = FakeChain(response(analysis(), None, 3))
    result = build_research_graph(
        classification_chain=classifier, planning_chain=FakeChain()
    ).invoke(initial())
    assert result["input_tokens"] is None
    assert result["output_tokens"] is None
    assert result["usage_complete"] is False


@pytest.mark.parametrize(
    "metadata,expected",
    [
        ({"input_tokens": 11}, (11, None, False)),
        ({"output_tokens": 13}, (None, 13, False)),
        (
            {"input_tokens": -1, "output_tokens": 13},
            (None, 13, False),
        ),
        (
            {"input_tokens": 11, "output_tokens": -2},
            (11, None, False),
        ),
        (
            {"input_tokens": True, "output_tokens": 13},
            (None, 13, False),
        ),
        (
            {"input_tokens": 11, "output_tokens": False},
            (11, None, False),
        ),
    ],
)
def test_usage_extraction_keeps_independently_valid_counts(metadata, expected):
    raw = AIMessage(content="{}")
    object.__setattr__(raw, "usage_metadata", metadata)
    assert extract_usage(raw) == expected


def test_missing_planning_usage_propagates_after_complete_classification():
    classifier = FakeChain(response(analysis("comparison", True), 10, 4))
    planner = FakeChain(response(plan(), None, None))
    result = build_research_graph(
        classification_chain=classifier, planning_chain=planner
    ).invoke(initial())
    assert result["model_calls"] == 2
    assert result["input_tokens"] is None
    assert result["output_tokens"] is None
    assert result["usage_complete"] is False


def test_partial_planning_usage_preserves_independently_accountable_total():
    classifier = FakeChain(response(analysis("comparison", True), 10, 4))
    planner = FakeChain(
        response(
            plan(),
            malformed_usage={"input_tokens": 7, "output_tokens": -2},
        )
    )
    result = build_research_graph(
        classification_chain=classifier, planning_chain=planner
    ).invoke(initial())
    assert result["input_tokens"] == 17
    assert result["output_tokens"] is None
    assert result["usage_complete"] is False


def test_cyclic_completion_budget_boundary_exhaustion_and_pool_exhaustion():
    graph = build_cyclic_graph(("one", "two"))
    state = {
        "question": "Q",
        "findings": [],
        "iterations": 0,
        "target_findings": 2,
        "max_iterations": 2,
        "sufficient_evidence": False,
        "status": "pending",
        "summary": "",
        "execution_path": [],
    }
    original = dict(state)
    result = graph.invoke(state)
    assert result["status"] == "completed"  # target reached exactly at budget
    assert result["iterations"] == 2
    assert state == original
    limited = graph.invoke({**state, "target_findings": 3, "max_iterations": 1})
    assert limited["status"] == "iteration_limit"
    exhausted = graph.invoke({**state, "target_findings": 3, "max_iterations": 5})
    assert exhausted["status"] == "iteration_limit"
    assert exhausted["iterations"] == 5
    assert len(exhausted["findings"]) == 2


@pytest.mark.parametrize("target,budget", [(0, 1), (1, 0), (True, 1), (1, 1.5)])
def test_cyclic_graph_rejects_invalid_limits_through_public_invocation(target, budget):
    graph = build_cyclic_graph()
    state = {
        "question": "Q",
        "findings": [],
        "iterations": 0,
        "target_findings": target,
        "max_iterations": budget,
        "sufficient_evidence": False,
        "status": "pending",
        "summary": "",
        "execution_path": [],
    }
    with pytest.raises(ValueError, match="positive integer"):
        graph.invoke(state)


def test_graph_recursion_error_propagates():
    graph = build_cyclic_graph()
    state = {
        "question": "Q",
        "findings": [],
        "iterations": 0,
        "target_findings": 10,
        "max_iterations": 15,
        "sufficient_evidence": False,
        "status": "pending",
        "summary": "",
        "execution_path": [],
    }
    with pytest.raises(GraphRecursionError):
        graph.invoke(state, config={"recursion_limit": 4})


def test_streaming_matches_invoke_combined_stream_and_keeps_stable_snapshots():
    graph = build_cyclic_graph()
    state = {
        "question": "Q",
        "findings": [],
        "iterations": 0,
        "target_findings": 2,
        "max_iterations": 5,
        "sufficient_evidence": False,
        "status": "pending",
        "summary": "",
        "execution_path": [],
    }
    invoked = graph.invoke(state)
    updates = list(graph.stream(state, stream_mode="updates"))
    snapshots = list(graph.stream(state, stream_mode="values"))
    combined = list(graph.stream(state, stream_mode=["updates", "values"]))
    combined_updates = [event for mode, event in combined if mode == "updates"]
    combined_values = [event for mode, event in combined if mode == "values"]
    assert [next(iter(event)) for event in updates] == [
        "retrieve",
        "assess",
        "retrieve",
        "assess",
        "synthesise",
    ]
    assert snapshots[-1] == invoked
    assert combined_updates == updates
    assert combined_values == snapshots
    assert snapshots[1]["findings"] == ["AI agents can invoke external tools."]


def test_partial_stream_progress_survives_recursion_error():
    graph = build_cyclic_graph()
    state = {
        "question": "Q",
        "findings": [],
        "iterations": 0,
        "target_findings": 10,
        "max_iterations": 15,
        "sufficient_evidence": False,
        "status": "pending",
        "summary": "",
        "execution_path": [],
    }
    observed = []
    with pytest.raises(GraphRecursionError):
        for snapshot in graph.stream(
            state, stream_mode="values", config={"recursion_limit": 4}
        ):
            observed.append(deepcopy(snapshot))
    assert len(observed) == 5
    assert observed[-1]["iterations"] == 2
    assert observed[-1]["status"] == "pending"
    assert len(observed[-1]["findings"]) == 2


def test_message_reducer_replaces_by_message_id_and_preserves_tool_association():
    class State(TypedDict):
        messages: Annotated[list, add_messages]

    request = AIMessage(
        content="",
        id="assistant-request-message",
        tool_calls=[
            {"name": "lookup", "args": {}, "id": "call-1", "type": "tool_call"}
        ],
    )
    tool = ToolMessage(content="result", tool_call_id="call-1", id="tool-1")
    initial_answer = AIMessage(content="old", id="assistant-answer-message")
    revised = AIMessage(content="revised", id="assistant-answer-message")
    graph = StateGraph(State)
    graph.add_node("request", lambda state: {"messages": [request]})
    graph.add_node("tool_result", lambda state: {"messages": [tool]})
    graph.add_node("answer", lambda state: {"messages": [initial_answer]})
    graph.add_node("revise", lambda state: {"messages": [revised]})
    graph.add_edge(START, "request")
    graph.add_edge("request", "tool_result")
    graph.add_edge("tool_result", "answer")
    graph.add_edge("answer", "revise")
    graph.add_edge("revise", END)

    human = HumanMessage(content="Q", id="human-message")
    result = graph.compile().invoke({"messages": [human]})
    messages = result["messages"]
    assert len(messages) == 4
    assert messages[0] == human
    assert messages[1] == request
    assert messages[2] == tool
    assert messages[3].content == "revised"
    assert messages[3].id == initial_answer.id
    assert request.tool_calls[0]["id"] == tool.tool_call_id
    assert request.id != request.tool_calls[0]["id"]
    assert tool.id != tool.tool_call_id
    assert len({message.id for message in messages}) == 4
    # add_messages replaces the matching answer while preserving unrelated entries.
    direct = add_messages([human, request, tool, initial_answer], [revised])
    assert direct == messages
    assert len(add([human, initial_answer], [revised])) == 3


def test_state_default_replacement_and_additive_reducers():
    class Replace(TypedDict):
        question: str
        finding: str
        counter: int

    graph = StateGraph(Replace)
    graph.add_node(
        "first", lambda state: {"finding": "first", "counter": state["counter"] + 1}
    )
    graph.add_node(
        "second", lambda state: {"finding": "second", "counter": state["counter"] + 1}
    )
    graph.add_edge(START, "first")
    graph.add_edge("first", "second")
    graph.add_edge("second", END)
    result = graph.compile().invoke(
        {"question": "retained", "finding": "initial", "counter": 0}
    )
    assert result == {
        "question": "retained",
        "finding": "second",
        "counter": 2,
    }

    class Additive(TypedDict):
        findings: Annotated[list[str], add]
        count: Annotated[int, add]

    graph = StateGraph(Additive)
    graph.add_node("first", lambda state: {"findings": ["first"], "count": 1})
    graph.add_node("second", lambda state: {"findings": ["second"], "count": 1})
    graph.add_edge(START, "first")
    graph.add_edge("first", "second")
    graph.add_edge("second", END)
    assert graph.compile().invoke({"findings": [], "count": 0}) == {
        "findings": ["first", "second"],
        "count": 2,
    }
