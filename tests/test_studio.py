import importlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from aion import models, studio
from aion.agent import AGENT_POLICY
from aion.config import ModelConfig
from aion.graph_agent import initial_agent_state
from aion.tools import calculate_accuracy, calculate_mean, calculate_percentage_change

ROOT = Path(__file__).parents[1]
FIXTURE_DIR = ROOT / "examples" / "studio"
TOOLS = [calculate_mean, calculate_percentage_change, calculate_accuracy]


def test_studio_configuration_registers_both_graphs():
    config = json.loads((ROOT / "langgraph.json").read_text())
    assert config["graphs"] == {
        "cyclic_research": "./src/aion/studio.py:cyclic_graph",
        "autonomous_agent": "./src/aion/studio.py:autonomous_agent",
        "persistent_research": "./src/aion/studio.py:persistent_research",
    }


def test_studio_import_builds_agent_without_model_inference(monkeypatch):
    model = Mock(spec=BaseChatModel)
    model.bind_tools.return_value = RunnableLambda(
        lambda _: AIMessage(content="this must not be invoked")
    )
    monkeypatch.setattr(models, "create_chat_model", Mock(return_value=model))
    module = importlib.reload(studio)
    models.create_chat_model.assert_called_once_with(ModelConfig())
    model.bind_tools.assert_called_once_with(TOOLS)
    model.invoke.assert_not_called()
    assert "invoke_model" in module.autonomous_agent.get_graph().nodes
    assert {"retrieve", "assess", "synthesise", "stop_at_limit"} <= set(
        module.cyclic_graph.get_graph().nodes
    )

    # Restore the module's real model-backed compiled graph after this isolated check.
    monkeypatch.undo()
    importlib.reload(studio)


@pytest.mark.parametrize(
    ("filename", "reasoning_history"),
    [
        ("s01_direct_answer.json", True),
        ("s02_single_tool.json", True),
        ("s03_dependent_tool.json", True),
        ("s04_filtered_reasoning_history.json", False),
    ],
)
def test_autonomous_agent_studio_fixtures_match_input_schema(
    filename, reasoning_history
):
    fixture = json.loads((FIXTURE_DIR / filename).read_text())
    parsed = studio.autonomous_agent.get_input_schema().model_validate(fixture)
    assert parsed.question
    assert parsed.max_model_calls == 6 and parsed.max_tool_calls == 10
    assert parsed.include_reasoning_history is reasoning_history


def test_public_studio_graph_accepts_minimal_input_and_executes_tool():
    first = AIMessage(
        content="",
        tool_calls=[_tool_call()],
        usage_metadata={"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
    )
    final = AIMessage(
        content="The mean is 21.",
        usage_metadata={"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
    )
    model, captured = _sequenced_model(first, final)
    graph = studio.build_agent_graph(
        model,
        TOOLS,
        input_schema=studio.AgentQuestionInput,
        input_initializer=studio.initialize_agent_question,
    )
    result = graph.invoke(
        {"question": "Calculate the mean of 12, 18, 24 and 30."},
        config={"recursion_limit": 50},
    )
    assert result["answer"] == "The mean is 21."
    assert result["model_calls"] == 2 and result["tool_calls"] == 1
    assert result["messages"][0].content == AGENT_POLICY
    assert captured["contexts"][1][-1].tool_call_id == "stream-call"


def test_public_studio_input_validation_and_overrides():
    schema = studio.autonomous_agent.get_input_schema()
    with pytest.raises(Exception, match="question"):
        schema.model_validate({})
    with pytest.raises(Exception, match="question"):
        schema.model_validate({"question": "   "})
    with pytest.raises(Exception, match="max_model_calls"):
        schema.model_validate({"question": "Q", "max_model_calls": True})
    parsed = schema.model_validate(
        {
            "question": "Q",
            "max_model_calls": 2,
            "max_tool_calls": 3,
            "include_reasoning_history": False,
        }
    )
    state = studio.initialize_agent_question(parsed)
    assert state["max_model_calls"] == 2 and state["max_tool_calls"] == 3
    assert state["include_reasoning_history"] is False
    assert state["model_calls"] == state["tool_calls"] == 0
    assert (
        studio.build_agent_graph(Mock(spec=BaseChatModel), TOOLS).get_input_schema()
        is not None
    )


def _sequenced_model(*responses):
    captured = {"contexts": []}
    iterator = iter(responses)

    def respond(messages):
        captured["contexts"].append(list(messages))
        return next(iterator)

    model = Mock(spec=BaseChatModel)
    model.bind_tools.return_value = RunnableLambda(respond)
    return model, captured


def _tool_call(call_id="stream-call"):
    return {
        "name": "calculate_mean",
        "args": {"values": [12, 18, 24, 30]},
        "id": call_id,
        "type": "tool_call",
    }


def _normalized(state):
    result = dict(state)
    result["messages"] = []
    for message in state["messages"]:
        item = message.model_dump(mode="python")
        item.pop("id", None)
        result["messages"].append(item)
    return result


def test_agent_stream_updates_and_values_match_invocation():
    first = AIMessage(
        content="",
        id="stream-model-call",
        tool_calls=[_tool_call()],
        usage_metadata={"input_tokens": 10, "output_tokens": 4, "total_tokens": 14},
    )
    final = AIMessage(
        content="The mean is 21.",
        id="stream-final-answer",
        usage_metadata={"input_tokens": 12, "output_tokens": 3, "total_tokens": 15},
    )
    invoke_model, _ = _sequenced_model(first, final)
    invoke_graph = studio.build_agent_graph(invoke_model, TOOLS)
    invoke_state = initial_agent_state("Calculate the mean.")
    expected = invoke_graph.invoke(invoke_state)

    stream_first = AIMessage(
        content="",
        id="stream-model-call",
        tool_calls=[_tool_call()],
        usage_metadata={"input_tokens": 10, "output_tokens": 4, "total_tokens": 14},
    )
    stream_final = AIMessage(
        content="The mean is 21.",
        id="stream-final-answer",
        usage_metadata={"input_tokens": 12, "output_tokens": 3, "total_tokens": 15},
    )
    stream_model, _ = _sequenced_model(stream_first, stream_final)
    stream_graph = studio.build_agent_graph(stream_model, TOOLS)
    updates, snapshots, messages_events = [], [], []
    for mode, event in stream_graph.stream(
        initial_agent_state("Calculate the mean."),
        stream_mode=["updates", "values", "messages"],
    ):
        if mode == "updates":
            updates.append(event)
        elif mode == "values":
            snapshots.append(event)
        elif mode == "messages":
            messages_events.append(event)

    final_streamed = snapshots[-1]
    node_updates = [node for event in updates for node in event]
    tool_messages = [
        m for m in final_streamed["messages"] if isinstance(m, ToolMessage)
    ]
    assert {"invoke_model", "execute_tools", "finalise_answer"} <= set(node_updates)
    assert final_streamed["answer"] == "The mean is 21."
    assert final_streamed["status"] == "completed"
    assert final_streamed["model_calls"] == 2
    assert final_streamed["tool_calls"] == 1
    assert len(tool_messages) == 1
    assert tool_messages[0].tool_call_id == "stream-call"
    assert tool_messages[0].content == "21.0"
    assert final_streamed["input_tokens"] == 22
    assert final_streamed["output_tokens"] == 7
    assert final_streamed["usage_complete"] is True
    assert final_streamed["trace_complete"] is True
    assert final_streamed["history_protocol_valid"] is True
    assert _normalized(final_streamed) == _normalized(expected)
    assert isinstance(messages_events, list)


def test_exported_cyclic_studio_graph_preserves_experiment_33_fixtures():
    cyclic_fixtures = ROOT / "examples" / "experiment_33"
    fixture = json.loads((cyclic_fixtures / "scenario_a.json").read_text())
    result = studio.cyclic_graph.invoke(fixture)
    assert result["iterations"] == 3
    assert result["status"] == "completed"
    assert len(result["findings"]) == 3
