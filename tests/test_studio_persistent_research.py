"""Studio adapter tests use the actual persistent research graph."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from aion.research_session_graph import build_persistent_research_graph
from aion.sessions import ResearchSession, StudioResearchInput

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "examples" / "studio"
sys.path.insert(0, str(ROOT))


def _demo_dependencies():
    return importlib.import_module(
        "examples.studio.research_dependencies"
    ).build_demo_dependencies()


def _run_fixture(filename: str):
    graph = build_persistent_research_graph(
        _demo_dependencies(),
        checkpointer=InMemorySaver(),
        input_schema=StudioResearchInput,
    )
    request = json.loads((FIXTURES / filename).read_text())
    thread_id = f"studio-{Path(filename).stem}"
    config = {"configurable": {"thread_id": thread_id}}
    output = graph.invoke(request, config)
    while any(
        getattr(task, "interrupts", ()) for task in graph.get_state(config).tasks
    ):
        output = graph.invoke(Command(resume={"decision": "continue"}), config)
    session = ResearchSession.from_json(output["session_json"])
    return session, graph, config


def test_studio_input_is_concise_and_validated():
    direct = json.loads((FIXTURES / "r01_persistent_direct.json").read_text())
    request = StudioResearchInput.model_validate(direct)
    assert request.question == "What is overfitting in machine learning?"
    assert request.interaction_profile == "autonomous"
    with pytest.raises(ValueError, match="question"):
        StudioResearchInput.model_validate({})
    with pytest.raises(ValueError, match="extra"):
        StudioResearchInput.model_validate({**direct, "unexpected": True})
    with pytest.raises(ValueError, match="response_path"):
        StudioResearchInput.model_validate(
            {**direct, "configuration": {"response_path": "unknown"}}
        )


def test_studio_thread_is_bound_to_its_original_question():
    graph = build_persistent_research_graph(
        _demo_dependencies(),
        checkpointer=InMemorySaver(),
        input_schema=StudioResearchInput,
    )
    config = {"configurable": {"thread_id": "studio-identity"}}
    request = {
        "question": "What is overfitting?",
        "configuration": {"response_path": "direct_conceptual"},
    }
    graph.invoke(request, config)
    with pytest.raises(ValueError, match="unrelated research question"):
        graph.invoke(
            {
                "question": "A different question",
                "configuration": {"response_path": "direct_conceptual"},
            },
            config,
        )


def test_registered_factory_requires_explicit_dependency_mode(monkeypatch):
    from aion import studio

    monkeypatch.delenv("AION_STUDIO_MODE", raising=False)
    monkeypatch.delenv("AION_STUDIO_DEPENDENCIES", raising=False)
    with pytest.raises(RuntimeError, match="AION_STUDIO_MODE"):
        studio.persistent_research()
    monkeypatch.setenv("AION_STUDIO_MODE", "demo")
    monkeypatch.setenv(
        "AION_STUDIO_DEPENDENCIES",
        "examples.studio.research_dependencies:build_demo_dependencies",
    )
    graph = studio.persistent_research()
    assert (
        graph.get_input_schema()
        .model_validate({"question": "Q", "interaction_profile": "autonomous"})
        .question
        == "Q"
    )
    assert {
        "interpret_question_and_route",
        "execute_direct_response",
        "execute_investigation",
        "synthesise_and_validate_grounding",
        "verify_candidate",
        "render_and_finalise",
    } <= set(graph.get_graph().nodes)


def test_direct_and_numerical_studio_fixtures_use_persistent_graph():
    direct, _, _ = _run_fixture("r01_persistent_direct.json")
    numerical, _, _ = _run_fixture("r02_persistent_numerical.json")
    assert direct.route == "direct_conceptual"
    assert direct.rendered_result is not None
    assert not direct.source_workspace or not direct.source_workspace.entries
    assert numerical.route == "research"
    assert numerical.numerical_results["mean"].value == 80.0
    assert numerical.numerical_results["percentage_change"].value == 15.0
    assert numerical.plan_execution is not None
    assert numerical.resolved_dependencies
    assert numerical.termination_reason == "completed"


def test_multi_unit_synthetic_evidence_studio_fixture_integrity():
    session, graph, config = _run_fixture("r03_persistent_synthetic_evidence.json")
    assert session.route == "research"
    assert session.source_workspace is not None
    assert session.evidence_ledger is not None
    assert session.source_workspace.entries
    assert session.evidence_ledger.evidence
    assert any("synthetic" in item.casefold() for item in session.limitations)
    assert session.synthesis is not None
    assert session.deterministic_verification is not None
    # The final checkpoint and public history remain inspectable after all
    # committed continuation boundaries have been consumed.
    assert graph.get_state(config).next == ()
    assert len(list(graph.get_state_history(config))) > 1


def test_strict_fresh_process_restores_json_session_contracts():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "persistent_research_studio_example",
        ROOT / "examples" / "105_persistent_research_studio.py",
    )
    assert spec is not None and spec.loader is not None
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    probe = example._run_strict_serialization_probe()
    assert probe["strict_fresh_process"]["restored"] is True
    assert probe["strict_fresh_process"]["result"] == {
        "mean": 80.0,
        "percentage_change": 15.0,
    }
    assert probe["strict_fresh_process"]["checkpoint_channel_types"] == {
        "session_json": "str",
        "question": "NoneType",
        "session_id": "NoneType",
        "interaction_profile": "NoneType",
        "interaction_policy": "NoneType",
        "intervention_context": "NoneType",
        "configuration": "NoneType",
    }
    assert probe["strict_fresh_process"]["evidence_ids"]
    assert probe["strict_fresh_process"]["source_ids"]
    assert probe["temporary_artifacts_removed"] is True
