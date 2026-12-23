"""Studio-facing interventions use the production graph contracts."""

from __future__ import annotations

import importlib
import json
import shutil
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


def _graph():
    dependencies = importlib.import_module(
        "examples.studio.research_dependencies"
    ).build_demo_dependencies()
    return build_persistent_research_graph(
        dependencies,
        checkpointer=InMemorySaver(),
        input_schema=StudioResearchInput,
    )


def _run(graph, name: str, thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    request = json.loads((FIXTURES / name).read_text())
    graph.invoke(request, config)
    return config, ResearchSession.from_json(
        graph.get_state(config).values["session_json"]
    )


def _resume(graph, config, request, decision, **fields):
    return graph.invoke(
        Command(
            resume={
                "request_id": request.request_id,
                "decision": decision,
                **fields,
            }
        ),
        config,
    )


def test_studio_clarification_uses_typed_interrupt_and_preserves_pending_after_invalid():
    graph = _graph()
    config, pending = _run(
        graph, "r04_persistent_clarification.json", "84b-test-clarification"
    )
    request = pending.pending_intervention
    interrupt_item = graph.get_state(config).tasks[0].interrupts[0]
    assert request.intervention_type == "clarification"
    assert interrupt_item.value["request_id"] == request.request_id
    assert interrupt_item.id != request.request_id
    assert interrupt_item.response_schema["properties"]["request_id"]["const"] == (
        request.request_id
    )
    invalid_schema = interrupt_item.response_schema["$defs"]
    assert (
        next(iter(invalid_schema.values()))["properties"]["total_predictions"][
            "minimum"
        ]
        == 80
    )

    with pytest.raises(ValueError):
        graph.invoke(Command(resume="not-a-structured-response"), config)
    assert (
        ResearchSession.from_json(
            graph.get_state(config).values["session_json"]
        ).pending_intervention.request_id
        == request.request_id
    )

    with pytest.raises(ValueError):
        _resume(
            graph,
            config,
            request,
            "provide",
            values={"total_predictions": 70},
        )
    assert (
        ResearchSession.from_json(
            graph.get_state(config).values["session_json"]
        ).pending_intervention.request_id
        == request.request_id
    )

    result = graph.invoke(
        Command(
            resume={
                "request_id": request.request_id,
                "decision": "provide",
                "values": {"total_predictions": 100},
            }
        ),
        config,
    )
    completed = ResearchSession.from_json(result["session_json"])
    assert completed.original_question == pending.original_question
    assert completed.numerical_results["accuracy"].value == 80.0
    assert completed.clarifications == {"total_predictions": 100}
    assert completed.progress["clarification_provenance"] == {
        "total_predictions": "user_clarification"
    }
    assert len(completed.intervention_history) == 1


def test_studio_unavailable_and_stale_responses_do_not_execute_accuracy():
    graph = _graph()
    config, pending = _run(
        graph, "r04_persistent_clarification.json", "84b-unavailable-test"
    )
    request = pending.pending_intervention
    other_config, other_session = _run(
        graph, "r04_persistent_clarification.json", "84b-unrelated-test"
    )
    assert other_config != config
    with pytest.raises(ValueError):
        graph.invoke(
            Command(
                resume={
                    "decision": "provide",
                    "request_id": other_session.pending_intervention.request_id,
                    "values": {"total_predictions": 100},
                }
            ),
            config,
        )
    assert (
        ResearchSession.from_json(
            graph.get_state(config).values["session_json"]
        ).pending_intervention.request_id
        == request.request_id
    )
    unavailable = _resume(graph, config, request, "unavailable")
    result = ResearchSession.from_json(unavailable["session_json"])
    assert result.termination_reason == "required_information_unavailable"
    assert not result.numerical_results


def test_studio_proposal_and_resource_approval_preserve_existing_boundaries():
    graph = _graph()
    autonomous_config, autonomous = _run(
        graph,
        "r03_persistent_synthetic_evidence.json",
        "84b-autonomous-evidence-test",
    )
    assert autonomous.interaction_policy.profile == "autonomous"
    assert autonomous.pending_intervention is None
    assert autonomous.source_workspace and autonomous.source_workspace.entries
    assert graph.get_state(autonomous_config).tasks

    graph = _graph()
    config, proposal = _run(
        graph, "r05_persistent_proposal_approval.json", "84b-proposal-test"
    )
    assert proposal.pending_intervention.intervention_type == "proposal_approval"
    assert proposal.source_workspace is None
    rejected = ResearchSession.from_json(
        _resume(
            graph,
            config,
            proposal.pending_intervention,
            "reject",
        )["session_json"]
    )
    assert rejected.termination_reason == "proposal_approval_rejected"
    assert rejected.source_workspace is None

    graph = _graph()
    config, resource = _run(
        graph, "r06_persistent_resource_approval.json", "84b-resource-test"
    )
    request = resource.pending_intervention
    assert request.intervention_type == "resource_approval"
    assert request.operation_id == "fixture-source-inspection-v1"
    assert request.estimate.action_dispatches == 1
    rejected = ResearchSession.from_json(
        _resume(graph, config, request, "reject")["session_json"]
    )
    assert rejected.termination_reason == "resource_approval_rejected"
    assert rejected.source_workspace is None

    graph = _graph()
    _, approved_pending = _run(
        graph, "r05_persistent_proposal_approval.json", "84b-proposal-approve-test"
    )
    approved = graph.invoke(
        Command(
            resume={
                "request_id": approved_pending.pending_intervention.request_id,
                "decision": "approve",
            }
        ),
        {"configurable": {"thread_id": "84b-proposal-approve-test"}},
    )
    approved_session = ResearchSession.from_json(approved["session_json"])
    assert approved_session.source_workspace.entries

    graph = _graph()
    config, hard = _run(graph, "r06a_persistent_hard_limit.json", "84b-hard-limit-test")
    assert hard.status == "blocked"
    assert hard.termination_reason == "hard_resource_limit:action_dispatches"
    assert hard.pending_intervention is None
    assert not hard.source_workspace
    assert not graph.get_state(config).tasks


def test_studio_committed_continuation_preserves_existing_source_and_evidence():
    graph = _graph()
    config, pending = _run(
        graph, "r07_persistent_continuation.json", "84b-continuation-test"
    )
    before = graph.get_state(config)
    assert before.tasks and before.tasks[0].interrupts
    assert pending.investigation_continuation is not None
    assert pending.source_workspace and pending.evidence_ledger is not None
    assert not pending.evidence_ledger.evidence
    source_ids = [item.key for item in pending.source_workspace.entries]
    committed_actions = pending.progress["action_history"]
    original_question = pending.original_question
    while any(
        getattr(task, "interrupts", ()) for task in graph.get_state(config).tasks
    ):
        output = graph.invoke(Command(resume={"decision": "continue"}), config)
    completed = ResearchSession.from_json(output["session_json"])
    assert completed.original_question == original_question
    assert [item.key for item in completed.source_workspace.entries] == source_ids
    assert completed.progress["action_history"][: len(committed_actions)] == (
        committed_actions
    )
    assert completed.evidence_ledger.evidence
    assert completed.synthesis.status == "success"
    assert completed.deterministic_verification.status == "success"


def test_studio_resource_rejection_after_committed_unit_preserves_partial_state():
    graph = _graph()
    config, pending = _run(
        graph,
        "r08_persistent_resource_after_unit.json",
        "84b-resource-after-unit-test",
    )
    request = pending.pending_intervention
    assert request.intervention_type == "resource_approval"
    assert pending.investigation_continuation is not None
    assert pending.source_workspace and pending.source_workspace.entries
    source_ids = [item.key for item in pending.source_workspace.entries]
    rejected = ResearchSession.from_json(
        _resume(graph, config, request, "reject")["session_json"]
    )
    assert rejected.termination_reason == "resource_approval_rejected"
    assert [item.key for item in rejected.source_workspace.entries] == source_ids
    assert rejected.investigation_continuation is not None


@pytest.mark.skipif(
    shutil.which("langgraph") is None,
    reason="requires the optional studio dependency group",
)
def test_actual_development_server_api_interrupt_invalid_and_valid_resume():
    import importlib.util

    path = ROOT / "examples" / "106_persistent_research_studio_intervention.py"
    spec = importlib.util.spec_from_file_location("studio_intervention_example", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module._server_interrupt_resume()
    assert result["accuracy"] == 80.0
    assert result["pending_after_invalid"] is True
    assert result["stale_resume_error"]["error"] == "ValidationError"
    assert (
        result["aion_intervention_id"]
        == result["expected_response_schema"]["properties"]["request_id"]["const"]
    )
    assert result["langgraph_interrupt_id"] != result["aion_intervention_id"]
    assert result["decision_history"] == 1
    assert result["serializer_warning_lines"] == []
    assert result["initial_accuracy_execution_records"] == 0
    assert result["final_accuracy_execution_records"] == 1
