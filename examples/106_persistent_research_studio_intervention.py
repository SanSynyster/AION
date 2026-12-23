"""Exercise existing AION interventions through the Studio graph and API."""

from __future__ import annotations

import importlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import ValidationError

from aion.research_session_graph import build_persistent_research_graph
from aion.sessions import ResearchSession, StudioResearchInput

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "examples" / "studio"
sys.path.insert(0, str(ROOT))
build_demo_dependencies = importlib.import_module(
    "examples.studio.research_dependencies"
).build_demo_dependencies


def _graph():
    return build_persistent_research_graph(
        build_demo_dependencies(),
        checkpointer=InMemorySaver(),
        input_schema=StudioResearchInput,
    )


def _request(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


def _session(graph, config: dict) -> ResearchSession:
    return ResearchSession.from_json(graph.get_state(config).values["session_json"])


def _resume(graph, config: dict, response: dict) -> ResearchSession:
    result = graph.invoke(Command(resume=response), config)
    return ResearchSession.from_json(result["session_json"])


def _complete_continuation(graph, config: dict) -> ResearchSession:
    session = _session(graph, config)
    while any(
        getattr(task, "interrupts", ()) for task in graph.get_state(config).tasks
    ):
        result = graph.invoke(Command(resume={"decision": "continue"}), config)
        session = ResearchSession.from_json(result["session_json"])
    return session


def _direct_graph_controls() -> dict:
    output = {}

    graph = _graph()
    config = {"configurable": {"thread_id": "84b-clarification"}}
    graph.invoke(_request("r04_persistent_clarification.json"), config)
    pending = _session(graph, config)
    interrupt = graph.get_state(config).tasks[0].interrupts[0]
    request_id = pending.pending_intervention.request_id
    invalid_rejected = False
    try:
        _resume(
            graph,
            config,
            {
                "decision": "provide",
                "request_id": request_id,
                "values": {"total_predictions": 70},
            },
        )
    except ValidationError:
        invalid_rejected = True
    still_pending = _session(graph, config).pending_intervention is not None
    completed = _resume(
        graph,
        config,
        {
            "decision": "provide",
            "request_id": request_id,
            "values": {"total_predictions": 100},
        },
    )
    output["clarification"] = {
        "original_question": completed.original_question,
        "request_id": request_id,
        "langgraph_interrupt_id": interrupt.id,
        "response_schema": interrupt.response_schema,
        "invalid_rejected_and_still_pending": invalid_rejected and still_pending,
        "accuracy": completed.numerical_results["accuracy"].value,
        "clarifications": completed.clarifications,
        "clarification_provenance": completed.progress.get("clarification_provenance"),
        "decision_history": len(completed.intervention_history),
    }

    graph = _graph()
    config = {"configurable": {"thread_id": "84b-unavailable"}}
    graph.invoke(_request("r04_persistent_clarification.json"), config)
    request_id = _session(graph, config).pending_intervention.request_id
    unavailable = _resume(
        graph,
        config,
        {"decision": "unavailable", "request_id": request_id},
    )
    output["unavailable_information"] = {
        "status": unavailable.status,
        "termination_reason": unavailable.termination_reason,
        "numerical_results": unavailable.numerical_results,
    }

    graph = _graph()
    config = {"configurable": {"thread_id": "84b-proposal"}}
    graph.invoke(_request("r05_persistent_proposal_approval.json"), config)
    proposal = _session(graph, config)
    proposal_id = proposal.pending_intervention.proposal_id
    approved = _resume(
        graph,
        config,
        {"decision": "approve", "request_id": proposal.pending_intervention.request_id},
    )
    approved = (
        _complete_continuation(graph, config)
        if approved.investigation_continuation
        else approved
    )
    output["proposal_approval"] = {
        "proposal_id": proposal_id,
        "preapproval_sources": len(proposal.source_workspace.entries)
        if proposal.source_workspace
        else 0,
        "postapproval_sources": len(approved.source_workspace.entries)
        if approved.source_workspace
        else 0,
        "decision_history": len(approved.intervention_history),
        "termination_reason": approved.termination_reason,
    }

    graph = _graph()
    config = {"configurable": {"thread_id": "84b-proposal-rejected"}}
    graph.invoke(_request("r05_persistent_proposal_approval.json"), config)
    rejected_request = _session(graph, config).pending_intervention
    rejected = _resume(
        graph,
        config,
        {"decision": "reject", "request_id": rejected_request.request_id},
    )
    output["proposal_rejection"] = {
        "status": rejected.status,
        "termination_reason": rejected.termination_reason,
        "sources": len(rejected.source_workspace.entries)
        if rejected.source_workspace
        else 0,
    }

    graph = _graph()
    config = {"configurable": {"thread_id": "84b-resource"}}
    graph.invoke(_request("r06_persistent_resource_approval.json"), config)
    resource = _session(graph, config)
    resource_request = resource.pending_intervention
    rejected = _resume(
        graph,
        config,
        {"decision": "reject", "request_id": resource_request.request_id},
    )
    output["resource_rejection"] = {
        "operation_id": resource_request.operation_id,
        "estimate": resource_request.estimate.model_dump(mode="json"),
        "status": rejected.status,
        "termination_reason": rejected.termination_reason,
        "sources": len(rejected.source_workspace.entries)
        if rejected.source_workspace
        else 0,
    }

    graph = _graph()
    config = {"configurable": {"thread_id": "84b-resource-approved"}}
    graph.invoke(_request("r06_persistent_resource_approval.json"), config)
    resource_request = _session(graph, config).pending_intervention
    approved = _resume(
        graph,
        config,
        {"decision": "approve", "request_id": resource_request.request_id},
    )
    approved = (
        _complete_continuation(graph, config)
        if approved.investigation_continuation
        else approved
    )
    output["resource_approval"] = {
        "operation_id": resource_request.operation_id,
        "status": approved.status,
        "source_count": len(approved.source_workspace.entries)
        if approved.source_workspace
        else 0,
        "decision_history": len(approved.intervention_history),
    }

    graph = _graph()
    config = {"configurable": {"thread_id": "84b-hard-limit"}}
    graph.invoke(_request("r06a_persistent_hard_limit.json"), config)
    blocked = _session(graph, config)
    output["hard_limit"] = {
        "status": blocked.status,
        "termination_reason": blocked.termination_reason,
        "pending_intervention": blocked.pending_intervention is not None,
        "sources": len(blocked.source_workspace.entries)
        if blocked.source_workspace
        else 0,
    }

    graph = _graph()
    config = {"configurable": {"thread_id": "84b-resource-after-unit"}}
    graph.invoke(_request("r08_persistent_resource_after_unit.json"), config)
    partial = _session(graph, config)
    partial_request = partial.pending_intervention
    partial_source_ids = [item.key for item in partial.source_workspace.entries]
    partial_rejected = _resume(
        graph,
        config,
        {
            "decision": "reject",
            "request_id": partial_request.request_id,
        },
    )
    output["resource_rejection_after_committed_unit"] = {
        "pending_type": partial_request.intervention_type,
        "operation_id": partial_request.operation_id,
        "committed_source_ids": partial_source_ids,
        "source_ids_after_rejection": [
            item.key for item in partial_rejected.source_workspace.entries
        ]
        if partial_rejected.source_workspace
        else [],
        "investigation_continuation_preserved": partial_rejected.investigation_continuation
        is not None,
        "termination_reason": partial_rejected.termination_reason,
    }

    graph = _graph()
    config = {"configurable": {"thread_id": "84b-continuation"}}
    graph.invoke(_request("r07_persistent_continuation.json"), config)
    before = _session(graph, config)
    boundary_interrupt = graph.get_state(config).tasks[0].interrupts[0]
    boundary_checkpoint_id = graph.get_state(config).config["configurable"][
        "checkpoint_id"
    ]
    source_ids = (
        [entry.key for entry in before.source_workspace.entries]
        if before.source_workspace
        else []
    )
    evidence_ids = (
        [item.evidence_id for item in before.evidence_ledger.evidence]
        if before.evidence_ledger
        else []
    )
    resumed = _complete_continuation(graph, config)
    output["committed_continuation"] = {
        "interrupt_id": boundary_interrupt.id,
        "boundary_checkpoint_id": boundary_checkpoint_id,
        "original_question_preserved": resumed.original_question
        == before.original_question,
        "sources_before": source_ids,
        "sources_after": [entry.key for entry in resumed.source_workspace.entries]
        if resumed.source_workspace
        else [],
        "evidence_before": evidence_ids,
        "evidence_after": [
            item.evidence_id for item in resumed.evidence_ledger.evidence
        ]
        if resumed.evidence_ledger
        else [],
        "termination_reason": resumed.termination_reason,
        "synthesis": resumed.synthesis.status if resumed.synthesis else None,
        "verification": resumed.deterministic_verification.status
        if resumed.deterministic_verification
        else None,
    }
    return output


def _http_json(url: str, payload: dict | None = None) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.loads(response.read())


def _server_interrupt_resume() -> dict:
    executable = shutil.which("langgraph")
    if executable is None:
        raise RuntimeError(
            "langgraph CLI is unavailable; use the studio dependency group"
        )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory(prefix="aion-84b-server-") as temp:
        config_path = Path(temp) / "langgraph.json"
        config_path.write_text(
            json.dumps(
                {
                    "dependencies": [str(ROOT)],
                    "graphs": {
                        "persistent_research": f"{ROOT}/src/aion/studio.py:persistent_research"
                    },
                }
            )
        )
        env = dict(os.environ)
        env["AION_STUDIO_MODE"] = "demo"
        env["AION_STUDIO_DEPENDENCIES"] = (
            "examples.studio.research_dependencies:build_demo_dependencies"
        )
        env["LANGCHAIN_TRACING_V2"] = "false"
        env["LANGSMITH_TRACING"] = "false"
        process = subprocess.Popen(
            [
                executable,
                "dev",
                "--config",
                str(config_path),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--no-browser",
                "--no-reload",
            ],
            cwd=temp,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        base = f"http://127.0.0.1:{port}"
        try:
            for _ in range(80):
                if process.poll() is not None:
                    raise RuntimeError("LangGraph development server exited at startup")
                try:
                    _http_json(f"{base}/ok")
                    break
                except (OSError, urllib.error.URLError):
                    time.sleep(0.25)
            else:
                raise TimeoutError(
                    "LangGraph development server did not become healthy"
                )
            assistant = _http_json(
                f"{base}/assistants/search", {"graph_id": "persistent_research"}
            )[0]["assistant_id"]
            thread_id = _http_json(f"{base}/threads", {})["thread_id"]
            initial = _http_json(
                f"{base}/threads/{thread_id}/runs/wait",
                {
                    "assistant_id": assistant,
                    "input": _request("r04_persistent_clarification.json"),
                },
            )
            before = _http_json(f"{base}/threads/{thread_id}/state")
            interruption = before["interrupts"][0]
            persisted = json.loads(before["values"]["session_json"])
            pending_id = persisted["pending_intervention"]["request_id"]
            if interruption["value"]["request_id"] != pending_id:
                raise AssertionError(
                    "Studio interrupt and AION request identities differ"
                )
            stale = _http_json(
                f"{base}/threads/{thread_id}/runs/wait",
                {
                    "assistant_id": assistant,
                    "command": {
                        "resume": {
                            "decision": "provide",
                            "request_id": "stale-request-from-another-session",
                            "values": {"total_predictions": 100},
                        }
                    },
                },
            )
            after_stale = _http_json(f"{base}/threads/{thread_id}/state")
            if not stale.get("__error__") or not after_stale.get("interrupts"):
                raise AssertionError(
                    "stale response did not preserve pending interrupt"
                )
            invalid = _http_json(
                f"{base}/threads/{thread_id}/runs/wait",
                {
                    "assistant_id": assistant,
                    "command": {
                        "resume": {
                            "decision": "provide",
                            "request_id": pending_id,
                            "values": {"total_predictions": 70},
                        }
                    },
                },
            )
            after_invalid = _http_json(f"{base}/threads/{thread_id}/state")
            if not invalid.get("__error__") or not after_invalid.get("interrupts"):
                raise AssertionError(
                    "invalid response did not preserve pending interrupt"
                )
            resumed = _http_json(
                f"{base}/threads/{thread_id}/runs/wait",
                {
                    "assistant_id": assistant,
                    "command": {
                        "resume": {
                            "decision": "provide",
                            "request_id": pending_id,
                            "values": {"total_predictions": 100},
                        }
                    },
                },
            )
            final = ResearchSession.model_validate_json(resumed["session_json"])
            if final.session_id != thread_id:
                raise AssertionError("Studio thread and AION session identities differ")
            after = _http_json(f"{base}/threads/{thread_id}/state")
            result = {
                "thread_id": thread_id,
                "session_id": final.session_id,
                "langgraph_interrupt_id": interruption["id"],
                "pending_checkpoint_id": before["checkpoint_id"],
                "final_checkpoint_id": after["checkpoint_id"],
                "aion_intervention_id": pending_id,
                "expected_response_schema": interruption["response_schema"],
                "initial_run_pending": bool(persisted["pending_intervention"]),
                "invalid_resume_error": invalid["__error__"],
                "stale_resume_error": stale["__error__"],
                "pending_after_invalid": bool(after_invalid.get("interrupts")),
                "initial_state_available": bool(initial.get("session_json")),
                "initial_accuracy_execution_records": len(
                    persisted.get("step_execution_records", ())
                ),
                "accuracy": final.numerical_results["accuracy"].value,
                "final_accuracy_execution_records": len(final.step_execution_records),
                "original_question": final.original_question,
                "decision_history": len(final.intervention_history),
            }
        finally:
            process.terminate()
            try:
                _, server_logs = process.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                _, server_logs = process.communicate(timeout=5)
        result["serializer_warning_lines"] = [
            line for line in server_logs.splitlines() if "unregistered type" in line
        ]
        return result


def run_example() -> dict:
    return {
        "graph_id": "persistent_research",
        "direct_graph_controls": _direct_graph_controls(),
        "development_server_api": _server_interrupt_resume(),
        "fixture_content": "Synthetic source content is deterministic fixture data, not scientific evidence.",
        "operation_store": "Not configured in Studio; server-owned graph checkpoints only.",
    }


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2, sort_keys=True))
