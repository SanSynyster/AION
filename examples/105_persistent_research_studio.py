"""Exercise the Studio request adapter and production persistent graph."""

from __future__ import annotations

import importlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from aion.evidence_ledger import EvidenceLedger
from aion.research_session_graph import build_persistent_research_graph
from aion.retrieval.workspace import SourceWorkspace
from aion.sessions import ResearchSession, StudioResearchInput

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "examples" / "studio"
sys.path.insert(0, str(ROOT))
build_demo_dependencies = importlib.import_module(
    "examples.studio.research_dependencies"
).build_demo_dependencies


def _finish(
    graph, request: dict, thread_id: str
) -> tuple[ResearchSession, object, dict]:
    config = {"configurable": {"thread_id": thread_id}}
    output = graph.invoke(request, config)
    while any(
        getattr(task, "interrupts", ()) for task in graph.get_state(config).tasks
    ):
        output = graph.invoke(Command(resume={"decision": "continue"}), config)
    return ResearchSession.from_json(output["session_json"]), graph, config


def _strict_restore_worker(
    database: str, numerical_thread_id: str, evidence_thread_id: str
) -> dict:
    connection = sqlite3.connect(database, check_same_thread=False)
    try:
        graph = build_persistent_research_graph(
            build_demo_dependencies(),
            checkpointer=SqliteSaver(connection),
            input_schema=StudioResearchInput,
        )
        snapshot = graph.get_state({"configurable": {"thread_id": numerical_thread_id}})
        evidence_snapshot = graph.get_state(
            {"configurable": {"thread_id": evidence_thread_id}}
        )
        numerical_history = list(
            graph.get_state_history(
                {"configurable": {"thread_id": numerical_thread_id}}
            )
        )
        evidence_history = list(
            graph.get_state_history({"configurable": {"thread_id": evidence_thread_id}})
        )
        if not snapshot.values or not evidence_snapshot.values:
            raise AssertionError("strict restoration found no persisted state")
        session = ResearchSession.from_json(snapshot.values["session_json"])
        evidence_session = ResearchSession.from_json(
            evidence_snapshot.values["session_json"]
        )
        if (
            evidence_session.source_workspace is None
            or evidence_session.evidence_ledger is None
        ):
            raise AssertionError("strict evidence restoration is incomplete")
        workspace = SourceWorkspace.from_snapshot(evidence_session.source_workspace)
        ledger = EvidenceLedger.from_snapshot(
            evidence_session.evidence_ledger, workspace
        )
        return {
            "restored": True,
            "session_id": session.session_id,
            "status": session.status,
            "checkpoint_history_counts": {
                "numerical": len(numerical_history),
                "evidence": len(evidence_history),
            },
            "checkpoint_channel_types": {
                key: type(value).__name__ for key, value in snapshot.values.items()
            },
            "nested_contract_types": {
                "plan_execution": type(session.plan_execution).__name__
                if session.plan_execution
                else None,
                "numerical_results": {
                    key: type(value).__name__
                    for key, value in session.numerical_results.items()
                },
            },
            "numerical_result_types": {
                key: type(value).__name__
                for key, value in session.numerical_results.items()
            },
            "result": {
                key: value.value for key, value in session.numerical_results.items()
            },
            "source_ids": list(workspace.entries),
            "evidence_ids": [item.evidence_id for item in ledger.list_evidence()],
            "evidence_invocation_outcomes": len(evidence_session.invocation_outcomes),
            "evidence_synthesis_status": (
                evidence_session.synthesis.status
                if evidence_session.synthesis
                else None
            ),
            "evidence_verification_status": (
                evidence_session.deterministic_verification.status
                if evidence_session.deterministic_verification
                else None
            ),
        }
    finally:
        connection.close()


def _run_strict_serialization_probe() -> dict:
    with tempfile.TemporaryDirectory(prefix="aion-84a-serializer-") as directory:
        database = str(Path(directory) / "checkpoints.sqlite")
        connection = sqlite3.connect(database, check_same_thread=False)
        thread_id = "84a-strict-probe"
        evidence_thread_id = "84a-strict-evidence-probe"
        try:
            graph = build_persistent_research_graph(
                build_demo_dependencies(),
                checkpointer=SqliteSaver(connection),
                input_schema=StudioResearchInput,
            )
            request = json.loads(
                (FIXTURES / "r02_persistent_numerical.json").read_text()
            )
            session, _, _ = _finish(graph, request, thread_id)
            evidence_request = json.loads(
                (FIXTURES / "r03_persistent_synthetic_evidence.json").read_text()
            )
            evidence_session, _, _ = _finish(
                graph, evidence_request, evidence_thread_id
            )
            checkpoint_id = graph.get_state(
                {"configurable": {"thread_id": thread_id}}
            ).config["configurable"]["checkpoint_id"]
        finally:
            connection.close()
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--strict-worker",
            database,
            thread_id,
            evidence_thread_id,
        ]
        environment = dict(os.environ)
        environment["LANGGRAPH_STRICT_MSGPACK"] = "true"
        process = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            env=environment,
        )
        if process.returncode == 0:
            restoration = json.loads(process.stdout)
        else:
            restoration = {
                "restored": False,
                "return_code": process.returncode,
                "error": (process.stderr or process.stdout).strip()[-2000:],
            }
    artifacts_removed = not Path(directory).exists()
    return {
        "checkpoint_id": checkpoint_id,
        "source_process_results": {
            key: value.value for key, value in session.numerical_results.items()
        },
        "source_process_evidence_ids": [
            item.evidence_id for item in evidence_session.evidence_ledger.evidence
        ],
        "strict_fresh_process": restoration,
        "temporary_artifacts_removed": artifacts_removed,
    }


def run_example() -> dict:
    outcomes = {}
    topology = None
    for name in (
        "r01_persistent_direct.json",
        "r02_persistent_numerical.json",
        "r03_persistent_synthetic_evidence.json",
    ):
        graph = build_persistent_research_graph(
            build_demo_dependencies(),
            checkpointer=InMemorySaver(),
            input_schema=StudioResearchInput,
        )
        topology = sorted(graph.get_graph().nodes)
        request = json.loads((FIXTURES / name).read_text())
        session, graph, config = _finish(graph, request, Path(name).stem)
        state = graph.get_state(config)
        if name.startswith("r03"):
            workspace = session.source_workspace
            ledger = session.evidence_ledger
            if workspace is None or ledger is None:
                raise AssertionError(
                    "evidence fixture did not persist source and ledger"
                )
            workspace = SourceWorkspace.from_snapshot(workspace)
            restored_ledger = EvidenceLedger.from_snapshot(ledger, workspace)
            evidence_count = len(restored_ledger.list_evidence())
        else:
            evidence_count = (
                len(session.evidence_ledger.evidence) if session.evidence_ledger else 0
            )
        outcomes[name] = {
            "session_id": session.session_id,
            "route": session.route,
            "status": session.status,
            "checkpoint_id": state.config["configurable"]["checkpoint_id"],
            "topology_nodes": len(topology),
            "sources": len(session.source_workspace.entries)
            if session.source_workspace
            else 0,
            "evidence": evidence_count,
            "numerical_results": {
                key: value.value for key, value in session.numerical_results.items()
            },
            "step_execution_records": len(session.step_execution_records),
            "invocation_outcomes": len(session.invocation_outcomes),
            "synthesis_status": session.synthesis.status if session.synthesis else None,
            "verification_status": (
                session.deterministic_verification.status
                if session.deterministic_verification
                else None
            ),
            "rendered_output_available": session.rendered_result is not None,
            "limitations": list(session.limitations),
            "checkpoint_history": len(list(graph.get_state_history(config))),
        }
    return {
        "registered_graph_id": "persistent_research",
        "topology": topology,
        "workflows": outcomes,
        "serializer_probe": _run_strict_serialization_probe(),
        "demo_mode": "Explicit fixture dependencies; synthetic evidence is not scientific evidence.",
        "operation_store": "Not configured by the Studio graph factory; Studio owns checkpoint lifecycle only.",
    }


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--strict-worker":
        print(json.dumps(_strict_restore_worker(*sys.argv[2:]), sort_keys=True))
    else:
        print(json.dumps(run_example(), indent=2, sort_keys=True))
