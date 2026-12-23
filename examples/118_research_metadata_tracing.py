"""Project compact AION metadata and inspect local framework context only."""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from langsmith import tracing_context

from aion.iterative_investigation import InvestigationBudgets
from aion.observability import (
    final_research_metadata,
    framework_metadata_config,
    initial_research_metadata,
)
from aion.research_run import run_research
from aion.session_manager import ResearchSessionManager

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, filename: str):
    path = ROOT / "examples" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load deterministic fixture {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixtures = _load("metadata_fixture_100", "100_persistent_research_graph.py")
trace_demo = _load("metadata_trace_demo_117", "117_framework_execution_tracing.py")
production_demo = _load(
    "metadata_production_demo_111", "111_production_execution_traces.py"
)
lifecycle_demo = _load(
    "metadata_lifecycle_demo_112", "112_trace_continuation_and_recovery.py"
)


def _run(kind: str, run_id: str, *, collect=False):
    question = {
        "direct": fixtures.DIRECT_QUESTION,
        "numerical": fixtures.NUMERICAL_QUESTION,
        "evidence": fixtures.EVIDENCE_QUESTION,
    }[kind]
    config = fixtures._session(question, run_id, kind).configuration
    collector = trace_demo.InMemoryRunCollector() if collect else None
    metadata = initial_research_metadata(
        config,
        execution_mode="nonpersistent",
        model_id="deterministic-fixture" if kind != "direct" else None,
    )
    framework_config = framework_metadata_config(
        metadata, tags=("aion-008c", "112C", "synthetic")
    )
    if collector is not None:
        framework_config["callbacks"] = [collector]
    with tracing_context(enabled=False):
        result = run_research(
            question,
            config,
            fixtures.make_dependencies(kind),
            framework_config=framework_config,
        )
    return result, metadata, final_research_metadata(result), collector


def main() -> None:
    # A — actual direct research route; collector sees run headers, not payloads.
    direct, direct_initial, direct_final, collector = _run(
        "direct", "112c-direct", collect=True
    )
    assert direct.response_path == "direct_conceptual"
    assert direct_final.route == direct.response_path
    assert (
        direct_final.model_invocation_count
        == direct.resource_measurements.actual_model_calls
        + direct.resource_measurements.simulated_model_calls
    )
    assert direct_final.source_count == 0 and direct_final.evidence_count == 0
    assert collector is not None and collector.runs
    assert any(
        run["metadata"].get("trace_id") == direct.run_id for run in collector.runs
    )
    print("A direct research: local-only framework metadata")
    print(
        {
            "initial": direct_initial.model_dump(mode="json"),
            "final": direct_final.model_dump(mode="json"),
        }
    )
    print(
        "framework run headers:",
        [(run["name"], run["run_type"]) for run in collector.runs],
    )

    # B — existing ProductionResearchRuntime plan executor, not a substitute graph.
    numeric_question = fixtures.NUMERICAL_QUESTION
    dependencies = fixtures.make_dependencies("numerical")
    runtime = dependencies.investigation_factory(
        question=numeric_question,
        run_id="112c-numerical",
        model=dependencies.model,
        budgets=InvestigationBudgets(),
        overall_deadline=time.monotonic() + 30,
        model_execution_kind="simulated",
    )
    production = runtime.invoke()
    numerical_final = final_research_metadata(production.execution)
    assert numerical_final.terminal_status == production.execution.status
    assert numerical_final.logical_action_count == 2
    values = {
        item.step_id: item.numerical_value
        for item in production.execution.output_summaries
    }
    assert values == {"mean": 80.0, "percentage_change": 15.0}
    print("B numerical research plan:", numerical_final.model_dump(mode="json"))

    # C — deterministic synthetic evidence path and aggregate completeness.
    evidence, _, evidence_final, _ = _run("evidence", "112c-evidence")
    assert evidence_final.source_count is not None
    assert evidence_final.evidence_count is not None
    assert evidence_final.route == evidence.response_path
    print("C evidence-backed research:", evidence_final.model_dump(mode="json"))

    # D — persist, suspend, restore through a fresh manager, then continue.
    continuation_fixture = production_demo.continuation_fixture
    session_id = "112c-persistent"
    question = continuation_fixture.QUESTION
    configuration = continuation_fixture.make_session(session_id).configuration
    persistent_initial = initial_research_metadata(
        configuration, execution_mode="persistent", session_id=session_id
    )
    persistent_config = framework_metadata_config(
        persistent_initial, tags=("aion-008c", "112C", "synthetic", "persistent")
    )
    checkpoint_path = operation_path = None
    with TemporaryDirectory(prefix="aion-112c-") as directory:
        root = Path(directory)
        checkpoint_path = root / "checkpoints.sqlite"
        operation_path = root / "operations.sqlite"
        with ResearchSessionManager(
            checkpoint_path=checkpoint_path,
            operation_path=operation_path,
            dependencies_factory=continuation_fixture.make_dependencies,
        ) as manager:
            session = manager.create_session(
                question, session_id=session_id, configuration=configuration
            )
            suspended = manager.execute(
                session.session_id, framework_config=persistent_config
            )
            assert suspended.status == "awaiting_continuation"
            before_rows = manager.get_operation_history(session_id)
            suspended_metadata = final_research_metadata(
                suspended, operation_history=before_rows
            )
        with ResearchSessionManager(
            checkpoint_path=checkpoint_path,
            operation_path=operation_path,
            dependencies_factory=continuation_fixture.make_dependencies,
        ) as manager:
            restored = lifecycle_demo._load_session(manager, session_id)
            restored_metadata = final_research_metadata(
                restored, operation_history=manager.get_operation_history(session_id)
            )
            assert restored_metadata.trace_id == suspended_metadata.trace_id
            completed = restored
            while manager.inspect(session_id).lifecycle == "awaiting_continuation":
                completed = manager.resume(
                    session_id, framework_config=persistent_config
                )
            rows = manager.get_operation_history(session_id)
    persistent_final = final_research_metadata(completed, operation_history=rows)
    assert persistent_final.session_id == session_id
    assert persistent_final.physical_attempt_count == len(
        {row.get("attempt_id") for row in rows if row.get("attempt_id")}
    )
    assert persistent_final.terminal_status == completed.status
    print("D persistent session initial:", persistent_initial.model_dump(mode="json"))
    print(
        "D suspended/restored states:",
        suspended_metadata.terminal_status,
        restored_metadata.terminal_status,
    )
    print("D persistent session final:", persistent_final.model_dump(mode="json"))

    # E — uncertain model usage and pending persistent work remain incomplete.
    uncertain = production_demo._timeout_result()
    uncertain_metadata = final_research_metadata(uncertain)
    assert uncertain_metadata.terminal_status == "unresolved"
    assert uncertain_metadata.model_invocation_attempt_count == 1
    assert uncertain_metadata.input_token_completeness == "unavailable"
    pending = production_demo._pending_intervention("112c-pending")
    pending_metadata = final_research_metadata(pending)
    assert pending_metadata.terminal_status == "awaiting_continuation"
    assert pending_metadata.physical_attempt_count is None
    print("E uncertain model execution:", uncertain_metadata.model_dump(mode="json"))
    print("E pending session:", pending_metadata.model_dump(mode="json"))


if __name__ == "__main__":
    main()
