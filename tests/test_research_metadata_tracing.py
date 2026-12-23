from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from langsmith import tracing_context
from langsmith.run_trees import RunTree

from aion.observability import (
    ResearchTraceMetadata,
    final_research_metadata,
    framework_metadata_config,
    initial_research_metadata,
)
from aion.research_run import ResearchRunConfig
from aion.session_manager import ResearchSessionManager

ROOT = Path(__file__).parents[1]


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


example = _load("metadata_example_118", "examples/118_research_metadata_tracing.py")


def test_metadata_is_versioned_json_and_initial_projection_has_no_outcome():
    metadata = initial_research_metadata(
        ResearchRunConfig(run_id="metadata-run"), execution_mode="nonpersistent"
    )
    data = metadata.model_dump(mode="json")

    assert data["schema_version"] == 1
    assert data["trace_id"] == "metadata-run"
    assert data["execution_id_basis"] == "authoritative"
    assert data["route"] is None
    assert data["terminal_status"] is None
    assert (
        ResearchTraceMetadata.model_validate_json(metadata.model_dump_json())
        == metadata
    )
    assert framework_metadata_config(metadata, tags=("synthetic",))["tags"] == [
        "synthetic"
    ]


def test_persistent_metadata_does_not_promote_session_id_to_execution_identity():
    metadata = initial_research_metadata(
        ResearchRunConfig(run_id="configured-run"),
        execution_mode="persistent",
        session_id="stable-session",
    )

    assert metadata.trace_id == "stable-session"
    assert metadata.session_id == "stable-session"
    assert metadata.execution_id is None
    assert metadata.execution_id_basis == "unavailable"


def test_metadata_labels_reject_payload_like_values():
    with pytest.raises(ValueError, match="compact non-sensitive identifier"):
        initial_research_metadata(
            ResearchRunConfig(run_id="safe-id"),
            execution_mode="nonpersistent",
            model_id="private question text",
        )


def test_direct_production_metadata_matches_result_and_is_data_minimised():
    result, initial, final, collector = example._run(
        "direct", "metadata-direct", collect=True
    )

    assert result.response_path == final.route == "direct_conceptual"
    assert final.trace_id == result.run_id
    assert final.model_invocation_count == (
        result.resource_measurements.actual_model_calls
        + result.resource_measurements.simulated_model_calls
    )
    assert final.source_count == 0 and final.evidence_count == 0
    assert "original_question" not in initial.model_dump(mode="json")
    assert collector is not None
    assert any(
        run["metadata"].get("trace_id") == result.run_id for run in collector.runs
    )


def test_default_research_metadata_path_never_submits_framework_trace(monkeypatch):
    submissions = []
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setattr(
        RunTree, "post", lambda *args, **kwargs: submissions.append("post")
    )
    monkeypatch.setattr(
        RunTree, "patch", lambda *args, **kwargs: submissions.append("patch")
    )

    result, _, final, collector = example._run("direct", "metadata-local", collect=True)

    assert final.trace_id == result.run_id
    assert collector is not None and collector.runs
    assert submissions == []


def test_plan_metadata_uses_executed_steps_and_preserves_numerical_results():
    import time

    from aion.iterative_investigation import InvestigationBudgets

    dependencies = example.fixtures.make_dependencies("numerical")
    runtime = dependencies.investigation_factory(
        question=example.fixtures.NUMERICAL_QUESTION,
        run_id="metadata-plan",
        model=dependencies.model,
        budgets=InvestigationBudgets(),
        overall_deadline=time.monotonic() + 30,
        model_execution_kind="simulated",
    )
    production = runtime.invoke()
    metadata = final_research_metadata(production.execution)

    assert metadata.logical_action_count == len(production.execution.step_results) == 2
    assert {
        item.step_id: item.numerical_value
        for item in production.execution.output_summaries
    } == {"mean": 80.0, "percentage_change": 15.0}


def test_evidence_and_unknown_usage_are_projected_without_raw_payloads():
    evidence, _, evidence_meta, _ = example._run("evidence", "metadata-evidence")
    timeout = example.production_demo._timeout_result()
    uncertain = final_research_metadata(timeout)

    assert evidence_meta.source_count is not None
    assert evidence_meta.evidence_count is not None
    assert evidence_meta.route == evidence.response_path
    assert uncertain.input_token_completeness == "unavailable"
    assert uncertain.output_token_completeness == "unavailable"
    assert uncertain.terminal_status == "unresolved"
    assert uncertain.model_invocation_attempt_count == 1
    assert uncertain.recovery_status == "not_applicable"


def test_persistent_final_metadata_is_stable_and_read_only():
    question = example.fixtures.EVIDENCE_QUESTION
    session_id = "metadata-persistent"
    configuration = example.fixtures._session(
        question, session_id, "evidence"
    ).configuration
    with TemporaryDirectory(prefix="aion-metadata-test-") as directory:
        root = Path(directory)
        with ResearchSessionManager(
            checkpoint_path=root / "checkpoints.sqlite",
            operation_path=root / "operations.sqlite",
            dependencies_factory=lambda: example.fixtures.make_dependencies("evidence"),
        ) as manager:
            created = manager.create_session(
                question, session_id=session_id, configuration=configuration
            )
            initial = initial_research_metadata(
                configuration,
                execution_mode="persistent",
                session_id=session_id,
            )
            collector = example.trace_demo.InMemoryRunCollector()
            framework_config = framework_metadata_config(initial)
            framework_config["callbacks"] = [collector]
            with tracing_context(enabled=False):
                completed = manager.execute(
                    created.session_id, framework_config=framework_config
                )
            rows_before = manager.get_operation_history(session_id)
            snapshot = completed.to_json()
            first = final_research_metadata(completed, operation_history=rows_before)
            second = final_research_metadata(completed, operation_history=rows_before)
            rows_after = manager.get_operation_history(session_id)

    assert first == second
    assert first.session_id == session_id
    assert first.trace_id == session_id
    assert first.physical_attempt_count == len(rows_before)
    assert any(run["metadata"].get("trace_id") == session_id for run in collector.runs)
    assert rows_after == rows_before
    assert completed.to_json() == snapshot
