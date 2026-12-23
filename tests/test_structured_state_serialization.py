"""Focused serialization coverage for Experiment 79D fixtures."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import ValidationError

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
spec = importlib.util.spec_from_file_location(
    "aion_serialization_example", EXAMPLES / "85_structured_state_serialization.py"
)
assert spec is not None and spec.loader is not None
experiment = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = experiment
spec.loader.exec_module(experiment)


def test_structured_values_round_trip_and_history_are_preserved(tmp_path: Path) -> None:
    database = tmp_path / "serialization.sqlite"
    config = {"configurable": {"thread_id": "test-serialization"}}
    history_config = {"configurable": {"thread_id": "test-history"}}
    fixtures = experiment.make_contracts()
    counter = {"calls": 0}

    with SqliteSaver.from_conn_string(str(database)) as saver:
        graph = experiment.build_graph(
            saver, experiment.DeterministicRuntimeDependency(101), counter
        )
        graph.invoke(
            {
                "primitive_values": experiment.make_primitives(),
                "educational_native": fixtures["educational"],
                "question_analysis": fixtures["analysis"],
                "research_plan": fixtures["plan"],
                "source_reference": fixtures["source"],
                "evidence_record": fixtures["evidence"],
                "execution_record": fixtures["execution"],
                "resource_measurements": fixtures["resources"],
                "pending_step": fixtures["pending_step"],
                "messages": fixtures["messages"],
                "educational_envelope": fixtures["envelope"],
                "research_plan_envelope": fixtures["plan_envelope"],
            },
            config,
        )
        restored = graph.get_state(config).values
        assert restored["educational_native"] == fixtures["educational"]
        assert type(restored["educational_native"].owner) is type(
            fixtures["educational"].owner
        )
        assert [type(item) for item in restored["educational_native"].evidence] == [
            type(item) for item in fixtures["educational"].evidence
        ]
        assert restored["research_plan"] == fixtures["plan"]
        assert restored["source_reference"] == fixtures["source"]
        assert restored["evidence_record"].verify_text()
        assert restored["evidence_record"].evidence_id == "evidence-001"
        assert restored["execution_record"] == fixtures["execution"]
        assert restored["resource_measurements"].total_tokens is None
        pending_resources = restored["pending_step"].resources
        if isinstance(pending_resources, dict):
            assert pending_resources["model_invocations"] is None
        else:
            assert pending_resources.model_invocations is None
        assert restored["messages"][2].tool_calls[0]["id"] == "tool-call-001"
        assert restored["messages"][3].tool_call_id == "tool-call-001"
        assert restored["messages"][2].usage_metadata["total_tokens"] == 10
        assert (
            restored["primitive_values"]["datetime"]
            == experiment.make_primitives()["datetime"]
        )
        # JsonPlus in the installed version materializes tuples as lists.
        assert restored["primitive_values"]["tuple"] == ["left", "right"]

        graph.invoke({"educational_native": fixtures["educational"]}, history_config)
        historical = graph.get_state(history_config)
        graph.update_state(
            history_config,
            {"educational_native": experiment.make_educational_record("Revised")},
        )
        snapshots = list(graph.get_state_history(history_config))
        old = next(
            snapshot
            for snapshot in snapshots
            if getattr(snapshot.values.get("educational_native"), "title", None)
            == "Process discovery fixture"
        )
        assert graph.get_state(old.config).values["educational_native"].title == (
            "Process discovery fixture"
        )
        latest = graph.get_state(history_config)
        assert latest.values["educational_native"].title == "Revised"
        assert (
            latest.config["configurable"]["checkpoint_id"]
            != historical.config["configurable"]["checkpoint_id"]
        )
        calls_before_inspection = counter["calls"]
        graph.get_state(old.config)
        assert counter["calls"] == calls_before_inspection

    assert database.exists()


def test_explicit_envelope_validation_and_serializer_defaults() -> None:
    import inspect

    from structured_state_fixtures import reconstruct_envelope

    envelope = experiment.make_contracts()["envelope"]
    restored = reconstruct_envelope(envelope)
    assert restored.optional_note is None
    assert restored == experiment.make_educational_record()

    invalid = {**envelope, "payload": dict(envelope["payload"])}
    invalid["payload"].pop("title")
    try:
        reconstruct_envelope(invalid)
    except ValidationError:
        pass
    else:
        raise AssertionError("Missing required title was accepted")

    try:
        reconstruct_envelope({**envelope, "schema_version": 99})
    except ValueError as exc:
        assert "Unsupported schema version" in str(exc)
    else:
        raise AssertionError("Unsupported version was accepted")

    signature = inspect.signature(JsonPlusSerializer)
    assert signature.parameters["pickle_fallback"].default is False


def test_independent_process_restoration_and_runtime_boundary(tmp_path: Path) -> None:
    database = str(tmp_path / "separate-process.sqlite")
    process_a, stderr_a = experiment.run_worker("A", database)
    process_b, stderr_b = experiment.run_worker("B", database)

    assert process_a["returncode"] == process_b["returncode"] == 0
    assert process_a["pid"] != process_b["pid"]
    assert process_a["node_calls"] == 2
    assert process_b["node_calls"] == 0
    assert process_a["latest_checkpoint_id"] == process_b["checkpoint_id"]
    assert process_b["native_models"]["educational"]["type_equal"]
    assert process_b["native_models"]["research_plan"]["value_equal"]
    assert process_b["messages"]["tool_history_valid"]
    assert process_b["runtime"]["dependency_is_in_state"] is False
    assert process_b["runtime"]["persisted_output_from_prior_process"] is True
    assert "unregistered type" in stderr_a
    assert "unregistered type" in stderr_b
