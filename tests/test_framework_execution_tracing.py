import importlib.util
import sys
from pathlib import Path

import pytest
from langchain_core.messages import ToolMessage
from langsmith.run_trees import RunTree

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "framework_execution_example_117",
    ROOT / "examples/117_framework_execution_tracing.py",
)
assert SPEC is not None and SPEC.loader is not None
example = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = example
SPEC.loader.exec_module(example)


def _no_submit(monkeypatch):
    submissions = []
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setattr(
        RunTree, "post", lambda *args, **kwargs: submissions.append("post")
    )
    monkeypatch.setattr(
        RunTree, "patch", lambda *args, **kwargs: submissions.append("patch")
    )
    return submissions


def test_local_framework_runs_have_hierarchy_without_external_submission(monkeypatch):
    submissions = _no_submit(monkeypatch)
    output = example.run_local_demo()

    assert output["workflow_execution"] == "completed"
    assert output["delivery"]["hosted_tracing_requested"] is False
    assert output["delivery"]["remote_delivery"] == "unverified"
    lcel = output["scenarios"]["a_lcel"]
    root = next(run for run in lcel["runs"] if run["parent_run_id"] is None)
    children = [run for run in lcel["runs"] if run["parent_run_id"] == root["id"]]
    assert root["name"] == "aion_lcel_question_pipeline"
    assert {run["name"] for run in children} == {
        "trim_question",
        "normalise_question",
    }
    assert all(run["metadata"]["experiment"] == "112B" for run in children)
    assert all(run["duration_seconds"] is not None for run in lcel["runs"])
    assert submissions == []


def test_existing_tools_are_automatically_nested_with_correct_results(monkeypatch):
    submissions = _no_submit(monkeypatch)
    result, runs = example.scenario_b_tools()
    root = next(run for run in runs if run["parent_run_id"] is None)
    tools = [run for run in runs if run["run_type"] == "tool"]

    assert result == {"mean": 80, "relative_change_percent": 15}
    assert {run["name"] for run in tools} == {
        "calculate_mean",
        "calculate_percentage_change",
    }
    assert all(run["parent_run_id"] == root["id"] for run in tools)
    assert submissions == []


def test_conditional_graph_observes_only_selected_nodes_and_results(monkeypatch):
    submissions = _no_submit(monkeypatch)
    direct, direct_runs = example.scenario_c_graph("Explain the fixture.")
    calculation, calculation_runs = example.scenario_c_graph("Calculate the fixture.")

    assert direct["selected_route"] == "direct"
    assert direct["execution_path"] == ["route_decision", "direct", "finalise"]
    assert {run["name"] for run in direct_runs} >= {"direct", "finalise"}
    assert not any(run["run_type"] == "tool" for run in direct_runs)
    assert calculation["selected_route"] == "calculate"
    assert calculation["execution_path"] == [
        "route_decision",
        "calculate",
        "finalise",
    ]
    assert (calculation["mean"], calculation["relative_change_percent"]) == (80, 15)
    assert {run["name"] for run in calculation_runs if run["run_type"] == "tool"} == {
        "calculate_mean",
        "calculate_percentage_change",
    }
    assert not any(run["name"] == "direct" for run in calculation_runs)
    assert submissions == []


def test_scripted_agent_trace_agrees_with_authoritative_execution_counters(monkeypatch):
    submissions = _no_submit(monkeypatch)
    result, runs, counter = example.scenario_d_agent()
    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]

    assert result["status"] == "completed"
    assert result["model_calls"] == counter["simulated_model_invocations"] == 3
    assert result["tool_calls"] == len(tool_messages) == 2
    assert [message.content for message in tool_messages] == ["80.0", "15.0"]
    assert result["input_tokens"] is None
    assert result["output_tokens"] is None
    assert result["usage_complete"] is False
    assert [run["name"] for run in runs].count("invoke_model") == 3
    assert {run["name"] for run in runs if run["run_type"] == "tool"} == {
        "calculate_mean",
        "calculate_percentage_change",
    }
    assert all(run["status"] == "completed" for run in runs)
    assert submissions == []


def test_delivery_callback_reports_async_error_without_claiming_remote_delivery():
    delivery = example.DeliveryStatus()
    delivery.record_error(RuntimeError("403 Forbidden"))
    report = delivery.as_dict(requested=True)

    assert report["submission_processing"] == "submission_error_observed"
    assert report["observed_errors"] == [{"type": "RuntimeError", "status_code": 403}]
    assert report["remote_delivery"] == "unverified"


def test_hosted_flush_callback_surfaces_mocked_async_ingestion_failure(monkeypatch):
    clients = []

    class MockClient:
        def __init__(self, **kwargs):
            self.error_callback = kwargs["tracing_error_callback"]
            self.options = kwargs
            self.closed = False
            clients.append(self)

        def flush(self):
            self.error_callback(RuntimeError("403 Forbidden"))

        def close(self):
            self.closed = True

    class MockTracingContext:
        def __init__(self, **kwargs):
            self.options = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(example, "Client", MockClient)
    monkeypatch.setattr(example, "tracing_context", MockTracingContext)
    monkeypatch.setenv(example.HOSTED_OPT_IN, "1")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-only-placeholder")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "https://aws.api.smith.langchain.com")

    output = example.run_hosted_demo()

    assert output["workflow_execution"] == "completed"
    assert output["delivery"]["submission_processing"] == "submission_error_observed"
    assert output["delivery"]["observed_errors"][0]["status_code"] == 403
    assert output["delivery"]["remote_delivery"] == "unverified"
    assert clients[0].options["hide_inputs"] is True
    assert clients[0].options["omit_traced_runtime_info"] is True
    assert clients[0].closed is True


def test_delivery_without_callback_error_is_still_not_remote_confirmation():
    report = example.DeliveryStatus().as_dict(requested=True)
    assert report["submission_processing"] == "processing_completed_no_error_observed"
    assert report["remote_delivery"] == "unverified"


def test_hosted_mode_requires_explicit_activation_and_key(monkeypatch):
    monkeypatch.delenv(example.HOSTED_OPT_IN, raising=False)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="explicitly enable"):
        example.run_hosted_demo()

    monkeypatch.setenv(example.HOSTED_OPT_IN, "1")
    with pytest.raises(RuntimeError, match="LANGSMITH_API_KEY"):
        example.run_hosted_demo()
