"""Exercise optional tracing config and fallback with deterministic AION fixtures."""

from __future__ import annotations

import importlib.util
import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from langsmith import Client

from aion.iterative_investigation import InvestigationBudgets
from aion.observability import (
    ObservabilityConfig,
    OptionalObservabilityExecution,
    execute_session_observed,
    initial_research_metadata,
    run_research_observed,
)
from aion.observability.runtime import _redact_trace_error
from aion.research_run import ResearchDependencies, ResearchRunConfig, run_research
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


fixtures = _load("optional_demo_fixture_100", "100_persistent_research_graph.py")
continuation = _load(
    "optional_demo_fixture_101", "101_resumable_research_investigation.py"
)
framework_demo = _load(
    "optional_demo_framework_117", "117_framework_execution_tracing.py"
)


def _direct(run_id: str):
    config = fixtures._session(fixtures.DIRECT_QUESTION, run_id, "direct").configuration
    return config, fixtures.make_dependencies("direct")


class MockHostedClient:
    """No-network LangSmith client stand-in used only by this demonstration."""

    def __init__(self, *, callback_error: Exception | None = None, **kwargs):
        self.options = kwargs
        self.callback_error = callback_error

    def flush(self):
        if self.callback_error is not None:
            self.options["tracing_error_callback"](self.callback_error)

    def close(self):
        return None


def _inspect_synthetic_capture() -> dict[str, bool]:
    sentinel = "SYNTHETIC_112D_SENTINEL"
    client = Client(
        api_url="https://aws.api.smith.langchain.com",
        api_key="synthetic-test-value",
        hide_inputs=True,
        hide_outputs=True,
        hide_metadata=False,
        omit_traced_runtime_info=True,
        anonymizer=_redact_trace_error,
    )
    # The actual production client uses an error-only anonymizer; the SDK's
    # input/output hiding is applied by _run_transform to every run shape.
    rows = []
    for name, parent, run_type in (
        ("research-root", None, "chain"),
        ("graph-child", "00000000-0000-0000-0000-000000000001", "chain"),
        ("tool-child", "00000000-0000-0000-0000-000000000001", "tool"),
        ("model-child", "00000000-0000-0000-0000-000000000001", "llm"),
    ):
        rows.append(
            client._run_transform(
                {
                    "id": "00000000-0000-0000-0000-000000000002",
                    "parent_run_id": parent,
                    "name": name,
                    "run_type": run_type,
                    "inputs": {"sentinel": sentinel},
                    "outputs": {"sentinel": sentinel},
                    "error": f"exception contains {sentinel}",
                    "extra": {"metadata": {"aion_run_id": "safe-demo-id"}},
                },
                copy=True,
            )
        )
    payload = json.dumps(rows, default=str)
    return {
        "root_and_nested_inputs_hidden": all(row["inputs"] == {} for row in rows),
        "root_and_nested_outputs_hidden": all(row["outputs"] == {} for row in rows),
        "safe_metadata_retained": all(
            row["extra"]["metadata"].get("aion_run_id") == "safe-demo-id"
            for row in rows
        ),
        "error_fields_redacted": all(row.get("error") == "[redacted]" for row in rows),
        "sentinel_absent_from_transformed_payload": sentinel not in payload,
    }


def main() -> None:
    collector = framework_demo.InMemoryRunCollector()

    # A — local-only wins over ambient SDK defaults and an ambient key.
    config, dependencies = _direct("112d-local")
    local_result, local_report = run_research_observed(
        fixtures.DIRECT_QUESTION,
        config,
        dependencies,
        local_callbacks=(collector,),
        environment={
            "LANGSMITH_TRACING": "true",
            "LANGSMITH_API_KEY": "synthetic-unused-value",
            "LANGSMITH_PROJECT": "ignored-ambient-project",
        },
    )
    assert local_result.response_path == "direct_conceptual"
    assert local_report.effective_mode == "local_only"
    assert local_report.workflow_execution == "succeeded"
    assert collector.runs and collector.runs[0]["metadata"]["trace_id"] == config.run_id
    print("A local-only:", local_report.model_dump(mode="json"))
    print("  run headers:", [(run["name"], run["run_type"]) for run in collector.runs])

    # B — disabling optional callbacks does not disable AION's result records.
    disabled_config, disabled_dependencies = _direct("112d-disabled")
    disabled_result, disabled_report = run_research_observed(
        fixtures.DIRECT_QUESTION,
        disabled_config,
        disabled_dependencies,
        observability=ObservabilityConfig(mode="disabled"),
        environment={"LANGSMITH_TRACING": "true"},
    )
    assert disabled_result.resource_measurements.model_call_attempts == 1
    assert disabled_result.response_path == "direct_conceptual"
    print(
        "B tracing disabled; AION records retained:",
        disabled_report.model_dump(mode="json"),
    )

    # C — explicit hosted config is mocked; inspect SDK pre-submission payloads.
    hosted_config, _ = _direct("112d-hosted-mock")
    initial = initial_research_metadata(hosted_config, execution_mode="nonpersistent")

    def hosted_factory(**kwargs):
        return MockHostedClient(**kwargs)

    with OptionalObservabilityExecution(
        ObservabilityConfig(
            mode="hosted",
            project_name="aion-008c-112d-development",
            api_endpoint="https://aws.api.smith.langchain.com",
            tags=("synthetic", "112D"),
        ),
        initial_metadata=initial,
        environment={"LANGSMITH_API_KEY": "synthetic-test-value"},
        client_factory=hosted_factory,
        context_factory=lambda **kwargs: nullcontext(),
        langchain_context_factory=lambda **kwargs: nullcontext(),
    ) as hosted:
        hosted.mark_workflow("succeeded")
    capture = _inspect_synthetic_capture()
    assert all(capture.values())
    print("C mocked hosted config:", hosted.report.model_dump(mode="json"))
    print("  capture inspection:", capture)

    # D — missing key and asynchronous authorization error are nonfatal.
    missing_result, missing_report = run_research_observed(
        fixtures.DIRECT_QUESTION,
        ResearchRunConfig(run_id="112d-missing-key", response_path="direct_conceptual"),
        fixtures.make_dependencies("direct"),
        observability=ObservabilityConfig(
            mode="hosted", project_name="aion-008c-112d-development"
        ),
        environment={"LANGSMITH_TRACING": "true"},
    )
    assert missing_result.resource_measurements.model_call_attempts == 1
    print("D configuration fallback:", missing_report.model_dump(mode="json"))

    config, dependencies = _direct("112d-submission-error")

    def failing_factory(**kwargs):
        return MockHostedClient(
            callback_error=PermissionError("403 synthetic authorization failure"),
            **kwargs,
        )

    with OptionalObservabilityExecution(
        ObservabilityConfig(mode="hosted", project_name="aion-008c-112d-development"),
        initial_metadata=initial_research_metadata(
            config, execution_mode="nonpersistent"
        ),
        environment={"LANGSMITH_API_KEY": "synthetic-test-value"},
        client_factory=failing_factory,
        context_factory=lambda **kwargs: nullcontext(),
        langchain_context_factory=lambda **kwargs: nullcontext(),
    ) as tracing:
        result = run_research(
            fixtures.DIRECT_QUESTION,
            config,
            dependencies,
            framework_config=tracing.framework_config,
        )
        tracing.mark_workflow("succeeded")
    assert result.resource_measurements.model_call_attempts == 1
    print(
        "  submission failure after one research run:",
        tracing.report.model_dump(mode="json"),
    )

    numeric_dependencies = fixtures.make_dependencies("numerical")
    numeric_runtime = numeric_dependencies.investigation_factory(
        question=fixtures.NUMERICAL_QUESTION,
        run_id="112d-numerical-plan",
        model=numeric_dependencies.model,
        budgets=InvestigationBudgets(),
        overall_deadline=__import__("time").monotonic() + 30,
        model_execution_kind="simulated",
    )
    with OptionalObservabilityExecution(
        ObservabilityConfig(mode="hosted", project_name="aion-008c-112d-development"),
        environment={"LANGSMITH_API_KEY": "synthetic-test-value"},
        client_factory=failing_factory,
        context_factory=lambda **kwargs: nullcontext(),
        langchain_context_factory=lambda **kwargs: nullcontext(),
    ) as numerical_observation:
        numeric_result = numeric_runtime.invoke()
        numerical_observation.mark_workflow("succeeded")
    numeric_values = {
        row.step_id: row.numerical_value
        for row in numeric_result.execution.output_summaries
    }
    assert numeric_values == {"mean": 80.0, "percentage_change": 15.0}
    assert len(numeric_result.execution.step_results) == 2
    print(
        "  numerical plan retained after optional delivery failure:",
        numeric_values,
        numerical_observation.report.submission_processing,
    )

    failing_dependencies = ResearchDependencies(
        model=object(),
        investigation_factory=lambda **kwargs: None,
        classify_route=lambda _: "direct_conceptual",
        direct_answer=lambda *_: (_ for _ in ()).throw(RuntimeError("fixture failure")),
    )
    failed_result, failed_report = run_research_observed(
        "Synthetic failure control",
        ResearchRunConfig(
            run_id="112d-real-research-failure", response_path="direct_conceptual"
        ),
        failing_dependencies,
    )
    assert (
        failed_result.failure_diagnostics
        and failed_report.workflow_execution == "failed"
    )
    print(
        "  genuine research failure remains failed:", failed_report.workflow_execution
    )

    # E — persistent suspension, fresh-manager restoration and continuation.
    sid = "112d-persistent"
    template = continuation.make_session(sid)
    session_metadata = initial_research_metadata(
        template.configuration, execution_mode="persistent", session_id=sid
    )
    with TemporaryDirectory(prefix="aion-112d-demo-") as directory:
        root = Path(directory)
        checkpoints, operations = (
            root / "checkpoints.sqlite",
            root / "operations.sqlite",
        )
        with ResearchSessionManager(
            checkpoint_path=checkpoints,
            operation_path=operations,
            dependencies_factory=continuation.make_dependencies,
        ) as manager:
            manager.create_session(
                template.original_question,
                session_id=sid,
                configuration=template.configuration,
            )
            suspended, suspend_report = execute_session_observed(
                manager,
                sid,
                session_metadata,
                observability=ObservabilityConfig(
                    mode="hosted", project_name="aion-008c-112d-development"
                ),
                environment={"LANGSMITH_TRACING": "true"},
            )
            assert suspended.status == "awaiting_continuation"
        assert b"LANGSMITH_API_KEY" not in checkpoints.read_bytes()
        with ResearchSessionManager(
            checkpoint_path=checkpoints,
            operation_path=operations,
            dependencies_factory=continuation.make_dependencies,
        ) as manager:
            completed = suspended
            last_report = suspend_report
            while manager.inspect(sid).lifecycle == "awaiting_continuation":
                completed, last_report = execute_session_observed(
                    manager,
                    sid,
                    session_metadata,
                    observability=ObservabilityConfig(mode="local_only"),
                    resume=True,
                )
    assert completed.session_id == sid and completed.status in {
        "completed",
        "finalised",
    }
    print(
        "E persistent session:",
        {
            "session_id": sid,
            "suspended": suspended.status,
            "completed": completed.status,
            "effective_mode_after_restore": last_report.effective_mode,
        },
    )


if __name__ == "__main__":
    main()
