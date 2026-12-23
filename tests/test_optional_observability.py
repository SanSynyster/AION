from __future__ import annotations

import importlib.util
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from langsmith.run_trees import RunTree

import aion.observability.runtime as runtime_module
from aion.observability import (
    ObservabilityConfig,
    OptionalObservabilityExecution,
    execute_session_observed,
    initial_research_metadata,
    resolve_observability,
    run_research_observed,
)
from aion.observability.runtime import _redact_trace_error
from aion.research_run import ResearchDependencies, ResearchRunConfig, run_research
from aion.session_manager import ResearchSessionManager

ROOT = Path(__file__).parents[1]


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fixture = _load(
    "optional_observability_fixture_100", "examples/100_persistent_research_graph.py"
)
continuation = _load(
    "optional_observability_fixture_101",
    "examples/101_resumable_research_investigation.py",
)


def _direct(run_id: str):
    config = fixture._session(fixture.DIRECT_QUESTION, run_id, "direct").configuration
    return config, fixture.make_dependencies("direct")


def test_default_local_mode_ignores_ambient_activation_and_preserves_records(
    monkeypatch,
):
    submissions = []
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setattr(
        RunTree, "post", lambda *args, **kwargs: submissions.append("post")
    )
    monkeypatch.setattr(
        RunTree, "patch", lambda *args, **kwargs: submissions.append("patch")
    )
    monkeypatch.setattr(
        runtime_module,
        "Client",
        lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("local mode created Client")
        ),
    )
    config, dependencies = _direct("optional-local")

    result, report = run_research_observed(
        fixture.DIRECT_QUESTION,
        config,
        dependencies,
        environment={
            "LANGSMITH_TRACING": "true",
            "LANGSMITH_API_KEY": "synthetic-key-must-not-activate",
            "LANGSMITH_PROJECT": "ambient-project",
        },
    )

    assert result.run_id == config.run_id
    assert result.response_path == "direct_conceptual"
    assert result.resource_measurements.model_call_attempts == 1
    assert report.effective_mode == "local_only"
    assert report.hosted_tracing_requested is False
    assert report.workflow_execution == "succeeded"
    assert report.remote_delivery == "not_requested"
    assert submissions == []


def test_disabled_mode_keeps_authoritative_research_result():
    config, dependencies = _direct("optional-disabled")
    result, report = run_research_observed(
        fixture.DIRECT_QUESTION,
        config,
        dependencies,
        observability=ObservabilityConfig(mode="disabled"),
        environment={"LANGSMITH_API_KEY": "unused"},
    )

    assert result.run_id == config.run_id
    assert result.termination_information["investigation"] == "not_started"
    assert result.resource_measurements.model_call_attempts == 1
    assert report.requested_mode == report.effective_mode == "disabled"
    assert report.submission_processing == "not_requested"


def test_configuration_precedence_and_missing_credentials_fallback():
    resolved = resolve_observability(
        ObservabilityConfig(
            mode="hosted",
            project_name="explicit-project",
            api_endpoint="https://aws.api.smith.langchain.com",
            workspace_id="explicit-workspace",
        ),
        environment={
            "LANGSMITH_API_KEY": "synthetic-key",
            "LANGSMITH_PROJECT": "environment-project",
            "LANGSMITH_ENDPOINT": "https://api.smith.langchain.com",
            "LANGSMITH_WORKSPACE_ID": "environment-workspace",
        },
    )
    missing = resolve_observability(
        ObservabilityConfig(mode="hosted", project_name="explicit-project"),
        environment={"LANGSMITH_TRACING": "true"},
    )
    missing_project = resolve_observability(
        ObservabilityConfig(mode="hosted"),
        environment={"LANGSMITH_API_KEY": "synthetic-key"},
    )

    assert resolved.effective_mode == "hosted"
    assert resolved.project_name == "explicit-project"
    assert resolved.api_endpoint == "https://aws.api.smith.langchain.com"
    assert resolved.workspace_id == "explicit-workspace"
    assert missing.effective_mode == "local_only"
    assert missing.configuration_fallback == "missing_api_key"
    assert missing_project.configuration_fallback == "missing_project_name"
    assert "api_key" not in ObservabilityConfig(mode="hosted").model_dump()


def test_hosted_context_uses_safe_capture_and_reports_mocked_async_failure():
    constructed = []
    context_options = []

    class MockClient:
        def __init__(self, **kwargs):
            constructed.append(kwargs)
            self.kwargs = kwargs

        def flush(self):
            self.kwargs["tracing_error_callback"](PermissionError("403 synthetic auth"))

        def close(self):
            return None

    def context_factory(**kwargs):
        context_options.append(kwargs)
        return nullcontext()

    config = ObservabilityConfig(
        mode="hosted",
        project_name="aion-008c-112d-development",
        api_endpoint="https://aws.api.smith.langchain.com",
        workspace_id="synthetic-workspace",
        tags=("synthetic", "112D"),
    )
    metadata = initial_research_metadata(
        ResearchRunConfig(run_id="safe-run"), execution_mode="nonpersistent"
    )
    with OptionalObservabilityExecution(
        config,
        initial_metadata=metadata,
        environment={"LANGSMITH_API_KEY": "synthetic-key"},
        client_factory=MockClient,
        context_factory=context_factory,
        langchain_context_factory=lambda **kwargs: nullcontext(),
    ) as active:
        active.mark_workflow("succeeded")

    report = active.report
    options = constructed[0]
    assert options["api_url"] == config.api_endpoint
    assert options["workspace_id"] == "synthetic-workspace"
    assert options["hide_inputs"] is True and options["hide_outputs"] is True
    assert options["hide_metadata"] is False
    assert context_options[0]["enabled"] is True
    assert report.submission_processing == "submission_error_observed"
    assert report.observed_errors[0].status_code == 403
    assert report.remote_delivery == "unverified"
    assert "synthetic-key" not in report.model_dump_json()


def test_client_initialization_failure_falls_back_without_reexecuting_research():
    config, dependencies = _direct("optional-init-fallback")

    def fail_client(**kwargs):
        raise OSError("synthetic network unavailable")

    with OptionalObservabilityExecution(
        ObservabilityConfig(mode="hosted", project_name="synthetic-project"),
        environment={"LANGSMITH_API_KEY": "synthetic-key"},
        client_factory=fail_client,
    ) as active:
        result = run_research(
            fixture.DIRECT_QUESTION,
            config,
            dependencies,
            framework_config=active.framework_config,
        )
        active.mark_workflow("succeeded")
    report = active.report

    assert result.resource_measurements.model_call_attempts == 1
    assert result.response_path == "direct_conceptual"
    assert report.effective_mode == "local_only"
    assert report.configuration_fallback == "client_initialization_failed"
    assert report.workflow_execution == "succeeded"


@pytest.mark.parametrize(
    "failure", [PermissionError("403 synthetic"), OSError("synthetic network down")]
)
def test_submission_failure_does_not_invalidate_or_repeat_research(failure):
    config, dependencies = _direct(f"optional-submit-{type(failure).__name__}")
    invocations = []

    class MockClient:
        def __init__(self, **kwargs):
            self.error_callback = kwargs["tracing_error_callback"]

        def flush(self):
            self.error_callback(failure)

        def close(self):
            return None

    with OptionalObservabilityExecution(
        ObservabilityConfig(mode="hosted", project_name="synthetic-project"),
        environment={"LANGSMITH_API_KEY": "synthetic-key"},
        client_factory=MockClient,
        context_factory=lambda **kwargs: nullcontext(),
        langchain_context_factory=lambda **kwargs: nullcontext(),
    ) as active:
        result = run_research(
            fixture.DIRECT_QUESTION,
            config,
            dependencies,
            framework_config=active.framework_config,
        )
        invocations.append(result.run_id)
        active.mark_workflow("succeeded")

    assert invocations == [config.run_id]
    assert result.resource_measurements.model_call_attempts == 1
    assert active.report.workflow_execution == "succeeded"
    assert active.report.submission_processing == "submission_error_observed"
    assert active.report.remote_delivery == "unverified"


def test_sdk_capture_controls_hide_nested_inputs_outputs_and_error_but_keep_metadata():
    from langsmith import Client

    sentinel = "SYNTHETIC_PRIVATE_SENTINEL_112D"
    client = Client(
        api_url="https://aws.api.smith.langchain.com",
        api_key="synthetic-test-key",
        hide_inputs=True,
        hide_outputs=True,
        hide_metadata=False,
        omit_traced_runtime_info=True,
        anonymizer=_redact_trace_error,
    )
    transformed = []
    for name, parent, run_type in (
        ("root", None, "chain"),
        ("tool-child", "00000000-0000-0000-0000-000000000001", "tool"),
        ("model-child", "00000000-0000-0000-0000-000000000001", "llm"),
    ):
        payload = client._run_transform(
            {
                "id": "00000000-0000-0000-0000-000000000002",
                "parent_run_id": parent,
                "name": name,
                "run_type": run_type,
                "inputs": {"question": sentinel},
                "outputs": {"answer": sentinel},
                "error": f"exception contained {sentinel}",
                "extra": {"metadata": {"aion_run_id": "safe-run", "schema_version": 1}},
            },
            copy=True,
        )
        transformed.append(payload)
    serialized = json.dumps(transformed, default=str)
    assert sentinel not in serialized
    assert all(item["inputs"] == {} and item["outputs"] == {} for item in transformed)
    assert all(
        "safe-run" in json.dumps(item["extra"]["metadata"]) for item in transformed
    )
    assert all(item["error"] == "[redacted]" for item in transformed)


def test_installed_framework_tracer_hides_actual_nested_runs_before_mocked_transport(
    monkeypatch,
):
    from langchain_core.runnables import RunnableLambda
    from langsmith import Client
    from langsmith.run_trees import RunTree

    captured = []

    def client_factory(**kwargs):
        return Client(**kwargs)

    def capture_post(run_tree, *args, **kwargs):
        del args, kwargs
        raw = run_tree._get_dicts_safe()
        captured.append(run_tree.client._run_transform(raw, copy=True))

    monkeypatch.setattr(RunTree, "post", capture_post)
    monkeypatch.setattr(RunTree, "patch", lambda *args, **kwargs: None)

    config = ObservabilityConfig(
        mode="hosted",
        project_name="synthetic-project",
        api_endpoint="https://aws.api.smith.langchain.com",
    )
    metadata = initial_research_metadata(
        ResearchRunConfig(run_id="payload-inspection"), execution_mode="nonpersistent"
    )
    pipeline = (
        RunnableLambda(lambda value: value).with_config(
            {"run_name": "synthetic_prepare"}
        )
        | RunnableLambda(lambda value: {"result": value["sentinel"]})
    ).with_config({"run_name": "synthetic_root"})
    with OptionalObservabilityExecution(
        config,
        initial_metadata=metadata,
        environment={"LANGSMITH_API_KEY": "synthetic-test-key"},
        client_factory=client_factory,
    ) as active:
        result = pipeline.invoke(
            {"sentinel": "SYNTHETIC_NESTED_SECRET"},
            config=active.framework_config,
        )
        active.mark_workflow("succeeded")

    assert result == {"result": "SYNTHETIC_NESTED_SECRET"}
    assert len(captured) >= 2
    assert any(run.get("parent_run_id") for run in captured)
    serialized = json.dumps(captured, default=str)
    assert "SYNTHETIC_NESTED_SECRET" not in serialized
    assert all(run.get("inputs", {}) == {} for run in captured if "inputs" in run)
    assert all(run.get("outputs", {}) == {} for run in captured if "outputs" in run)
    assert "payload-inspection" in serialized
    assert "synthetic-test-key" not in serialized
    assert active.report.remote_delivery == "unverified"


def test_genuine_research_failure_remains_failure_under_local_observability():
    dependencies = ResearchDependencies(
        model=object(),
        investigation_factory=lambda **kwargs: None,
        classify_route=lambda _: "direct_conceptual",
        direct_answer=lambda *_: (_ for _ in ()).throw(RuntimeError("fixture failure")),
    )
    result, report = run_research_observed(
        "Synthetic direct research failure",
        ResearchRunConfig(
            run_id="optional-genuine-failure", response_path="direct_conceptual"
        ),
        dependencies,
        observability=ObservabilityConfig(mode="local_only"),
    )

    assert result.failure_diagnostics
    assert report.workflow_execution == "failed"
    assert report.effective_mode == "local_only"


def test_persistent_continuation_falls_back_without_checkpoint_credentials():
    session_id = "optional-persistent-session"
    template = continuation.make_session(session_id)
    initial = initial_research_metadata(
        template.configuration, execution_mode="persistent", session_id=session_id
    )
    host_without_key = ObservabilityConfig(
        mode="hosted", project_name="explicit-project"
    )
    with TemporaryDirectory(prefix="aion-112d-test-") as directory:
        root = Path(directory)
        checkpoint_path, operation_path = (
            root / "checkpoints.sqlite",
            root / "operations.sqlite",
        )
        with ResearchSessionManager(
            checkpoint_path=checkpoint_path,
            operation_path=operation_path,
            dependencies_factory=continuation.make_dependencies,
        ) as manager:
            manager.create_session(
                template.original_question,
                session_id=session_id,
                configuration=template.configuration,
            )
            suspended, first_report = execute_session_observed(
                manager,
                session_id,
                initial,
                observability=host_without_key,
                environment={"LANGSMITH_TRACING": "true"},
            )
            assert suspended.status == "awaiting_continuation"
            assert first_report.configuration_fallback == "missing_api_key"
        checkpoint_bytes = checkpoint_path.read_bytes()
        assert b"LANGSMITH_API_KEY" not in checkpoint_bytes
        assert b"synthetic-key" not in checkpoint_bytes
        with ResearchSessionManager(
            checkpoint_path=checkpoint_path,
            operation_path=operation_path,
            dependencies_factory=continuation.make_dependencies,
        ) as manager:
            restored = suspended
            while manager.inspect(session_id).lifecycle == "awaiting_continuation":
                restored, report = execute_session_observed(
                    manager,
                    session_id,
                    initial,
                    observability=ObservabilityConfig(mode="local_only"),
                    resume=True,
                )
    assert restored.session_id == session_id
    assert restored.status in {"completed", "finalised"}
    assert report.workflow_execution == "succeeded"
