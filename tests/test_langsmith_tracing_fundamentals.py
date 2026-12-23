import importlib.util
from pathlib import Path

import pytest
from langsmith.run_trees import RunTree
from langsmith.utils import tracing_is_enabled

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "langsmith_tracing_example_116",
    ROOT / "examples/116_langsmith_tracing_fundamentals.py",
)
assert SPEC is not None and SPEC.loader is not None
example = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(example)


def test_local_demo_returns_expected_results_and_nested_local_context(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    assert tracing_is_enabled() is False
    submitted = []
    monkeypatch.setattr(
        RunTree, "post", lambda *args, **kwargs: submitted.append("post")
    )
    monkeypatch.setattr(
        RunTree, "patch", lambda *args, **kwargs: submitted.append("patch")
    )

    result = example.run_local_demo()

    assert result["result"] == {"mean": 80, "relative_change_percent": 15}
    observations = result["observations"]
    assert [item["name"] for item in observations] == [
        "aion_synthetic_numerical_research",
        "calculate_mean",
        "calculate_relative_change",
    ]
    root = observations[0]
    assert root["parent_run_id"] is None
    assert all(item["trace_id"] == root["trace_id"] for item in observations)
    assert [item["parent_run_id"] for item in observations[1:]] == [
        root["id"],
        root["id"],
    ]
    assert all("synthetic" in item["tags"] for item in observations)
    assert all(item["metadata"]["experiment"] == "112A" for item in observations)
    assert submitted == []


def test_hosted_demo_requires_deliberate_opt_in_and_api_key(monkeypatch):
    monkeypatch.delenv(example.HOSTED_OPT_IN, raising=False)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="explicitly enable"):
        example.run_hosted_demo()

    monkeypatch.setenv(example.HOSTED_OPT_IN, "1")
    with pytest.raises(RuntimeError, match="LANGSMITH_API_KEY"):
        example.run_hosted_demo()
