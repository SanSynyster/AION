"""Local-first LangSmith tracing fundamentals using synthetic arithmetic only."""

from __future__ import annotations

import contextvars
import os
import warnings
from typing import Any

from langsmith import Client, get_current_run_tree, traceable, tracing_context
from langsmith.utils import LangSmithMissingAPIKeyWarning

DEMO_PROJECT = "aion-008c-112a-development"
HOSTED_OPT_IN = "AION_LANGSMITH_HOSTED_DEMO"
_observations: contextvars.ContextVar[list[dict[str, Any]] | None] = (
    contextvars.ContextVar("aion_langsmith_observations", default=None)
)


def _record_current_run() -> None:
    """Capture local run context fields for the educational demonstration."""
    run = get_current_run_tree()
    captured = _observations.get()
    if run is not None and captured is not None:
        captured.append(
            {
                "id": str(run.id),
                "trace_id": str(run.trace_id),
                "parent_run_id": str(run.parent_run_id) if run.parent_run_id else None,
                "name": run.name,
                "run_type": run.run_type,
                "tags": list(run.tags or []),
                "metadata": dict(run.metadata or {}),
            }
        )


@traceable(
    name="calculate_mean",
    run_type="tool",
    tags=["synthetic", "numerical"],
    metadata={"operation": "mean", "fixture": "dependent-numerical-v1"},
    process_inputs=lambda _inputs: {"fixture": "synthetic-numbers"},
    process_outputs=lambda output: {"mean": output},
)
def calculate_mean(values: list[float]) -> float:
    _record_current_run()
    return sum(values) / len(values)


@traceable(
    name="calculate_relative_change",
    run_type="tool",
    tags=["synthetic", "numerical"],
    metadata={"operation": "relative_change", "fixture": "dependent-numerical-v1"},
    process_inputs=lambda _inputs: {"fixture": "synthetic-numbers"},
    process_outputs=lambda output: {"relative_change_percent": output},
)
def calculate_relative_change(start: float, end: float) -> float:
    _record_current_run()
    return ((end - start) / start) * 100


@traceable(
    name="aion_synthetic_numerical_research",
    run_type="chain",
    tags=["aion-008c", "deterministic", "synthetic"],
    metadata={"experiment": "112A", "workflow": "dependent-numerical-fixture"},
    process_inputs=lambda _inputs: {"fixture": "dependent-numerical-v1"},
    process_outputs=lambda output: {
        "mean": output["mean"],
        "relative_change_percent": output["relative_change_percent"],
    },
)
def run_numerical_workflow() -> dict[str, float]:
    _record_current_run()
    mean = calculate_mean([70, 80, 90])
    relative_change = calculate_relative_change(mean, 92)
    return {"mean": mean, "relative_change_percent": relative_change}


def _run(enabled: bool | str, client: Client | None = None) -> dict[str, Any]:
    observations: list[dict[str, Any]] = []
    token = _observations.set(observations)
    try:
        with tracing_context(
            enabled=enabled,
            project_name=DEMO_PROJECT,
            tags=["aion-008c", "deterministic", "synthetic"],
            metadata={
                "experiment": "112A",
                "mode": "local" if enabled == "local" else "hosted",
            },
            client=client,
        ):
            result = run_numerical_workflow()
        return {"result": result, "observations": observations}
    finally:
        _observations.reset(token)


def run_local_demo() -> dict[str, Any]:
    """Run with in-memory RunTrees; the installed SDK does not post them."""
    # The SDK constructs a cached client for RunTree context even though local
    # tracing never sends data. Missing-key warnings describe hosted use only.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LangSmithMissingAPIKeyWarning)
        return _run(enabled="local")


def run_hosted_demo() -> dict[str, Any]:
    """Submit only the synthetic demo after two explicit owner-side checks."""
    if os.environ.get(HOSTED_OPT_IN) != "1":
        raise RuntimeError(
            f"Set {HOSTED_OPT_IN}=1 to explicitly enable hosted tracing."
        )
    if not os.environ.get("LANGSMITH_API_KEY"):
        raise RuntimeError("LANGSMITH_API_KEY is required for hosted tracing.")

    client = Client(
        hide_inputs=True,
        hide_outputs=False,
        hide_metadata=False,
        omit_traced_runtime_info=True,
    )
    try:
        return _run(enabled=True, client=client)
    finally:
        client.flush()
        client.close()


def main() -> None:
    if os.environ.get(HOSTED_OPT_IN) == "1":
        result = run_hosted_demo()
        mode = "explicit hosted mode"
    else:
        result = run_local_demo()
        mode = "local-only mode (no external submission)"
    print(f"Mode: {mode}")
    print(f"Synthetic result: {result['result']}")
    print(f"Observed local run context: {result['observations']}")


if __name__ == "__main__":
    main()
