# Demonstration index

Commands below assume the dependencies were synchronized with
`uv sync --locked`. These examples use deterministic injected dependencies
unless explicitly stated otherwise; none of the listed commands performs live
inference or external retrieval.

| Example | Command | What it demonstrates | Requirements / limits |
|---|---|---|---|
| Persistent session interface | `uv run --locked python examples/104_research_session_interface.py` | Production session manager, SQLite checkpoints and operation records, typed intervention, restoration in fresh processes, and inspection | Scripted dependencies; no network or Studio group; does not establish model capability |
| Production execution traces | `uv run --locked python examples/111_production_execution_traces.py` | Trace projections over direct, numerical, evidence-backed, persistent, pending and uncertain synthetic executions | Injected dependencies and temporary databases; no live providers; current-state projections are not an immutable event log |
| Optional observability | `uv run --locked python examples/119_optional_observability.py` | Local-only and explicitly configured hosted-mode contracts, metadata and safe persistence observations | Uses injected/test dependencies; no hosted trace is submitted by the documented deterministic run; does not prove remote delivery |
| Reusable evaluation | `uv run --locked python examples/122_reproducible_evaluation_runner.py` | Original `aion-public-demo` v1.0.0 synthetic fixture, runtime/reference separation, capture and deterministic criterion results | No model or network; not the private historical benchmark and not a reproduction of live results |
| Trace continuation and recovery | `uv run --locked python examples/112_trace_continuation_and_recovery.py` | Trace projection across supported persistent continuation and durable operation reuse | Synthetic/injected dependencies; SQLite is temporary; no exactly-once guarantee |

The `119` example exercises configuration and application-level integration
with deterministic dependencies. A mode named `hosted` in the example is not
evidence that a remote service received a trace. No credentials are needed
for these commands.

## Public regression tests

The public test suite includes reusable evaluation runner, schedule,
durable-capture, continuation, review-packet, architecture-adapter, and
measurement assertions using the original synthetic `aion-public-demo`
fixture where a benchmark is needed. Historical frozen-benchmark and
execution-record checks that depend on the private archive are not included.
See [`development.md`](development.md) for scope and local test commands.
