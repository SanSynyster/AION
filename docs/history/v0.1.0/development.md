# Development

## Requirements and checks

The project targets Python 3.12 and uses `uv` with a committed lockfile. From
the repository root:

```sh
uv sync --locked
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv lock --check
```

Run a selected deterministic example, for example:

```sh
uv run --locked python examples/104_research_session_interface.py
uv run --locked python examples/111_production_execution_traces.py
uv run --locked python examples/122_reproducible_evaluation_runner.py
```

The test suite is deterministic by default. One test that starts an actual
optional Studio server is skipped when the `langgraph` executable from the
Studio dependency group is absent. This is not a general network or model
integration suite.
The public suite uses original synthetic fixtures and includes reusable
evaluation runner, scheduling, capture, continuation, adapter, and criterion
regression tests. Archive-specific tests that require the private frozen
benchmarks, reference collections, or historical execution records remain
private; the public suite does not reproduce the complete private historical
regression archive. Test counts indicate executed assertions, not a measured
code-coverage percentage. In the validated core environment, 977 items were
collected: 976 passed and the optional Studio server integration was skipped.
With the locked Studio group installed, that integration passed and all 977
items passed. The restored evaluation modules contributed 29 production
adapter, 52 comparative harness, and 16 reproducible runner passing items;
all 16 runner items use the public synthetic fixture.

Five narrow historical/example-specific assertions remain excluded: two
production adapter tests import private Examples 124/125, two harness tests
read the private frozen benchmark/reference collection, and one verification
test imports an excluded legacy workflow script. Their source tests remain in
the private archive. Other modules that depend on excluded historical records
also remain private.

## Optional Studio

```sh
uv sync --locked --group studio
uv run --locked --group studio langgraph dev --host 127.0.0.1 --port 2024 --no-browser
```

The development server is optional and should remain bound to localhost for
local use. See [`development/langgraph-studio.md`](development/langgraph-studio.md).
Studio execution does not imply that the standalone session manager and Studio
use the same operation-attempt store.

## Package map

- `src/aion/`: model, research, tools, synthesis, verification, sessions,
  persistence, observability and evaluation implementation.
- `tests/`: unit and deterministic integration tests. Public evaluation
  examples use `tests/fixtures/public-evaluation-v1.json`.
- `examples/`: focused executable demonstrations with labelled dependencies.
- `docs/architecture/`: architecture records and implementation boundaries.
- `docs/research-results.md`: cleared summary of sparse historical findings;
  raw research archives are not included in this public candidate.

The source-checkout quickstart is validated with the committed lockfile.
Different or unlocked LangGraph versions may emit different persistence
warnings or have stricter deserialization requirements. The current locked
version restored the example session successfully despite its observed
unregistered msgpack type warnings; future compatibility may require explicit
type registration or another bounded change.

Runtime code calls the research and session interfaces. Examples compose
those interfaces with deterministic dependencies. Evaluation code keeps
runtime-safe task input separate from references and deterministic criteria.
Scientific summaries describe historical observations but do not replace the
private raw archive or make its results reproducible from this repository.

## Observability and credentials

Local-only observability is the default. Hosted LangSmith export requires
explicit supported application-level activation and appropriate configuration.
Ambient tracing suppression is scoped to supported protected AION execution
entry points that install a selected tracing context; arbitrary LangChain
calls and evaluation-runner execution are not universally covered. Keep
credentials in local ignored configuration and out of session or benchmark
data. No secret is needed for deterministic checks.

## Contribution boundaries

Do not present the historical research comparison as proof of architecture
superiority. Keep fixture output distinct from real inference. Preserve
unknown and incomplete measurements and identify whether a change exercises a
deterministic fixture, local model, or external provider. The license and
third-party content boundaries are described in
[`third-party-licenses.md`](third-party-licenses.md).
