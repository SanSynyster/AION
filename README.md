# AION

### Autonomous Intelligence & Research Platform

**Persistent research. Traceable evidence. Measurable execution.**

AION is a local-first, extensible research agent framework for persistent,
evidence-backed investigation and reproducible evaluation of agentic AI
systems. It is an engineering research prototype, not a production-ready
commercial platform.

**Release candidate:** 0.1.0 · **License:** Apache-2.0 for original AION
material. Third-party content and dependency licenses remain separate.
See the [v0.1.0 release notes](docs/release-notes-v0.1.0.md).

## What AION does

AION combines LangChain model and tool interfaces with LangGraph execution
flows. Depending on the task and configured runtime, it can route a question
to direct answering or research, construct and execute a structured plan,
retrieve and inspect sources, maintain an evidence ledger, synthesize a
candidate answer, and apply optional deterministic verification. Persistent
sessions add SQLite-backed checkpoints, typed human interventions, resumable
boundaries and durable operation outcomes.

The project exists to make agent execution inspectable: preserve state and
evidence provenance, account for work and uncertainty, and evaluate execution
criteria separately from answer quality.

## Implemented capabilities

- Direct answering, structured research planning and numerical tools.
- Conditional search, source inspection, document reading and evidence-ledger
  workflows.
- Persistent sessions, clarification and approval interventions, and bounded
  recovery of recorded operation outcomes.
- Common trace projections plus resource and latency summaries that preserve
  unknown and incomplete measurements.
- Optional LangSmith integration. Local-only behaviour is the default;
  hosted export requires explicit supported application activation.
- Versioned benchmark contracts, runtime-safe task inputs, architecture
  adapters, durable execution capture and deterministic criterion evaluation.
- Evaluation continuation and matched comparisons, including paired
  verification projections where the original candidate is eligible.

## Architecture at a glance

```mermaid
flowchart LR
    Q[User question] --> R{Classification and routing}
    R -->|direct route| A[Direct answer]
    R -->|research route| P[Structured plan]
    P --> X[Tools and, when configured, providers]
    X --> W[Workspace and evidence ledger]
    W --> S[Synthesis]
    A --> O[Result]
    S --> O
    O -. optional .-> V[Deterministic verification]
    O --> PS[Optional persistent session]
    X -. observations .-> T[Trace, resource and latency projections]
    S -. observations .-> T
    PS -. checkpoints and records .-> T
    T --> E[Separate evaluation framework]
```

This is a conceptual view, not an exact graph listing. Routing is conditional;
external retrieval is not mandatory, and verification may be disabled,
ineligible or incomplete. See [architecture](docs/architecture.md).

## Deterministic quickstart

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). No Ollama service,
model download, API key, network retrieval, hosted tracing or paid service is
needed for this example:

```sh
uv sync --locked
uv run --locked python examples/104_research_session_interface.py
```

The demonstration uses scripted dependencies with AION's production session
manager, temporary SQLite checkpoint and operation stores, and existing
numerical execution paths. It exercises session isolation, typed clarification,
cross-process restoration and read-only inspection. It does not measure model
capability or reproduce historical live results. See [quickstart](docs/quickstart.md).

## Optional local model execution

AION's implemented inference provider is Ollama. Install Ollama separately,
start its local service, then obtain the default model:

```sh
ollama serve
ollama pull qwen3:4b
```

The configuration interface is `aion.config.ModelConfig`; the default is
`provider="ollama"`, `model_name="qwen3:4b"`, temperature `0.0`, reasoning
enabled and `http://localhost:11434`. For a model-backed local graph, install
the optional Studio group and start the local server:

```sh
uv sync --locked --group studio
uv run --locked --group studio langgraph dev --host 127.0.0.1 --port 2024 --no-browser
```

Select `autonomous_agent` in the local Studio interface and submit a question.
This optional path performs real local inference and can use substantial
memory and compute. Model output and structured-plan reliability vary; no
fallback provider is configured. AION does not currently implement a general
provider-selection service. Details and configuration limits are in the
[quickstart](docs/quickstart.md) and [Studio guide](docs/development/langgraph-studio.md).

## Demonstrations

The [example index](docs/examples.md) lists runnable deterministic examples,
their dependencies and what each demonstrates. Start with 104 for sessions,
111 for trace projections, 119 for optional local observability, and 122 for
the original synthetic public evaluation fixture. Deterministic fixtures
exercise software paths; they are not live model quality results.

## Persistence and human intervention

`ResearchSessionManager` provides stable session identities, SQLite-backed
LangGraph checkpoints, session inspection, typed clarification and approval
responses, and supported continuation or operation recovery boundaries.
Checkpoint data and the optional durable operation store are separate SQLite
databases. Recovery validates recorded identities and outcomes; it does not
provide distributed exactly-once execution or guarantee recovery of every
external call. See the [persistent session design](docs/architecture/persistent-research-sessions.md).

## Observability and evaluation

Trace projections describe existing research, plan and session records without
replacing them as authoritative state. Resource summaries distinguish logical
operations from physical attempts and preserve unknown, zero and incomplete
values. Latency values retain their measurement scopes. Ambient tracing
suppression is provided only inside supported protected AION entry points that
install a selected tracing context; it is not universal for arbitrary
LangChain calls or evaluation-runner execution. See [architecture](docs/architecture.md)
and [development](docs/development.md).

The public benchmark `aion-public-demo` v1.0.0 is an original synthetic
demonstration, not the private historical benchmark. Runtime inputs exclude
reference answers and evaluator-only criteria. Execution capture is journaled
before evaluation, allowing missing evaluation work to continue without
rerunning a compatible captured execution. Deterministic criteria cannot
establish the semantic truth of every factual claim. See [evaluation
example](examples/122_reproducible_evaluation_runner.py).

## Research findings and limitations

The historical comparison established no defensible overall architecture
ranking. Autonomous plan compilation failed on Q05, Q07 and Q16; on Q19 the
autonomous path supplied an unsupported denominator and synthesis grounding
failed before a final candidate was produced. Correct arithmetic alone did not
establish required procedure, and numerical tool correctness did not establish
valid argument provenance. No eligible live paired-verification result was
recorded. Evidence and measurement observations were incomplete.

The corrected supplementary known token subtotal is 6,026, but it is
incomplete and does not establish efficiency superiority. Retrospective
assessments were not independent blinded human annotation. The original and
supplementary runs were separate, and both supplementary fixed-retrieval
observations were invalid for the intended baseline. The [public research
summary](docs/research-results.md) gives the bounded findings.

## Development

```sh
uv sync --locked
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv lock --check
```

The package source is in `src/aion/`, tests and deterministic fixtures are in
`tests/`, and selected runnable examples are in `examples/`. Read
[development](docs/development.md) for package layout, Studio setup and
contribution checks. GitHub Actions is configured for deterministic checks;
this candidate has not yet run on GitHub.

## Roadmap

Phase 1 single-agent research foundations are implemented. Planned phases are
advanced RAG; multi-agent orchestration and external agent integrations;
memory and knowledge graphs; analytical intelligence and MCP; reliability and
uncertainty; full-stack platform work; and adaptive intelligence. These later
phases are not implemented in this release candidate.

## License and attribution

Original AION code is licensed under [Apache-2.0](LICENSE). This license does
not override third-party content or dependency licenses. See
[third-party licensing notes](docs/third-party-licenses.md).
