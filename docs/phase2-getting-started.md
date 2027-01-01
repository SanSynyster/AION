# Phase 2 getting started

This guide starts with the repository's deterministic examples. These use
temporary synthetic inputs and scripted dependencies; they exercise AION code
without running a model or downloading research datasets.

## Requirements

- Python 3.12
- `uv`
- The repository's locked Python dependencies

From the repository root:

```bash
uv sync --locked
```

The default examples below need no Ollama process, model download, API key or
benchmark dataset. They create temporary SQLite stores and remove them when
finished. Output is fixture behavior, not a scientific result.

## Run a short capability tour

### Canonical ingestion and revision handling

```bash
uv run --locked python examples/129_canonical_document_ingestion.py
```

This ingests authored text, Markdown, HTML and a synthetic PDF into canonical
documents and revisions, then inspects lifecycle behavior.

### Lexical indexing and retrieval

```bash
uv run --locked python examples/130_configured_lexical_indexes.py
```

This creates two chunk/index configurations and queries the SQLite FTS-backed
lexical path. It demonstrates configuration identity and index lifecycle.

### Hybrid retrieval with an offline embedding double

```bash
uv run --locked python examples/230_aion_017b_native_retrieval.py
```

This is a specialist explicit-plan example. It creates an authored synthetic
corpus, supplies deterministic four-dimensional fake embeddings, builds
lexical and dense indexes, performs hybrid retrieval and explicitly registers
canonical evidence. It does not contact a model service.

### Reranking and selected evidence

```bash
uv run --locked python examples/232_aion_017d_rerank_context_synthesis.py
```

This uses an injected deterministic reranker and synthesis double while
exercising the production retrieval, context selection, evidence registration
and synthesis-input path. Its ranks and response are illustrative fixture
values.

### Ordinary production research path

```bash
uv run --locked python examples/236_aion_017g3_ordinary_agentic_research.py
```

This runs `run_research()` with a temporary canonical corpus, a scripted
classification/planning/synthesis setup and the actual progressive production
orchestration. It prints the planner-facing capabilities, executed steps,
registered evidence, production synthesis status and measured fixture
resources. It is not a claim that a live model makes the same decisions.

### Optional adaptive retrieval and correction

```bash
uv run --locked python examples/233_aion_017e_adaptive_research.py
```

This is a specialist explicit-plan integration, not the default behavior of
every ordinary research call. It configures an adaptive retrieval request and
uses the existing production plan/runtime path with a temporary synthetic
collection. The adaptive outcome can remain structurally unresolved; the
example does not establish semantic sufficiency.

### Persistent research sessions

```bash
uv run --locked python examples/104_research_session_interface.py
```

This exercises session creation, production graph execution, SQLite checkpoint
restoration, typed intervention and inspection using deterministic fixture
dependencies. It does not perform live inference.

### Production orchestration

```bash
uv run --locked python examples/236_aion_017g3_ordinary_agentic_research.py
```

This runs the ordinary `run_research()` and progressive production paths with
a temporary synthetic corpus and scripted classification, planning and
synthesis. It exercises capability projection, retrieval, registration and
synthesis admission without a private benchmark or live model.

## Optional neural reranking

Install the public reranking extra when an application explicitly uses the
local MiniLM or Qwen reranker providers:

```bash
uv sync --locked --extra rerank
```

The v0.2.0 lock resolves Transformers 5.25.1, Sentence Transformers 5.7.0,
PyTorch 2.16.0, and Hugging Face Hub 2.9.0. The providers keep their existing
model IDs and immutable revisions, load only cached snapshots, and set
`trust_remote_code=False`. See
[`dependency security notes`](dependency-security-v0.2.0.md) for the advisory
resolution and compatibility checks.

These are the public installation dependencies. They do not replace or
retroactively identify the historical AION-018 experimental environment; the
published AION-018 effects remain tied to their preserved historical records.

## Local model-backed use

AION's implemented model client is Ollama. Ollama is installed separately
from the Python dependencies. A local model-backed invocation is optional and
requires the service and model to be available:

```bash
ollama serve
ollama pull qwen3:4b
```

The default `ModelConfig` selects `qwen3:4b`; applications can supply an
explicit model configuration to the model factory and inject that model into
`ResearchDependencies`. For example, the ordinary API shape is:

```python
result = run_research(question, configuration, dependencies)
```

`dependencies` supplies the chat model and an investigation factory; a local
retrieval profile additionally needs explicit `Phase2ResearchConfiguration`
and `Phase2RuntimeDependencies`. The profile, corpus/index identities and
available adapters govern the actions. Starting Ollama alone does not
configure a corpus or make every retrieval capability available.

LangGraph Studio is an optional local development interface. Its graphs and
dependency modes are documented in
[`docs/development/langgraph-studio.md`](development/langgraph-studio.md).
The Studio server may itself use its development interface's local runtime;
it is not an AION-hosted user service. Browser/server startup and local model
execution are separate from the fixture tour above.

## Preparing a user-owned corpus

For a small local or synthetic corpus, start with example 129 to understand
ingestion and 130 for lexical index configuration. Example 230 shows how an
explicit hybrid plan binds a dense embedding space and a lexical configuration.
For the production profile resolver and capability projection, inspect and
run `examples/235_aion_017g2_capability_composition.py`; it is a capability
inspection example and does not execute the retrieval profile.

Production corpus preparation is an explicit write operation. It creates or
updates canonical records, chunks, vectors and indexes, so use a dedicated
store and configure resource and disk limits. Research assignment execution
can then use the prepared store read-only. Do not point examples at private
campaign databases or copy frozen evaluator inputs into a runtime corpus.

There is no single public CLI that downloads and configures a general research
corpus. Source acquisition, content rights, ingestion, embedding model
identity, index freshness and retrieval-profile configuration must be handled
explicitly by the application.

## Other runnable examples

The public tree retains fixture-based Phase 2 examples and the public v0.1.0
example set, including the support files for examples 105 and 106. The older
examples are preserved for compatibility and may have optional package, local
server, model or external-service requirements; inspect each example before
running it. The default CI does not invoke examples that require local services
or live providers.
