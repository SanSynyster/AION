# AION

**Persistent research. Traceable evidence. Measurable execution.**

**AION v0.2.0** · Phase 2 research engine · successor source snapshot to public v0.1.0 · [release notes](docs/release-notes-v0.2.0.md).

AION is a local-first research engine for investigating questions with canonical source records, configurable retrieval, evidence provenance, bounded orchestration and reproducible evaluation. It is an engineering research prototype, not a production-ready commercial service.

## Why AION

Research systems need to do more than return passages. They must preserve which document revision and sentence supported a result, distinguish retrieved candidates from evidence admitted to a model, record execution and resource observations, and represent uncertainty when an operation did not finish. AION makes these boundaries explicit so retrieval, orchestration, answer generation and evaluation can be inspected separately.

## Implemented capabilities

- Canonical document, revision, section and sentence records with identity checks and configurable chunking.
- SQLite full-text lexical retrieval, dense retrieval through injected embedding providers, reciprocal-rank hybrid fusion and optional neural reranking.
- Query transformation, multi-query and decomposition mechanisms that can be configured for a request.
- Context expansion and budget-aware evidence selection with explicit inclusion and exclusion decisions.
- Typed research plans and actions, progressive LangGraph orchestration, evidence registration, synthesis admission and optional verification.
- Persistent SQLite-backed research sessions and bounded reuse of recorded completed operations.
- Resource accounting, execution observations and evaluation adapters that keep operational delivery separate from answer quality.

These are available mechanisms, not a fixed chain that runs for every question. The configured profile, runtime dependencies and execution policy determine which capabilities are available. AION does not claim general autonomous superiority, semantic entailment guarantees or exactly-once external execution.

## Architecture

```mermaid
flowchart LR
    Q[Research request] --> O[Configured orchestration]
    O --> R[Lexical, dense or hybrid retrieval]
    R --> C[Context expansion and selection]
    C --> E[Canonical evidence registration]
    E --> S[Bounded synthesis admission]
    S --> V[Optional verification]
    O -. conditional .-> A[Optional adaptive retrieval]
    O -. persistent configuration .-> P[Session checkpoints and operation records]
    R -. observations .-> M[Resource and evaluation records]
    S -. observations .-> M
```

See the [technical architecture guide](docs/architecture/phase2-system-architecture.md) and [getting-started guide](docs/phase2-getting-started.md).

## Research Studio

The [`web-demo/`](web-demo/README.md) directory contains a static browser walkthrough. Its interaction replay uses a reproducible synthetic corpus and disclosed deterministic test doubles. The scientific results view is a separate set of verified aggregate observations. The Studio is not a live backend, does not run inference, and has no deployed public demo URL in this source candidate.

## Scientific findings

The completed H/X campaign captured all assignments but is only partially scientifically valid. In the valid observed comparisons, reranked dense retrieval increased final-packet complete evidence recovery over dense retrieval by 7.08 percentage points (n=240; 95% CI +2.08 to +12.08; Holm p=.0467), while answer token F1 for reranked-evidence D4 over dense-evidence D3 increased by 8.83 points (n=240; 95% CI +3.99 to +13.78; Holm p=.0021). Autonomous A4 had 42.5 percentage points lower complete admitted evidence support than fixed dense A1 (n=80; 95% CI −53.75 to −31.25; Holm p=.00006).

Reranking did not meet the frozen practical-value criteria: observed incremental latency was 28.72 seconds per question, including 19.62 seconds of model loading; the remaining 9.10-second arithmetic difference is not a measured optimized deployment. The executed D prompt deviated from the approved prompt, and D4−D3 applies to the common prompt actually used. A4−A3 and comparative authored-X results are invalid, both NFCorpus contrasts are unavailable, and D1 abstention does not establish lack of pretrained factual knowledge. The six-contrast protocol remains unfinished. Review the [qualified findings guide](docs/phase2-scientific-findings.md) for limits, unknown-reference bounds and interpretation.

The results were independently checked through AI-assisted review and recalculation of preserved records. This was not external experimental replication or independent human semantic annotation.

## Quickstart

Requires Python 3.12 and `uv`. The examples use temporary authored fixtures; they do not need research datasets, a model service or model downloads.

```bash
uv sync --locked
uv run --locked python examples/129_canonical_document_ingestion.py
uv run --locked python examples/230_aion_017b_native_retrieval.py
uv run --locked python examples/236_aion_017g3_ordinary_agentic_research.py
```

For retrieval profiles, context processing, adaptive paths, session recovery, and optional local Ollama configuration, see the [getting-started guide](docs/phase2-getting-started.md). AION does not automatically download an Ollama model.

## Repository map

- `src/aion/` — research orchestration, canonical retrieval, evidence, persistence, synthesis, verification and observations.
- `examples/` — bounded fixture-based demonstrations.
- `tests/` — selected deterministic software regressions.
- `docs/architecture/` and `docs/phase2-*.md` — architecture, workflow and scientific interpretation.
- `web-demo/` — static synthetic Research Studio and fixture generator.

## Limits and boundaries

Original AION code is licensed under Apache-2.0. This does not grant rights to third-party datasets, retrieved source material or model weights. HotpotQA material, NFCorpus material, raw campaign captures, evaluator labels and private outputs are not included. NFCorpus usage rights remain unresolved and its two planned scientific contrasts are unavailable. Authored challenge cases were AI-assisted and are not independent human annotations. AION's separate checkpoint and operation stores do not provide general cross-store atomicity, exactly-once external calls or arbitrary mid-action recovery.

## Development

```bash
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv lock --check
```

The release tests are a selected public-safe subset. They do not reproduce the full private research suite or require private datasets.
