# ADR-008: Reusable Observability and Evaluation Interfaces

- **Status:** Accepted for AION-008
- **Date:** 2026-12-23
- **Decision owners:** AION maintainers

## Context

AION research execution, tools and persistent sessions already own execution state and records. Experiments need stable trace/resource views, optional external tracing, and repeatable architecture assessment without creating a second authoritative research store. Future RAG, multi-agent and persistent architectures may have different internals, while evaluations still need shared case identity, criterion outcomes and comparable measurements.

## Decisions

1. **Project traces over authoritative records.** Typed `ExecutionEvent`/`ExecutionTrace` views and projections represent research runs, plan execution and persistent sessions. Projection provenance and incomplete hierarchy remain explicit.
2. **Carry measurement provenance and completeness.** Resource and latency summaries retain source, scope, basis, known subtotal and completeness. Unknown is not zero; logical operations are distinct from physical attempts; reused outcomes and uncertain dispatches remain distinct.
3. **Keep external tracing optional.** LangSmith complements local observability. Disabled and local-only modes remain available, local-only is default, and hosted tracing requires explicit activation. Trace submission is not workflow success and successful processing is not independently verified remote visibility.
4. **Separate runtime from evaluator inputs.** Benchmark cases expose a runtime-safe input projection. References, expected values and criterion definitions are not passed to the architecture adapter unless explicitly part of the task input.
5. **Separate execution and assessment records.** Persist an execution capture before criterion evaluation. Evaluator failure does not replace execution status, and compatible captures can be reevaluated without repeating research.
6. **Validate explicit schedule identity before dispatch.** An approved ordered case/architecture/trial schedule must be materialized and validated; default rotation is not a substitute for a specified experimental schedule.
7. **Represent verification as paired work.** Deterministic verification references the original candidate and execution. It does not generate an independent answer or duplicate inherited research resources.
8. **Guard shared sequential experiment admissions.** One in-process budget gates actual model and provider boundaries; admissions are appended before dispatch and outcomes follow. Admission means allowed attempt, not proof of remote receipt. This is not distributed coordination.
9. **Capture bounded evidence only from existing records.** Review projections retain available source/evidence identity and bounded passage text/citation relationships. They do not fetch new evidence or infer source support.

## Alternatives considered

- **Replace local records with a tracing vendor:** rejected because local records remain authoritative, hosted services may be unavailable, and tracing capture has independent privacy/delivery semantics.
- **One universal architecture execution schema:** rejected because architecture internals differ. Shared observations cover comparison needs while adapters preserve source-specific records.
- **Evaluate answers during execution or rerun after evaluator failure:** rejected because execution must remain auditable and optional evaluation failure must not repeat costly or uncertain work.
- **Treat D as a fourth architecture:** rejected because D is paired deterministic verification, not independent candidate generation.
- **Use one aggregate score and normalized timing:** rejected because criteria have different meanings and resource/latency scopes are not always compatible.
- **Persist budgets in a central service:** rejected for the current sequential local experiment runner; no distributed experiment platform is needed.

## Consequences and trade-offs

The interfaces allow deterministic local examples and optional hosted tracing while preserving unknowns. Historical imports remain compatibility observations, not new executions. A shared case/criterion vocabulary improves reuse but cannot manufacture missing traces, evidence, token usage or causal dependency records. Explicit validation can reject malformed category-specific adapter configuration before dispatch. The current architecture-specific adapters and some one-off experiment wrappers still require careful review; this ADR does not claim all provider paths or hosted payloads are sanitized or remotely verified.

## Reuse

Benchmark contracts, evaluators and the runner are intended for later advanced RAG, multi-agent and persistent execution evaluations. Each new architecture needs a thin adapter and supported observations; no architecture is required to expose identical internal state. This decision does not approve future experiments or imply research quality.
