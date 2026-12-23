# ADR-006: Research execution capabilities and evidence-based strategy selection

## Status

Accepted for the AION-006I consolidation. This decision records the implemented
capability set and future selection principle; it does not implement adaptive
routing or establish routing thresholds.

## Context

AION-006 implements direct generation, fixed retrieval-assisted generation,
numerical/tool execution, autonomous investigation and deterministic
verification. The 72A–72D comparative work used 24 questions but closed with 13
standard primary slots unexecuted, one setup failure, one interrupted workflow,
and five unavailable D records. The observed answer correctness counts were
A=10/19, B=11/19, C=5/19 and D=5/19 under the report's criterion definition.
These denominators are not identical case sets, and D reuses C's candidate
content. The benchmark did not show that the current autonomous architecture
improves overall answer quality.

The experiments nevertheless demonstrate different capabilities and costs.
Direct answers were often adequate on simple conceptual and arithmetic tasks.
Fixed retrieval acquired useful document passages in some cases but did not
cover every requested research dimension. Autonomous research exposed execution
state and acquired evidence in some cases, while also misrouting, missing
dependent calculations and supplying an invented Q19 denominator. Deterministic
verification added deterministic processing at about 0.176 seconds over 19 canonical D
derivations, but it did not provide semantic corroboration and missed the Q19
input-provenance error.

## Decision

Retain direct generation, fixed retrieval-assisted generation, tool-enabled
execution, autonomous research and deterministic verification as distinct
capabilities. Future workflow design should select capabilities according to
the user's requested procedure, evidence requirements, task complexity and
resource constraints. Autonomous research is not the default answer to every
task. Semantic verification remains separate and optional because accepted live
outcomes have not yet been demonstrated.

## Consequences

- Keep the integrated `run_research()` entry point and existing component
  interfaces; do not add a second research architecture for consolidation.
- Preserve transparent execution and verification records, including unknown
  states and incomplete requirement inventories.
- Treat citation/reference checks, execution checks and semantic support as
  distinct outcomes.
- Future routing is a research question. No empirical threshold or optimal
  routing policy is established by this benchmark.
- Preserve the incomplete comparative run and its failures as evidence; do not
  reinterpret them as a completed or representative population study.

## Evidence and limitations

The original analysis is in the [72D report](../research-results.md);
the [72D-v2 erratum](../research-results.md)
corrects completeness labels, resource totals and canonical D timing without
changing historical captures. The corrected known token subtotal is 100,970
and remains incomplete. One local Qwen3:8b configuration was used, provider
and execution timing varied across three run segments, and four scientific
reference criteria remained partly established.
The review was Codex-assisted rather than independent scientific validation.
The Q19 argument-provenance failure remains a known analytical reliability
limitation and is retained as a future regression case.
