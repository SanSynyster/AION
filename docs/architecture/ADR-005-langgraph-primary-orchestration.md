# ADR-005: LangGraph as primary agent orchestration

## Status

Accepted for AION-005I.

## Context

AION-003 implemented a bounded manual model/tool loop first. It made control
flow, validation, tool feedback and termination easy to learn and served as a
reference architecture for experiments. AION-004 added LangGraph foundations.
Experiments 41A and 41C compared both implementations under deterministic and
paired live conditions.

## Decision

Use LangGraph as AION's primary orchestration framework for future agent
capabilities. Retain the manual agent as an educational example, reference
architecture and comparison baseline. Do not duplicate every future capability
in both implementations. Keep model creation and inference injected through the
existing model-agnostic interfaces.

## Evidence and trade-offs

Experiment 41A observed matching expected terminal outcomes in 24/24
architecture-scenario runs and 11/12 normalized functional matches before the
usage-accounting consolidation. D11 and budget type validation exposed
differences; both are aligned in 005I. Scripted orchestration medians favored
the manual implementation by 0.49–1.13 ms, with graph/manual ratios of 4.05x to
7.46x. Manual registry construction and tool binding occurred inside its timed
call; graph setup was compiled outside the timed call.

Experiment 41C observed 7/8 strict successes for each arm, 8/8 execution/protocol
successes, and matching semantic trajectories in all eight pairs. Both failed
E04's required-tool procedure while giving numerically correct answers. The
sample does not establish general superiority, equivalence, non-inferiority,
statistical significance or causal effects. LangGraph adds a runtime dependency
and orchestration overhead. It provides explicit routing, reducer-managed state,
streaming, graph visualization and intermediate inspection that support future
research workflows.

## Consequences

New orchestration should use explicit graph state, nodes and conditional edges
where they make control flow inspectable. The manual implementation remains
available for comparison and instruction. Existing tool definitions and
injected model interfaces remain shared.

Studio and in-memory graph execution do not mean AION has application-level
checkpoint persistence, distributed execution or production human approval.
Persistence and human-in-the-loop designs remain future work. E04 motivates
research into action verification and procedural adherence, but no verification
layer or policy change is part of this decision.
