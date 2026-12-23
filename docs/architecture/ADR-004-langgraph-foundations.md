# ADR-004: LangGraph foundations

## Status

Accepted for AION-004.

## Context

AION-003 established a bounded manual tool-calling loop whose model, tool
execution, feedback and termination are explicit in application code. AION
needs to learn graph state and control flow while retaining that implementation
as the behavioral baseline. Nine owner-run experiments explored LangGraph
state, reducers, routing, cycles, recursion and streaming.

## Decision

- Use `StateGraph` with explicit `TypedDict` state schemas and partial mapping
  updates. Keys without reducers use the latest update; nodes leave unrelated
  keys untouched. An unchanged input dictionary is not evidence of deep-copy
  isolation or immutability.
- Use reducers only where accumulation is intended. List concatenation and
  integer addition preserve contributions across nodes. `add_messages` uses
  message IDs to replace matching messages in place or append new messages.
- Keep message identity separate from tool-call identity. Message IDs govern
  reducer replacement. An assistant tool-call ID associates a `ToolMessage`
  response through `tool_call_id`; the simulated examples do not execute tools.
- Route the model-directed graph from structured `QuestionAnalysis`. Evidence
  requirements take precedence over calculation intent. Research planning is
  invoked only for the research branch, reuses AION's planning chain and
  evidence-consistency helper, and reports parse or consistency failures.
- Inject classification and planning chains when building the graph. The
  default builder composes the existing model factory and chains; fake chains
  make graph behavior deterministic in tests.
- Bound cyclic retrieval with a positive application iteration budget and
  expose LangGraph's independent recursion limit through invocation config.
  Reaching the evidence target on the final allowed retrieval completes
  successfully. Either count limit is independent of wall-clock or token
  limits.
- Use LangGraph `updates` and `values` streams for execution observability.
  Streamed in-memory snapshots are not durable persistence and do not provide
  automatic resumption.

## Consequences

`src/aion/graphs.py` contains the model-directed classification/planning graph,
its routing and usage accounting, and the bounded predefined-evidence graph.
The research graph expects a complete `ResearchGraphState`; callers can use
`initial_research_state(question)` to construct it with fresh mutable fields.
The educational examples retain distinct learning objectives. Experiments 24–
28 and 31 remain self-contained; experiments 29, 30 and 32 use the extracted
components where reuse is meaningful.

Missing or invalid token usage is represented as unavailable (`None`) and
marks accounting incomplete. It is not reported as a measured zero. Model-call
counts remain exact graph invocation counts. The current research graph's
calculation and direct branches are selection placeholders; neither calculates
nor generates an answer.

The existing AION-003 manual agent remains in place. Its explicit tool
validation, associated tool results, multi-call behavior and execution limits
are not replaced by these foundations.

## Limitations and deferred work

The predefined evidence pool and finding-count sufficiency check do not perform
research or assess evidence quality. The graph does not execute a research
plan, retrieve sources, invoke tools, checkpoint state, resume after failure,
run parallel branches or orchestrate multiple agents. Recursion limits and
application iteration limits do not impose timeouts. Structured model output
can be syntactically valid yet scientifically weak. The observed model
classification and planning are exploratory results, not a held-out benchmark.

AION-005 is the planned next milestone for integrating graph foundations into
AION's broader execution architecture. It is intentionally outside this ADR's
implementation scope; the complete graph-based autonomous agent remains
unimplemented.
