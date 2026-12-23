# Persistent research sessions

## Production architecture

The persistent interface composes AION's existing research capabilities. It
does not introduce another research engine.

```mermaid
flowchart LR
    App[Application] --> SM[ResearchSessionManager]
    SM --> G[Persistent research graph]
    G --> RR[Existing research orchestration]
    RR --> PE[ResearchPlanExecutor]
    RR --> IR[Iterative investigation runtime]
    PE --> PR[ProductionResearchRuntime handlers]
    IR --> PR
    PR --> SW[SourceWorkspace]
    PR --> EL[EvidenceLedger]
    G --> CP[(LangGraph checkpoint SQLite)]
    PR --> OS[(Operation-attempt SQLite)]
    G --> RS[Versioned ResearchSession JSON]
    SM --> View[Derived summary and history]
    Studio[LangGraph Studio] --> G
```

`ResearchSession` is the authoritative application-state contract. Its
versioned JSON payload contains the original question, lifecycle, configuration
and policy values, typed research interpretation and requirements, source and
evidence snapshots, investigation continuation and histories, numerical and
step-execution records, decisions, synthesis, verification and rendered result
where those stages have been reached. A field for a later stage may remain
absent in an earlier session.

The persistent research graph validates this payload at stage boundaries and
replaces it with a complete updated snapshot. The graph delegates substantive
work to the same orchestration used by `run_research()`: direct responses,
interpretation/routing, progressive actions, iterative assessment,
`ResearchPlanExecutor`, `ProductionResearchRuntime`, synthesis and
verification. The iterative runtime owns investigation methodology and
continuation state; it is not copied into a second persistent implementation.

`ProductionResearchRuntime` dispatches existing handlers and owns the live
workspace and evidence-ledger objects during a process. `SourceWorkspace`
owns canonical source registrations and inspected content; `EvidenceLedger`
owns registered passage, claim and association contracts. Their snapshots are
restored through existing public validation and integrity checks. Runtime
models, search providers, inspectors, HTTP clients, callbacks, graphs and
credentials are reconstructed from injected dependencies and never stored in
session state.

## Session manager API

The application-facing class is `aion.session_manager.ResearchSessionManager`.
Its actual public methods and contracts are:

| Method | Signature | Returns |
|---|---|---|
| `create_session` | `(question: str, *, session_id: str \| None = None, configuration: ResearchRunConfig \| None = None, interaction_policy: InteractionPolicy \| None = None, initial_progress: dict[str, object] \| None = None)` | New persisted `ResearchSession`; no research execution |
| `execute` | `(session_id: str)` | `ResearchSession`; accepts only `created` state |
| `inspect` | `(session_id: str)` | Derived immutable `ResearchSessionSummary`; no research execution |
| `list_sessions` | `()` | Tuple of derived summaries discovered using public checkpoint listing |
| `get_pending_intervention` | `(session_id: str)` | `InterventionRequest \| None` |
| `respond` | `(session_id: str, intervention_id: str, response: object)` | Updated `ResearchSession` after existing identity/schema validation |
| `resume` | `(session_id: str)` | Updated `ResearchSession` from a supported committed investigation boundary |
| `recover` | `(session_id: str)` | Updated `ResearchSession` from a supported pending completed-operation recovery |
| `get_history` | `(session_id: str)` | Tuple of checkpoint metadata dictionaries from public LangGraph history APIs |
| `get_operation_history` | `(session_id: str)` | Tuple of durable attempt dictionaries; empty if no operation store was configured |
| `close` | `()` | `None`; closes manager-owned SQLite connections |

The manager also supports `with` cleanup. Its constructor is
`ResearchSessionManager(*, checkpoint_path, dependencies_factory,
operation_path=None)`. The dependency factory is called for graph operations;
runtime ownership follows existing AION dependency rules, while the manager
owns the checkpoint and optional operation-store connections.

`session_id` is the stable AION session identity and is used as the LangGraph
`thread_id` in this implementation. It remains distinct in meaning from plan,
logical-operation, physical-attempt and checkpoint identities. Reusing an
existing ID is rejected, including for an unrelated question. No authentication
or concurrent-session guarantees are provided.

### Runnable deterministic example

This uses the existing labelled fixture dependencies in the 83B example. It
creates a real production graph session and operation store, executes the
dependent numerical plan, inspects results, then closes owned connections.

```python
import importlib
import sys
from pathlib import Path

from aion.session_manager import ResearchSessionManager

sys.path.insert(0, str(Path("examples").resolve()))
fixture = importlib.import_module("100_persistent_research_graph")
template = fixture._session(
    fixture.NUMERICAL_QUESTION, "documentation-session", "numerical"
)

with ResearchSessionManager(
    checkpoint_path="/tmp/aion-research-checkpoints.sqlite",
    operation_path="/tmp/aion-research-operations.sqlite",
    dependencies_factory=lambda: fixture.make_dependencies("numerical"),
) as sessions:
    session = sessions.create_session(
        template.original_question,
        session_id=template.session_id,
        configuration=template.configuration,
        initial_progress=template.progress,
    )
    completed = sessions.execute(session.session_id)
    summary = sessions.inspect(completed.session_id)
    assert summary.numerical_results == {"mean": 80.0, "percentage_change": 15.0}
```

To handle an intervention, read `get_pending_intervention()` and provide its
`request_id` to `respond()` with the existing structured response. For example,
the accuracy clarification response is `{"decision":"provide",
"request_id":"<pending request_id>","values":{"total_predictions":100}}`.
For an `awaiting_continuation` summary, call `resume(session_id)`; do not resend
the question. For `recoverable_operation`, call `recover(session_id)`. Ordinary
resume rejects both pending interventions and operation-recovery state.

## Persistence and restoration boundaries

LangGraph checkpoints store the graph state, whose authoritative research
payload is `session_json`, an explicitly versioned and validated JSON
representation. JSON mode preserves nested Pydantic data as JSON-compatible
values, and restoration uses `ResearchSession.from_json()` / nested
`model_validate` boundaries. No pickle fallback is enabled. Source and evidence
snapshots are restored with workspace and ledger validation; missing sources or
invalid evidence associations are rejected. Unknown token, latency, server
duration and resource values remain unknown rather than being changed to zero.

The iterative investigation has committed unit boundaries. A unit may contain
multiple model or tool operations; changes inside an uncommitted unit are not
recoverable by ordinary continuation. `resume()` proceeds only when the graph
has pending work at a committed continuation boundary. It is not time travel or
an arbitrary checkpoint selector.

Human decisions are represented in the session's intervention history and
bound to an AION intervention request identity. `respond()` delegates to the
production validator and guards stale requests. Interaction profiles are
autonomous (default), guided and approval-based. Supported boundaries include
structured essential-input clarification, configured initial proposal review,
and resource approval when an estimate/threshold is available. Hard limits are
checked before a request can authorize dispatch and cannot be overridden.
Clarification depends on supported structured missing-input metadata; general
ambiguity detection and proposal revision are not implemented. Arbitrary raw
LangGraph resume requests have not all been shown to receive the manager's
application-level validation.

The operation-attempt store is a separate SQLite database from the LangGraph
checkpoint database. It records logical identity, physical attempts, dispatch
observations and typed terminal outcomes. The demonstrated recovery boundary is
a completed outcome durably recorded before the corresponding graph/application
state update has been committed. Reuse validates session, operation
representation, planned/resolved inputs, dependency provenance and identity,
then reapplies supported state effects to the current research runtime.
Search, inspection, passage reading/evidence registration and numerical plan
steps were exercised. Incomplete, unknown and incompatible records block
ordinary redispatch. The two SQLite stores are not one atomic transaction;
failures before durable terminal outcome remain uncertain. No exactly-once
guarantee, automatic retry, model invocation recovery or production provider
reconciliation is provided.

Resource history distinguishes logical actions, physical operation attempts,
completed outcomes and reused results. A reuse does not add a physical attempt
or duplicate the original consumption. Configured investigation budgets and
cumulative counters are persisted at supported continuation boundaries.
Action-limit preservation and selected recovery cases were demonstrated, not
every resource category. Session, pending-intervention, checkpoint-history and
operation-history inspection use read APIs and do not invoke research.

## Serialization findings

Explicit JSON was adopted after native nested contracts were restored as
unvalidated dictionaries in earlier experiments. It is the authoritative
application-state boundary, and fresh-process tests restored the required
typed session, source, evidence, numerical, invocation, synthesis and
verification contracts without dispatching research.

Strict serializer evidence is mixed. 84A's isolated Studio path restored with
`LANGGRAPH_STRICT_MSGPACK=true`. 84D restored the standalone authoritative
session JSON and continued tested sessions under strict mode, but public
history inspection reported blocked native contract values, including
`ExecutableResearchPlan`, `PlanExecutionBudget`, `StepExecutionResult`,
`NumericalResultOutput`, `ResolvedReferenceUse`, `PlanExecutionEvent`,
`PercentageChangeInputs`, `MeanInputs` and `AccuracyInputs`. 84E did not broaden
the serializer policy or migrate historical checkpoints. Complete historical
checkpoint fidelity and warning-free strict restoration are not claimed.

## Studio integration

`langgraph.json` preserves `cyclic_research` and `autonomous_agent` and
registers `persistent_research` from `src/aion/studio.py`. Studio selects
explicit `AION_STUDIO_MODE` and `AION_STUDIO_DEPENDENCIES`; fixture dependencies
are only selected when demo mode is configured. The development server owns
checkpoint lifecycle. The standalone manager's checkpoint and operation stores
are not shared with Studio, and operation-attempt storage is not active in the
tested Studio configuration.

The server/API was exercised with deterministic dependencies. The hosted Studio
browser was not visually verified. For server URL and fixture instructions see
[`docs/development/langgraph-studio.md`](../development/langgraph-studio.md).

## Existing nonpersistent interface

`aion.research_run.run_research(question, configuration, dependencies)` remains
the integrated nonpersistent API. `ResearchSessionManager` invokes the
persistent graph over the same substantive routing, execution, synthesis and
verification capabilities. Existing direct callers do not need to adopt the
manager. The deterministic comparison matched direct and synthetic
evidence-backed outcomes; it did not establish a complete six-scenario
comparison, universal resumability, or improved scientific answer quality.

The consolidated evidence and limitations are indexed in the
[AION-007 milestone report](ADR-007-persistent-research-sessions.md).
