# ADR-007: Persistent research sessions and durable execution

## Status

Accepted for AION-007H-A consolidation. The decision describes the implemented
session and recovery boundaries and preserves the experimental limitations. It
does not establish universal recovery, exactly-once execution, concurrent
execution or scientific validity.

## Context

AION's integrated `run_research()` workflow already performs interpretation,
routing, direct response or bounded iterative investigation, production action
execution, source/evidence management, synthesis and verification. Applications
also need a durable way to inspect and continue research, pause for a bounded
human decision, and recover selected operation outcomes without rebuilding the
research methodology.

Experiments 78A–82E established LangGraph checkpointing, SQLite persistence,
interrupts, structured human decisions, operation attempts and conservative
recovery in bounded controls. Implementations 83A–83F integrated these concerns
with AION research contracts. Experiments 84A–84E evaluated Studio, restoration,
operation recovery, isolation and architecture comparisons. The evidence is
deterministic and bounded. Some controls remain incomplete, especially exact
cross-unit dependent numerical continuation, restart-safe no-progress threshold
two, strict historical checkpoint fidelity, provider reconciliation and a full
matched architecture comparison.

## Decision

Keep `ResearchSession` as the single authoritative application-state contract.
Persist it as versioned JSON in the `session_json` channel of the existing
persistent research graph. Use the graph's sequential stage boundaries and the
iterative investigation's committed unit boundaries to checkpoint updated
state. Keep `run_research()` and all current research components as the
substantive execution implementation.

Expose persistent application operations through the thin
`ResearchSessionManager`. It creates a session without executing research,
executes the production graph, derives inspection summaries, lists sessions
from public checkpoint APIs, returns checkpoint/operation history, validates
human responses through existing intervention mechanisms, resumes only a
committed investigation continuation, and delegates supported recovery to the
existing operation recovery path.

Keep operation attempts in the existing SQLite operation store, separate from
LangGraph checkpoint storage. Record a physical attempt before dispatch and a
typed terminal outcome when observed. Reuse a completed result only when the
session/operation identity, representation, inputs and dependency provenance
match, and only for operation categories whose application effects can be
reconstructed through existing contracts. Treat incomplete, unknown or
incompatible attempts conservatively. Do not automatically retry unresolved
operations.

Keep runtime models, providers, inspectors, HTTP clients, executors, compiled
graphs, credentials and database connections outside session JSON. Recreate
runtime dependencies through existing dependency injection. The manager owns
its configured SQLite connections and closes them through `close()` or context
management; other runtime ownership remains with the existing dependency
contracts.

Use `session_id` as the LangGraph `thread_id` in this implementation, while
retaining distinct meanings for the AION session, research plan, logical
operation, physical attempt and checkpoint identities. Keep standalone session
storage separate from Studio server-owned checkpoint persistence. The tested
Studio graph does not configure the standalone operation store.

## Alternatives considered

- **Wrap all of `run_research()` in one persistent node:** rejected because it
  would not expose meaningful research-stage or committed investigation-unit
  boundaries.
- **Build a second persistent research engine:** rejected because it would
  duplicate progressive action selection, execution, evidence and synthesis
  behavior.
- **Persist live runtime objects or use pickle fallback:** rejected because
  runtime clients are process-local and application contracts require explicit
  validation at restoration.
- **Use one database transaction for graph checkpoints and operation results:**
  not adopted. The official LangGraph SQLite saver and the existing operation
  store have separate ownership and transaction boundaries; no distributed
  transaction layer was introduced.
- **Automatically retry every incomplete attempt:** rejected because missing a
  terminal record does not prove non-execution. Unknown outcomes stay blocked
  absent an explicit supported observation.
- **Use Studio as the session manager's storage interface:** rejected because
  the development server owns its checkpoint lifecycle and does not expose the
  manager's operation-store configuration in the tested integration.

## Consequences

- Existing nonpersistent callers continue using `run_research()` unchanged.
- Applications can create, execute, inspect, discover, respond, resume and
  recover sessions through a typed application-facing service.
- Source and evidence identities, execution history, numerical dependency
  provenance, decision history, resource observations and partial progress are
  preserved at supported boundaries.
- Supported completed operation results can be reapplied after a durable
  outcome was stored but before its corresponding application-state update was
  checkpointed.
- Inspection is read-only with respect to research execution.
- Session IDs are sequential local identities, not authorization or
  multi-tenant boundaries. Concurrent execution safety is not provided.
- Checkpoint state and operation history can temporarily diverge because they
  commit separately. No atomicity or exactly-once guarantee follows.
- Failure before a durable terminal operation outcome remains uncertain.
  Model invocation recovery and production-provider reconciliation are not
  supported.
- Interaction policies expose validated clarification and applicable proposal
  or resource decisions. General ambiguity detection and proposal revision are
  not implemented.
- Hard resource limits remain binding; approval does not create allowance.
  Cumulative preservation is demonstrated for selected action/recovery controls
  but not exhaustively across all resource types.
- The authoritative session JSON restored under strict serializer tests, but
  some native values in historical checkpoint channels remain blocked/warned.
  Warning-free, lossless historical restoration is not claimed.
- The deterministic matched comparison found equivalent direct and
  evidence-backed outcomes, but did not establish a complete scenario set or
  improved research quality.

## Supported guarantees and limits

The tested guarantees are bounded to sequential local controls: distinct
session state, stable persisted identities, validated nested application state,
committed-boundary continuation, selected completed-result reuse,
intervention validation through supported application boundaries, unresolved
outcome blocking, and non-executing inspection. Search, source inspection,
passage reading/evidence registration and numerical plan steps have supported
operation-store controls. A completed numerical plan preserved mean 80 and
percentage change 15 with a dependency reference from the latter to the former.

The following are not guaranteed: arbitrary in-node crash recovery, exact
mean-to-percentage continuation across separate committed investigation units,
no-progress threshold-two behavior across restart, full historical strict-mode
fidelity, live-provider behavior, model-call recovery, provider reconciliation,
automatic retry, atomic cross-store updates, exactly-once execution, concurrent
execution, distributed persistence, cross-session caching or memory, or
scientific correctness.

See the [AION-007 milestone report](persistent-research-sessions.md)
and the [persistent-session architecture](persistent-research-sessions.md) for
the detailed experimental record and API.
