# Architecture

AION uses LangChain interfaces for chat models and tools and LangGraph for
conditional execution and persistent graph state. The diagrams here are
conceptual; the concrete entry points and stage contracts remain in source.

## Conditional research execution

```mermaid
flowchart TD
    Q[Question and permitted task context] --> C[Classification and routing]
    C -->|direct| D[Direct model answer]
    C -->|research| P[Plan or investigation]
    P -->|numerical task| N[Numerical operation handlers]
    P -->|evidence task, if configured| R[Search and source handlers]
    R --> W[Source workspace]
    N --> S[Synthesis when applicable]
    W --> L[Evidence ledger]
    L --> S
    D --> A[Candidate/result]
    S --> A
    A -. optional and eligible .-> V[Deterministic verification]
```

Not every question follows every path. Retrieval depends on the plan and
configured providers. Verification can be disabled, unavailable or unable to
run when an eligible candidate is absent. Evidence registration, citation
resolution and semantic support are separate observations.

## Persistent lifecycle

```mermaid
stateDiagram-v2
    [*] --> Created: create session
    Created --> Running: execute
    Running --> Suspended: typed clarification or approval needed
    Suspended --> Running: validate response / resume supported boundary
    Running --> Recoverable: durable operation outcome awaits state application
    Recoverable --> Running: validate and reuse recorded outcome
    Running --> Completed
    Running --> Failed
    Suspended --> Failed
```

The session manager stores LangGraph checkpoints in SQLite. An optional
operation-attempt store uses a separate SQLite database. Supported recovery
reuses compatible, durably recorded outcomes; the stores are not one atomic
transaction. AION does not claim exactly-once distributed execution, automatic
retry, or recovery of every provider/model invocation. Session lifetime and
active execution duration are different measurements. See
[`persistent-research-sessions.md`](architecture/persistent-research-sessions.md)
for the detailed interface and boundaries.

## Evaluation lifecycle

```mermaid
flowchart LR
    B[Versioned benchmark contract] --> I[Runtime-safe task input]
    I --> S[Explicit case / architecture / trial schedule]
    S --> X[Architecture adapter executes]
    X --> C[Durable execution capture]
    C --> E[Separate criterion evaluation]
    E --> J[Evaluation journal]
    C -->|capture exists; evaluation missing| E
    J --> M[Matched comparison with explicit denominators]
    C -->|eligible original candidate| V[Paired verification projection]
```

References and evaluator-only data remain outside runtime task inputs. The
runner can evaluate an existing compatible capture without repeating
architecture execution. A paired verification projection is derived from an
original execution and is not an independent answer. The public synthetic
fixture exercises these contracts; it is not the private historical benchmark
and does not reproduce live experimental outcomes.
