# AION Phase 2 system architecture

This guide follows the implemented interfaces in `src/aion/`. It describes
available paths, not a promise that each mechanism runs for every request.
`run_research()` is the ordinary integrated entry point. Configured retrieval,
reranking, adaptive control, semantic assessment and persistence depend on
explicit runtime configuration and available dependencies.

## System and dependency boundaries

```mermaid
flowchart LR
    APP[Application code] -->|question, config, injected dependencies| RR[aion.research_run.run_research]
    APP -->|create / execute / inspect| SM[ResearchSessionManager]
    SM --> PG[Persistent LangGraph graph]
    PG -->|uses shared research workflow| ORCH[Progressive investigation and routing]
    RR --> ORCH
    ORCH --> RT[ProductionResearchRuntime]
    RT --> ACT[Typed action handlers]
    ACT -->|optional configured retrieval| DB[(SQLiteCorpusStore)]
    DB --> LEX[SQLite FTS lexical index]
    DB --> DENSE[Dense vectors and descriptors]
    ACT -->|if external capabilities enabled| PROVIDERS[Injected or owned search / inspection providers]
    ACT --> SW[SourceWorkspace]
    SW --> EL[EvidenceLedger]
    ORCH -->|if research reaches synthesis| SYN[Synthesis admission and generation]
    EL --> SYN
    SYN --> VERIFY[Optional verification]
    SM --> CP[(LangGraph checkpoint SQLite)]
    RT --> OPS[(Optional operation-attempt SQLite)]
    RR --> OBS[Result, trace and resource observations]
    OBS --> EVAL[Separate evaluation infrastructure]
```

The ordinary path is assembled by `aion.research_run.run_research`. It accepts
an injected LangChain chat model and an investigation factory through
`ResearchDependencies`. A configured Phase 2 profile is resolved before
execution; profile dependencies include canonical corpus access and optional
embedding/reranker adapters. The `ProductionResearchRuntime` owns per-run
workspace and ledger state and typed operation handlers. Search and document
acquisition providers are separate, conditionally constructed dependencies.
They are not prerequisites for local canonical retrieval.

`ResearchSessionManager` wraps the persistent graph around the same
substantive research workflow. It does not create another retrieval or
investigation engine. Observability projections summarize existing records;
they are not an immutable event ledger and do not replace capture or provider
records.

## Canonical ingestion, chunking and retrieval

```mermaid
flowchart TD
    SRC[Local bytes or source metadata] --> ING[CanonicalIngestionService]
    ING --> SEC[Typed content sections]
    SEC --> DOC[(Canonical document and revision records)]
    DOC --> COL[Collection membership]
    DOC --> CHUNK[Versioned chunk generation]
    CHUNK --> FTS[SQLite FTS index descriptor]
    CHUNK --> EMB[Configured embedding provider]
    EMB --> VEC[(Persistent vectors with embedding-space identity)]
    VEC --> DIDX[Dense index descriptor]
    Q[Original query] -->|optional transformation / decomposition| T[Accepted query inputs]
    Q -->|no transformation| T
    FTS --> SP[Lexical retrieval]
    VEC --> DN[Dense retrieval]
    T -->|sparse configuration| SP
    T -->|dense configuration| DN
    T -->|hybrid configuration| FUSE[Hybrid rank fusion]
    SP -->|both components requested| FUSE[Hybrid rank fusion]
    DN -->|both components requested| FUSE
    SP --> POOL[Ranked candidate pool]
    DN --> POOL
    FUSE --> POOL
```

`SourceReference`, `ContentSection`, canonical document/revision contracts,
collection membership and chunk identities are defined in the retrieval
package. `CanonicalIngestionService` converts supported local content formats
into sections and calls the canonical store. A content revision is distinct
from a document identity. Chunk configuration and chunk generation are
identified, so index materialization is tied to an explicit configuration.

`SQLiteCorpusStore` provides the canonical metadata store and lexical FTS
index. `DenseIndexManager` uses an injected embedding provider to materialize
vectors and build a dense index descriptor for a named embedding space. The
implemented embedding adapters include Ollama; a user can inject another
provider conforming to the contracts. The built-in application inference
configuration uses Ollama. A hybrid request executes sparse and dense
components, then fuses their rankings; hybrid is not a separate physical
SQLite index. Retrieval mode, collection, expected index identities and
configuration identities are checked at the operation boundary.

`query_understanding`, `multi_query`, `hyde` and `decomposition` provide typed
question/requirement, alternative-query and decomposition mechanisms. Their
use is opt-in through the relevant caller or profile; AION does not transform
every query before retrieval. Accepted queries and their provenance can then
participate according to the configured retrieval request.

## Configured retrieval, context and evidence

```mermaid
flowchart LR
    PROFILE[Resolved retrieval profile] --> RET[One configured sparse / dense / hybrid operation]
    RET --> CAND[Candidate pool with canonical provenance]
    CAND -->|if configured and available| RERANK[Injected neural reranker]
    CAND -->|otherwise / no rerank| EXPAND[Canonical context expansion]
    RERANK --> EXPAND
    EXPAND --> SELECT[Budget-aware context selector]
    SELECT --> AUTH[Canonical identity, revision, offset and text checks]
    AUTH --> REGISTER[Explicit evidence registration]
    REGISTER --> LEDGER[Run-scoped EvidenceLedger]
    SELECT --> SERIAL[Configured serialized-context representation]
    LEDGER --> ADMIT[Production synthesis admission]
    SERIAL --> ADMIT
    ADMIT --> MODEL[Actual supplied synthesis request, if dispatched]
```

The profile determines whether a request uses lexical, dense or hybrid
retrieval. Candidate pooling can preserve component ranks, candidate identity
and provenance. Neural reranking is an optional provider-backed step; it is not
automatically available or run for all profiles. Canonical context expansion
and `select_context()` are separately configured. Selection records inclusion
and exclusion decisions under the selected character/serialization budget.

Retrieval candidates are not yet registered evidence. The existing production
registration action authenticates canonical source, revision, collection,
sentence identity, offsets and content before adding selected evidence to the
`EvidenceLedger`. Evidence registered in the ledger is not thereby known to be
semantically sufficient. Synthesis admission builds and serializes a bounded
model input from the registered evidence; actual admission and actual transport
delivery are distinct observations. Citation identity does not prove entailment.

## Ordinary progressive research orchestration

```mermaid
flowchart TD
    Q[Research request] --> ROUTE[Interpretation and response routing]
    ROUTE -->|direct conceptual path| DIRECT[Direct response]
    ROUTE -->|research path| CLASS[Question classification and requirements]
    CLASS --> PLAN[Progressive action proposal]
    PLAN --> CHECK[Validate against current action catalogue, state and budgets]
    CHECK -->|accepted action| DISPATCH[Typed production handler]
    DISPATCH -->|search / inspect / retrieve / calculate / register| RESULT[Observed action result]
    RESULT --> CLASSIFY[Update state, evidence and limitations]
    CLASSIFY -->|bounded continuation| PLAN
    CLASSIFY -->|terminal / limits / failure| SYN[Synthesis admission]
    SYN -->|eligible and dispatched| ANSWER[Validated research response]
    SYN -->|not eligible / failed| FALLBACK[Deterministic evidence or limitation report]
    ANSWER --> VERIFY[Optional deterministic or hybrid verification]
    FALLBACK --> OUT[Rendered result and resource observations]
    VERIFY --> OUT
    DIRECT --> OUT
```

The progressive graph offers actions based on current runtime capability and
state. The model can select among offered actions; application code validates
and dispatches the selected typed action. The bounded action and invocation
budgets stop continuation. A direct completion, a retrieval step, failed
proposal, evidence assessment and synthesis are distinct outcomes. Not every
research route retrieves, and not every registered passage is sent to a model.

`run_research()` may use deterministic procedural/finding checks, and a
separate hybrid semantic assessment is available only when configured and
budgeted. Deterministic checks establish narrow recorded or structural facts;
they do not establish broad semantic truth. Model-assisted assessment is not
independent validation. If an upstream request has uncertain server-side
execution, downstream synthesis or verification may be stopped to avoid
overlapping uncertain calls.

## Optional adaptive retrieval and correction

Adaptive retrieval is an optional configured capability. It is distinct from
ordinary retrieval selection and from the default progressive action cycle.
The `adaptive_retrieval` contracts can derive a bounded next action from
authenticated state and declared capabilities. `adaptive_execution` executes
the proposed action through injected retrieval/authentication dependencies.
The production adapter is reachable when an adaptive profile and its
prerequisites are installed.

```mermaid
flowchart TD
    IN[Adaptive request and evidence requirements] --> CAP[Resolved available / unavailable capabilities]
    CAP --> STATE[Authenticated retrieval and evidence state]
    STATE --> POLICY[Bounded next-action policy]
    POLICY -->|typed proposal| ADMIT[Validate capability, identity and child budget]
    ADMIT -->|accepted| EXEC[Existing retrieval / expansion / selection executor]
    EXEC --> AUTH[Authenticate selected canonical spans]
    AUTH --> UPDATE[Update adaptive state and resource observations]
    UPDATE -->|justified progress and budget| STATE
    UPDATE -->|no progress / unsupported / exhausted / unresolved| TERM[Typed terminal outcome]
    ADMIT -->|rejected or unavailable| TERM
```

The controller may end with insufficient evidence or an unavailable
assessment. Structural coverage is not semantic sufficiency. Corrective
retrieval is bounded by the request's capability and resource configuration;
there is no oracle route that forces a preferred strategy. An interrupted
adaptive action is not generally resumable from a mid-action checkpoint.

## Persistent session and recovery boundary

```mermaid
sequenceDiagram
    participant Client
    participant Manager as ResearchSessionManager
    participant Graph as Persistent LangGraph
    participant Run as Existing research orchestration
    participant CP as Checkpoint SQLite
    participant OP as Optional operation SQLite
    Client->>Manager: create_session / execute
    Manager->>Graph: invoke session JSON by thread identity
    Graph->>Run: run or continue a committed workflow unit
    Run->>OP: record supported operation attempts/outcomes
    Graph->>CP: checkpoint graph and validated session state
    Client->>Manager: inspect / resume / recover
    Manager->>CP: read persisted checkpoint and history
    Manager->>OP: validate matching completed outcome (recover only)
    Manager->>Graph: continue supported boundary / apply compatible outcome
```

The versioned `ResearchSession` JSON is the application state restored from a
LangGraph checkpoint. Runtime models, providers and clients are reconstructed
from injected dependencies rather than serialized. The optional durable
operation-attempt store and the checkpoint database are separate SQLite
stores. They are not one atomic transaction. `recover()` can reapply a
compatible, durably completed operation when graph state was not yet updated;
incomplete, unknown or incompatible records block ordinary redispatch.

These boundaries do not provide cross-store atomicity, exactly-once external
execution, automatic retry, model-call recovery or arbitrary interruption
recovery. Resume proceeds from supported committed workflow boundaries, not
from within every adaptive or external action. Session lifetime, model time
and active execution duration are different measures.

## Code map

| Responsibility | Main implementation |
|---|---|
| Ordinary application orchestration | `src/aion/research_run.py` |
| Progressive action cycle | `src/aion/progressive_research.py` |
| Typed production handlers and per-run state | `src/aion/production_research.py` |
| Canonical documents and ingestion | `src/aion/retrieval/documents.py`, `ingestion.py`, `storage.py` |
| Dense, hybrid and reranking | `src/aion/retrieval/dense.py`, `hybrid.py`, `reranking/` |
| Expansion and selected context | `src/aion/retrieval/context_expansion.py`, `context_selection.py` |
| Adaptive policy and execution | `src/aion/adaptive_retrieval.py`, `adaptive_execution.py` |
| Persistent graph and API | `src/aion/research_session_graph.py`, `session_manager.py` |
| Resource and evaluation contracts | `src/aion/observability/`, `src/aion/evaluation/` |
