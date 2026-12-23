# AION research capabilities

## Public workflow

`aion.research_run.run_research(question, configuration, dependencies)` is the
primary integrated workflow. `ResearchRunConfig` specifies verification mode,
model-call and time budgets, and synthesis/verification context bounds.
`ResearchDependencies` supplies a LangChain `BaseChatModel`, an investigation
factory and optional route/direct-answer functions. The factory creates the
existing shared investigation runtime; this module does not create another
research architecture. The returned `ResearchRunResult` serializes the original
question, investigation state, synthesis outcome or evidence fallback,
verification outcomes, rendered response, limitations and resource measurements.

Modes are `none`, `deterministic` and `hybrid`. `none` preserves the
unverified workflow. `deterministic` is the default and checks applicable
procedural requirements, structural/provenance facts, numerical execution and
application-owned facts. `hybrid` adds separately invoked model assessment
within the configured small budget. The 68B live proposals were all rejected;
therefore model-based supported outcomes have not been demonstrated in that
evaluation. Decomposition remains optional.

## Component flow and state ownership

```mermaid
flowchart TD
    M[Injected model abstraction] --> I[Request interpretation and routing]
    I --> T[Action-specific research tools]
    T --> P[Production providers and source inspectors]
    P --> D[Document acquisition and bounded page/section reading]
    D --> L[Application-owned workspace and evidence ledger]
    T --> X[Application-owned execution records and numerical results]
    L --> R[Bounded iterative investigation and assessment]
    X --> R
    R --> S[Evidence-grounded synthesis]
    S --> G[Structural grounding and deterministic fallback]
    G --> V[Procedural and deterministic finding checks]
    V --> H[Optional separate semantic assessment]
    H --> F[Verification-aware presentation and resource accounting]
```

The model proposes classifications, actions, assessments, follow-up proposals,
claims and synthesis. Application code validates proposals, owns canonical
identifiers, dispatches tools, records actual results, registers evidence,
checks integrity and determines whether an invocation has an uncertain server
state. Wikipedia/MediaWiki and OpenAlex provide search/inspection paths.
Provider-native source inspection and bounded HTML/PDF extraction are available
where content can be acquired. `EvidenceLedger` and `SourceWorkspace` retain
run-scoped records; they do not certify source truth or claim support.

Plan contracts and the deterministic executor remain useful focused interfaces.
The integrated `run_research()` path uses action-specific execution and bounded
iterative investigation, then synthesizes from registered passages and completed
numerical records. Structural citation validity is distinct from semantic
support. Procedural checks concern known recorded requirements, whose inventory
may be incomplete. Deterministic finding checks establish narrow facts only;
semantic support is model-assessed only when a valid separate proposal is
accepted. Neither method is independent scientific corroboration.

If a prior model call has a structured uncertain server-execution outcome,
downstream synthesis is not invoked. The existing deterministic evidence report
preserves registered passages, completed calculations and execution limitations;
it does not claim server cancellation. Caller-wait limits and cooperative run
deadlines remain distinct and do not provide a hard return-time guarantee.

## Capability and evidence boundary

Implemented capabilities include bounded retrieval, source inspection, document
extraction, structured evidence registration, executable/action-specific
research operations, iterative follow-up, evidence-grounded synthesis,
deterministic procedural/finding checks and optional semantic assessment. The
comparative benchmark shows that implementation does not establish dependable
execution: routing and requirement extraction were incomplete in cases, dependent
calculations were missed, Q19 used an invented accuracy denominator, evidence
coverage and synthesis varied, all ten 68B semantic proposals were rejected,
and the comparative benchmark itself was incomplete. See the final report for
measured scope and denominators.
