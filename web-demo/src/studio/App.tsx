import { useMemo, useState } from "react";
import { fixture, navigation, type View } from "./types";

const profileNotes: Record<string, string> = {
  sparse: "SQLite FTS5 BM25 · native score (lower is better)",
  dense: "Dense retrieval · signed feature-hash test double · native similarity score",
  hybrid: "Reciprocal-rank fusion · fused rank score, not a probability",
  "dense-reranked":
    "Dense candidates reordered by the deterministic fixture reranker · test-double scores",
};

function Icon({ name }: { name: string }) {
  const paths: Record<string, string> = {
    grid: "M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z",
    search: "m20 20-4.5-4.5M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 0 1 15 0Z",
    route: "M4 6h6m4 0h6M7 6v12m10-12v12M4 18h6m4 0h6M10 6l4 6-4 6",
    book: "M5 4.5A2.5 2.5 0 0 1 7.5 2H20v18H7.5A2.5 2.5 0 0 1 5 17.5Zm0 0v13M5 18a2 2 0 0 1 2-2h13",
    chart: "M4 19V5m0 14h16M8 15l3-4 3 2 5-7",
  };
  return (
    <svg
      aria-hidden="true"
      className="icon"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d={paths[name] ?? paths.grid} />
    </svg>
  );
}

function Header({ view, setView }: { view: View; setView: (view: View) => void }) {
  return (
    <header className="topbar">
      <button
        type="button"
        className="brand"
        onClick={() => setView("overview")}
        aria-label="AION Research Studio home"
      >
        <span className="brand-mark">
          <span />
          <span />
          <span />
        </span>
        <span>
          <strong>AION</strong>
          <small>RESEARCH STUDIO</small>
        </span>
      </button>
      <nav aria-label="Main navigation" className="main-nav">
        {navigation.map((item) => (
          <button
            type="button"
            key={item.id}
            aria-current={view === item.id ? "page" : undefined}
            onClick={() => setView(item.id)}
          >
            {item.label}
          </button>
        ))}
      </nav>
      <div className="static-pill">
        <span className="pulse-dot" />
        STATIC REPLAY
      </div>
    </header>
  );
}

function SectionHeading({
  eyebrow,
  title,
  description,
  right,
}: {
  eyebrow: string;
  title: string;
  description: string;
  right?: React.ReactNode;
}) {
  return (
    <div className="section-heading">
      <div>
        <p className="eyebrow">{eyebrow}</p>
        <h1>{title}</h1>
        <p className="lede">{description}</p>
      </div>
      {right}
    </div>
  );
}

function Overview({ go }: { go: (view: View) => void }) {
  const stages = [
    ["01", "Prepare", "Canonical documents, revisions and sentence chunks"],
    ["02", "Retrieve", "Configured sparse, dense, fused or reranked paths"],
    ["03", "Select", "Expand and fit evidence to a serialized context budget"],
    ["04", "Register", "Authenticate evidence identities before synthesis"],
    ["05", "Research", "Progressive planning, actions and supported synthesis"],
  ];
  return (
    <>
      <section className="hero hero-grid">
        <div className="hero-copy">
          <p className="eyebrow">
            <span className="eyebrow-line" /> PHASE 2 · INTERACTIVE WALKTHROUGH
          </p>
          <h1>
            Research, with the evidence trail <em>in view.</em>
          </h1>
          <p className="hero-lede">
            AION is a modular research engine that retrieves canonical evidence, processes it under
            explicit budgets and carries authenticated sources into a progressive investigation.
          </p>
          <div className="hero-actions">
            <button type="button" className="button-primary" onClick={() => go("retrieval")}>
              Explore retrieval <span>↗</span>
            </button>
            <button type="button" className="button-text" onClick={() => go("research")}>
              Follow a research run <span>→</span>
            </button>
          </div>
          <div className="hero-note">
            <span className="status-dot" /> No backend, model or account required
          </div>
        </div>
        <div className="hero-diagram" role="img" aria-label="AION research workflow diagram">
          <div className="diagram-top">
            <span className="mini-label">EVIDENCE WORKFLOW</span>
            <span className="diagram-id">AION / 02</span>
          </div>
          <div className="diagram-question">
            <span className="small-icon">⌕</span>
            <div>
              <small>RESEARCH REQUEST</small>
              <strong>What does the evidence say?</strong>
            </div>
            <span className="flow-arrow">↘</span>
          </div>
          <div className="diagram-retrieval">
            <div className="diagram-node node-accent">
              <b>01</b>
              <strong>Retrieval</strong>
              <small>configured path</small>
            </div>
            <div className="node-options">
              <span>LEXICAL</span>
              <span>DENSE</span>
              <span>HYBRID</span>
              <span>RERANK*</span>
            </div>
          </div>
          <div className="diagram-link">
            ↓ <span>candidates → context selection</span>
          </div>
          <div className="diagram-evidence">
            <div className="evidence-glyph">▤</div>
            <div>
              <small>AUTHENTICATED EVIDENCE</small>
              <strong>canonical identity · provenance</strong>
            </div>
            <span className="evidence-count">E · 02</span>
          </div>
          <div className="diagram-link">
            ↓ <span>registered evidence only</span>
          </div>
          <div className="diagram-synthesis">
            <span className="synthesis-orb">✳</span>
            <div>
              <small>PROGRESSIVE RESEARCH</small>
              <strong>admit · synthesize · verify</strong>
            </div>
            <span className="terminal-badge">bounded</span>
          </div>
          <div className="diagram-foot">* Reranking is optional and profile dependent.</div>
        </div>
      </section>
      <div className="notice-band">
        <span className="notice-icon">i</span>
        <p>
          <strong>Static demonstration replay.</strong> The interactions below use synthetic
          authored sources and captured outputs from AION production paths with deterministic test
          doubles. They are not live model runs or benchmark results.
        </p>
        <button type="button" onClick={() => go("results")}>
          See verified findings <span>→</span>
        </button>
      </div>
      <section className="flow-section">
        <div className="split-heading">
          <div>
            <p className="eyebrow">SYSTEM IN ONE VIEW</p>
            <h2>Capabilities connect when the configured workflow calls for them.</h2>
          </div>
          <p>
            Retrieval profiles, adaptive correction and synthesis are distinct paths. A request does
            not automatically invoke every mechanism.
          </p>
        </div>
        <div className="flow-cards">
          {stages.map(([n, title, text], i) => (
            <div className="flow-card" key={n}>
              <span className="flow-number">{n}</span>
              <h3>{title}</h3>
              <p>{text}</p>
              {i < stages.length - 1 && <span className="flow-card-arrow">→</span>}
            </div>
          ))}
        </div>
      </section>
      <section className="explore-band">
        <div>
          <p className="eyebrow">TAKE A CLOSER LOOK</p>
          <h2>From candidate ranking to model-visible context.</h2>
        </div>
        <div className="explore-links">
          <button type="button" onClick={() => go("retrieval")}>
            <span className="explore-icon">
              <Icon name="search" />
            </span>
            <span>
              <strong>Compare retrieval profiles</strong>
              <small>Inspect candidates, ranks and selection</small>
            </span>
            <b>↗</b>
          </button>
          <button type="button" onClick={() => go("evidence")}>
            <span className="explore-icon">
              <Icon name="book" />
            </span>
            <span>
              <strong>Trace an evidence record</strong>
              <small>Follow identity, registration and admission</small>
            </span>
            <b>↗</b>
          </button>
        </div>
      </section>
    </>
  );
}

function RetrievalExplorer({ openEvidence }: { openEvidence: (id: string) => void }) {
  const profiles = fixture.retrieval_profiles;
  const [profileId, setProfileId] = useState("dense");
  const profile = profiles.find((p) => p.id === profileId) ?? profiles[0];
  const dense = profiles.find((p) => p.id === "dense") ?? profiles[0];
  const reranked = profiles.find((p) => p.id === "dense-reranked") ?? profiles[0];
  const [compare, setCompare] = useState(true);
  const candidates = profile.candidates;
  const maxScore = Math.max(
    ...candidates.map((c) => Math.abs(c.reranker_score ?? c.score)),
    0.0001,
  );
  return (
    <>
      <SectionHeading
        eyebrow="RETRIEVAL EXPLORER · SYNTHETIC EXECUTION REPLAY"
        title="Same question. Different retrieval paths."
        description="Inspect the actual result objects produced by AION's configured retrieval runtime over five fictional documents. Scores belong to their own retrieval path; they are not probabilities and are not cross-profile comparable."
        right={
          <div className="fixture-tag">
            <span className="pulse-dot" /> FIXTURE F-01
          </div>
        }
      />
      <div className="synthetic-strip">
        <span>TEST DOUBLE</span> Dense vectors use deterministic signed feature hashing. The
        reranker is a deterministic fixture adapter, not Qwen. Lexical retrieval uses the actual
        SQLite FTS5 path.
      </div>
      <div className="question-panel">
        <div className="question-label">
          <span className="tiny-square" /> QUESTION
        </div>
        <p>{fixture.question}</p>
        <div className="question-meta">
          <span>5 synthetic source records</span>
          <span>·</span>
          <span>{fixture.corpus.chunk_count} canonical chunks</span>
        </div>
      </div>
      <div className="profile-row" role="tablist" aria-label="Retrieval profile">
        {profiles.map((p) => (
          <button
            type="button"
            key={p.id}
            role="tab"
            aria-selected={profileId === p.id}
            onClick={() => setProfileId(p.id)}
          >
            <span className="profile-dot" />
            {p.label}
            {p.id === "dense-reranked" && <small>DOUBLE</small>}
          </button>
        ))}
      </div>
      <div className="profile-detail">
        <div>
          <span className="mini-label">ACTIVE PATH</span>
          <h2>{profile.label}</h2>
          <p>{profileNotes[profile.id]}</p>
        </div>
        <div className="profile-stats">
          <div>
            <strong>{profile.candidate_count}</strong>
            <span>candidate passages</span>
          </div>
          <div>
            <strong>{profile.selected_context_spans.length}</strong>
            <span>selected spans</span>
          </div>
          <div>
            <strong>{profile.context_serialized_characters}</strong>
            <span>serialized characters</span>
          </div>
        </div>
      </div>
      <div className="resource-strip">
        <span>FIXTURE RESOURCES</span>
        <b>{profile.resource_counts.backend_retrieval_operations ?? "—"}</b> backend ops
        <b>{profile.resource_counts.query_embedding_operations ?? "—"}</b> query embeddings
        {profile.resource_counts.observed_reranking_pairs != null && (
          <>
            <b>{profile.resource_counts.observed_reranking_pairs}</b> reranking pairs
          </>
        )}
      </div>
      <div className="explorer-toolbar">
        <div>
          <h3>Candidate ordering</h3>
          <p>
            Rank reflects this path's ordering. Selection follows the configured context budget.
          </p>
        </div>
        <button
          type="button"
          className={`toggle-button ${compare ? "on" : ""}`}
          aria-pressed={compare}
          onClick={() => setCompare(!compare)}
        >
          <span className="toggle-track">
            <span />
          </span>{" "}
          Compare dense / reranked
        </button>
      </div>
      {compare && (
        <div className="compare-card">
          <div className="compare-header">
            <div>
              <span className="mini-label">ORDERING COMPARISON</span>
              <h3>Original dense candidates → fixture reranker</h3>
            </div>
            <span className="double-chip">DETERMINISTIC TEST DOUBLE</span>
          </div>
          <div className="compare-columns">
            {[
              [dense, "Dense candidates"],
              [reranked, "Reranked order"],
            ].map(([p, label]) => (
              <div className="rank-column" key={label as string}>
                <h4>{label as string}</h4>
                {(p as typeof dense).candidates.slice(0, 5).map((candidate) => (
                  <button
                    type="button"
                    className="rank-row"
                    key={candidate.identity}
                    onClick={() => openEvidence(candidate.identity)}
                  >
                    <span className="rank-num">
                      {(candidate as (typeof dense.candidates)[number]).final_rank}
                    </span>
                    <span className="rank-title">
                      {candidate.source_title}
                      <small>{candidate.identity.slice(0, 17)}…</small>
                    </span>
                    <span className="rank-change">
                      {candidate.selection_status === "selected" ? "IN CONTEXT" : "OUT"}
                    </span>
                  </button>
                ))}
              </div>
            ))}
          </div>
          <p className="compare-footnote">
            Only candidate order is compared here. Dense similarity, BM25 and fused RRF values use
            different score definitions.
          </p>
        </div>
      )}
      <div className="candidate-section">
        <div className="candidate-title">
          <div>
            <span className="mini-label">RESULT SET</span>
            <h3>{profile.label} candidates</h3>
          </div>
          <span className="candidate-count">
            {candidates.length} passages · sorted by{" "}
            {profile.id === "dense-reranked" ? "final rank" : "native rank"}
          </span>
        </div>
        <div className="candidate-list">
          {candidates.map((candidate) => (
            <button
              type="button"
              className={`candidate-card ${candidate.selection_status === "selected" ? "is-selected" : ""}`}
              key={candidate.identity}
              onClick={() => openEvidence(candidate.identity)}
            >
              <span className="candidate-rank">
                {candidate.final_rank ?? candidate.rank}
                <small>RANK</small>
              </span>
              <div className="candidate-main">
                <div className="candidate-meta">
                  <strong>{candidate.source_title}</strong>
                  <span>{candidate.selection_status === "selected" ? "SELECTED" : "EXCLUDED"}</span>
                </div>
                <p>{candidate.text}</p>
                <div className="selection-reason">
                  {candidate.selection_status === "selected" ? "SELECTED" : "EXCLUDED"} ·{" "}
                  {candidate.selection_reason}
                </div>
                <div className="candidate-foot">
                  <code>{candidate.identity.slice(0, 24)}…</code>
                  <span>
                    {candidate.section_id} · {candidate.start_offset}–{candidate.end_offset}
                  </span>
                </div>
              </div>
              <div className="score-cell">
                <strong>{(candidate.reranker_score ?? candidate.score).toFixed(3)}</strong>
                <span>{candidate.reranker_score_type ?? candidate.score_type}</span>
                <div className="score-bar">
                  <span
                    style={{
                      width: `${Math.max(6, (Math.abs(candidate.reranker_score ?? candidate.score) / maxScore) * 100)}%`,
                    }}
                  />
                </div>
                <span className="score-view">VIEW EVIDENCE ↗</span>
              </div>
            </button>
          ))}
        </div>
      </div>
      <div className="accounting-note">
        <span className="notice-icon">i</span>
        <p>
          <strong>Score reading:</strong> BM25, cosine-equivalent fixture similarity and RRF scores
          have different meanings. The bar length is only a within-view visual aid. It does not
          normalize or compare one profile against another.
        </p>
      </div>
    </>
  );
}

function ResearchExecution({ openEvidence }: { openEvidence: (id: string) => void }) {
  const run = fixture.ordinary_research;
  const [step, setStep] = useState(0);
  const steps = [
    { title: "Request", source: "run_research input", text: run.question, kind: "input" },
    {
      title: "Classification",
      source: "scripted QuestionAnalysis test double",
      text: `${run.classification.topic} · ${run.classification.intent} · ${run.classification.complexity}`,
      kind: "scripted",
    },
    {
      title: "Planner decision",
      source: "scripted ProgressiveDecision test double",
      text: `${run.decision.action} using ${run.decision.profile} profile`,
      kind: "scripted",
    },
    ...run.actual_action_steps.map((action) => ({
      title: action.action === "retrieve_corpus" ? "Local retrieval" : "Evidence registration",
      source: "actual production action result",
      text: `${action.status} · ${Object.entries(action.resources)
        .filter(([, value]) => value !== null)
        .map(([key, value]) => `${key.replaceAll("_", " ")}: ${value}`)
        .join(" · ")}`,
      kind: action.status,
    })),
    {
      title: "Synthesis admission",
      source: "production context admission",
      text: `${run.admitted_evidence_ids.length} evidence records admitted · ${run.serialized_context_characters} serialized characters`,
      kind: "admitted",
    },
    {
      title: "Synthesis input",
      source: "actual serialized prompt captured at scripted adapter",
      text: run.actual_serialized_model_input,
      kind: "prompt",
    },
    {
      title: "Terminal result",
      source: "scripted synthesis test double + production result object",
      text: `${run.synthesis_status} · ${run.terminal_response_type} · verification: ${run.verification_status}`,
      kind: "terminal",
    },
  ];
  const active = steps[step];
  return (
    <>
      <SectionHeading
        eyebrow="RESEARCH EXECUTION · PRODUCTION-PATH FIXTURE"
        title="Watch a bounded investigation unfold."
        description="This replay executes AION's ordinary run_research and ProgressiveResearchRuntime with real local retrieval, registration and synthesis-admission code. The classifier, planner choice and answer adapter are deterministic scripted doubles."
        right={
          <button type="button" className="button-outline" onClick={() => setStep(0)}>
            ↺ Reset replay
          </button>
        }
      />
      <div className="synthetic-strip">
        <span>FIXTURE DECISION</span> The lexical action shown below was supplied by a scripted test
        double. It is not a live autonomous model decision.
      </div>
      <div className="research-layout">
        <aside className="run-sidebar">
          <div className="run-label">
            <span className="live-indicator" /> REPLAY F-01 <span>ORDINARY PATH</span>
          </div>
          <div className="run-question">“{run.question}”</div>
          <div className="run-capabilities">
            <span className="mini-label">CONFIGURED OPPORTUNITY</span>
            {run.available_capabilities.profiles.map((profile) => (
              <div className="capability-row" key={profile.profile}>
                <span className="cap-status">●</span>
                <strong>{profile.profile}</strong>
                <small>{profile.status.replaceAll("_", " ")}</small>
              </div>
            ))}
          </div>
          <div className="run-sidebar-note">
            External capability providers are disabled for this fixture.
          </div>
        </aside>
        <div className="run-main">
          <div className="timeline-head">
            <div>
              <span className="mini-label">EXECUTION TRACE</span>
              <h2>Production workflow replay</h2>
            </div>
            <span className="trace-status">
              <span /> {run.phase_execution_status}
            </span>
          </div>
          <fieldset className="stepper" aria-label="Replay step controls">
            <button
              type="button"
              aria-label="Previous step"
              disabled={step === 0}
              onClick={() => setStep((value) => Math.max(0, value - 1))}
            >
              ←
            </button>
            <div className="step-progress">
              <div className="step-line">
                <span style={{ width: `${(step / (steps.length - 1)) * 100}%` }} />
              </div>
              <div className="step-indices">
                {steps.map((item, i) => (
                  <button
                    type="button"
                    aria-label={`Step ${i + 1}: ${item.title}`}
                    aria-current={step === i ? "step" : undefined}
                    key={item.title}
                    onClick={() => setStep(i)}
                  >
                    <span>{String(i + 1).padStart(2, "0")}</span>
                  </button>
                ))}
              </div>
            </div>
            <button
              type="button"
              aria-label="Next step"
              disabled={step === steps.length - 1}
              onClick={() => setStep((value) => Math.min(steps.length - 1, value + 1))}
            >
              →
            </button>
          </fieldset>
          <div className="trace-card">
            <div className="trace-card-top">
              <span className="trace-step">STEP {String(step + 1).padStart(2, "0")}</span>
              <span className={`trace-kind kind-${active.kind}`}>{active.source}</span>
            </div>
            <h3>{active.title}</h3>
            <p className={active.kind === "prompt" ? "prompt-view" : "trace-copy"}>{active.text}</p>
            {active.title === "Evidence registration" && (
              <div className="trace-evidence-links">
                {run.registered_evidence.map((record) => (
                  <button
                    type="button"
                    key={record.evidence_id}
                    onClick={() => openEvidence(record.evidence_id)}
                  >
                    {record.source_id} · {record.evidence_id.slice(0, 15)}… ↗
                  </button>
                ))}
              </div>
            )}
            {active.title === "Synthesis admission" && (
              <div className="admitted-list">
                {run.registered_evidence
                  .filter((item) => run.admitted_evidence_ids.includes(item.evidence_id))
                  .map((item) => (
                    <button
                      type="button"
                      onClick={() => openEvidence(item.evidence_id)}
                      key={item.evidence_id}
                    >
                      <span className="alias-chip">E</span>
                      {item.source_id}
                      <span>admitted + supplied ↗</span>
                    </button>
                  ))}
              </div>
            )}
            {active.title === "Terminal result" && (
              <div className="answer-box">
                <span className="mini-label">SCRIPTED RESPONSE OBSERVED BY ADAPTER</span>
                <p>{run.synthetic_response}</p>
              </div>
            )}
          </div>
          <div className="trace-footer">
            <span>
              Step {step + 1} of {steps.length}
            </span>
            <div>
              <button
                type="button"
                disabled={step === 0}
                onClick={() => setStep((value) => value - 1)}
              >
                Previous
              </button>
              <button
                type="button"
                disabled={step === steps.length - 1}
                onClick={() => setStep((value) => value + 1)}
              >
                Next step →
              </button>
            </div>
          </div>
        </div>
      </div>
      <div className="replay-observations">
        <div>
          <span className="mini-label">OPTIONAL ADAPTIVE PATH</span>
          <h3>Bounded correction can still end unresolved.</h3>
          <p>{fixture.adaptive_replay.disclosure}</p>
          <code>{JSON.stringify(fixture.adaptive_replay.observed_summary)}</code>
        </div>
        <div>
          <span className="mini-label">PERSISTENT SESSION EXAMPLE</span>
          <h3>Completed operation reuse has a boundary.</h3>
          <p>{fixture.session_replay.disclosure}</p>
          <code>{JSON.stringify(fixture.session_replay.observed_summary)}</code>
        </div>
      </div>
    </>
  );
}

function EvidenceExplorer({
  selectedIdentity,
  setSelectedIdentity,
}: {
  selectedIdentity: string | null;
  setSelectedIdentity: (id: string) => void;
}) {
  const [profileId, setProfileId] = useState("dense");
  const profile =
    fixture.retrieval_profiles.find((item) => item.id === profileId) ??
    fixture.retrieval_profiles[0];
  const linkedRegisteredEvidence = fixture.ordinary_research.registered_evidence.find(
    (item) => item.evidence_id === selectedIdentity,
  );
  const linkedProfileEvidence = profile.evidence.find(
    (item) => item.evidence_id === selectedIdentity,
  );
  const linkedSource = linkedRegisteredEvidence ?? linkedProfileEvidence;
  const selected =
    profile.candidates.find((item) => item.identity === selectedIdentity) ??
    profile.candidates.find((item) => {
      const overlapsLinkedCanonicalSpan =
        linkedSource &&
        linkedSource.source_id === item.source_id &&
        linkedSource.section_id === item.section_id &&
        item.start_offset < linkedSource.end_offset &&
        item.end_offset > linkedSource.start_offset;
      return Boolean(overlapsLinkedCanonicalSpan);
    }) ??
    profile.candidates.find((item) => item.selection_status === "selected") ??
    profile.candidates[0];
  const evidence = profile.evidence.find(
    (item) =>
      item.source_id === selected.source_id &&
      item.section_id === selected.section_id &&
      item.start_offset === selected.start_offset &&
      item.end_offset === selected.end_offset,
  );
  const registeredEvidence =
    linkedRegisteredEvidence ??
    fixture.ordinary_research.registered_evidence.find(
      (item) =>
        item.source_id === selected.source_id &&
        item.section_id === selected.section_id &&
        selected.start_offset < item.end_offset &&
        selected.end_offset > item.start_offset,
    );
  return (
    <>
      <SectionHeading
        eyebrow="EVIDENCE & CONTEXT · SYNTHETIC RECORDS"
        title="Evidence has a lifecycle, not just a rank."
        description="Inspect the canonical passage, retrieval provenance, selection decision, registration and synthesis admission. Each state is shown from the corresponding fixture record."
      />
      <div className="evidence-controls">
        <label htmlFor="evidence-profile">Fixture profile</label>
        <select
          id="evidence-profile"
          value={profileId}
          onChange={(event) => setProfileId(event.target.value)}
        >
          {fixture.retrieval_profiles.map((item) => (
            <option key={item.id} value={item.id}>
              {item.label}
            </option>
          ))}
        </select>
        <span className="evidence-hint">Choose a passage from the list to inspect its record.</span>
      </div>
      <div className="evidence-layout">
        <div className="evidence-list-panel">
          <div className="panel-head">
            <span className="mini-label">CANDIDATE PASSAGES</span>
            <span>{profile.candidates.length} records</span>
          </div>
          {profile.candidates.map((candidate) => (
            <button
              type="button"
              key={candidate.identity}
              className={`evidence-list-item ${candidate.identity === selected.identity ? "active" : ""}`}
              onClick={() => setSelectedIdentity(candidate.identity)}
            >
              <span className="evidence-list-rank">{candidate.final_rank ?? candidate.rank}</span>
              <span>
                <strong>{candidate.source_title}</strong>
                <small>{candidate.identity.slice(0, 20)}…</small>
              </span>
              <span className={`state-mark ${candidate.selection_status}`}>
                {candidate.selection_status === "selected" ? "SELECTED" : "EXCLUDED"}
              </span>
            </button>
          ))}
        </div>
        <div className="evidence-record">
          <div className="record-title">
            <div>
              <span className="mini-label">CANONICAL PASSAGE RECORD</span>
              <h2>{selected.source_title}</h2>
            </div>
            <span className={`state-pill ${selected.selection_status}`}>
              {selected.selection_status}
            </span>
          </div>
          <div className="record-passage">
            <span>PASSAGE TEXT</span>
            <blockquote>{selected.text}</blockquote>
          </div>
          <div className="record-fields">
            <Field label="Canonical chunk" value={selected.identity} />
            <Field label="Source identity" value={selected.source_id} />
            <Field
              label="Document / revision"
              value={`${selected.document_id} / ${selected.revision_id}`}
            />
            <Field
              label="Section / offsets"
              value={`${selected.section_id} · ${selected.start_offset}–${selected.end_offset}`}
            />
          </div>
          <div className="record-provenance">
            <h3>Retrieval provenance</h3>
            <div className="provenance-grid">
              <Field label="Profile" value={profile.label} />
              <Field label="Candidate rank" value={`${selected.rank}`} />
              <Field label="Final rank" value={`${selected.final_rank ?? selected.rank}`} />
              <Field
                label="Score definition"
                value={selected.reranker_score_type ?? selected.score_type}
              />
              <Field label="Index identity" value={profile.index_identity} />
              <Field
                label="Embedding space"
                value={profile.embedding_space_identity ?? "not used on lexical-only path"}
              />
            </div>
          </div>
          <div className="lifecycle">
            <h3>Evidence lifecycle</h3>
            <div className="lifecycle-steps">
              <Lifecycle label="Retrieved" status="Recorded" active />
              <Lifecycle
                label="Selected"
                status={
                  selected.selection_status === "selected" ? "In context" : "Excluded by selector"
                }
                active={selected.selection_status === "selected"}
              />
              <Lifecycle
                label="Registered"
                status={
                  evidence
                    ? "Yes · registered evidence record"
                    : registeredEvidence
                      ? "Yes · ordinary run"
                      : "No"
                }
                active={Boolean(evidence || registeredEvidence)}
              />
              <Lifecycle
                label="Admitted"
                status={
                  registeredEvidence &&
                  fixture.ordinary_research.admitted_evidence_ids.includes(
                    registeredEvidence.evidence_id,
                  )
                    ? `Supplied to scripted synthesis adapter · ${registeredEvidence.evidence_alias ?? "alias recorded in prompt"}`
                    : "Not shown as supplied"
                }
                active={Boolean(
                  registeredEvidence &&
                    fixture.ordinary_research.admitted_evidence_ids.includes(
                      registeredEvidence.evidence_id,
                    ),
                )}
              />
            </div>
            <p className="lifecycle-note">
              Registration authenticates a record; it does not itself mean the record was selected,
              admitted to synthesis or entailed a claim.
            </p>
          </div>
          <div className="context-budget">
            <div>
              <span className="mini-label">SERIALIZED CONTEXT ACCOUNTING</span>
              <strong>
                {profile.context_serialized_characters.toLocaleString()}{" "}
                <small>/ {profile.context_budget_characters.toLocaleString()} characters</small>
              </strong>
            </div>
            <div
              className="budget-track"
              role="img"
              aria-label={`${profile.context_serialized_characters} of ${profile.context_budget_characters} serialized characters`}
            >
              <span
                style={{
                  width: `${Math.min(100, (profile.context_serialized_characters / profile.context_budget_characters) * 100)}%`,
                }}
              />
            </div>
            <p>
              Character accounting from production context serialization. This is not a token
              estimate.
            </p>
          </div>
        </div>
      </div>
    </>
  );
}

function Field({ label, value }: { label: string; value: string }) {
  return (
    <div className="field">
      <span>{label}</span>
      <code>{value}</code>
    </div>
  );
}
function Lifecycle({ label, status, active }: { label: string; status: string; active: boolean }) {
  return (
    <div className={`lifecycle-step ${active ? "complete" : ""}`}>
      <span className="life-dot">{active ? "✓" : "·"}</span>
      <div>
        <strong>{label}</strong>
        <small>{status}</small>
      </div>
    </div>
  );
}

function Results() {
  const findings = [
    {
      tag: "B · EVIDENCE RECOVERY",
      title: "Reranked vs dense",
      value: "+7.08",
      unit: "pp complete support",
      n: "n = 240",
      ci: "+2.08 to +12.08",
      p: ".0467",
      tone: "positive",
      note: "R4 − R2 · complete evidence in final packet",
    },
    {
      tag: "D · ANSWER GENERATION",
      title: "Reranked vs dense",
      value: "+8.83",
      unit: "token F1 points",
      n: "n = 240",
      ci: "+3.99 to +13.78",
      p: ".0021",
      tone: "positive",
      note: "D4 − D3 · executed-prompt and unknown-reference qualifications apply",
    },
    {
      tag: "C · STRATEGY SELECTION",
      title: "Autonomous vs fixed dense",
      value: "−42.50",
      unit: "pp complete handoff support",
      n: "n = 80",
      ci: "−53.75 to −31.25",
      p: ".00006",
      tone: "negative",
      note: "A4 − A1 · admitted complete-support counts 14/80 vs 48/80",
    },
  ];
  return (
    <>
      <SectionHeading
        eyebrow="SCIENTIFIC RESULTS · VERIFIED AGGREGATES"
        title="Measured findings, separate from the demo."
        description="These values come from the corrected, independently checked AION-018 analysis. They are empirical aggregate results—not outputs from the synthetic replay above."
        right={
          <span className="verified-tag">
            <span>✓</span> VERIFIED ANALYSIS
          </span>
        }
      />
      <div className="results-disclosure">
        <span className="verified-seal">✓</span>
        <p>
          <strong>Scientific record:</strong> completed H/X campaign captures were analyzed under
          the frozen endpoints, but the campaign is only partially scientifically valid. Individual
          outcome data and evaluator exports are not included in this frontend.
        </p>
      </div>
      <div className="finding-grid">
        {findings.map((item) => (
          <article key={item.tag} className={`finding-card ${item.tone}`}>
            <div className="finding-top">
              <span>{item.tag}</span>
              <span className="finding-n">{item.n}</span>
            </div>
            <h2>{item.title}</h2>
            <div className="finding-value">
              {item.value}
              <small>{item.unit}</small>
            </div>
            <div className="finding-stats">
              <div>
                <span>95% interval</span>
                <strong>{item.ci}</strong>
              </div>
              <div>
                <span>Holm-adjusted p</span>
                <strong>{item.p}</strong>
              </div>
            </div>
            <p className="finding-note">{item.note}</p>
          </article>
        ))}
      </div>
      <section className="results-interpretation">
        <div>
          <p className="eyebrow">WHAT THE RESULTS DO — AND DO NOT — SAY</p>
          <h2>Statistical gains did not clear the practical-value bar.</h2>
          <p>
            Reranking improved the measured evidence-recovery and answer-F1 endpoints. Under the
            frozen practical thresholds, it did not establish practical value: the evidence-recovery
            interval's lower bound is +2.08 points against a +5-point threshold, and incremental
            latency was 28.72 seconds per question against a five-second limit.
          </p>
        </div>
        <div className="latency-card">
          <span className="mini-label">MEASURED RERANKING COST</span>
          <strong>
            28.72<span>s</span>
          </strong>
          <div className="latency-breakdown">
            <span>19.62s model loading</span>
            <span>9.10s remaining by subtraction</span>
          </div>
          <div className="limit-line">
            <span>5s practical limit</span>
            <i />
          </div>
          <small>The 9.10-second remainder is not a measured optimized deployment.</small>
        </div>
      </section>
      <section className="result-caveats">
        <h2>Limits and invalid comparisons</h2>
        <div className="caveat-grid">
          <div>
            <strong>Autonomous strategy</strong>
            <p>
              General superiority was not established. A4−A1 shows lower complete admitted support;
              A4−A3 is invalid because a wrapper defect impaired the deterministic comparator.
            </p>
          </div>
          <div>
            <strong>Authored X cases</strong>
            <p>
              Comparative X policy-quality findings are invalid due to execution defects. The cases
              remain descriptive challenge material, not population-generalizable evidence.
            </p>
          </div>
          <div>
            <strong>Closed book</strong>
            <p>
              D1 was unresolved on all 240 questions. This is complete abstention under the executed
              contract, not proof that the model lacks factual knowledge or that retrieval improves
              its pretrained knowledge.
            </p>
          </div>
          <div>
            <strong>Protocol coverage</strong>
            <p>
              Both NFCorpus primary contrasts are unavailable. The complete six-contrast protocol
              remains unfinished; no replacement dataset was used.
            </p>
          </div>
        </div>
        <div className="prompt-qualification">
          <span>QUALIFICATION</span>
          <p>
            D4−D3 used a common executed prompt that differed from the approved prompt. The result
            applies to that executed configuration. Unknown-reference sensitivity bounds are: effect
            envelope +8.42 to +9.25 points, bootstrap interval envelope +3.54 to +14.22, raw p upper
            bound .00154 and six-family adjusted upper bound .0077. D4 improves token F1 but does
            not meet the practical-value criteria.
          </p>
        </div>
      </section>
      <div className="results-footer">
        <span>Source: corrected AION-018E / AION-018F-V closure records</span>
        <span>No per-question evaluation data included</span>
      </div>
    </>
  );
}

export default function App() {
  const [view, setView] = useState<View>("overview");
  const [evidenceId, setEvidenceId] = useState<string | null>(null);
  const openEvidence = (identity: string) => {
    setEvidenceId(identity);
    setView("evidence");
  };
  const selectedLabel = useMemo(
    () => navigation.find((item) => item.id === view)?.label ?? "Overview",
    [view],
  );
  return (
    <div className="app-shell">
      <Header view={view} setView={setView} />
      <div className="page-wrap">
        <div className="breadcrumb">
          <span>STUDIO</span>
          <b>/</b>
          {selectedLabel.toUpperCase()}
          <span className="breadcrumb-right">AION PHASE 2 · LOCAL STATIC BUILD</span>
        </div>
        <main id="main-content">
          {view === "overview" && <Overview go={setView} />}
          {view === "retrieval" && <RetrievalExplorer openEvidence={openEvidence} />}
          {view === "research" && <ResearchExecution openEvidence={openEvidence} />}
          {view === "evidence" && (
            <EvidenceExplorer selectedIdentity={evidenceId} setSelectedIdentity={setEvidenceId} />
          )}
          {view === "results" && <Results />}
        </main>
      </div>
      <footer className="site-footer">
        <div>
          <span className="brand-mark small">
            <span />
            <span />
            <span />
          </span>
          <span>AION · RESEARCH STUDIO</span>
        </div>
        <p>
          Synthetic fixture replay and independently verified aggregate findings are separate by
          design.
        </p>
        <a className="site-license" href={`${import.meta.env.BASE_URL}LICENSE`}>
          Apache-2.0 · License
        </a>
      </footer>
    </div>
  );
}
