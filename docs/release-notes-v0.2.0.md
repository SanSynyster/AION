# AION v0.2.0 — Phase 2 research engine

AION v0.2.0 expands the public v0.1.0 single-agent research
foundations with canonical document and revision handling, configured lexical,
dense and hybrid retrieval, optional neural reranking, context expansion and
budget-aware selection, typed evidence registration, progressive production
orchestration, optional adaptive retrieval, persistent sessions, and resource
and evaluation observations.

The release includes a static Research Studio with synthetic fixture replay
and a separate aggregate scientific-results view. Synthetic rankings and
responses are generated through deterministic test doubles; they are not
model-quality results. The Studio does not run live inference.

The Phase 2 H/X campaign captured all 2,016 assignments and is only partially
scientifically valid. The valid observed results are summarized in
[`phase2-scientific-findings.md`](phase2-scientific-findings.md). A4−A3 and
comparative authored-X comparisons are invalid, both NFCorpus contrasts are
unavailable, and the executed D prompt differed from the approved prompt.
The six-contrast protocol remains unfinished. Reranking did not meet the
frozen practical-value criteria. No general autonomous superiority is claimed.

No private question-level evaluation data, source corpus, raw capture,
evaluator reference, model weight, database or research output is included.
Original AION material is Apache-2.0; this does not grant rights to third-party
source content or datasets. See `THIRD_PARTY_NOTICES.md` for scope.

## Public tree continuity

The v0.2.0 source snapshot retains all 249 files from the public v0.1.0 tree. It restores the 125 public files omitted by the earlier candidate, including all 64 omitted public regression modules, their example/fixture support and the historical architecture records. No file from the v0.1.0 tree is intentionally removed. Current Phase 2 landing guides supersede six v0.1.0 entry-point documents; their original contents are preserved under `docs/history/v0.1.0/`. The public export inventory and complete locked-dependency inventory are updated for this tree.

The optional Studio example support is restored. Example 106 requires the separately declared `studio` dependency group and starts a local development server for fixture-backed API interaction. It is intentionally not a network-dependent CI check.

These notes describe the versioned v0.2.0 source snapshot. They do not represent a completed GitHub release, remote CI run, or website deployment.

## Public reranking dependencies

The optional `rerank` extra resolves Transformers 5.25.1, Sentence Transformers
5.7.0, PyTorch 2.16.0, and Hugging Face Hub 2.9.0 in this public v0.2.0
lock. The update resolves the seven known Transformers advisory records against
the prior 4.57.6 lock; see [`dependency security notes`](dependency-security-v0.2.0.md).
Historical AION-018 model identities, dependency identities, captures,
configurations, and measured findings are unchanged. The public installation
update is not the environment used to measure those historical effects.
