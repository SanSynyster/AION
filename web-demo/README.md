# AION Research Studio

A static, browser-based Phase 2 walkthrough. Use Node.js 24.15 or newer for the
frontend toolchain. The application has no backend,
accounts, API keys, Ollama dependency or runtime network calls. Its fixture
contains synthetic authored source text and deterministic outputs captured by
running AION's local production retrieval, evidence registration and ordinary
research paths with test doubles. Verified AION-018 aggregate findings appear
in a separate view and are never generated from that fixture.

## Run locally

From this directory:

```bash
npm ci
npm run dev
```

Open the local URL printed by Vite. The app works without the Python research
datasets, model files or a running Ollama server.

## Validate and build

```bash
npm run typecheck
npm run lint
npm test
npm run build
npm run preview
```

The default build uses relative asset URLs, so it works from a repository
subpath. For GitHub Pages under this repository's current name:

```bash
npm run build:pages
```

For another project-site subpath, set `VITE_BASE_PATH` in the shell and run
`npm run build`; for example, `VITE_BASE_PATH=/project-name/ npm run build`.
This builds local static files only; no website deployment or release publication is performed by this command.

## Fixture provenance and schema

`src/fixtures/studio-fixture.json` is produced by:

```bash
uv run --locked python web-demo/tools/generate_fixtures.py
uv run --locked python web-demo/tools/generate_fixtures.py --check
```

The generator creates a temporary SQLite corpus from five fictional Lumen
Array records, then executes AION's `SQLiteCorpusStore`, `DenseIndexManager`,
`ProductionResearchRuntime`, retrieval handlers, registration action and
`run_research`/`ProgressiveResearchRuntime`. Dense vectors use deterministic
signed token feature hashing; the reranker reuses the offline deterministic
fixture from `examples/232_aion_017d_rerank_context_synthesis.py`. The ordinary
research classification, planner decision and synthesis adapter are scripted
test doubles. No external requests are issued. Volatile timings and random
session identifiers are excluded from the stable fixture; resource counts and
execution outcomes remain observed production result fields.

The JSON schema is represented by its `schema_version`, `corpus`, `indexes`,
`retrieval_profiles`, `ordinary_research`, optional `adaptive_replay`,
`session_replay` and `provenance` objects. Candidate ranks, scores, canonical
identities, offsets, selector dispositions and registered/admitted records are
serialized from execution objects. The `fixture_sha256` hashes canonical JSON
without that checksum field; `provenance.source_sha256` binds the generator and
relevant source examples. Use the check command to verify deterministic
regeneration.

## Views

- **Overview** — architecture and the boundary between configured optional
  paths.
- **Retrieval explorer** — lexical, dense, hybrid RRF and dense plus fixture
  reranker outputs, with candidate selection and ranking comparison.
- **Research execution** — step controls for a real production-path replay
  using scripted model decisions, plus normalized observations from existing
  adaptive and persistent-session examples.
- **Evidence & context** — canonical passage identity, rank provenance,
  selected/excluded state, registration/admission state and serialized
  character budget. Character counts are not token estimates.
- **Scientific results** — the three independently verified primary H results
  and their qualifications, separate from synthetic fixture outcomes.

## Demonstration capture plan

For a short review video, start on Overview; show the static replay disclosure;
switch dense to dense plus fixture reranker and note that scores are not
cross-profile comparable; open a passage in Evidence & Context; step through
request, retrieval, registration and synthesis admission; finish in Scientific
Results and state that the H/X campaign is only partially scientifically
valid. Use screenshots from the local build only. Label every fixture trace as
synthetic execution replay and do not narrate test-double output as a live
model result.


For the public project site, the Pages workflow builds under the repository-name path (`/AION/`). It is manually dispatched and is not deployed by this source snapshot.
