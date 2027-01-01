# Third-party notices and dependency scope

Original AION source and documentation are licensed under Apache-2.0 in
[`LICENSE`](LICENSE). The following direct packages were present in the locked
runtime/development environment. License strings are copied from installed
package metadata and are not a legal compatibility opinion.

| Package | Locked version | Metadata license |
|---|---:|---|
| langchain-core | 1.9.4 | MIT |
| langchain | 1.6.0 | MIT |
| langchain-ollama | 1.2.0 | MIT |
| langgraph | 1.3.3 | MIT |
| pydantic | 2.14.4 | MIT |
| httpx | 0.29.0 | BSD-3-Clause |
| beautifulsoup4 | 4.15.0 | MIT License |
| pypdf | 7.4.0 | BSD-3-Clause |
| langgraph-checkpoint-sqlite | 3.2.0 | MIT |
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| ollama (development) | 0.6.5 | MIT |
| pytest (development) | 9.2.0 | MIT |
| ruff (development) | 0.17.7 | MIT |

The optional `rerank` extra is not installed or bundled by this source
candidate. It declares `huggingface-hub`, `sentence-transformers`, `torch`
and `transformers`; review the license and redistribution notices supplied
by each selected distribution before using or redistributing those packages.
The static Studio dependencies are pinned in
[`web-demo/package-lock.json`](web-demo/package-lock.json); direct package
metadata reports MIT for React, React DOM, Vite and its React plugin, MIT OR
Apache-2.0 for Biome, and Apache-2.0 for TypeScript. Transitive packages keep
their own notices and licenses.

AION does not vendor dependency source trees or redistribute package archives
in this candidate. No research dataset, retrieved passage, evaluation
reference, model weights, SQLite corpus or vector index is included. The
project license does not provide rights to third-party source material or
datasets. This notice is a direct-dependency scope summary, not an exhaustive
transitive-license audit or legal determination.
