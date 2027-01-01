# Third-party content and dependency licensing

## Project license

Original AION material is licensed under Apache-2.0 as declared in the public `pyproject.toml` and the root `LICENSE`. This applies only to material the project owner has the right to license. It does not relicense dependencies, external research content, benchmark material or other third-party works. The package does not bundle dependency source trees, wheels, model weights or an environment.

## Locked dependency inventory

The public `uv.lock` contains 104 package records: AION itself plus 103 external packages. At this validation, exact-version installed distribution metadata was available for AION and 100 external packages; 96 of those external records exposed a license identifier/expression directly. Four installed external packages had no identifier in METADATA, so their exact installed wheel license files were inspected. Three locked third-party entries were not installed on this macOS/Python environment and were checked using the exact locked-version PyPI wheel metadata and license files. License labels below are source metadata or documented expressions; they are not legal conclusions about compatibility.

| Package | Locked version | Dependency role | License metadata / expression | Evidence |
|---|---:|---|---|
| `aion` | `0.1.0` | project | Apache-2.0 | Project `pyproject.toml` metadata; not a third-party dependency. |
| `aiosqlite` | `0.22.1` | transitive: runtime | MIT | Exact installed wheel license file; PyPI 0.22.1 metadata classifier. |
| `annotated-types` | `0.8.0` | transitive: runtime, dev, studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `anyio` | `4.16.0` | transitive: runtime, dev, studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `attrs` | `26.1.0` | transitive: studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `beautifulsoup4` | `4.15.0` | transitive: runtime | MIT License | Exact-version installed distribution METADATA (License-Expression/License). |
| `blockbuster` | `1.5.29` | transitive: studio | Apache-2.0 | Exact installed wheel `dist-info/licenses/LICENSE`; PyPI 1.5.29 classifier. |
| `certifi` | `2026.11.20` | transitive: runtime, dev, studio | MPL-2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `cffi` | `2.1.1` | transitive: studio | MIT-0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `charset-normalizer` | `3.5.3` | transitive: runtime, studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `click` | `8.5.1` | transitive: studio | BSD-3-Clause | Exact-version installed distribution METADATA (License-Expression/License). |
| `cloudpickle` | `3.1.3` | transitive: studio | BSD-3-Clause | Exact-version installed distribution METADATA (License-Expression/License). |
| `colorama` | `0.4.6` | transitive: dev (Windows marker) | BSD-3-Clause | [exact PyPI wheel](https://pypi.org/project/colorama/0.4.6/) and [source license](https://github.com/tartley/colorama/blob/0.4.6/LICENSE.txt) |
| `croniter` | `7.0.0` | transitive: studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `cryptography` | `51.0.1` | transitive: studio | Apache-2.0 OR BSD-3-Clause | Exact-version installed distribution METADATA (License-Expression/License). |
| `distro` | `1.9.0` | transitive: runtime, studio | Apache License, Version 2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `forbiddenfruit` | `0.1.5` | transitive: studio | GPL-3.0-or-later OR MIT | Exact installed wheel includes both COPYING files; [official 0.1.5 README](https://github.com/clarete/forbiddenfruit/blob/0.1.5/README.md) says dual licensed. |
| `googleapis-common-protos` | `1.76.0` | transitive: studio | Apache-2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `grpcio` | `1.85.5` | transitive: studio | Apache-2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `grpcio-health-checking` | `1.81.2` | transitive: studio | Apache-2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `grpcio-tools` | `1.81.1` | transitive: studio | Apache-2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `h11` | `0.16.0` | transitive: runtime, dev, studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `httpcore` | `1.0.9` | transitive: runtime, dev, studio | BSD-3-Clause | Exact-version installed distribution METADATA (License-Expression/License). |
| `httpcore2` | `2.18.1` | transitive: runtime, studio | BSD-3-Clause | Exact-version installed distribution METADATA (License-Expression/License). |
| `httptools` | `0.9.0` | transitive: studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `httpx` | `0.29.0` | transitive: runtime, dev, studio | BSD-3-Clause | Exact-version installed distribution METADATA (License-Expression/License). |
| `httpx2` | `2.18.1` | transitive: runtime, studio | BSD-3-Clause | Exact-version installed distribution METADATA (License-Expression/License). |
| `httpx2-jsfetch` | `1.0` | transitive: runtime, studio (Emscripten marker) | BSD-3-Clause | [exact PyPI wheel](https://pypi.org/project/httpx2-jsfetch/1.0/) |
| `idna` | `3.22` | transitive: runtime, dev, studio | BSD-3-Clause | Exact-version installed distribution METADATA (License-Expression/License). |
| `iniconfig` | `2.3.1` | transitive: dev | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `jsonpatch` | `1.48` | transitive: runtime, studio | BSD-3-Clause | Exact-version installed distribution METADATA (License-Expression/License). |
| `jsonpointer` | `3.12` | transitive: runtime, studio | BSD-3-Clause | Exact-version installed distribution METADATA (License-Expression/License). |
| `jsonschema` | `4.26.0` | transitive: studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `jsonschema-rs` | `0.44.1` | transitive: studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `jsonschema-specifications` | `2025.9.1` | transitive: studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `langchain` | `1.6.0` | transitive: runtime | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `langchain-core` | `1.9.4` | transitive: runtime, studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `langchain-ollama` | `1.2.0` | transitive: runtime | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `langchain-protocol` | `0.0.22` | transitive: runtime, studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `langgraph` | `1.3.3` | transitive: runtime, studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `langgraph-api` | `0.20.3` | transitive: studio | Elastic-2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `langgraph-api-core-bin` | `0.20.3` | transitive: studio | Elastic-2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `langgraph-checkpoint` | `4.3.2` | transitive: runtime, studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `langgraph-checkpoint-sqlite` | `3.2.0` | transitive: runtime | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `langgraph-cli` | `0.5.1` | transitive: studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `langgraph-prebuilt` | `1.1.3` | transitive: runtime, studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `langgraph-sdk` | `0.4.17` | transitive: runtime, studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `langsmith` | `0.16.12` | transitive: runtime, studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `mcp` | `2.3.0` | transitive: studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `mcp-types` | `2.3.0` | transitive: studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `meteorjson` | `3.13.0` | transitive: runtime, studio | MPL-2.0 AND (Apache-2.0 OR MIT) | Exact-version installed distribution METADATA (License-Expression/License). |
| `ollama` | `0.6.5` | transitive: runtime, dev | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `opentelemetry-api` | `1.45.3` | transitive: studio | Apache-2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `opentelemetry-exporter-http-transport` | `0.66b3` | transitive: studio | Apache-2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `opentelemetry-exporter-otlp-common` | `0.66b3` | transitive: studio | Apache-2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `opentelemetry-exporter-otlp-proto-common` | `1.45.3` | transitive: studio | Apache-2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `opentelemetry-exporter-otlp-proto-http` | `1.45.3` | transitive: studio | Apache-2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `opentelemetry-exporter-prometheus` | `0.66b3` | transitive: studio | Apache-2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `opentelemetry-proto` | `1.45.3` | transitive: studio | Apache-2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `opentelemetry-sdk` | `1.45.3` | transitive: studio | Apache-2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `opentelemetry-semantic-conventions` | `0.66b3` | transitive: studio | Apache-2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `ormsgpack` | `1.13.1` | transitive: runtime, studio | Apache-2.0 OR MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `packaging` | `26.4` | transitive: runtime, dev, studio | Apache-2.0 OR BSD-2-Clause | Exact-version installed distribution METADATA (License-Expression/License). |
| `pathspec` | `1.1.1` | transitive: studio | MPL-2.0 | Exact installed wheel license file; PyPI 1.1.1 classifier. |
| `pluggy` | `1.7.0` | transitive: dev | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `prometheus-client` | `0.26.0` | transitive: studio | Apache-2.0 AND BSD-2-Clause | Exact-version installed distribution METADATA (License-Expression/License). |
| `protobuf` | `6.33.6` | transitive: studio | 3-Clause BSD License | Exact-version installed distribution METADATA (License-Expression/License). |
| `pycparser` | `3.12` | transitive: studio | BSD-3-Clause | Exact-version installed distribution METADATA (License-Expression/License). |
| `pydantic` | `2.14.4` | transitive: runtime, dev, studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `pydantic-core` | `2.50.5` | transitive: runtime, dev, studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `pygments` | `2.21.0` | transitive: dev | BSD-2-Clause | Exact-version installed distribution METADATA (License-Expression/License). |
| `pyjwt` | `2.15.1` | transitive: studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `pypdf` | `7.4.0` | transitive: runtime | BSD-3-Clause | Exact-version installed distribution METADATA (License-Expression/License). |
| `pytest` | `9.2.0` | transitive: dev | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `python-dateutil` | `4.0.0` | transitive: studio | BSD-3-Clause | Exact-version installed distribution METADATA (License-Expression/License). |
| `python-dotenv` | `1.2.4` | transitive: studio | BSD-3-Clause | Exact-version installed distribution METADATA (License-Expression/License). |
| `python-multipart` | `0.0.34` | transitive: studio | Apache-2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `pywin32` | `312` | transitive: studio (Windows marker) | PSF (package-level); component notices vary | [exact PyPI wheel](https://pypi.org/project/pywin32/312/) |
| `pyyaml` | `6.0.4` | transitive: runtime, studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `referencing` | `0.37.0` | transitive: studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `requests` | `2.34.2` | transitive: runtime, studio | Apache-2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `requests-toolbelt` | `1.0.0` | transitive: runtime, studio | Apache 2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `rpds-py` | `2026.9.1` | transitive: studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `ruff` | `0.17.7` | transitive: dev | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `setuptools` | `84.2.1` | transitive: studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `sniffio` | `1.3.1` | transitive: runtime, studio | MIT OR Apache-2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `soupsieve` | `4.1.5` | transitive: runtime | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `sqlite-vec` | `0.1.9` | transitive: runtime | MIT License, Apache License, Version 2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `sse-starlette` | `3.8.0` | transitive: studio | BSD-3-Clause | Exact-version installed distribution METADATA (License-Expression/License). |
| `starlette` | `1.10.0` | transitive: studio | BSD-3-Clause | Exact-version installed distribution METADATA (License-Expression/License). |
| `structlog` | `25.5.0` | transitive: studio | MIT OR Apache-2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `tenacity` | `9.2.1` | transitive: runtime, studio | Apache-2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `truststore` | `0.10.5` | transitive: runtime, studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `typing-extensions` | `4.16.0` | transitive: runtime, dev, studio | PSF-2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `typing-inspection` | `0.4.5` | transitive: runtime, dev, studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `tzdata` | `2026.6` | transitive: studio | Apache-2.0 | Exact-version installed distribution METADATA (License-Expression/License). |
| `urllib3` | `2.8.0` | transitive: runtime, studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `uuid-utils` | `0.20.0` | transitive: runtime, studio | BSD-3-Clause | Exact-version installed distribution METADATA (License-Expression/License). |
| `uvicorn` | `0.57.0` | transitive: studio | BSD-3-Clause | Exact-version installed distribution METADATA (License-Expression/License). |
| `uvloop` | `0.24.0` | transitive: studio | MIT License | Exact-version installed distribution METADATA (License-Expression/License). |
| `watchfiles` | `1.3.0` | transitive: studio | MIT | Exact-version installed distribution METADATA (License-Expression/License). |
| `websockets` | `17.4` | transitive: runtime, studio | BSD-3-Clause | Exact-version installed distribution METADATA (License-Expression/License). |
| `xxhash` | `4.1.0` | transitive: runtime, studio | BSD-2-Clause | Exact-version installed distribution METADATA (License-Expression/License). |
| `zstandard` | `0.26.0` | transitive: runtime, studio | BSD-3-Clause | Exact-version installed distribution METADATA (License-Expression/License). |

### License details and limits

- The four installed distributions whose METADATA lacked a license identifier were `aiosqlite` 0.22.1 (MIT), `blockbuster` 1.5.29 (Apache-2.0), `forbiddenfruit` 0.1.5 (dual GPL-3.0-or-later or MIT), and `pathspec` 1.1.1 (MPL-2.0). Their exact installed `dist-info/licenses` files were inspected. The `forbiddenfruit` 0.1.5 upstream source explicitly describes dual licensing.
- The three entries absent locally were `colorama` 0.4.6 (BSD-3-Clause), `httpx2-jsfetch` 1.0 (BSD-3-Clause), and `pywin32` 312 (package metadata says PSF). The last is a Windows-only transitive dependency. Its Windows wheel also contains component-specific notices, including LGPL-2.1 and MIT; the exact wheel inventory was inspected. `colorama` is marker-gated to Windows in this lock, and `httpx2-jsfetch` is Emscripten-specific.
- `langgraph-api` and its `langgraph-api-core-bin` optional Studio dependency are Elastic-2.0. They are reached through the optional `studio` group and are installed separately by users who choose that group. AION does not bundle or redistribute them. Elastic-2.0 is not represented here as an OSI-approved open-source license; users must review the applicable terms before their use case.
- The lock also includes MPL-2.0 and compound/multiple-license metadata (including `meteorjson`, `cryptography`, `packaging`, `prometheus-client`, `sniffio`, `structlog`, `sqlite-vec`, `ormsgpack` and `forbiddenfruit`). The table preserves the installed metadata wording rather than interpreting ambiguous conjunctions or commas. Permissive licenses still carry their notice/disclaimer conditions; MPL and LGPL notices may impose source or attribution obligations on redistribution of covered material.
- A prior release-preparation note recorded 96 installed metadata entries, 91 with license identifiers, and eight absent entries, but it did not preserve the names of those eight. This validation found that five are now present locally; it cannot reliably reconstruct which five. The present exact-version state above is complete for the 103 external lock records and makes no claim about the earlier unidentified list.

This inventory concerns dependency declarations and package metadata. Installing packages separately is not the same as AION bundling their source or binaries. The AION wheel and source distribution are inspected separately during release validation. For any future redistribution of dependencies or proprietary/third-party works, preserve the applicable upstream notices and verify current terms. This inventory is not a legal opinion.

## Research content excluded

Raw historical benchmark references, evidence ledgers, retrieved passages, abstracts, publisher text, PDF excerpts and candidate answers that may reproduce third-party material are not included in this public source candidate. The public summary contains original analysis and does not publish those passages. A source URL or bibliographic citation alone does not establish redistribution permission.
