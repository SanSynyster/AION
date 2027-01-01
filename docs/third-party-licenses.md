# Third-party content and dependency licensing

## Project license

AION is licensed under Apache-2.0 for material the project owner may license. This does not relicense dependencies, datasets, retrieved source content, or model weights. AION does not bundle dependency source trees, wheels, or model weights. See the root `LICENSE` and `THIRD_PARTY_NOTICES.md`.

## Complete v0.2.0 lockfile package inventory

The committed `uv.lock` contains 153 exact package records, including AION and optional development, Studio, and reranking dependencies. The table lists every name/version. License labels are exact-version upstream metadata when available; the prior exact-lock inventory supplies reviewed labels for unchanged records. “Inspect exact artifact” means the release metadata did not provide a concise license identifier, not that the package has no license. The inventory records metadata and is not a legal compatibility opinion. AION does not redistribute dependency artifacts.

| Package | Locked version | License metadata / evidence |
|---|---:|---|
| `aion` | `0.2.0` | Apache-2.0 · project pyproject metadata |
| `aiosqlite` | `0.22.1` | MIT · prior exact-version review |
| `annotated-doc` | `0.0.7` | MIT · exact-version PyPI metadata |
| `annotated-types` | `0.8.0` | MIT · prior exact-version review |
| `anyio` | `4.16.0` | MIT · prior exact-version review |
| `attrs` | `26.1.0` | MIT · prior exact-version review |
| `beautifulsoup4` | `4.15.0` | MIT License · prior exact-version review |
| `blockbuster` | `1.5.29` | Apache-2.0 · prior exact-version review |
| `certifi` | `2026.11.20` | MPL-2.0 · prior exact-version review |
| `cffi` | `2.1.1` | MIT-0 · prior exact-version review |
| `charset-normalizer` | `3.5.3` | MIT · prior exact-version review |
| `click` | `8.5.1` | BSD-3-Clause · prior exact-version review |
| `cloudpickle` | `3.1.3` | BSD-3-Clause · prior exact-version review |
| `colorama` | `0.4.6` | BSD-3-Clause · prior exact-version review |
| `croniter` | `7.0.0` | MIT · prior exact-version review |
| `cryptography` | `51.0.1` | Apache-2.0 OR BSD-3-Clause · prior exact-version review |
| `cuda-bindings` | `13.5.1` | Apache-2.0 · exact-version PyPI metadata |
| `cuda-pathfinder` | `1.10.2` | Apache-2.0 · exact-version PyPI metadata |
| `cuda-toolkit` | `13.2.2` | No concise identifier in exact-version PyPI metadata; inspect exact artifact license files · exact-version PyPI metadata |
| `distro` | `1.9.0` | Apache License, Version 2.0 · prior exact-version review |
| `filelock` | `4.7.0` | MIT · exact-version PyPI metadata |
| `forbiddenfruit` | `0.1.5` | GPL-3.0-or-later OR MIT · prior exact-version review |
| `fsspec` | `2026.9.0` | BSD-3-Clause · exact-version PyPI metadata |
| `googleapis-common-protos` | `1.76.0` | Apache-2.0 · prior exact-version review |
| `grpcio` | `1.85.5` | Apache-2.0 · prior exact-version review |
| `grpcio-health-checking` | `1.81.2` | Apache-2.0 · prior exact-version review |
| `grpcio-tools` | `1.81.1` | Apache-2.0 · prior exact-version review |
| `h11` | `0.16.0` | MIT · prior exact-version review |
| `hf-xet` | `1.8.2` | Apache-2.0 · exact-version PyPI metadata |
| `httpcore` | `1.0.9` | BSD-3-Clause · prior exact-version review |
| `httpcore2` | `2.18.1` | BSD-3-Clause · prior exact-version review |
| `httptools` | `0.9.0` | MIT · prior exact-version review |
| `httpx` | `0.29.0` | BSD-3-Clause · prior exact-version review |
| `httpx2` | `2.18.1` | BSD-3-Clause · prior exact-version review |
| `httpx2-jsfetch` | `1.0` | BSD-3-Clause · prior exact-version review |
| `huggingface-hub` | `2.9.0` | Apache · exact-version PyPI metadata |
| `idna` | `3.22` | BSD-3-Clause · prior exact-version review |
| `iniconfig` | `2.3.1` | MIT · prior exact-version review |
| `jinja2` | `3.1.6` | No concise identifier in exact-version PyPI metadata; inspect exact artifact license files · exact-version PyPI metadata |
| `joblib` | `1.6.0` | BSD-3-Clause · exact-version PyPI metadata |
| `jsonpatch` | `1.48` | BSD-3-Clause · prior exact-version review |
| `jsonpointer` | `3.12` | BSD-3-Clause · prior exact-version review |
| `jsonschema` | `4.26.0` | MIT · prior exact-version review |
| `jsonschema-rs` | `0.44.1` | MIT · prior exact-version review |
| `jsonschema-specifications` | `2025.9.1` | MIT · prior exact-version review |
| `kernels` | `0.19.3` | Apache-2.0 · exact-version PyPI metadata |
| `langchain` | `1.6.0` | MIT · prior exact-version review |
| `langchain-core` | `1.9.4` | MIT · prior exact-version review |
| `langchain-ollama` | `1.2.0` | MIT · prior exact-version review |
| `langchain-protocol` | `0.0.22` | MIT · prior exact-version review |
| `langgraph` | `1.3.3` | MIT · prior exact-version review |
| `langgraph-api` | `0.20.3` | Elastic-2.0 · prior exact-version review |
| `langgraph-api-core-bin` | `0.20.3` | Elastic-2.0 · prior exact-version review |
| `langgraph-checkpoint` | `4.3.2` | MIT · prior exact-version review |
| `langgraph-checkpoint-sqlite` | `3.2.0` | MIT · prior exact-version review |
| `langgraph-cli` | `0.5.1` | MIT · prior exact-version review |
| `langgraph-prebuilt` | `1.1.3` | MIT · prior exact-version review |
| `langgraph-sdk` | `0.4.17` | MIT · prior exact-version review |
| `langsmith` | `0.16.12` | MIT · prior exact-version review |
| `markdown-it-py` | `4.4.0` | MIT · exact-version PyPI project metadata |
| `markupsafe` | `3.0.4` | BSD-3-Clause · exact-version PyPI metadata |
| `mcp` | `2.3.0` | MIT · prior exact-version review |
| `mcp-types` | `2.3.0` | MIT · prior exact-version review |
| `mdurl` | `0.1.2` | MIT · exact-version PyPI project metadata |
| `meteorjson` | `3.13.0` | MPL-2.0 AND (Apache-2.0 OR MIT) · prior exact-version review |
| `mpmath` | `1.3.0` | BSD · exact-version PyPI metadata |
| `narwhals` | `2.31.0` | MIT · exact-version PyPI metadata |
| `networkx` | `3.7` | BSD-3-Clause · exact-version PyPI metadata |
| `numpy` | `2.5.5` | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 · exact-version PyPI metadata |
| `nvidia-cublas` | `13.4.3.11` | LicenseRef-NVIDIA-Proprietary · exact-version PyPI metadata |
| `nvidia-cuda-cccl` | `13.3.5.0.6` | LicenseRef-NVIDIA-Proprietary · exact-version PyPI metadata |
| `nvidia-cuda-cupti` | `13.2.86` | No concise identifier in exact-version PyPI metadata; inspect exact artifact license files · exact-version PyPI metadata |
| `nvidia-cuda-nvrtc` | `13.2.86` | No concise identifier in exact-version PyPI metadata; inspect exact artifact license files · exact-version PyPI metadata |
| `nvidia-cuda-runtime` | `13.2.86` | No concise identifier in exact-version PyPI metadata; inspect exact artifact license files · exact-version PyPI metadata |
| `nvidia-cudnn-cu13` | `9.28.1.4` | No concise identifier in exact-version PyPI metadata; inspect exact artifact license files · exact-version PyPI metadata |
| `nvidia-cufft` | `12.2.0.57` | No concise identifier in exact-version PyPI metadata; inspect exact artifact license files · exact-version PyPI metadata |
| `nvidia-cufile` | `1.17.1.22` | No concise identifier in exact-version PyPI metadata; inspect exact artifact license files · exact-version PyPI metadata |
| `nvidia-cusolver` | `12.2.0.11` | No concise identifier in exact-version PyPI metadata; inspect exact artifact license files · exact-version PyPI metadata |
| `nvidia-cusparse` | `12.7.10.12` | No concise identifier in exact-version PyPI metadata; inspect exact artifact license files · exact-version PyPI metadata |
| `nvidia-cusparselt-cu13` | `0.8.1.post1` | NVIDIA Proprietary Software · exact-version PyPI metadata |
| `nvidia-nccl-cu13` | `2.32.3` | No concise identifier in exact-version PyPI metadata; inspect exact artifact license files · exact-version PyPI metadata |
| `nvidia-nvjitlink` | `13.5.79` | LicenseRef-NVIDIA-Proprietary · exact-version PyPI metadata |
| `nvidia-nvshmem-cu13` | `3.8.0` | No concise identifier in exact-version PyPI metadata; inspect exact artifact license files · exact-version PyPI metadata |
| `nvidia-nvtx` | `13.2.86` | No concise identifier in exact-version PyPI metadata; inspect exact artifact license files · exact-version PyPI metadata |
| `ollama` | `0.6.5` | MIT · prior exact-version review |
| `opentelemetry-api` | `1.45.3` | Apache-2.0 · prior exact-version review |
| `opentelemetry-exporter-http-transport` | `0.66b3` | Apache-2.0 · prior exact-version review |
| `opentelemetry-exporter-otlp-common` | `0.66b3` | Apache-2.0 · prior exact-version review |
| `opentelemetry-exporter-otlp-proto-common` | `1.45.3` | Apache-2.0 · prior exact-version review |
| `opentelemetry-exporter-otlp-proto-http` | `1.45.3` | Apache-2.0 · prior exact-version review |
| `opentelemetry-exporter-prometheus` | `0.66b3` | Apache-2.0 · prior exact-version review |
| `opentelemetry-proto` | `1.45.3` | Apache-2.0 · prior exact-version review |
| `opentelemetry-sdk` | `1.45.3` | Apache-2.0 · prior exact-version review |
| `opentelemetry-semantic-conventions` | `0.66b3` | Apache-2.0 · prior exact-version review |
| `ormsgpack` | `1.13.1` | Apache-2.0 OR MIT · prior exact-version review |
| `packaging` | `26.4` | Apache-2.0 OR BSD-2-Clause · prior exact-version review |
| `pathspec` | `1.1.1` | MPL-2.0 · prior exact-version review |
| `pluggy` | `1.7.0` | MIT · prior exact-version review |
| `prometheus-client` | `0.26.0` | Apache-2.0 AND BSD-2-Clause · prior exact-version review |
| `protobuf` | `6.33.6` | 3-Clause BSD License · prior exact-version review |
| `pycparser` | `3.12` | BSD-3-Clause · prior exact-version review |
| `pydantic` | `2.14.4` | MIT · prior exact-version review |
| `pydantic-core` | `2.50.5` | MIT · prior exact-version review |
| `pygments` | `2.21.0` | BSD-2-Clause · prior exact-version review |
| `pyjwt` | `2.15.1` | MIT · prior exact-version review |
| `pypdf` | `7.4.0` | BSD-3-Clause · prior exact-version review |
| `pytest` | `9.2.0` | MIT · prior exact-version review |
| `python-dateutil` | `4.0.0` | BSD-3-Clause · prior exact-version review |
| `python-dotenv` | `1.2.4` | BSD-3-Clause · prior exact-version review |
| `python-multipart` | `0.0.34` | Apache-2.0 · prior exact-version review |
| `pywin32` | `312` | PSF (package-level); component notices vary · prior exact-version review |
| `pyyaml` | `6.0.4` | MIT · prior exact-version review |
| `referencing` | `0.37.0` | MIT · prior exact-version review |
| `regex` | `2026.12.23` | Apache-2.0 AND CNRI-Python · exact-version PyPI metadata |
| `requests` | `2.34.2` | Apache-2.0 · prior exact-version review |
| `requests-toolbelt` | `1.0.0` | Apache 2.0 · prior exact-version review |
| `rich` | `15.0.0` | MIT · exact-version PyPI metadata |
| `rpds-py` | `2026.9.1` | MIT · prior exact-version review |
| `ruff` | `0.17.7` | MIT · prior exact-version review |
| `safetensors` | `0.8.0` | No concise identifier in exact-version PyPI metadata; inspect exact artifact license files · exact-version PyPI metadata |
| `scikit-learn` | `1.10.0` | BSD-3-Clause · exact-version PyPI metadata |
| `scipy` | `1.18.1` | OSI Approved :: BSD License · exact-version PyPI metadata |
| `sentence-transformers` | `5.7.0` | Apache-2.0 · exact-version PyPI metadata |
| `setuptools` | `84.2.1` | MIT · prior exact-version review |
| `shellingham` | `1.5.4` | ISC License · exact-version PyPI metadata |
| `sniffio` | `1.3.1` | MIT OR Apache-2.0 · prior exact-version review |
| `soupsieve` | `4.1.5` | MIT · prior exact-version review |
| `sqlite-vec` | `0.1.9` | MIT License, Apache License, Version 2.0 · prior exact-version review |
| `sse-starlette` | `3.8.0` | BSD-3-Clause · prior exact-version review |
| `starlette` | `1.10.0` | BSD-3-Clause · prior exact-version review |
| `structlog` | `25.5.0` | MIT OR Apache-2.0 · prior exact-version review |
| `sympy` | `1.14.0` | BSD · exact-version PyPI metadata |
| `tenacity` | `9.2.1` | Apache-2.0 · prior exact-version review |
| `threadpoolctl` | `3.8.0` | BSD-3-Clause · exact-version PyPI metadata |
| `tokenizers` | `0.23.3` | No concise identifier in exact-version PyPI metadata; inspect exact artifact license files · exact-version PyPI metadata |
| `tomlkit` | `0.15.3` | MIT · exact-version PyPI metadata |
| `torch` | `2.16.0` | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib · exact-version PyPI metadata |
| `tqdm` | `4.70.2` | MPL-2.0 AND MIT · exact-version PyPI metadata |
| `transformers` | `5.25.1` | Apache 2.0 License · exact-version PyPI metadata |
| `triton` | `3.9.0` | MIT · exact-version PyPI metadata |
| `truststore` | `0.10.5` | MIT · prior exact-version review |
| `typer` | `0.35.0` | MIT · exact-version PyPI metadata |
| `typing-extensions` | `4.16.0` | PSF-2.0 · prior exact-version review |
| `typing-inspection` | `0.4.5` | MIT · prior exact-version review |
| `tzdata` | `2026.6` | Apache-2.0 · prior exact-version review |
| `urllib3` | `2.8.0` | MIT · prior exact-version review |
| `uuid-utils` | `0.20.0` | BSD-3-Clause · prior exact-version review |
| `uvicorn` | `0.57.0` | BSD-3-Clause · prior exact-version review |
| `uvloop` | `0.24.0` | MIT License · prior exact-version review |
| `watchfiles` | `1.3.0` | MIT · prior exact-version review |
| `websockets` | `17.4` | BSD-3-Clause · prior exact-version review |
| `xxhash` | `4.1.0` | BSD-2-Clause · prior exact-version review |
| `zstandard` | `0.26.0` | BSD-3-Clause · prior exact-version review |

## Optional and bundled dependency notes

Optional dependencies may have different terms from AION. In particular, the reranking extra pulls in machine-learning packages and platform-specific NVIDIA packages; review exact distribution notices for the selected platform before redistribution. The optional `studio` dependency graph can include Elastic-2.0 packages. These are not bundled in the AION source candidate. This inventory is not a legal opinion.

## Preserved v0.1.0 inventory

The detailed earlier inventory and its source-specific notices remain at [`docs/history/v0.1.0/third-party-licenses.md`](history/v0.1.0/third-party-licenses.md).

## Research-content boundary

Raw benchmark references, retrieved passages, evidence ledgers, candidate answers, evaluator inputs and research captures are excluded. A source URL or citation does not establish redistribution permission.
