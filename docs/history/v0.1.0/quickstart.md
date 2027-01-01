# Quickstart

## Deterministic session demonstration

Requirements: Python 3.12, `uv`, and the dependencies declared by AION. From
the repository root:

```sh
uv sync --locked
uv run --locked python examples/104_research_session_interface.py
```

This uses scripted model and investigation dependencies with the production
`ResearchSessionManager`, actual session graph, numerical handlers, temporary
SQLite checkpoint and operation stores, typed clarification, process restart
and inspection. It requires no Ollama process, model download, external
provider, API key or hosted tracing. It demonstrates persistence and control
flow, not model performance. Temporary files are removed by the example.

Expected output is a JSON object with `local_sessions` and `cross_process`
sections. Assertions in the script check distinct sessions, numerical results,
intervention restoration, checkpoint continuity, and that inspection itself
adds no operation attempts.

## Optional model-backed local graph

AION's implemented inference provider is Ollama. Install Ollama using its
official instructions, then in one terminal start the local service if it is
not already running:

```sh
ollama serve
```

In another terminal, obtain the default model and start the optional local
LangGraph development server:

```sh
ollama pull qwen3:4b
uv sync --locked --group studio
uv run --locked --group studio langgraph dev --host 127.0.0.1 --port 2024 --no-browser
```

Open the local URL printed by the server, select `autonomous_agent`, and
submit a question such as `Calculate the mean of 12, 18, 24 and 30.` The
`ModelConfig` defaults to Ollama at `http://localhost:11434`, temperature 0,
reasoning enabled, and `qwen3:4b`. The graph creates a model client locally;
inference begins when a graph is invoked. There is no automatic provider
fallback. Model downloads consume disk space, and inference requires local
memory and compute. Model output and structured tool-call reliability vary.

The deterministic example above is preferred for a first run. Do not infer
live quality from fixture results. Hosted LangSmith tracing is not required.
See the [optional Studio guide](development/langgraph-studio.md) for the
development server boundary.
