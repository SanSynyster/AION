# Optional local LangGraph Studio

AION includes an optional LangGraph Studio development entry point. It runs
locally and is separate from the static Research Studio in `web-demo/`.

```bash
uv sync --locked --group studio
uv run --locked --group studio langgraph dev --host 127.0.0.1 --port 2024 --no-browser
```

The local graph configuration is in `langgraph.json`. Select a registered
AION graph in the local Studio interface. A model-backed graph may call the
configured local Ollama service; deterministic fixture examples do not need
Studio or Ollama. Keep this development server bound to localhost unless a
separately reviewed deployment configuration is provided.
