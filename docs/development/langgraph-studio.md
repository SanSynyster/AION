# Optional LangGraph Studio

LangGraph Studio is an optional developer interface. It is not required for
the deterministic Python demonstrations or regression suite. Install its
optional dependency group with `uv sync --locked --group studio`, then start
the local development server:

```sh
uv run --locked --group studio langgraph dev --host 127.0.0.1 --port 2024 --no-browser
```

The application config is in [`langgraph.json`](../../langgraph.json). Keep the
server bound to localhost for local inspection. Studio may provide a browser
interface that itself requires sign-in; no hosted tracing is required for
local graph execution. Model-backed graph paths require a separately installed
and configured local Ollama service. The project's `.env.example` contains
blank optional configuration placeholders; do not commit local credentials.

`langgraph.json` configures the development server to load a local `.env`
file. Review that file and the server environment before startup. Studio
server startup is outside the protected AION execution entry points that
install AION's selected tracing context, so local-only tracing guarantees do
not universally suppress arbitrary framework or server activity. Hosted
tracing still requires supported explicit application-level activation.
