# AION v0.1.0 — first public research prototype

This is AION's first public research prototype release. It provides a local
Python package, deterministic examples, a regression suite, and reusable
interfaces for research execution and evaluation. It is not production-ready
and does not claim general autonomous research superiority.

## Included capabilities

- Model configuration and an Ollama chat-model adapter.
- LangChain model and tool interfaces, with LangGraph orchestration for
  conditional agent and research execution.
- Research classification, structured planning, numerical tools, and
  conditional evidence acquisition and source handling.
- Evidence workspace and ledger contracts, synthesis, and optional
  deterministic verification.
- Persistent sessions with SQLite checkpoints, typed human intervention, and
  bounded durable operation outcome recovery.
- Trace, resource and latency projections with explicit unknown and incomplete
  measurement states.
- Versioned benchmark contracts, runtime-safe task inputs, durable evaluation
  capture, deterministic criteria and matched comparisons.
- Public synthetic demonstrations that require no model or provider access.

## Research limitations

Historical evaluation did not establish an overall architecture ranking.
Autonomous plan compilation failed on Q05, Q07 and Q16; the Q19 autonomous
execution used an unsupported denominator and synthesis grounding failed.
No eligible live paired-verification result was recorded. Evidence and
measurement capture were incomplete. The corrected 6,026-token supplementary
subtotal is incomplete and is not an efficiency comparison. See
[`research-results.md`](research-results.md).

Advanced RAG, multi-agent orchestration, adaptive model selection and the
later roadmap phases are not included. The public synthetic fixture does not
reproduce private historical live experiments.

## License

Original AION material is licensed under Apache-2.0. Third-party dependencies
and external research material retain their own licenses and terms; see
[`third-party-licenses.md`](third-party-licenses.md).
