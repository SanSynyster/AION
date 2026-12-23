# ADR-001: Model abstraction and dependency injection

## Status

Accepted for the initial foundation.

## Context

AION is intended to support multiple language models
and inference providers without coupling agent logic
to a specific provider implementation.

## Decision

Use LangChain's BaseChatModel as the common interface.

Construct provider-specific models through a central
factory using validated Pydantic configuration.

Initially support Ollama with Qwen3:4b.

Pass model instances into application components
through dependency injection.

Use reasoning=True as the provisional Qwen3 default
because the initial experiment observed cleaner
separation of reasoning and final response content.
Each reasoning configuration was evaluated once. The
recorded wall times are individual observations, not
comparative performance benchmarks.

At this milestone, reasoning intentionally accepts
only True, False, and None.

## Consequences

- Centralised model configuration
- Reduced provider coupling
- Easier substitution of test doubles
- Extensible provider support
- Provider-specific capabilities still require validation

The reasoning configuration decision is based on a
small exploratory experiment and may be revised.

## Alternatives

- Direct provider SDK integration throughout the codebase
- Hardcoded model construction inside each agent
- A custom model abstraction independent of LangChain

These alternatives are not selected for the initial
implementation.
