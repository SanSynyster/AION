# ADR-002: LangChain foundations and structured research contracts

## Status

Accepted for AION-002.

## Decision

- Treat question classification, research planning, and plan execution as
  separate processing stages. Plan execution is not yet implemented.
- Use LCEL to compose reusable prompt, model and parser processing pipelines.
- Use Pydantic models as structured application contracts for question analysis
  and research plans.
- Request provider-supported JSON-schema structured output, retaining the raw
  response and parsing result for evaluation.
- Treat schema validity and semantic correctness as separate concerns; a valid
  object can still contain an incorrect classification or incomplete plan.
- Provisionally adopt an explicit evidence policy that favors requiring external
  evidence when empirical or current claims make the need uncertain.
- Keep async and parallel interfaces available without assuming they accelerate
  local inference.

## Consequences

Classification and planning pipelines can be composed and tested through
LangChain interfaces. Raw response metadata remains available for evaluation.
The policy choice is based on a small owner-run exploratory sample and is not a
generalisable accuracy claim.

Provider-specific JSON-schema support and compatibility remain future concerns.
