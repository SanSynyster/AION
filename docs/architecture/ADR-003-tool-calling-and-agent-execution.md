# ADR-003: Tool calling and bounded agent execution

## Status

Accepted for AION-003.

## Context

AION needed to demonstrate how a model can select tools while application code
retains control over execution, validation, result association and stopping.
The project also needed to study dependent calls and reasoning-context
serialization before introducing graph orchestration.

## Decision

- Define numerical capabilities as LangChain tools with typed argument schemas
  and explicit validation.
- Use model-directed tool selection through `BaseChatModel.bind_tools()`.
- Execute requested tools in application code and return associated
  `ToolMessage` results to the next model invocation.
- Preserve the manually implemented bounded agent loop. It supports multiple
  independent tool calls in a response and dependent calls across invocations.
- Enforce positive model-invocation and tool-execution count limits. Reject an
  over-budget tool batch atomically and attach explicit non-execution error
  messages for every request in that batch.
- Preserve the complete execution history. Build a separate inference context
  when filtering historical `reasoning_content` is requested.
- Keep `include_reasoning_history=True` as the framework default. Filtered
  history remains an experimental, provider-specific option.
- Expose trace completeness, history protocol validity and usage completeness
  separately from the termination status and answer text.

The manual loop is the learning foundation for later LangGraph study. It is not
replaced by a prebuilt LangChain agent or graph at this milestone. Its explicit
model, tool and feedback stages provide the behavior and control-flow baseline
that AION-004 can map into LangGraph nodes and transitions.

## Consequences

Tool requests and results remain inspectable and deterministic tool behavior
can be tested without inference. A batch that exceeds the remaining tool budget
is not partially executed. Its `ToolMessage` errors mean “not executed”; they
do not increment the executed-call or tool-error counts. Malformed or ambiguous
call IDs terminate with an invalid-request status before any call in that batch
executes, and the resulting history is marked incomplete and not protocol-valid.

`trace_complete` means every normalized request has an outcome, including an
explicit budget rejection. A protocol-valid history has no unresolved or
ambiguously associated tool-call IDs under the implemented validation rules.
This does not guarantee provider compatibility or safe automatic resumption. A
model-limit result can have a complete, protocol-valid history
but no final answer; a malformed-request result does not. `completed` means the
loop received a response without further valid tool requests. It does not mean
the answer is correct, complete or non-empty.

Resource limits count model invocations and tool executions. They are not
wall-clock timeouts or token-budget guarantees. `max_model_calls` counts model
invocations. `max_tool_calls` counts admitted requests dispatched to the tool
executor, including unknown-tool, argument-validation and domain-error
attempts. A batch is admitted only if every call fits in the remaining budget;
otherwise none in that batch executes, each receives a non-execution error
`ToolMessage`, and `rejected_tool_calls` records the batch size. Rejected calls
do not increment `tool_calls` or `tool_errors`. Token counters sum available
input/output usage; consumers must check `usage_complete` before treating those
counters as complete.

`completed` means the loop received an assistant response with no further valid
tool requests. The visible answer may still be empty or semantically wrong.

The context filter removes only `reasoning_content` from copied AI messages.
The installed Ollama adapter serializes that metadata as the `thinking` field;
server-side processing of that field remains provider-specific and is not fully
established by client inspection. Filtering can affect future decisions, so the
default remains full history pending broader evidence.

## Limitations

The loop has no wall-clock cancellation, persistent memory, external retrieval,
RAG, graph orchestration or multi-agent coordination. Normal termination does
not evaluate semantic answer quality. Provider-specific tool-call and reasoning
serialization still require compatibility testing. The observed live results
are small exploratory samples, not evidence of general reliability.

## Alternatives considered

- Use a prebuilt agent abstraction immediately.
- Introduce LangGraph orchestration in this milestone.
- Make filtered reasoning history the default after one small evaluation.

These alternatives are deferred so AION-003 remains a small, directly testable
foundation and the context option remains experimental.
