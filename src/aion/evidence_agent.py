"""Inspection-enabled research workflow with a run-scoped evidence ledger."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from time import perf_counter
from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ConfigDict, Field

from aion.claim_generation import (
    ClaimGenerationError,
    ClaimGenerationResult,
    EvidenceContextLimits,
    PreparedEvidenceContext,
    create_claim_generation_chain,
    invoke_claim_generation,
    parse_claim_generation_output,
    prepare_evidence_context,
    register_claim_proposal,
    validate_claim_proposal,
)
from aion.evidence import EvidenceLink
from aion.evidence_ledger import (
    EvidenceLedger,
    EvidenceLedgerError,
    EvidenceLedgerSnapshot,
)
from aion.graph_agent import AgentQuestionInput, build_agent_graph, initial_agent_state
from aion.research_agent import INSPECTION_AGENT_POLICY, SeededSource
from aion.retrieval import (
    DocumentFetcher,
    OpenAlexInspector,
    OpenAlexSearchProvider,
    SearchProvider,
    SourceInspector,
    WikipediaInspector,
    WikipediaSearchProvider,
)
from aion.retrieval.document_extraction import extract_html, extract_pdf
from aion.retrieval.document_fetch import sanitize_url
from aion.retrieval.inspection_tools import create_inspection_retrieval_tools
from aion.retrieval.workspace import SourceWorkspace
from aion.tools import calculate_accuracy, calculate_mean, calculate_percentage_change


class StructuralClaimAssessment(BaseModel):
    """Counts and IDs describing ledger structure, never semantic validity."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    proposed_claim_count: int = Field(ge=0)
    registered_claim_count: int = Field(ge=0)
    unlinked_claim_ids: tuple[str, ...] = ()
    linked_claim_ids: tuple[str, ...] = ()
    claims_with_supporting_relationship_ids: tuple[str, ...] = ()
    claims_with_contradictory_relationship_ids: tuple[str, ...] = ()
    claims_with_contextual_relationship_ids: tuple[str, ...] = ()
    claims_with_insufficient_relationship_ids: tuple[str, ...] = ()
    claims_only_insufficient_relationship_ids: tuple[str, ...] = ()
    unreferenced_evidence_ids: tuple[str, ...] = ()


class EvidenceResearchResult(BaseModel):
    """Technical workflow result; it does not claim scientific verification."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    research_question: str
    acquisition_answer: str | None = None
    acquisition_status: str
    acquisition_trace_complete: bool
    claim_generation_status: Literal[
        "generated",
        "skipped_no_evidence",
        "skipped_acquisition_incomplete",
        "invocation_failed",
        "context_failed",
        "parse_failed",
        "validation_failed",
        "registration_failed",
    ]
    claim_generation_limitations: tuple[str, ...] = ()
    claim_generation_context_status: Literal[
        "not_prepared", "prepared", "delivery_unknown", "response_received"
    ] = "not_prepared"
    evidence_gaps: tuple[str, ...] = ()
    evidence_context: PreparedEvidenceContext | None = None
    claim_proposal: ClaimGenerationResult | None = None
    structural_assessment: StructuralClaimAssessment
    source_workspace_summary: dict[str, object]
    evidence_ledger: EvidenceLedgerSnapshot
    acquisition_trace_summary: dict[str, object]
    acquisition_trace: tuple[dict[str, object], ...]
    resources: dict[str, object]
    overall_status: Literal[
        "completed", "partial_acquisition", "claim_generation_failed"
    ]
    scientific_validity: Literal["not_assessed"] = "not_assessed"
    result_timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


def assess_ledger_structure(
    snapshot: EvidenceLedgerSnapshot,
    proposal: ClaimGenerationResult | None = None,
) -> StructuralClaimAssessment:
    links_by_claim: dict[str, list[EvidenceLink]] = {}
    referenced_evidence: set[str] = set()
    for relationship in snapshot.relationships:
        links_by_claim.setdefault(relationship.claim_id, []).append(relationship)
        referenced_evidence.add(relationship.evidence_id)

    def claims_with(kind: str) -> tuple[str, ...]:
        return tuple(
            claim.claim_id
            for claim in snapshot.claims
            if any(
                link.relationship == kind
                for link in links_by_claim.get(claim.claim_id, ())
            )
        )

    linked = tuple(
        claim.claim_id
        for claim in snapshot.claims
        if links_by_claim.get(claim.claim_id)
    )
    unlinked = tuple(
        claim.claim_id
        for claim in snapshot.claims
        if not links_by_claim.get(claim.claim_id)
    )
    only_insufficient = tuple(
        claim.claim_id
        for claim in snapshot.claims
        if links_by_claim.get(claim.claim_id)
        and all(
            link.relationship == "insufficient"
            for link in links_by_claim[claim.claim_id]
        )
    )
    return StructuralClaimAssessment(
        proposed_claim_count=len(proposal.claims) if proposal else len(snapshot.claims),
        registered_claim_count=len(snapshot.claims),
        unlinked_claim_ids=unlinked,
        linked_claim_ids=linked,
        claims_with_supporting_relationship_ids=claims_with("supports"),
        claims_with_contradictory_relationship_ids=claims_with("contradicts"),
        claims_with_contextual_relationship_ids=claims_with("contextualises"),
        claims_with_insufficient_relationship_ids=claims_with("insufficient"),
        claims_only_insufficient_relationship_ids=only_insufficient,
        unreferenced_evidence_ids=tuple(
            item.evidence_id
            for item in snapshot.evidence
            if item.evidence_id not in referenced_evidence
        ),
    )


class EvidenceAgentRuntime(AbstractContextManager):
    """Reusable dependencies; each invoke owns a fresh workspace and ledger."""

    def __init__(
        self,
        model: BaseChatModel,
        providers: tuple[SearchProvider, SearchProvider],
        inspectors: tuple[SourceInspector, SourceInspector],
        *,
        document_fetcher: DocumentFetcher | None = None,
        html_extractor: Callable = extract_html,
        pdf_extractor: Callable = extract_pdf,
        numerical_tools: Sequence[BaseTool] = (
            calculate_mean,
            calculate_percentage_change,
            calculate_accuracy,
        ),
        owned_backends: tuple[object, ...] = (),
    ) -> None:
        self.model = model
        self.providers = providers
        self.inspectors = inspectors
        self.document_fetcher = document_fetcher
        self.html_extractor = html_extractor
        self.pdf_extractor = pdf_extractor
        self.numerical_tools = tuple(numerical_tools)
        self.owned_backends = owned_backends

    def invoke(
        self,
        question: str | dict,
        *,
        seeded_sources: Sequence[SeededSource] = (),
        max_acquisition_model_calls: int = 10,
        max_tool_calls: int = 15,
        max_document_attempts: int = 2,
        max_claim_generation_calls: int = 1,
        include_reasoning_history: bool = True,
        captured_at: datetime | None = None,
    ) -> EvidenceResearchResult:
        if max_claim_generation_calls != 1:
            raise ValueError(
                "this workflow supports exactly one claim-generation invocation"
            )
        if isinstance(question, str):
            values = {"question": question}
        elif isinstance(question, dict):
            values = dict(question)
        else:
            raise TypeError("question must be a string or mapping")
        values.setdefault("max_model_calls", max_acquisition_model_calls)
        values.setdefault("max_tool_calls", max_tool_calls)
        values.setdefault("include_reasoning_history", include_reasoning_history)
        validated = AgentQuestionInput.model_validate(values)
        workspace = SourceWorkspace(max_document_attempts=max_document_attempts)
        ledger = EvidenceLedger(workspace.run_id)
        for seed in seeded_sources:
            workspace.seed(seed.reference, seed.provenance)
        owns_fetcher = self.document_fetcher is None
        fetcher = self.document_fetcher or DocumentFetcher()
        pending_reads: dict[str, tuple[str, dict[str, object], ToolMessage]] = {}
        registration_errors: list[str] = []
        acquisition_model_latencies_ms: list[float] = []
        workflow_started = perf_counter()

        tools = (
            *self.numerical_tools,
            *create_inspection_retrieval_tools(
                workspace=workspace,
                wikipedia_provider=self.providers[0],
                scholarly_provider=self.providers[1],
                wikipedia_inspector=self.inspectors[0],
                openalex_inspector=self.inspectors[1],
                document_fetcher=fetcher,
                html_extractor=self.html_extractor,
                pdf_extractor=self.pdf_extractor,
            ),
        )

        def register_tool_result(call, result: ToolMessage) -> None:
            if call.get("name") != "read_source_sections" or result.status == "error":
                return
            source_artifact = result.artifact
            if not isinstance(source_artifact, dict) or not isinstance(
                result.content, str
            ):
                return
            call_id = result.tool_call_id
            try:
                ids = ledger.register_section_read_result(
                    workspace,
                    content=result.content,
                    artifact=source_artifact,
                    tool_call_id=call_id,
                    expected_tool_call_id=call.get("id"),
                    delivery_status="unknown",
                )
            except EvidenceLedgerError as exc:
                registration_errors.append(type(exc).__name__)
                workspace.events.append(
                    {
                        "operation": "evidence_registration",
                        "tool_call_id": call_id,
                        "outcome": type(exc).__name__,
                    }
                )
                return
            result.artifact = {
                **source_artifact,
                "registered_evidence_ids": list(ids),
                "delivery_status": "unknown",
            }
            pending_reads[call_id] = (result.content, source_artifact, result)
            workspace.events.append(
                {
                    "operation": "evidence_registration",
                    "tool_call_id": call_id,
                    "outcome": "registered",
                    "evidence_ids": list(ids),
                }
            )

        def observe_model_response(
            context: Sequence[AnyMessage], _response: AIMessage, latency_ms: float
        ) -> None:
            acquisition_model_latencies_ms.append(round(latency_ms, 2))
            included_tool_ids = {
                message.tool_call_id
                for message in context
                if isinstance(message, ToolMessage)
                and message.name == "read_source_sections"
            }
            for call_id in sorted(included_tool_ids & pending_reads.keys()):
                content, artifact, tool_message = pending_reads[call_id]
                try:
                    ledger.register_section_read_result(
                        workspace,
                        content=content,
                        artifact=artifact,
                        tool_call_id=call_id,
                        expected_tool_call_id=call_id,
                        delivery_status="delivered",
                    )
                except EvidenceLedgerError as exc:
                    registration_errors.append(type(exc).__name__)
                    continue
                tool_message.artifact = {
                    **tool_message.artifact,
                    "delivery_status": "included_in_successful_acquisition_invocation",
                }

        own_http = owns_fetcher
        try:
            graph = build_agent_graph(
                self.model,
                tools,
                after_tool_call=register_tool_result,
                on_model_response=observe_model_response,
            )
            state = graph.invoke(
                initial_agent_state(
                    validated.question,
                    max_model_calls=validated.max_model_calls,
                    max_tool_calls=validated.max_tool_calls,
                    include_reasoning_history=validated.include_reasoning_history,
                    system_policy=INSPECTION_AGENT_POLICY,
                )
            )
        finally:
            if own_http:
                fetcher.close()

        snapshot = ledger.snapshot(captured_at)
        evidence_gaps: list[str] = []
        context = None
        claim_status: Literal[
            "generated",
            "skipped_no_evidence",
            "skipped_acquisition_incomplete",
            "invocation_failed",
            "context_failed",
            "parse_failed",
            "validation_failed",
            "registration_failed",
        ]
        claim_limitations: list[str] = list(registration_errors)
        claim_tokens_in: int | None = None
        claim_tokens_out: int | None = None
        claim_latency: float | None = None
        claim_generation_invoked = False
        claim_proposal: ClaimGenerationResult | None = None
        claim_context_status: Literal[
            "not_prepared", "prepared", "delivery_unknown", "response_received"
        ] = "not_prepared"
        if state["status"] != "completed":
            claim_status = "skipped_acquisition_incomplete"
            claim_tokens_in = 0
            claim_tokens_out = 0
            claim_limitations.append(
                f"Acquisition ended with status {state['status']}."
            )
        elif not snapshot.evidence:
            claim_status = "skipped_no_evidence"
            claim_tokens_in = 0
            claim_tokens_out = 0
            if (
                workspace.search_requests
                or workspace.inspections_requested
                or workspace.entries
            ):
                evidence_gaps.append(
                    "No exact nonempty section-reading passages were registered."
                )
        else:
            evidence_source_ids = {item.passage.source_id for item in snapshot.evidence}
            try:
                context = prepare_evidence_context(
                    validated.question,
                    snapshot,
                    [record.evidence_id for record in snapshot.evidence],
                    source_metadata=[
                        entry.inspected
                        for key, entry in workspace.entries.items()
                        if key in evidence_source_ids
                    ],
                    limits=EvidenceContextLimits(),
                )
            except ClaimGenerationError as exc:
                claim_status = "context_failed"
                claim_tokens_in = 0
                claim_tokens_out = 0
                claim_limitations.append(type(exc).__name__)
            else:
                claim_context_status = "prepared"
                claim_generation_invoked = True
                invocation = invoke_claim_generation(
                    create_claim_generation_chain(self.model), context
                )
                claim_latency = invocation.latency_ms
                claim_context_status = invocation.context_status
                if invocation.status == "invocation_failure":
                    claim_status = "invocation_failed"
                    claim_limitations.append(
                        f"Claim-generation invocation failed: {invocation.error_type}."
                    )
                else:
                    raw = (
                        invocation.output.get("raw")
                        if isinstance(invocation.output, dict)
                        else None
                    )
                    usage = getattr(raw, "usage_metadata", None)
                    if usage:
                        claim_tokens_in = usage.get("input_tokens")
                        claim_tokens_out = usage.get("output_tokens")
                    try:
                        proposal = parse_claim_generation_output(invocation.output)
                        claim_proposal = proposal
                    except ClaimGenerationError as exc:
                        claim_status = "parse_failed"
                        claim_limitations.append(type(exc).__name__)
                    else:
                        try:
                            validate_claim_proposal(proposal, context, ledger)
                        except ClaimGenerationError as exc:
                            claim_status = "validation_failed"
                            claim_limitations.append(type(exc).__name__)
                        else:
                            try:
                                registration = register_claim_proposal(
                                    proposal,
                                    context,
                                    ledger,
                                    model_name=getattr(self.model, "model", None),
                                )
                            except ClaimGenerationError as exc:
                                claim_status = "registration_failed"
                                claim_limitations.append(type(exc).__name__)
                            else:
                                claim_status = "generated"
                                claim_limitations.extend(
                                    registration.evidence_limitations
                                )
                                if proposal.insufficient_evidence:
                                    evidence_gaps.extend(proposal.evidence_limitations)

        snapshot = ledger.snapshot(captured_at)
        workspace_summary = workspace.summary()
        assessment = assess_ledger_structure(snapshot, claim_proposal)
        acquisition_calls = state["model_calls"]
        total_input = _sum_usage(state.get("input_tokens"), claim_tokens_in)
        total_output = _sum_usage(state.get("output_tokens"), claim_tokens_out)
        tool_messages = [
            message for message in state["messages"] if isinstance(message, ToolMessage)
        ]
        trace_summary = {
            "message_count": len(state["messages"]),
            "tool_message_count": len(tool_messages),
            "trace_complete": state["trace_complete"],
            "history_protocol_valid": state["history_protocol_valid"],
            "usage_complete": state["usage_complete"],
            "tool_errors": state["tool_errors"],
            "rejected_tool_calls": state["rejected_tool_calls"],
            "registration_errors": registration_errors,
        }
        resources = {
            "acquisition_model_invocations": acquisition_calls,
            "acquisition_model_latency_ms": round(
                sum(acquisition_model_latencies_ms), 2
            ),
            "claim_generation_invocations": int(claim_generation_invoked),
            "maximum_total_model_invocations": max_acquisition_model_calls
            + max_claim_generation_calls,
            "admitted_tool_requests": state["tool_calls"],
            "rejected_tool_requests": state["rejected_tool_calls"],
            "document_attempts": workspace.document_attempts,
            "search_tool_requests": workspace_summary["counters"]["search_requests"],
            "search_http_requests": workspace.search_http_requests,
            "inspection_requests": workspace.inspection_http_requests,
            "document_http_requests": workspace.document_http_requests,
            "canonical_evidence_records": len(snapshot.evidence),
            "acquisition_observations": len(snapshot.acquisitions),
            "sections_actually_read": workspace_summary["counters"]["sections_read"],
            "claim_context_included": len(context.included_evidence_ids)
            if context
            else 0,
            "claim_context_omitted": len(context.omitted_evidence) if context else 0,
            "claim_context_characters": context.rendered_characters if context else 0,
            "proposed_claims": (
                len(claim_proposal.claims)
                if claim_proposal
                else 0
                if claim_status
                in {"skipped_no_evidence", "skipped_acquisition_incomplete"}
                else None
            ),
            "proposed_relationships": (
                sum(len(claim.relationships) for claim in claim_proposal.claims)
                if claim_proposal
                else 0
                if claim_status
                in {"skipped_no_evidence", "skipped_acquisition_incomplete"}
                else None
            ),
            "registered_claims": len(snapshot.claims),
            "registered_relationships": len(snapshot.relationships),
            "acquisition_input_tokens": state.get("input_tokens"),
            "acquisition_output_tokens": state.get("output_tokens"),
            "claim_generation_input_tokens": claim_tokens_in,
            "claim_generation_output_tokens": claim_tokens_out,
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "total_tokens": _sum_usage(total_input, total_output),
            "claim_generation_latency_ms": claim_latency,
            "end_to_end_latency_ms": round(
                (perf_counter() - workflow_started) * 1000, 2
            ),
            "provider_reported_usage": [
                {
                    "source_id": item["source_id"],
                    "value": source.get("provider_usage_value"),
                    "unit": source.get("provider_usage_unit"),
                }
                for item in workspace_summary.get("sources", [])
                for source in [item]
                if source.get("provider_usage_value") is not None
            ]
            or None,
        }
        overall = (
            "partial_acquisition"
            if state["status"] != "completed"
            else "claim_generation_failed"
            if claim_status
            in {
                "invocation_failed",
                "context_failed",
                "parse_failed",
                "validation_failed",
                "registration_failed",
            }
            else "completed"
        )
        return EvidenceResearchResult(
            run_id=workspace.run_id,
            research_question=validated.question,
            acquisition_answer=state.get("answer"),
            acquisition_status=state["status"],
            acquisition_trace_complete=state["trace_complete"],
            claim_generation_status=claim_status,
            claim_generation_limitations=tuple(dict.fromkeys(claim_limitations)),
            claim_generation_context_status=claim_context_status,
            evidence_gaps=tuple(dict.fromkeys(evidence_gaps)),
            evidence_context=context,
            claim_proposal=claim_proposal,
            structural_assessment=assessment,
            source_workspace_summary=workspace_summary,
            evidence_ledger=snapshot,
            acquisition_trace_summary=trace_summary,
            acquisition_trace=_capture_trace(state["messages"]),
            resources=resources,
            overall_status=overall,
        )

    def close(self) -> None:
        for backend in getattr(self, "owned_backends", ()):
            close = getattr(backend, "close", None)
            if close is not None:
                close()

    def __enter__(self):
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _sum_usage(left, right):
    return left + right if left is not None and right is not None else None


def _capture_trace(messages: Sequence[AnyMessage]) -> tuple[dict[str, object], ...]:
    """Keep protocol evidence and bounded visible text, excluding raw reasoning."""
    captured = []
    for message in messages:
        if isinstance(message, (HumanMessage, SystemMessage)):
            continue
        if isinstance(message, AIMessage):
            captured.append(
                {
                    "role": "assistant",
                    "visible_text": str(message.text),
                    "tool_calls": [
                        {
                            "id": call.get("id"),
                            "name": call.get("name"),
                            "arguments": call.get("args"),
                        }
                        for call in message.tool_calls
                    ],
                    "invalid_tool_calls": [
                        {"name": call.get("name"), "error": call.get("error")}
                        for call in message.invalid_tool_calls
                    ],
                }
            )
        elif isinstance(message, ToolMessage):
            captured.append(
                {
                    "role": "tool",
                    "name": message.name,
                    "tool_call_id": message.tool_call_id,
                    "status": message.status,
                    "content": str(message.content),
                    "artifact": _capture_artifact(message.artifact),
                }
            )
    return tuple(captured)


def _capture_artifact(value):
    """Bound third-party strings in trace artifacts; model-visible content stays exact."""
    if isinstance(value, dict):
        return {key: _capture_artifact(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_capture_artifact(item) for item in value]
    if isinstance(value, str):
        if value.startswith(("https://", "http://")):
            return sanitize_url(value)
        if len(value) > 1200:
            return value[:1200] + " [application trace artifact shortened]"
    return value


def build_evidence_agent(
    model: BaseChatModel,
    *,
    wikipedia_provider: SearchProvider | None = None,
    scholarly_provider: SearchProvider | None = None,
    wikipedia_inspector: SourceInspector | None = None,
    openalex_inspector: SourceInspector | None = None,
    document_fetcher: DocumentFetcher | None = None,
    html_extractor: Callable = extract_html,
    pdf_extractor: Callable = extract_pdf,
    numerical_tools: Sequence[BaseTool] = (
        calculate_mean,
        calculate_percentage_change,
        calculate_accuracy,
    ),
) -> EvidenceAgentRuntime:
    """Construct the evidence-enabled runtime; default HTTP clients are owned."""
    wiki = wikipedia_provider or WikipediaSearchProvider()
    openalex = scholarly_provider or OpenAlexSearchProvider()
    wiki_inspector = wikipedia_inspector or WikipediaInspector()
    oa_inspector = openalex_inspector or OpenAlexInspector()
    owned = tuple(
        backend
        for backend, injected in (
            (wiki, wikipedia_provider),
            (openalex, scholarly_provider),
            (wiki_inspector, wikipedia_inspector),
            (oa_inspector, openalex_inspector),
        )
        if injected is None
    )
    runtime = EvidenceAgentRuntime(
        model,
        (wiki, openalex),
        (wiki_inspector, oa_inspector),
        document_fetcher=document_fetcher,
        html_extractor=html_extractor,
        pdf_extractor=pdf_extractor,
        numerical_tools=numerical_tools,
        owned_backends=owned,
    )
    return runtime
