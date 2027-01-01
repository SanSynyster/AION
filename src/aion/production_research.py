"""Production adapters connecting existing AION research capabilities to plans.

The plan executor remains capability-agnostic. This module owns one runtime's
workspace, ledger, provider clients, and adapters for that runtime only.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from time import perf_counter
from uuid import uuid4

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, ConfigDict, Field

from aion.claim_generation import (
    ClaimGenerationError,
    create_claim_generation_chain,
    invoke_claim_generation,
    parse_claim_generation_output,
    prepare_evidence_context,
    register_claim_proposal,
)
from aion.config import ModelConfig
from aion.evidence_agent import StructuralClaimAssessment, assess_ledger_structure
from aion.evidence_ledger import EvidenceLedger, EvidenceLedgerSnapshot
from aion.models import create_chat_model
from aion.operation_recovery import SQLiteOperationStore, TrackedActionHandler
from aion.plan_executor import (
    ActionOutcome,
    CandidateSourcesOutput,
    ClaimGenerationOutput,
    ExpectedActionFailure,
    ExtractedDocumentOutput,
    InspectedSourceOutput,
    NumericalResultOutput,
    PlanExecutionBudget,
    PlanExecutionResult,
    ResearchPlanExecutor,
    ReturnedPassageDescriptor,
    ReturnedPassagesOutput,
    SectionDescriptor,
    SectionInventoryOutput,
    SourceCandidate,
    StepResourceMeasurements,
)
from aion.research_plans import (
    ClaimInputs,
    ExecutableResearchPlan,
    ListSectionInputs,
    ReadSectionInputs,
    SearchInputs,
    SourceInputs,
)
from aion.retrieval import (
    DocumentFetcher,
    OpenAlexInspector,
    OpenAlexSearchProvider,
    RetrievalError,
    SourceWorkspace,
    WikipediaInspector,
    WikipediaSearchProvider,
    create_inspection_retrieval_tools,
)
from aion.retrieval.actions import CorpusRetrievalActionHandlers
from aion.retrieval.dense import DenseIndexManager
from aion.retrieval.errors import RetrievalAccessError
from aion.retrieval.hybrid import HybridRetriever
from aion.retrieval.lifecycle_actions import CanonicalCorpusLifecycleHandlers
from aion.retrieval.workspace import SourceWorkspaceSnapshot
from aion.tools import (
    ToolDomainError,
    calculate_accuracy,
    calculate_mean,
    calculate_percentage_change,
)


class ProductionResearchResult(BaseModel):
    """Compact plan result plus application-managed run evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    execution: PlanExecutionResult
    workspace_summary: dict[str, object]
    evidence_ledger: EvidenceLedgerSnapshot
    structural_assessment: StructuralClaimAssessment
    claim_generation_outcomes: tuple[dict[str, object], ...] = ()
    limitations: tuple[str, ...] = ()
    end_to_end_elapsed_ms: float = Field(ge=0)


def _zero_resources(**kwargs) -> StepResourceMeasurements:
    return StepResourceMeasurements(
        model_invocations=0,
        tool_requests=0,
        http_requests=0,
        input_tokens=0,
        output_tokens=0,
        **kwargs,
    )


class _DeniedExternalDependency:
    """Network-free stand-in used by explicitly restricted research runs."""

    def __init__(self, provider: str) -> None:
        self.provider = provider
        self.last_request_count = 0
        self.last_request_http_statuses: tuple[int, ...] = ()

    def _deny(self, *_args, **_kwargs):
        raise RetrievalAccessError(
            self.provider, "external capability is disabled for this run"
        )

    search = _deny
    inspect = _deny
    fetch = _deny

    def close(self) -> None:
        return None


class ProductionResearchRuntime(AbstractContextManager):
    """One run's source/evidence state and injected or internally owned clients."""

    def __init__(
        self,
        *,
        run_id: str | None = None,
        wikipedia_provider=None,
        scholarly_provider=None,
        wikipedia_inspector=None,
        openalex_inspector=None,
        document_fetcher=None,
        corpus_store=None,
        dense_index_manager: DenseIndexManager | None = None,
        embedding_provider=None,
        reranker_provider=None,
        claim_model: BaseChatModel | None = None,
        model_factory: Callable[[], BaseChatModel] | None = None,
        seeded_sources: Sequence[tuple[object, str]] = (),
        html_extractor=None,
        pdf_extractor=None,
        operation_store: SQLiteOperationStore | None = None,
        fail_after_operation_outcome=None,
        external_capabilities_enabled: bool = True,
    ) -> None:
        self.run_id = run_id or uuid4().hex
        if not self.run_id.strip():
            raise ValueError("run_id must be nonempty")
        self.workspace = SourceWorkspace(run_id=self.run_id, max_document_attempts=2)
        self.ledger = EvidenceLedger(self.run_id)
        self._owned: list[object] = []
        self._closed = False
        self._executed = False
        self.operation_store = operation_store
        self.operation_session_id = self.run_id
        self.fail_after_operation_outcome = fail_after_operation_outcome
        self.external_capabilities_enabled = external_capabilities_enabled
        self.claim_model = claim_model
        self.model_factory = model_factory or (lambda: create_chat_model(ModelConfig()))
        self._owns_claim_model = False
        self.claim_generation_outcomes: list[dict[str, object]] = []
        self.last_action_outputs: dict[str, object] = {}
        self.last_action_failures: dict[str, dict[str, str]] = {}
        self._claim_invocations = 0
        self._claim_attempted = False
        self.model_invocation_records: list[dict[str, object]] = []
        self._corpus_action_handlers = []
        self._lifecycle_action_handlers = []
        self._model_invocation_timeout_seconds = 180.0
        self._investigation_deadline = None
        self._model_execution_kind = "simulated"
        self._html_extractor = html_extractor
        self._pdf_extractor = pdf_extractor
        if (
            dense_index_manager is not None
            and corpus_store is not None
            and dense_index_manager.store is not corpus_store
        ):
            raise ValueError("dense index manager must use the configured corpus store")
        self.corpus_store = corpus_store or (
            dense_index_manager.store if dense_index_manager is not None else None
        )
        self.dense_index_manager = dense_index_manager
        self.reranker_provider = reranker_provider
        if (
            self.dense_index_manager is None
            and self.corpus_store is not None
            and embedding_provider is not None
        ):
            self.dense_index_manager = DenseIndexManager(
                self.corpus_store, embedding_provider
            )

        def obtain(value, factory):
            if value is not None:
                return value
            instance = factory()
            self._owned.append(instance)
            return instance

        if external_capabilities_enabled:
            self.wikipedia_provider = obtain(
                wikipedia_provider, WikipediaSearchProvider
            )
            self.scholarly_provider = obtain(scholarly_provider, OpenAlexSearchProvider)
            self.wikipedia_inspector = obtain(wikipedia_inspector, WikipediaInspector)
            self.openalex_inspector = obtain(openalex_inspector, OpenAlexInspector)
            self.document_fetcher = obtain(document_fetcher, DocumentFetcher)
        else:
            # Do not even construct default network clients for a restricted run.
            self.wikipedia_provider = _DeniedExternalDependency("wikipedia")
            self.scholarly_provider = _DeniedExternalDependency("openalex")
            self.wikipedia_inspector = _DeniedExternalDependency("wikipedia")
            self.openalex_inspector = _DeniedExternalDependency("openalex")
            self.document_fetcher = _DeniedExternalDependency("document")
        for reference, provenance in seeded_sources:
            self.workspace.seed(reference, provenance)
        kwargs = {}
        if html_extractor is not None:
            kwargs["html_extractor"] = html_extractor
        if pdf_extractor is not None:
            kwargs["pdf_extractor"] = pdf_extractor
        tools = create_inspection_retrieval_tools(
            workspace=self.workspace,
            wikipedia_provider=self.wikipedia_provider,
            scholarly_provider=self.scholarly_provider,
            wikipedia_inspector=self.wikipedia_inspector,
            openalex_inspector=self.openalex_inspector,
            document_fetcher=self.document_fetcher,
            **kwargs,
        )
        self.tools = {item.name: item for item in tools}
        self._handlers = self._make_handlers()

    def restore_application_state(
        self,
        workspace_snapshot: SourceWorkspaceSnapshot,
        evidence_snapshot: EvidenceLedgerSnapshot,
        *,
        claim_generation_invocations: int = 0,
        claim_attempted: bool = False,
        claim_generation_outcomes: Sequence[dict] = (),
        model_invocation_records: Sequence[dict] = (),
    ) -> None:
        """Restore validated research data while retaining fresh runtime clients."""
        if (
            workspace_snapshot.run_id != self.run_id
            or evidence_snapshot.run_id != self.run_id
        ):
            raise ValueError(
                "restored workspace and evidence must match runtime run_id"
            )
        workspace = SourceWorkspace.from_snapshot(workspace_snapshot)
        ledger = EvidenceLedger.from_snapshot(evidence_snapshot, workspace)
        self.workspace = workspace
        self.ledger = ledger
        tools = create_inspection_retrieval_tools(
            workspace=self.workspace,
            wikipedia_provider=self.wikipedia_provider,
            scholarly_provider=self.scholarly_provider,
            wikipedia_inspector=self.wikipedia_inspector,
            openalex_inspector=self.openalex_inspector,
            document_fetcher=self.document_fetcher,
            **(
                {"html_extractor": self._html_extractor}
                if self._html_extractor is not None
                else {}
            ),
            **(
                {"pdf_extractor": self._pdf_extractor}
                if self._pdf_extractor is not None
                else {}
            ),
        )
        self.tools = {item.name: item for item in tools}
        # Existing action closures keep these handler instances. Update their
        # state references in place so an in-flight executor also sees a
        # restored workspace/ledger after completed-operation recovery.
        for handler in self._corpus_action_handlers:
            handler.workspace = workspace
            handler.ledger = ledger
        for handler in self._lifecycle_action_handlers:
            handler.workspace = workspace
        self._claim_invocations = claim_generation_invocations
        self._claim_attempted = claim_attempted
        self.claim_generation_outcomes = [
            dict(item) for item in claim_generation_outcomes
        ]
        self.model_invocation_records = [
            dict(item) for item in model_invocation_records
        ]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for backend in reversed(self._owned):
            close = getattr(backend, "close", None)
            if close is not None:
                close()
        if self._owns_claim_model and self.claim_model is not None:
            close = getattr(self.claim_model, "close", None)
            if close is not None:
                close()

    @property
    def handlers(self):
        return self._operation_aware_handlers()

    def _operation_aware_handlers(self):
        if self.operation_store is None:
            return dict(self._handlers)
        handlers = {
            action: TrackedActionHandler(
                handler,
                production=self,
                store=self.operation_store,
                session_id=self.operation_session_id,
                fail_after_outcome=self.fail_after_operation_outcome,
            )
            for action, handler in self._handlers.items()
        }
        return handlers

    def configure_operation_recovery(
        self,
        store: SQLiteOperationStore,
        *,
        session_id: str,
        fail_after_outcome=None,
    ) -> None:
        """Attach optional application-owned operation persistence to this run."""
        if self._executed:
            raise RuntimeError("operation recovery must be configured before execution")
        self.operation_store = store
        self.operation_session_id = session_id
        self.fail_after_operation_outcome = fail_after_outcome

    def restrict_external_capabilities(self) -> None:
        """Deny external provider actions at dispatch for restricted runs."""
        if self._executed:
            raise RuntimeError("external capabilities cannot change after execution")
        for name in (
            "wikipedia_provider",
            "scholarly_provider",
            "wikipedia_inspector",
            "openalex_inspector",
            "document_fetcher",
        ):
            dependency = getattr(self, name)
            if dependency in self._owned:
                close = getattr(dependency, "close", None)
                if close is not None:
                    close()
                self._owned.remove(dependency)
            provider = getattr(dependency, "provider", name)
            setattr(self, name, _DeniedExternalDependency(provider))
        self.external_capabilities_enabled = False
        self.tools = create_inspection_retrieval_tools(
            workspace=self.workspace,
            wikipedia_provider=self.wikipedia_provider,
            scholarly_provider=self.scholarly_provider,
            wikipedia_inspector=self.wikipedia_inspector,
            openalex_inspector=self.openalex_inspector,
            document_fetcher=self.document_fetcher,
            **(
                {"html_extractor": self._html_extractor}
                if self._html_extractor is not None
                else {}
            ),
            **(
                {"pdf_extractor": self._pdf_extractor}
                if self._pdf_extractor is not None
                else {}
            ),
        )
        self.tools = {item.name: item for item in self.tools}
        self._handlers = self._make_handlers()

    def restore_workspace_and_ledger(
        self,
        workspace_snapshot: SourceWorkspaceSnapshot,
        evidence_snapshot: EvidenceLedgerSnapshot,
    ) -> None:
        """Restore validated operation effects without resetting invocation history."""
        self.restore_application_state(
            workspace_snapshot,
            evidence_snapshot,
            claim_generation_invocations=self._claim_invocations,
            claim_attempted=self._claim_attempted,
            claim_generation_outcomes=tuple(self.claim_generation_outcomes),
            model_invocation_records=tuple(self.model_invocation_records),
        )

    def _invoke_tool(self, name: str, **kwargs):
        try:
            operation = self.tools[name].func
            # The tool function is wrapped in an agent-only counter that labels
            # returned text as model-facing. A plan action has no ToolMessage
            # delivery boundary, so call the same underlying operation without
            # recording fictitious tool/model visibility counters.
            operation = getattr(operation, "__wrapped__", operation)
            return operation(**kwargs)
        except RetrievalError as exc:
            raise ExpectedActionFailure(
                type(exc).__name__,
                str(exc),
                resources=StepResourceMeasurements(
                    model_invocations=0,
                    tool_requests=0,
                    http_requests=None,
                    input_tokens=0,
                    output_tokens=0,
                ),
            ) from exc

    def _make_handlers(self):
        def search(tool_name):
            def handle(step, inputs: SearchInputs, context):
                started = perf_counter()
                _content, artifact = self._invoke_tool(
                    tool_name, query=inputs.query, limit=inputs.limit
                )
                keys = tuple(artifact.get("candidate_source_ids", ()))
                entries = [self.workspace.resolve(key) for key in keys]
                candidates = tuple(
                    SourceCandidate(
                        source_id=entry.key, title=entry.inspected.source.title
                    )
                    for entry in entries
                )[: inputs.limit]
                http_count = 1
                return ActionOutcome(
                    output=CandidateSourcesOutput(
                        output_type="candidate_sources", candidates=candidates
                    ),
                    limitations=("Search ranking does not establish source quality.",),
                    resources=StepResourceMeasurements(
                        model_invocations=0,
                        tool_requests=0,
                        http_requests=http_count,
                        input_tokens=0,
                        output_tokens=0,
                        elapsed_ms=(perf_counter() - started) * 1000,
                    ),
                )

            return handle

        def inspect(step, inputs: SourceInputs, context):
            started = perf_counter()
            before = self.workspace.inspection_http_requests
            self._invoke_tool("inspect_source", source_id=inputs.source_id)
            entry = self.workspace.resolve(inputs.source_id)
            return ActionOutcome(
                output=InspectedSourceOutput(
                    output_type="inspected_source",
                    source_id=entry.key,
                    title=entry.inspected.source.title,
                ),
                limitations=entry.inspected.limitations,
                resources=StepResourceMeasurements(
                    model_invocations=0,
                    tool_requests=0,
                    http_requests=self.workspace.inspection_http_requests - before,
                    input_tokens=0,
                    output_tokens=0,
                    elapsed_ms=(perf_counter() - started) * 1000,
                ),
            )

        def retrieve(step, inputs: SourceInputs, context):
            started = perf_counter()
            before = self.workspace.document_http_requests
            _, _artifact = self._invoke_tool(
                "retrieve_document", source_id=inputs.source_id
            )
            entry = self.workspace.resolve(inputs.source_id)
            sections = entry.inspected.sections
            return ActionOutcome(
                output=ExtractedDocumentOutput(
                    output_type="extracted_document",
                    document_id=f"document:{entry.key}:{entry.inspected.revision_id or entry.inspected.document_format or 'retrieved'}",
                    source_id=entry.key,
                    version_id=(
                        entry.selected_location.location.version
                        if entry.selected_location
                        else None
                    ),
                    detected_format=entry.inspected.document_format,
                    page_count=entry.inspected.document_page_count,
                    readable_text_available=bool(sections),
                ),
                limitations=entry.inspected.limitations,
                resources=StepResourceMeasurements(
                    model_invocations=0,
                    tool_requests=0,
                    http_requests=self.workspace.document_http_requests - before,
                    input_tokens=0,
                    output_tokens=0,
                    elapsed_ms=(perf_counter() - started) * 1000,
                ),
            )

        def inventory(step, inputs: ListSectionInputs, context):
            self._invoke_tool(
                "list_source_sections",
                source_id=inputs.source_id,
                offset=inputs.offset,
                limit=inputs.limit,
            )
            entry = self.workspace.resolve(inputs.source_id)
            sections = entry.inspected.sections[
                inputs.offset : inputs.offset + inputs.limit
            ]
            return ActionOutcome(
                output=SectionInventoryOutput(
                    output_type="section_inventory",
                    source_id=entry.key,
                    sections=tuple(
                        SectionDescriptor(
                            section_id=item.section_id,
                            heading=item.heading,
                            content_type=item.section_type,
                            page_number=item.page_start,
                        )
                        for item in sections
                    ),
                ),
                limitations=entry.inspected.limitations,
                resources=_zero_resources(),
            )

        def read(step, inputs: ReadSectionInputs, context):
            started = perf_counter()
            content, artifact = self._invoke_tool(
                "read_source_sections",
                source_id=inputs.source_id,
                section_ids=list(inputs.section_ids),
                max_chars=inputs.max_characters,
            )
            event_id = f"plan-step:{context.run_id}:{context.plan_id}:{step.step_id}"
            try:
                evidence_ids = self.ledger.register_application_section_read_result(
                    self.workspace,
                    content=content,
                    artifact=artifact,
                    execution_id=event_id,
                )
            except ValueError as exc:
                raise ExpectedActionFailure(
                    "passage_registration_failure",
                    "returned passage failed ledger validation",
                    resources=_zero_resources(http_requests=0),
                ) from exc
            descriptors = tuple(
                ReturnedPassageDescriptor(
                    passage_id=f"passage:{ref['section_id']}:{ref['offset_start']}:{ref['offset_end']}",
                    section_id=str(ref["section_id"]),
                    page_number=ref.get("page_start"),
                )
                for ref in artifact["passages"]
            )
            return ActionOutcome(
                output=ReturnedPassagesOutput(
                    output_type="returned_passages",
                    source_id=inputs.source_id,
                    passages=descriptors,
                    registered_evidence_ids=evidence_ids,
                ),
                limitations=(
                    "Passages are application-acquired; model delivery is not asserted.",
                ),
                resources=StepResourceMeasurements(
                    model_invocations=0,
                    tool_requests=0,
                    http_requests=0,
                    input_tokens=0,
                    output_tokens=0,
                    elapsed_ms=(perf_counter() - started) * 1000,
                ),
            )

        def numerical(name):
            def handle(step, inputs, context):
                try:
                    if name == "calculate_mean":
                        value = calculate_mean.invoke({"values": list(inputs.values)})
                    elif name == "calculate_percentage_change":
                        value = calculate_percentage_change.invoke(
                            {
                                "old_value": inputs.old_value,
                                "new_value": inputs.new_value,
                            }
                        )
                    else:
                        value = calculate_accuracy.invoke(
                            {
                                "correct_predictions": inputs.correct_predictions,
                                "total_predictions": inputs.total_predictions,
                            }
                        )
                except ToolDomainError as exc:
                    raise ExpectedActionFailure(
                        "numerical_domain_error", str(exc), resources=_zero_resources()
                    ) from exc
                return ActionOutcome(
                    output=NumericalResultOutput(
                        output_type="numerical_result", value=value
                    ),
                    resources=_zero_resources(),
                )

            return handle

        def claims(step, inputs: ClaimInputs, context):
            if self._claim_attempted:
                raise ExpectedActionFailure(
                    "claim_generation_budget_exhausted",
                    "one claim-generation invocation is allowed per run",
                    resources=_zero_resources(),
                )
            ids = tuple(inputs.evidence_ids)
            if not ids:
                raise ExpectedActionFailure(
                    "no_registered_evidence",
                    "claim generation requires registered evidence",
                    resources=_zero_resources(),
                )
            self._claim_attempted = True
            sources = tuple(
                entry.inspected
                for entry in self.workspace.entries.values()
                if any(
                    self.ledger.get_evidence(eid).passage.source_id == entry.key
                    for eid in ids
                )
            )
            try:
                prepared = prepare_evidence_context(
                    inputs.research_question, self.ledger, ids, source_metadata=sources
                )
            except ClaimGenerationError as exc:
                self.claim_generation_outcomes.append(
                    {"status": "context_failed", "error_type": type(exc).__name__}
                )
                raise ExpectedActionFailure(
                    "evidence_context_failure", str(exc), resources=_zero_resources()
                ) from exc
            if not prepared.included_evidence_ids:
                raise ExpectedActionFailure(
                    "no_eligible_evidence",
                    "no complete evidence passage fit the claim context",
                    resources=_zero_resources(),
                )
            if self.claim_model is None:
                self.claim_model = self.model_factory()
                self._owns_claim_model = True
            chain = create_claim_generation_chain(self.claim_model)
            self._claim_invocations += 1
            invocation_started = time.monotonic()
            remaining = self._model_invocation_timeout_seconds
            if self._investigation_deadline is not None:
                remaining = min(
                    remaining, self._investigation_deadline - invocation_started
                )
            if remaining <= 0:
                raise ExpectedActionFailure(
                    "overall_deadline_reached",
                    "overall investigation deadline elapsed before claim generation",
                    resources=StepResourceMeasurements(
                        model_invocations=0,
                        tool_requests=0,
                        http_requests=0,
                        input_tokens=None,
                        output_tokens=None,
                        elapsed_ms=0,
                    ),
                )
            result_queue = queue.Queue(maxsize=1)

            def invoke_claim():
                try:
                    result_queue.put(
                        ("result", invoke_claim_generation(chain, prepared))
                    )
                except Exception as exc:  # noqa: BLE001 - transferred to action handler
                    result_queue.put(("error", exc))

            threading.Thread(
                target=invoke_claim, name="aion-claim-generation", daemon=True
            ).start()
            try:
                kind, response = result_queue.get(timeout=remaining)
            except queue.Empty as exc:
                elapsed_ms = (time.monotonic() - invocation_started) * 1000
                self.model_invocation_records.append(
                    {
                        "purpose": "claim_generation",
                        "model_identity": _safe_model_identity(self.claim_model),
                        "execution": self._model_execution_kind,
                        "status": "caller_wait_timeout",
                        "input_tokens": None,
                        "output_tokens": None,
                        "total_tokens": None,
                        "elapsed_seconds": elapsed_ms / 1000,
                        "deadline_seconds": remaining,
                        "deadline_outcome": "timeout",
                        "server_execution_status": "unknown",
                    }
                )
                raise ExpectedActionFailure(
                    "claim_generation_timeout",
                    "claim-generation caller wait deadline expired; server state is unknown",
                    resources=StepResourceMeasurements(
                        model_invocations=1,
                        tool_requests=0,
                        http_requests=0,
                        input_tokens=None,
                        output_tokens=None,
                        elapsed_ms=elapsed_ms,
                    ),
                ) from exc
            if kind == "error":
                elapsed_ms = (time.monotonic() - invocation_started) * 1000
                transport_timeout = isinstance(response, httpx.TimeoutException)
                self.model_invocation_records.append(
                    {
                        "purpose": "claim_generation",
                        "model_identity": _safe_model_identity(self.claim_model),
                        "execution": self._model_execution_kind,
                        "status": "transport_timeout"
                        if transport_timeout
                        else "transport_failure",
                        "error_type": type(response).__name__,
                        "input_tokens": None,
                        "output_tokens": None,
                        "total_tokens": None,
                        "elapsed_seconds": elapsed_ms / 1000,
                        "deadline_seconds": remaining,
                        "deadline_outcome": "transport_timeout"
                        if transport_timeout
                        else "transport_failure",
                        "server_execution_status": "unknown"
                        if transport_timeout
                        else "not_reported",
                    }
                )
                raise ExpectedActionFailure(
                    "claim_generation_transport_failure",
                    f"claim-generation transport failed ({type(response).__name__})",
                    resources=StepResourceMeasurements(
                        model_invocations=1,
                        tool_requests=0,
                        http_requests=0,
                        input_tokens=None,
                        output_tokens=None,
                        elapsed_ms=elapsed_ms,
                    ),
                ) from response
            invocation = response
            raw_message = (
                invocation.output.get("raw")
                if isinstance(invocation.output, dict)
                else None
            )
            usage = getattr(raw_message, "usage_metadata", None)
            input_tokens = (
                usage.get("input_tokens") if isinstance(usage, dict) else None
            )
            output_tokens = (
                usage.get("output_tokens") if isinstance(usage, dict) else None
            )
            self.model_invocation_records.append(
                {
                    "purpose": "claim_generation",
                    "model_identity": _safe_model_identity(self.claim_model),
                    "execution": self._model_execution_kind,
                    "status": invocation.status,
                    "error_type": invocation.error_type,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": input_tokens + output_tokens
                    if input_tokens is not None and output_tokens is not None
                    else None,
                    "elapsed_seconds": invocation.latency_ms / 1000,
                    "deadline_seconds": remaining,
                    "deadline_outcome": invocation.status,
                    "server_execution_status": "unknown"
                    if invocation.status == "transport_timeout"
                    else "not_reported",
                }
            )
            base_resources = StepResourceMeasurements(
                model_invocations=1,
                tool_requests=0,
                http_requests=0,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                elapsed_ms=invocation.latency_ms,
            )
            if invocation.status != "response_received":
                self.claim_generation_outcomes.append(
                    {
                        "status": "invocation_failed",
                        "context_id": prepared.context_id,
                        "error_type": invocation.error_type,
                    }
                )
                raise ExpectedActionFailure(
                    "claim_generation_invocation_failure",
                    f"claim generation invocation failed ({invocation.error_type or 'unknown error'})",
                    resources=base_resources,
                )
            try:
                proposal = parse_claim_generation_output(invocation.output)
                registration = register_claim_proposal(
                    proposal,
                    prepared,
                    self.ledger,
                    model_name=getattr(self.claim_model, "model", None)
                    or getattr(self.claim_model, "model_name", None),
                )
            except ClaimGenerationError as exc:
                self.claim_generation_outcomes.append(
                    {
                        "status": "proposal_rejected",
                        "context_id": prepared.context_id,
                        "error_type": type(exc).__name__,
                    }
                )
                raise ExpectedActionFailure(
                    "claim_proposal_rejected", str(exc), resources=base_resources
                ) from exc
            self.claim_generation_outcomes.append(
                {
                    "status": "registered",
                    "context_id": prepared.context_id,
                    "rendered_context": prepared.rendered_context,
                    "proposal": proposal.model_dump(mode="json"),
                    "included_evidence_ids": list(prepared.included_evidence_ids),
                    "omitted_evidence_ids": [
                        item.evidence_id for item in prepared.omitted_evidence
                    ],
                    "claim_ids": list(registration.claim_ids),
                    "relationship_count": registration.relationship_count,
                    "insufficient_evidence": registration.insufficient_evidence,
                }
            )
            return ActionOutcome(
                output=ClaimGenerationOutput(
                    output_type="claim_generation_result",
                    claim_ids=registration.claim_ids,
                    relationship_count=registration.relationship_count,
                    insufficient_evidence=registration.insufficient_evidence,
                ),
                limitations=proposal.evidence_limitations,
                resources=base_resources,
            )

        handlers = {
            "search_general_information": search("search_wikipedia"),
            "search_scholarly_literature": search("search_scholarly_literature"),
            "inspect_source": inspect,
            "retrieve_document": retrieve,
            "list_source_sections": inventory,
            "read_source_sections": read,
            "calculate_mean": numerical("calculate_mean"),
            "calculate_percentage_change": numerical("calculate_percentage_change"),
            "calculate_accuracy": numerical("calculate_accuracy"),
            "generate_structured_claims": claims,
        }
        if not self.external_capabilities_enabled:
            for action in (
                "search_general_information",
                "search_scholarly_literature",
                "inspect_source",
                "retrieve_document",
            ):

                def deny_external(step, inputs, context, *, _action=action):
                    raise ExpectedActionFailure(
                        "external_capability_denied",
                        f"restricted experiment denied external action {_action}",
                        resources=StepResourceMeasurements(
                            model_invocations=0,
                            tool_requests=0,
                            http_requests=0,
                            input_tokens=0,
                            output_tokens=0,
                        ),
                    )

                handlers[action] = deny_external
        if self.corpus_store is not None:
            from aion.retrieval.adaptive_actions import AdaptiveResearchActionHandler

            hybrid = (
                HybridRetriever(self.corpus_store, self.dense_index_manager)
                if self.dense_index_manager is not None
                else None
            )
            corpus_handlers = CorpusRetrievalActionHandlers(
                retriever=self.corpus_store,
                resolver=self.corpus_store,
                ledger=self.ledger,
                workspace=self.workspace,
                dense_retriever=self.dense_index_manager,
                hybrid_retriever=hybrid,
                reranker_provider=self.reranker_provider,
            )
            self._corpus_action_handlers.append(corpus_handlers)
            handlers.update(corpus_handlers.handlers)
            lifecycle_handlers = CanonicalCorpusLifecycleHandlers(
                workspace=self.workspace,
                corpus_store=self.corpus_store,
                dense_index_manager=self.dense_index_manager,
            )
            self._lifecycle_action_handlers.append(lifecycle_handlers)
            handlers.update(lifecycle_handlers.handlers)
            handlers["adaptive_retrieve"] = AdaptiveResearchActionHandler(
                store=self.corpus_store,
                dense_index=self.dense_index_manager,
                hybrid_retriever=hybrid,
                reranker_provider=self.reranker_provider,
            )
        self.last_action_outputs = {}
        self.last_action_failures = {}
        captured = {}
        for action, handler in handlers.items():

            def capture(step, inputs, context, *, _handler=handler, _action=action):
                action_id = step.step_id if step is not None else _action
                try:
                    outcome = _handler(step, inputs, context)
                except ExpectedActionFailure as error:
                    self.last_action_failures[action_id] = {
                        "category": error.category,
                        "message": str(error),
                    }
                    raise
                else:
                    self.last_action_outputs[action_id] = outcome.output
                    return outcome

            captured[action] = capture
        return captured

    def execute(
        self, plan: ExecutableResearchPlan, *, budget: PlanExecutionBudget | None = None
    ) -> ProductionResearchResult:
        if self._closed:
            raise RuntimeError("research runtime is closed")
        if self._executed:
            raise RuntimeError("a production runtime can execute only one plan")
        self._executed = True
        started = perf_counter()
        handlers = self._operation_aware_handlers()
        execution = ResearchPlanExecutor(handlers).invoke(
            plan,
            run_id=self.run_id,
            budget=budget or PlanExecutionBudget(max_attempted_actions=12),
        )
        snapshot = self.ledger.snapshot()
        assessment = assess_ledger_structure(snapshot)
        return ProductionResearchResult(
            run_id=self.run_id,
            execution=execution,
            workspace_summary=self.workspace.summary(),
            evidence_ledger=snapshot,
            structural_assessment=assessment,
            claim_generation_outcomes=tuple(self.claim_generation_outcomes),
            limitations=tuple(plan.limitations),
            end_to_end_elapsed_ms=(perf_counter() - started) * 1000,
        )


def _safe_model_identity(model):
    for value in (getattr(model, "model", None), getattr(model, "model_name", None)):
        if isinstance(value, str) and value.strip():
            return value
    return type(model).__name__
