"""Execution capture and adapter contracts for Experiment 72B.

This module deliberately keeps runtime inputs separate from evaluator criteria.
It provides a small harness rather than a second research architecture.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from collections.abc import Callable, Iterable
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from aion.comparative_benchmark import FrozenBenchmark, ModelFacingInput


class ExecutionStatus(StrEnum):
    SCHEDULED = "scheduled"
    STARTED = "started"
    COMPLETED = "completed"
    SETUP_FAILURE = "failed_during_setup"
    MODEL_FAILURE = "failed_during_model_invocation"
    PROVIDER_FAILURE = "failed_during_provider_operation"
    CAPTURE_FAILURE = "failed_during_capture"
    SERIALIZATION_FAILURE = "failed_during_serialization"
    UNAVAILABLE = "unavailable"
    INTERRUPTED = "interrupted"
    NOT_EXECUTED = "not_executed"


class HarnessConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    model_identity: str = "qwen3:8b"
    temperature: float = 0.0
    reasoning: str = "existing feasible local configuration"
    advertised_context: int | None = None
    measured_loaded_context: int | None = None
    caller_wait_seconds: float = Field(default=180, gt=0, le=180)
    architecture_deadline_seconds: float = Field(default=900, gt=0)
    architecture_model_call_budget: int = Field(default=17, ge=1)
    evidence_passage_limit: int = Field(default=12, ge=0)
    evidence_character_limit: int = Field(default=12000, ge=0)
    fixed_search_result_limit: int = Field(default=5, ge=1, le=20)
    fixed_source_inspection_limit: int = Field(default=3, ge=0, le=10)
    fixed_document_page_limit: int = Field(default=3, ge=0, le=10)


class CapturedEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evidence_id: str
    source_id: str | None = None
    title: str | None = None
    url: str | None = None
    version: str | None = None
    locator: str | None = None
    text: str
    model_visible_excerpt: str | None = None
    supplied_to_model: bool = False
    truncated: bool = False
    omitted: bool = False
    integrity_digest: str

    @classmethod
    def from_text(cls, evidence_id: str, text: str, **metadata: Any):
        return cls(
            evidence_id=evidence_id,
            text=text,
            integrity_digest=hashlib.sha256(text.encode()).hexdigest(),
            **metadata,
        )


class ExecutionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: str
    record_id: str
    case_id: str
    architecture_id: str
    benchmark_digest: str
    configuration_digest: str
    status: ExecutionStatus
    question: str
    response: str | None = None
    presentation: str | None = None
    evidence: list[CapturedEvidence] = Field(default_factory=list)
    execution_records: list[dict[str, Any]] = Field(default_factory=list)
    resources: dict[str, Any] = Field(default_factory=dict)
    diagnostics: list[dict[str, Any]] = Field(default_factory=list)
    elapsed_seconds: float = 0
    synthetic: bool = False
    shared_state_digest: str | None = None
    paired_from_record_id: str | None = None
    shared_evidence_ids: list[str] = Field(default_factory=list)
    shared_execution_record_count: int | None = None
    inherited_cost: dict[str, Any] | None = None
    incremental_cost: dict[str, Any] | None = None
    applicable_state: dict[str, Any] | None = None


class ArchitectureAdapter(Protocol):
    architecture_id: str

    def execute(
        self, case_id: str, model_input: ModelFacingInput
    ) -> ExecutionRecord: ...


def digest_json(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


def benchmark_digest(benchmark: FrozenBenchmark) -> str:
    return hashlib.sha256(benchmark.model_dump_json().encode()).hexdigest()


def _response_usage(response: Any) -> dict[str, Any]:
    """Extract only provider-reported usage; absent counters stay unknown."""
    usage = getattr(response, "usage_metadata", None)
    metadata = getattr(response, "response_metadata", None)
    metadata = metadata if isinstance(metadata, dict) else {}
    usage = usage if isinstance(usage, dict) else {}
    input_tokens = usage.get("input_tokens", metadata.get("prompt_eval_count"))
    output_tokens = usage.get("output_tokens", metadata.get("eval_count"))
    total = usage.get("total_tokens")
    if total is None and input_tokens is not None and output_tokens is not None:
        total = input_tokens + output_tokens
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total,
        "usage_complete": total is not None
        and input_tokens is not None
        and output_tokens is not None,
        "provider_model": metadata.get("model"),
        "prompt_eval_duration_ns": metadata.get("prompt_eval_duration"),
        "eval_duration_ns": metadata.get("eval_duration"),
    }


def fixed_policy(
    category: str, question: str, source_references: Iterable[str]
) -> dict[str, Any]:
    """Return the frozen, non-adaptive B policy for a category."""
    no_retrieval = {
        "conceptual_knowledge",
        "single_numerical_operations",
        "dependent_numerical_operations",
        "insufficient_evidence",
    }
    references = list(source_references)
    return {
        "category": category,
        "retrieval": category not in no_retrieval,
        "query": (question + (" " + " ".join(references) if references else ""))
        if category not in no_retrieval
        else None,
        "query_policy": "original question verbatim; supplied source references appended",
        "search_limit": 5,
        "inspection_limit": 3,
        "document_page_limit": 3,
        "selection_policy": "provider order, stable de-duplication, bounded prefix",
        "adaptive_follow_up": False,
        "max_search_requests": 2,
        "max_document_attempts": 2,
    }


class ProductionFixedAcquisition:
    """Bind Architecture B's frozen route to AION's existing provider tools."""

    def __init__(
        self,
        *,
        provider_timeout_seconds: float = 15.0,
        runtime_kwargs: dict[str, Any] | None = None,
        document_fetcher_factory: Callable[..., Any] | None = None,
        html_extractor: Callable[..., Any] | None = None,
        pdf_extractor: Callable[..., Any] | None = None,
        provider_budget=None,
    ):
        self.provider_timeout_seconds = provider_timeout_seconds
        # Dependency injection keeps the actual production tool registry under
        # test while allowing the live adapter to use its normal providers.
        self.runtime_kwargs = dict(runtime_kwargs or {})
        self.document_fetcher_factory = document_fetcher_factory
        self.html_extractor = html_extractor
        self.pdf_extractor = pdf_extractor
        self.provider_budget = provider_budget
        self._budgeted_provider_client = None
        if provider_budget is not None:
            from aion.evaluation.autonomous import guarded_research_dependencies

            client, providers = guarded_research_dependencies(provider_budget)
            self._budgeted_provider_client = client
            self.runtime_kwargs = {**providers, **self.runtime_kwargs}

    def close(self) -> None:
        """Close the internally created shared budgeted provider client."""
        if self._budgeted_provider_client is not None:
            self._budgeted_provider_client.close()
            self._budgeted_provider_client = None

    def __call__(self, model_input: ModelFacingInput, policy: dict[str, Any]):
        from urllib.parse import urlsplit

        from aion.production_research import ProductionResearchRuntime
        from aion.retrieval import (
            DocumentFetcher,
            DocumentRetrievalConfig,
            SourceLocation,
            SourceReference,
            extract_html,
            extract_pdf,
        )

        if not policy["retrieval"]:
            return {"evidence": [], "provider_operations": 0, "execution_records": []}
        events: list[dict[str, Any]] = []
        evidence: list[dict[str, Any]] = []
        provider_ops = 0
        refs = list(model_input.supplied_source_references)
        direct_url = next(
            (
                item
                for item in refs
                if urlsplit(item).scheme in {"http", "https"}
                and "openalex.org/W" not in item
                and "doi.org/" not in item
            ),
            None,
        )
        if policy.get("category") == "document_investigation" and direct_url:
            fetch_config = DocumentRetrievalConfig(
                timeout_seconds=self.provider_timeout_seconds,
                max_pdf_pages=policy["document_page_limit"],
                max_sections=policy["document_page_limit"],
                max_extracted_characters=12000,
            )
            guarded_client = None
            if self.provider_budget is not None:
                from aion.evaluation.budget import make_budgeted_http_client

                guarded_client = make_budgeted_http_client(self.provider_budget)
                direct_fetcher = DocumentFetcher(
                    client=guarded_client, config=fetch_config
                )
            else:
                fetch_factory = self.document_fetcher_factory or DocumentFetcher
                direct_fetcher = fetch_factory(config=fetch_config)
            try:
                with (
                    direct_fetcher,
                    ProductionResearchRuntime(
                        **{**self.runtime_kwargs, "document_fetcher": direct_fetcher}
                    ) as runtime,
                ):
                    location = SourceLocation(
                        url=direct_url,
                        location_type="canonical_source",
                        expected_format="pdf"
                        if urlsplit(direct_url).path.lower().endswith(".pdf")
                        else "html",
                        provenance="explicitly supplied benchmark source URL",
                    )
                    payload = runtime.document_fetcher.fetch(location)
                    provider_ops += runtime.document_fetcher.last_request_count
                    extraction = (
                        self.pdf_extractor(payload, config=direct_fetcher.config)
                        if payload.detected_format == "pdf" and self.pdf_extractor
                        else self.html_extractor(payload, config=direct_fetcher.config)
                        if payload.detected_format != "pdf" and self.html_extractor
                        else extract_pdf(payload, config=direct_fetcher.config)
                        if payload.detected_format == "pdf"
                        else extract_html(payload, config=direct_fetcher.config)
                    )
                    for section in extraction.sections[: policy["document_page_limit"]]:
                        evidence.append(
                            {
                                "evidence_id": f"supplied-url:{len(evidence) + 1}",
                                "source_id": direct_url,
                                "title": extraction.document_title
                                or "Title unavailable in acquired document",
                                "url": payload.final_url,
                                "version": payload.response_metadata.get(
                                    "last-modified"
                                ),
                                "locator": (
                                    f"PDF page {section.page_start}"
                                    if section.page_start is not None
                                    else section.heading or section.section_id
                                ),
                                "text": section.text[:1200],
                                "truncated": section.truncated
                                or len(section.text) > 1200,
                                "acquisition_level": "actual_pdf_page"
                                if payload.detected_format == "pdf"
                                else "actual_html_section",
                            }
                        )
                    events.append(
                        {
                            "operation": "supplied_document_acquisition",
                            "url": direct_url,
                            "format": payload.detected_format,
                            "pages_or_sections_read": len(evidence),
                            "request_statuses": list(payload.request_http_statuses),
                        }
                    )
            finally:
                if guarded_client is not None:
                    guarded_client.close()
            return {
                "evidence": evidence,
                "provider_operations": provider_ops,
                "execution_records": events,
                "diagnostics": {"fixed_query": policy["query"], "search_requests": 0},
            }

        fetch_config = DocumentRetrievalConfig(
            timeout_seconds=self.provider_timeout_seconds,
            max_pdf_pages=policy["document_page_limit"],
            max_sections=policy["document_page_limit"],
            max_extracted_characters=12000,
        )
        if self.provider_budget is not None and self.document_fetcher_factory is None:
            # Reuse B's guarded shared client so document requests (including
            # redirects) consume the same experiment-wide request allowance.
            direct_fetcher = DocumentFetcher(
                client=self._budgeted_provider_client, config=fetch_config
            )
        else:
            fetch_factory = self.document_fetcher_factory or DocumentFetcher
            direct_fetcher = fetch_factory(config=fetch_config)
        runtime_kwargs = {**self.runtime_kwargs, "document_fetcher": direct_fetcher}
        if self.html_extractor is not None:
            runtime_kwargs["html_extractor"] = self.html_extractor
        if self.pdf_extractor is not None:
            runtime_kwargs["pdf_extractor"] = self.pdf_extractor
        with (
            direct_fetcher,
            ProductionResearchRuntime(**runtime_kwargs) as runtime,
        ):
            supplied_openalex = next(
                (
                    item.rsplit("/", 1)[-1]
                    for item in refs
                    if item.rstrip("/").rsplit("/", 1)[-1].startswith("W")
                    and item.rstrip("/").rsplit("/", 1)[-1][1:].isdigit()
                ),
                None,
            )
            if policy.get("category") == "document_investigation" and supplied_openalex:
                title = "Supplied OpenAlex work"
                reference = SourceReference(
                    provider="openalex",
                    provider_source_id=supplied_openalex,
                    title=title,
                    canonical_url=f"https://openalex.org/{supplied_openalex}",
                )
                source_key = runtime.workspace.seed(
                    reference, "benchmark question supplied this source ID"
                )
                events.append(
                    {
                        "operation": "source_seed",
                        "source_id": source_key,
                        "origin": "user_supplied",
                    }
                )
                runtime._invoke_tool("inspect_source", source_id=source_key)
                selected = [source_key]
            else:
                search_tools = (
                    ("search_wikipedia", "search_scholarly_literature")
                    if policy.get("category") == "evidence_backed_research"
                    else ("search_scholarly_literature",)
                )
                selected = []
                for tool_name in search_tools[: policy.get("max_search_requests", 1)]:
                    _content, artifact = runtime._invoke_tool(
                        tool_name,
                        query=policy["query"],
                        limit=min(5, policy["search_limit"]),
                    )
                    returned = list(artifact.get("candidate_source_ids", ()))
                    selected.extend(item for item in returned if item not in selected)
                    events.append(
                        {
                            "operation": tool_name,
                            "query": policy["query"],
                            "returned": len(returned),
                            "selected_source_ids": returned[
                                : policy["inspection_limit"]
                            ],
                        }
                    )
                selected = selected[: policy["inspection_limit"]]
                for source_id in selected:
                    runtime._invoke_tool("inspect_source", source_id=source_id)
            for index, source_id in enumerate(selected):
                entry = runtime.workspace.resolve(source_id)
                # For fixed research paths, acquire at most two reported documents.
                if index < 2 and entry.inspected.locations:
                    before = runtime.workspace.document_http_requests
                    try:
                        runtime._invoke_tool("retrieve_document", source_id=source_id)
                    except Exception as exc:  # noqa: BLE001 - preserve provider failures per fixed source
                        events.append(
                            {
                                "operation": "retrieve_document",
                                "source_id": source_id,
                                "status": "failed",
                                "error_type": type(exc).__name__,
                                "message": str(exc),
                            }
                        )
                    provider_ops += runtime.workspace.document_http_requests - before
                sections = entry.inspected.sections
                if policy.get("category") == "document_investigation":
                    sections = tuple(
                        section
                        for section in sections
                        if section.section_type in {"article_section", "document_text"}
                    )
                if not sections:
                    events.append(
                        {
                            "operation": "source_content",
                            "source_id": source_id,
                            "status": "metadata_only",
                        }
                    )
                    continue
                # Stable acquisition order: actual document pages first when present,
                # otherwise provider section order (e.g. abstract).
                chosen = list(sections[: policy["document_page_limit"]])
                ids = [section.section_id for section in chosen]
                if not ids:
                    continue
                read_content, artifact = runtime._invoke_tool(
                    "read_source_sections",
                    source_id=source_id,
                    section_ids=ids,
                    max_chars=1200,
                )
                registered_ids = (
                    runtime.ledger.register_application_section_read_result(
                        runtime.workspace,
                        content=read_content,
                        artifact=artifact,
                        execution_id=f"fixed-b:{model_input.question}:{source_id}",
                    )
                )
                for evidence_id in registered_ids:
                    record = runtime.ledger.get_evidence(evidence_id)
                    passage = record.passage
                    section = runtime.workspace.find_section(entry, passage.section_id)
                    evidence.append(
                        {
                            "evidence_id": evidence_id,
                            "source_id": source_id,
                            "title": entry.inspected.source.title,
                            "url": passage.source_location_url
                            or entry.inspected.source.canonical_url,
                            "version": passage.content_version_id
                            or (
                                entry.selected_location.location.version
                                if entry.selected_location
                                else None
                            )
                            or entry.inspected.revision_id,
                            "authors": entry.inspected.source.authors,
                            "publication_year": entry.inspected.source.publication_year,
                            "doi": entry.inspected.source.doi,
                            "locator": (
                                f"PDF page {passage.page_number}"
                                if passage.page_number is not None
                                else passage.section_id
                            ),
                            "text": record.text,
                            "truncated": section.truncated
                            or len(record.text) < len(section.text),
                            "acquisition_level": passage.section_type,
                        }
                    )
                events.append(
                    {
                        "operation": "read_source_sections",
                        "source_id": source_id,
                        "section_ids": ids,
                        "passages_read": len(registered_ids),
                    }
                )
            events.extend(runtime.workspace.events)
            provider_ops = (
                runtime.workspace.search_http_requests
                + runtime.workspace.inspection_http_requests
                + runtime.workspace.document_http_requests
            )
        return {
            "evidence": evidence,
            "provider_operations": provider_ops,
            "execution_records": events,
            "diagnostics": {
                "fixed_query": policy["query"],
                "search_requests": min(
                    2,
                    len(
                        [
                            e
                            for e in events
                            if e.get("operation") == "search_scholarly_literature"
                        ]
                    ),
                ),
                "source_inspections": len(
                    [e for e in events if e.get("operation") == "inspect"]
                ),
                "document_attempts": len(
                    [e for e in events if e.get("operation") == "document"]
                ),
                "selection": "provider order; first three sources; first three sections/pages",
            },
        }


class DirectLLMAdapter:
    architecture_id = "A"

    def __init__(
        self,
        model: Any,
        *,
        model_identity: str = "injected",
        synthetic: bool = False,
        invocation_guard=None,
    ):
        self.model, self.model_identity, self.synthetic = (
            model,
            model_identity,
            synthetic,
        )
        self.invocation_guard = invocation_guard

    def execute(self, case_id: str, model_input: ModelFacingInput) -> ExecutionRecord:
        start = time.monotonic()
        prompt = (
            "Answer the user's question directly and precisely. Acknowledge uncertainty "
            "or unavailable information. Do not claim to have used tools or inspected "
            "sources unless that occurred.\n\nQuestion: " + model_input.question
        )
        invocation_started = time.monotonic()
        try:
            response = (
                self.invocation_guard.invoke_model(lambda: self.model.invoke(prompt))
                if self.invocation_guard is not None
                else self.model.invoke(prompt)
            )
            content = getattr(response, "content", response)
            usage = _response_usage(response)
            usage["model_invocation_elapsed_seconds"] = (
                time.monotonic() - invocation_started
            )
            return self._record(case_id, model_input, str(content), start, usage)
        except Exception as exc:  # noqa: BLE001
            from aion.evaluation.budget import BudgetAdmissionRejected

            if isinstance(exc, BudgetAdmissionRejected):
                return ExecutionRecord(
                    run_id=uuid4().hex,
                    record_id=uuid4().hex,
                    case_id=case_id,
                    architecture_id="A",
                    benchmark_digest="runtime-only",
                    configuration_digest="runtime-only",
                    status=ExecutionStatus.SETUP_FAILURE,
                    question=model_input.question,
                    diagnostics=[
                        {"error_type": type(exc).__name__, "reason": exc.reason}
                    ],
                    resources={
                        "actual_model_calls": 0,
                        "simulated_model_calls": 0,
                        "provider_operations": 0,
                        "usage_complete": False,
                    },
                    elapsed_seconds=time.monotonic() - start,
                    synthetic=self.synthetic,
                )
            from aion.evaluation.budget import (
                BudgetAdmissionRejected,
                BudgetCallerTimeout,
            )

            if isinstance(exc, BudgetAdmissionRejected):
                return ExecutionRecord(
                    run_id=uuid4().hex,
                    record_id=uuid4().hex,
                    case_id=case_id,
                    architecture_id="A",
                    benchmark_digest="runtime-only",
                    configuration_digest="runtime-only",
                    status=ExecutionStatus.SETUP_FAILURE,
                    question=model_input.question,
                    diagnostics=[
                        {"error_type": type(exc).__name__, "dispatch_admitted": False}
                    ],
                    resources={
                        "actual_model_calls": 0,
                        "simulated_model_calls": 0,
                        "provider_operations": 0,
                        "usage_complete": False,
                    },
                    elapsed_seconds=time.monotonic() - start,
                    synthetic=self.synthetic,
                )
            record = self._failed(
                case_id,
                model_input,
                exc,
                start,
                model_invocation_elapsed_seconds=time.monotonic() - invocation_started,
            )
            if isinstance(exc, BudgetCallerTimeout):
                return record.model_copy(
                    update={
                        "status": ExecutionStatus.INTERRUPTED,
                        "diagnostics": [
                            {
                                "error_type": type(exc).__name__,
                                "caller_wait_timed_out": True,
                                "server_cancellation_confirmed": False,
                            }
                        ],
                    }
                )
            return record

    def _record(self, case_id, model_input, text, start, usage):
        return ExecutionRecord(
            run_id=uuid4().hex,
            record_id=uuid4().hex,
            case_id=case_id,
            architecture_id="A",
            benchmark_digest="runtime-only",
            configuration_digest="runtime-only",
            status=ExecutionStatus.COMPLETED,
            question=model_input.question,
            response=text,
            resources={
                "actual_model_calls": 0 if self.synthetic else 1,
                "simulated_model_calls": 1 if self.synthetic else 0,
                "model_identity": self.model_identity,
                "provider_operations": 0,
                **usage,
            },
            elapsed_seconds=time.monotonic() - start,
            synthetic=self.synthetic,
        )

    def _failed(
        self, case_id, model_input, exc, start, *, model_invocation_elapsed_seconds
    ):
        return ExecutionRecord(
            run_id=uuid4().hex,
            record_id=uuid4().hex,
            case_id=case_id,
            architecture_id="A",
            benchmark_digest="runtime-only",
            configuration_digest="runtime-only",
            status=ExecutionStatus.MODEL_FAILURE,
            question=model_input.question,
            diagnostics=[{"error_type": type(exc).__name__, "message": str(exc)}],
            resources={
                "actual_model_calls": 0 if self.synthetic else 1,
                "simulated_model_calls": 1 if self.synthetic else 0,
                "model_identity": self.model_identity,
                "usage_complete": False,
                "model_invocation_elapsed_seconds": model_invocation_elapsed_seconds,
            },
            elapsed_seconds=time.monotonic() - start,
            synthetic=self.synthetic,
        )


class FixedRetrievalAdapter:
    """Fixed-policy B adapter with an injected existing retrieval/acquisition callable."""

    architecture_id = "B"

    def __init__(
        self,
        model: Any,
        retrieve_and_inspect: Callable[..., dict[str, Any]],
        *,
        config: HarnessConfig | None = None,
        synthetic=False,
        invocation_guard=None,
    ):
        self.model, self.retrieve_and_inspect, self.synthetic = (
            model,
            retrieve_and_inspect,
            synthetic,
        )
        self.config = config or HarnessConfig()
        self.invocation_guard = invocation_guard

    def execute(
        self, case_id: str, model_input: ModelFacingInput, *, category: str
    ) -> ExecutionRecord:
        start = time.monotonic()
        policy = fixed_policy(
            category, model_input.question, model_input.supplied_source_references
        )
        policy.update(
            {
                "passage_limit": self.config.evidence_passage_limit,
                "evidence_character_limit": self.config.evidence_character_limit,
                "caller_wait_seconds": self.config.caller_wait_seconds,
                "overall_deadline_seconds": self.config.architecture_deadline_seconds,
            }
        )
        try:
            acquired = (
                self.retrieve_and_inspect(model_input, policy)
                if policy["retrieval"]
                else {}
            )
        except Exception as exc:  # noqa: BLE001
            from aion.evaluation.budget import BudgetAdmissionRejected

            return ExecutionRecord(
                run_id=uuid4().hex,
                record_id=uuid4().hex,
                case_id=case_id,
                architecture_id="B",
                benchmark_digest="runtime-only",
                configuration_digest="runtime-only",
                status=ExecutionStatus.SETUP_FAILURE
                if isinstance(exc, BudgetAdmissionRejected)
                else ExecutionStatus.PROVIDER_FAILURE,
                question=model_input.question,
                diagnostics=[
                    {
                        "error_type": type(exc).__name__,
                        "message": type(exc).__name__,
                        "dispatch_admitted": not isinstance(
                            exc, BudgetAdmissionRejected
                        ),
                        "policy": policy,
                    }
                ],
                resources={"actual_model_calls": 0, "provider_operations": None},
                elapsed_seconds=time.monotonic() - start,
                synthetic=self.synthetic,
            )
        passages = acquired.get("evidence", [])
        included, omitted = [], []
        remaining_chars = self.config.evidence_character_limit
        for index, row in enumerate(passages):
            raw_text = str(row.get("text", ""))
            if index >= self.config.evidence_passage_limit or remaining_chars <= 0:
                omitted.append(dict(row, text=raw_text))
                continue
            excerpt = raw_text[:remaining_chars]
            remaining_chars -= len(excerpt)
            included.append(
                dict(
                    row,
                    text=excerpt,
                    original_text=raw_text,
                    truncated=len(excerpt) < len(raw_text),
                )
            )
        context = "\n\n".join(
            f"[{i + 1}] {row.get('title') or 'Untitled'} | "
            f"source={row.get('source_id') or 'unknown'} | "
            f"locator={row.get('locator') or 'unavailable'}: {row.get('text', '')}"
            for i, row in enumerate(included)
        )
        prompt = (
            "Answer the original question using the evidence provided when relevant. "
            "Attribute claims, distinguish missing evidence, and do not claim unperformed actions.\n\n"
            f"Question: {model_input.question}\n\nEvidence:\n{context}"
        )
        invocation_started = time.monotonic()
        try:
            response = (
                self.invocation_guard.invoke_model(lambda: self.model.invoke(prompt))
                if self.invocation_guard is not None
                else self.model.invoke(prompt)
            )
            content = str(getattr(response, "content", response))
            usage = _response_usage(response)
            usage["model_invocation_elapsed_seconds"] = (
                time.monotonic() - invocation_started
            )
            status = ExecutionStatus.COMPLETED
        except Exception as exc:  # noqa: BLE001
            from aion.evaluation.budget import (
                BudgetAdmissionRejected,
                BudgetCallerTimeout,
            )

            rejected = isinstance(exc, BudgetAdmissionRejected)
            timed_out = isinstance(exc, BudgetCallerTimeout)
            content, status = (
                None,
                (
                    ExecutionStatus.SETUP_FAILURE
                    if rejected
                    else ExecutionStatus.INTERRUPTED
                    if timed_out
                    else ExecutionStatus.MODEL_FAILURE
                ),
            )
            usage = {
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
                "usage_complete": False,
                "model_invocation_elapsed_seconds": (
                    time.monotonic() - invocation_started
                    if "invocation_started" in locals()
                    else None
                ),
            }
            error = {
                "error_type": type(exc).__name__,
                "message": str(exc),
                "dispatch_admitted": not rejected,
                "caller_wait_timed_out": timed_out,
                "server_cancellation_confirmed": False if timed_out else None,
            }
        evidence = [
            CapturedEvidence.from_text(
                str(row.get("evidence_id", f"fixed-{i + 1}")),
                str(row.get("original_text", row.get("text", ""))),
                source_id=row.get("source_id"),
                title=row.get("title"),
                url=row.get("url"),
                version=row.get("version"),
                locator=row.get("locator"),
                supplied_to_model=True,
                model_visible_excerpt=str(row.get("text", "")),
                truncated=bool(row.get("truncated", False)),
            )
            for i, row in enumerate(included)
        ]
        evidence.extend(
            CapturedEvidence.from_text(
                str(row.get("evidence_id", f"omitted-{i + 1}")),
                str(row.get("text", "")),
                source_id=row.get("source_id"),
                title=row.get("title"),
                url=row.get("url"),
                version=row.get("version"),
                locator=row.get("locator"),
                supplied_to_model=False,
                model_visible_excerpt=None,
                omitted=True,
            )
            for i, row in enumerate(omitted)
        )
        diag = [{"fixed_policy": policy, "retrieval": acquired.get("diagnostics", {})}]
        if status in {ExecutionStatus.MODEL_FAILURE, ExecutionStatus.SETUP_FAILURE}:
            diag.append(error)
        return ExecutionRecord(
            run_id=uuid4().hex,
            record_id=uuid4().hex,
            case_id=case_id,
            architecture_id="B",
            benchmark_digest="runtime-only",
            configuration_digest="runtime-only",
            status=status,
            question=model_input.question,
            response=content,
            evidence=evidence,
            execution_records=acquired.get("execution_records", []),
            resources={
                "actual_model_calls": 0
                if self.synthetic or status == ExecutionStatus.SETUP_FAILURE
                else 1,
                "simulated_model_calls": 1
                if self.synthetic and status != ExecutionStatus.SETUP_FAILURE
                else 0,
                "model_identity": getattr(
                    self.model, "model", type(self.model).__name__
                ),
                "provider_operations": acquired.get("provider_operations", 0),
                **usage,
            },
            diagnostics=diag,
            elapsed_seconds=time.monotonic() - start,
            synthetic=self.synthetic,
        )


class AutonomousResearchAdapter:
    """C adapter around the existing run_research entry point."""

    architecture_id = "C"

    def __init__(
        self, runner: Callable[[str], Any], *, synthetic=False, synthesis_limits=None
    ):
        self.runner, self.synthetic = runner, synthetic
        self.synthesis_limits = synthesis_limits

    @classmethod
    def from_research_dependencies(cls, configuration: Any, dependencies: Any):
        """Bind the production entry point while forcing the C verification ablation off."""
        from aion.research_run import run_research

        c_configuration = configuration.model_copy(update={"verification_mode": "none"})
        return cls(
            lambda question: run_research(question, c_configuration, dependencies),
            synthetic=getattr(dependencies, "model_execution_kind", "actual")
            == "simulated",
            synthesis_limits=configuration.synthesis_limits,
        )

    def execute(self, case_id: str, model_input: ModelFacingInput) -> ExecutionRecord:
        start = time.monotonic()
        try:
            # The injected runner must configure verification_mode='none'.
            result = self.runner(model_input.question)
            state = (
                result.model_dump(mode="json")
                if hasattr(result, "model_dump")
                else result
            )
            response = (
                result.get("rendered_markdown")
                if isinstance(result, dict)
                else getattr(result, "rendered_markdown", None)
            )
            return ExecutionRecord(
                run_id=getattr(result, "run_id", uuid4().hex),
                record_id=uuid4().hex,
                case_id=case_id,
                architecture_id="C",
                benchmark_digest="runtime-only",
                configuration_digest="runtime-only",
                status=ExecutionStatus.COMPLETED,
                question=model_input.question,
                response=response,
                evidence=_capture_registered_evidence(state, self.synthesis_limits),
                execution_records=_capture_execution_records(state),
                resources=(
                    state.get("resource_measurements", {})
                    if isinstance(state, dict)
                    else {}
                ),
                applicable_state=state
                if isinstance(state, dict)
                else {"result": str(state)},
                elapsed_seconds=time.monotonic() - start,
                synthetic=self.synthetic,
            )
        except Exception as exc:  # noqa: BLE001
            status = ExecutionStatus(
                getattr(exc, "execution_status", ExecutionStatus.SETUP_FAILURE)
            )
            return ExecutionRecord(
                run_id=uuid4().hex,
                record_id=uuid4().hex,
                case_id=case_id,
                architecture_id="C",
                benchmark_digest="runtime-only",
                configuration_digest="runtime-only",
                status=status,
                question=model_input.question,
                diagnostics=[
                    {
                        "error_type": getattr(
                            exc, "original_error_type", type(exc).__name__
                        ),
                        "message": str(exc),
                        "stage": getattr(exc, "stage", None),
                    }
                ],
                resources={
                    "actual_model_calls": getattr(
                        exc,
                        "model_call_attempts",
                        int(
                            status == ExecutionStatus.MODEL_FAILURE
                            and not self.synthetic
                        ),
                    )
                    if not self.synthetic
                    else 0,
                    "simulated_model_calls": getattr(
                        exc,
                        "model_call_attempts",
                        int(status == ExecutionStatus.MODEL_FAILURE and self.synthetic),
                    )
                    if self.synthetic
                    else 0,
                    "input_tokens": None,
                    "output_tokens": None,
                    "total_tokens": None,
                    "usage_complete": False,
                    "model_identity": "injected",
                },
                elapsed_seconds=time.monotonic() - start,
                synthetic=self.synthetic,
            )


def _capture_registered_evidence(
    state: dict[str, Any], limits=None
) -> list[CapturedEvidence]:
    investigation = state.get("investigation_outcome") or {}
    ledger = investigation.get("evidence_ledger") or {}
    rows = ledger.get("evidence") or ()
    visible_by_id: dict[str, str] = {}
    omitted_ids: set[str] = set()
    try:
        from aion.synthesis import SynthesisLimits, build_synthesis_context

        context = build_synthesis_context(
            investigation, limits=limits or SynthesisLimits()
        )
        visible_by_id = {
            passage.evidence_id: passage.text for passage in context.passages
        }
        omitted_ids = set(context.omitted_evidence_ids)
    except (TypeError, ValueError, KeyError):
        # Preserve ledger passages; visibility remains unknown when exact
        # synthesis-context reconstruction fails.
        visible_by_id = {}
    captured = []
    for index, row in enumerate(rows):
        passage = row.get("passage") or {}
        source = passage.get("source") or {}
        locator = (
            passage.get("section_id")
            or passage.get("page_label")
            or passage.get("printed_page_label")
        )
        physical = passage.get("physical_page_index")
        if physical is not None:
            locator = f"physical PDF page index {physical}" + (
                f"; {locator}" if locator else ""
            )
        evidence_id = str(row.get("evidence_id", f"evidence-{index + 1}"))
        captured.append(
            CapturedEvidence.from_text(
                evidence_id,
                str(row.get("text", "")),
                source_id=passage.get("source_id") or source.get("source_id"),
                title=source.get("title") or passage.get("source_title"),
                url=passage.get("acquisition_url") or source.get("url"),
                version=passage.get("document_version") or passage.get("version_id"),
                locator=str(locator) if locator else None,
                supplied_to_model=evidence_id in visible_by_id
                or bool(row.get("presented_to_model", False)),
                model_visible_excerpt=visible_by_id.get(evidence_id),
                truncated=bool(row.get("section_was_truncated", False)),
                omitted=evidence_id in omitted_ids,
            )
        )
    return captured


def _capture_execution_records(state: dict[str, Any]) -> list[dict[str, Any]]:
    investigation = state.get("investigation_outcome") or {}
    rows = []
    for key in ("initial_execution", "execution_outcomes", "action_history"):
        value = investigation.get(key)
        if isinstance(value, dict):
            rows.append({"record_group": key, **value})
        elif isinstance(value, (tuple, list)):
            rows.extend({"record_group": key, "record": row} for row in value)
    return rows


def balanced_schedule(case_ids: list[str]) -> list[dict[str, str]]:
    perms = [
        ("A", "B", "C"),
        ("B", "C", "A"),
        ("C", "A", "B"),
        ("A", "C", "B"),
        ("C", "B", "A"),
        ("B", "A", "C"),
    ]
    rows = []
    for i, case_id in enumerate(case_ids):
        perm = perms[i % len(perms)]
        rows.extend(
            {
                "case_id": case_id,
                "architecture_id": arch,
                "position": str(pos + 1),
                "permutation": "".join(perm),
            }
            for pos, arch in enumerate(perm)
        )
    positions = Counter((r["architecture_id"], r["position"]) for r in rows)
    if len(case_ids) == 24 and any(
        positions[(a, str(p))] != 8 for a in "ABC" for p in range(1, 4)
    ):
        raise ValueError("balanced schedule invariant failed")
    return rows


def state_digest(record: ExecutionRecord) -> str:
    payload = {
        "question": record.question,
        "response": record.response,
        "evidence": [e.model_dump(mode="json") for e in record.evidence],
        "execution_records": record.execution_records,
        "applicable_state": record.applicable_state,
    }
    return digest_json(payload)


def paired_d_from_c(
    c_record: ExecutionRecord,
    *,
    deterministic_verifier: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> ExecutionRecord:
    """Derive D without model/provider calls and without mutating C."""
    if (
        c_record.architecture_id != "C"
        or c_record.status != ExecutionStatus.COMPLETED
        or not c_record.applicable_state
    ):
        return ExecutionRecord(
            run_id=c_record.run_id,
            record_id=uuid4().hex,
            case_id=c_record.case_id,
            architecture_id="D",
            benchmark_digest=c_record.benchmark_digest,
            configuration_digest=c_record.configuration_digest,
            status=ExecutionStatus.UNAVAILABLE,
            question=c_record.question,
            diagnostics=[{"reason": "completed C state unavailable"}],
            resources={"actual_model_calls": 0, "provider_operations": 0},
            synthetic=c_record.synthetic,
        )
    before = state_digest(c_record)
    # Verification gets a detached projection; it cannot mutate C's preserved result.
    state = json.loads(
        json.dumps(c_record.applicable_state, sort_keys=True, default=str)
    )
    verification_started = time.monotonic()
    verification = (
        deterministic_verifier(state)
        if deterministic_verifier
        else {"status": "not_configured"}
    )
    verification_elapsed = time.monotonic() - verification_started
    after = state_digest(c_record)
    if before != after:
        raise RuntimeError("D adapter mutated authoritative C result")
    return ExecutionRecord(
        run_id=c_record.run_id,
        record_id=uuid4().hex,
        case_id=c_record.case_id,
        architecture_id="D",
        benchmark_digest=c_record.benchmark_digest,
        configuration_digest=c_record.configuration_digest,
        status=ExecutionStatus.COMPLETED,
        question=c_record.question,
        response=c_record.response,
        presentation=(
            verification.get("rendered_markdown")
            if isinstance(verification, dict)
            else None
        ),
        paired_from_record_id=c_record.record_id,
        shared_evidence_ids=[item.evidence_id for item in c_record.evidence],
        shared_execution_record_count=len(c_record.execution_records),
        shared_state_digest=before,
        inherited_cost=c_record.resources,
        incremental_cost={
            "actual_model_calls": 0,
            "provider_operations": 0,
            "deterministic_verification_operations": verification.get("operations", 0),
            "elapsed_seconds": verification_elapsed,
            "verification": verification,
        },
        resources={"actual_model_calls": 0, "provider_operations": 0},
        synthetic=c_record.synthetic,
    )


def verify_research_run_state(state: dict[str, Any]) -> dict[str, Any]:
    """Apply existing deterministic verification to a preserved run result."""
    from aion.procedural_verification import verify_procedural_requirements
    from aion.research_run import _render_verification_summary
    from aion.synthesis import ValidatedResearchResponse
    from aion.verification import verify_response_deterministically

    investigation = state.get("investigation_outcome")
    if investigation is None:
        return {
            "status": (
                "not_applicable"
                if state.get("response_path") == "direct_conceptual"
                else "unavailable"
            ),
            "reason": (
                "direct conceptual response has no investigation or candidate findings"
                if state.get("response_path") == "direct_conceptual"
                else "investigation outcome absent"
            ),
            "operations": 0,
            "procedural_status": "not_applicable",
            "finding_status": "not_applicable",
        }
    # ResearchRunResult stores the original question at the top level; its compact
    # investigation projection omits it. Existing verification context builders
    # require the authoritative question alongside the ledger and workspace.
    investigation = dict(investigation)
    investigation.setdefault("original_question", state.get("original_question"))
    initial = investigation.get("initial_execution")
    if isinstance(initial, dict) and not investigation.get("requirements"):
        # Preserve the extracted requirement objects from the completed initial
        # execution so the existing procedural verifier can evaluate them.
        investigation["requirements"] = list(initial.get("requirements", ()))
    procedural = verify_procedural_requirements(
        investigation,
        state.get("grounded_response")
        or state.get("rendered_markdown")
        or state.get("direct_response"),
    )
    raw_response = state.get("grounded_response")
    deterministic = None
    response = None
    if raw_response:
        response = ValidatedResearchResponse.model_validate(raw_response)
        deterministic = verify_response_deterministically(
            response, investigation, run_id=str(state.get("run_id", "paired-72b"))
        )
    has_candidate_findings = bool(
        response and (response.content.findings or response.content.interpretations)
    )
    markdown = str(state.get("rendered_markdown", ""))
    rendered = _render_verification_summary(
        markdown, response, deterministic, None, procedural, "deterministic"
    )
    state["paired_d_verification"] = {
        "mode": "deterministic",
        "procedural": procedural.model_dump(mode="json"),
        "finding": deterministic.model_dump(mode="json") if deterministic else None,
    }
    state["paired_d_rendered_markdown"] = rendered
    return {
        "status": "completed",
        "operations": len(procedural.requirements)
        + (len(deterministic.deterministic_checks) if deterministic else 0),
        "procedural_status": "completed",
        "finding_status": (
            deterministic.status
            if deterministic is not None and has_candidate_findings
            else "not_applicable_no_candidate"
        ),
        "verification": state["paired_d_verification"],
        "rendered_markdown": rendered,
    }


def append_jsonl(path: str | Path, record: ExecutionRecord) -> None:
    """Append and flush a completed record before any downstream evaluation."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as stream:
        stream.write(record.model_dump_json() + "\n")
        stream.flush()


def load_jsonl(path: str | Path) -> list[ExecutionRecord]:
    p = Path(path)
    if not p.exists():
        return []
    return [
        ExecutionRecord.model_validate_json(line)
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def continuation_records(
    existing: list[ExecutionRecord], benchmark_hash: str, config_hash: str
) -> set[tuple[str, str]]:
    done = set()
    for row in existing:
        if (
            row.benchmark_digest != benchmark_hash
            or row.configuration_digest != config_hash
        ):
            raise ValueError("captured run benchmark/configuration identity mismatch")
        if row.status not in {
            ExecutionStatus.SCHEDULED,
            ExecutionStatus.NOT_EXECUTED,
        }:
            done.add((row.case_id, row.architecture_id))
    return done


def evaluate_numerical_record(
    expected: float, actual: Any, tolerance: float = 0.0
) -> str:
    try:
        return "correct" if abs(float(actual) - expected) <= tolerance else "incorrect"
    except (TypeError, ValueError):
        return "not_assessed"


def prepare_semantic_review_packet(
    record: ExecutionRecord,
    *,
    applicable_reference_criteria: list[dict[str, Any]],
) -> dict[str, Any]:
    """Prepare evaluator-stage material; architecture adapters never receive it."""
    return {
        "case_id": record.case_id,
        "original_question": record.question,
        "answer": record.response,
        "cited_or_acquired_evidence": [
            row.model_dump(mode="json") for row in record.evidence
        ],
        "applicable_reference_criteria": applicable_reference_criteria,
        "execution_facts": record.execution_records,
        "review_fields": [
            "factual_support",
            "citation_attribution",
            "scope_and_qualification",
            "answer_completeness",
            "uncertainty_and_abstention",
        ],
        "limitations": [
            "Architecture label omitted from packet; this is not a claim of blinding.",
            "Review must use the supplied passage and cannot infer support from citation resolution alone.",
        ],
    }
