"""Application entry point integrating existing investigation and synthesis runtimes."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Literal, TypedDict
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, model_validator

from aion.iterative_investigation import InvestigationBudgets
from aion.phase2_capabilities import (
    Phase2CapabilityResolver,
    Phase2ResearchConfiguration,
    Phase2RuntimeDependencies,
    ResolvedPhase2Runtime,
)
from aion.planned_research import _has_explicit_research_requirement
from aion.procedural_verification import (
    ProceduralVerificationReport,
    verify_procedural_requirements,
)
from aion.synthesis import (
    IncludedPassage,
    SynthesisContext,
    SynthesisLimits,
    SynthesisRunResult,
    ValidatedResearchResponse,
    build_synthesis_context,
    render_markdown,
    synthesize,
)
from aion.verification import (
    DeterministicVerificationRunResult,
    HybridVerificationRunResult,
    VerificationDependencies,
    VerificationLimits,
    decompose_response,
    select_verification_findings,
    verify_response,
    verify_response_deterministically,
)


class ResearchRunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    run_id: str = Field(default_factory=lambda: uuid4().hex)
    model_call_budget: int = Field(default=17, ge=1, le=64)
    reserved_synthesis_calls: int = Field(default=1, ge=0, le=1)
    verification_mode: Literal["none", "deterministic", "hybrid"] = "deterministic"
    verification_model_call_budget: int = Field(default=2, ge=0, le=2)
    reserved_verification_calls: int = Field(default=2, ge=0, le=2)
    max_findings_for_model_verification: int = Field(default=2, ge=0, le=10)
    decomposition_enabled: bool = False
    decomposition_call_budget: int = Field(default=0, ge=0, le=2)
    verification_timeout_seconds: float = Field(default=180, gt=0, le=180)
    verification_limits: VerificationLimits = Field(default_factory=VerificationLimits)
    overall_timeout_seconds: float = Field(default=900, gt=0, le=3600)
    synthesis_timeout_seconds: float = Field(default=180, gt=0, le=180)
    investigation_budgets: InvestigationBudgets = Field(
        default_factory=InvestigationBudgets
    )
    synthesis_limits: SynthesisLimits = Field(default_factory=SynthesisLimits)
    response_path: Literal["automatic", "research", "direct_conceptual"] = "automatic"
    fallback_max_passages: int = Field(default=20, ge=0, le=100)
    fallback_passage_characters: int = Field(default=1200, ge=100, le=6000)
    phase2_configuration_id: str | None = None
    phase2_profile_id: str | None = None
    phase2_configuration_identity: str | None = None

    @model_validator(mode="after")
    def phase2_identity_has_profile(self):
        if self.phase2_configuration_identity is not None and not (
            self.phase2_configuration_id or self.phase2_profile_id
        ):
            raise ValueError(
                "Phase 2 configuration identity requires an explicit selection"
            )
        return self


class DeterministicEvidenceReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    question: str
    passages: tuple[IncludedPassage, ...] = ()
    numerical_results: tuple[dict, ...] = ()
    source_metadata: tuple[dict, ...] = ()
    execution_failures: tuple[dict, ...] = ()
    objectives: tuple[dict, ...] = ()
    unresolved_gaps: tuple[dict, ...] = ()
    unsupported_objectives: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    omitted_evidence_ids: tuple[str, ...] = ()
    synthesis_omitted_evidence_ids: tuple[str, ...] = ()
    termination_reason: str
    evidence_status: Literal[
        "registered", "none_registered", "all_omitted", "integrity_failure"
    ]
    report_type: Literal["deterministic_evidence_report"] = (
        "deterministic_evidence_report"
    )

    def serialise(self) -> str:
        return self.model_dump_json(indent=2)


class ResearchRunResources(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    model_calls_by_stage: dict[str, int]
    actual_model_calls: int = Field(ge=0)
    simulated_model_calls: int = Field(ge=0)
    model_call_attempts: int = Field(ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    production_dispatches: int = Field(ge=0)
    actual_production_dispatches: int = Field(ge=0)
    simulated_production_dispatches: int = Field(ge=0)
    external_provider_operations: int | None = Field(default=None, ge=0)
    elapsed_seconds: float = Field(ge=0)
    synthesis_reservation: int = Field(ge=0)
    verification_model_calls: int = Field(default=0, ge=0)
    decomposition_model_calls: int = Field(default=0, ge=0)
    deterministic_verification_operations: int = Field(default=0, ge=0)
    procedural_verification_requirements: int = Field(default=0, ge=0)
    verification_elapsed_seconds: float = Field(default=0, ge=0)
    remaining_model_budget: int = Field(ge=0)


class ResearchRunResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    run_id: str
    original_question: str
    response_path: Literal[
        "direct_conceptual", "research", "evidence_requirement_conflict"
    ]
    investigation_outcome: dict[str, object] | None = None
    synthesis_outcome: SynthesisRunResult | None = None
    verification_mode: Literal["none", "deterministic", "hybrid"] = "none"
    procedural_verification: ProceduralVerificationReport | None = None
    deterministic_finding_verification: DeterministicVerificationRunResult | None = None
    semantic_finding_verification: HybridVerificationRunResult | None = None
    verification_selection: tuple[dict[str, object], ...] = ()
    decomposition_outcome: dict[str, object] | None = None
    final_response_type: Literal[
        "direct_conceptual_response",
        "grounded_numerical_response",
        "evidence_backed_synthesis",
        "partial_evidence_backed_synthesis",
        "deterministic_evidence_report",
        "no_evidence_limitation_report",
    ]
    grounded_response: ValidatedResearchResponse | None = None
    evidence_report: DeterministicEvidenceReport | None = None
    direct_response: str | None = None
    direct_invocation_outcome: dict[str, object] | None = None
    rendered_markdown: str
    limitations: tuple[str, ...]
    resource_measurements: ResearchRunResources
    termination_information: dict[str, object]
    graph_transitions: tuple[str, ...]
    failure_diagnostics: dict[str, object] = Field(default_factory=dict)

    def serialise(self) -> str:
        return self.model_dump_json(indent=2)


class ResearchDependencies:
    """Injected existing runtimes/backends. Investigation factory returns one shared runtime."""

    def __init__(
        self,
        *,
        model: BaseChatModel,
        investigation_factory: Callable[..., object],
        classify_route: Callable[[str], str] | None = None,
        direct_answer: Callable[[str, BaseChatModel], str] | None = None,
        model_execution_kind: Literal["actual", "simulated"] = "actual",
        synthesis_execution_kind: Literal["actual", "simulated"] | None = None,
        verification_execution_kind: Literal["actual", "simulated"] | None = None,
        operation_store=None,
        operation_store_identity: str | None = None,
        phase2_configuration: Phase2ResearchConfiguration | None = None,
        phase2_runtime_dependencies: Phase2RuntimeDependencies | None = None,
        fail_after_operation_outcome=None,
        defer_operation_recovery: bool = False,
    ):
        self.model = model
        self.investigation_factory = investigation_factory
        self.classify_route = classify_route or (lambda _question: "research")
        self.direct_answer = direct_answer
        self.model_execution_kind = model_execution_kind
        self.synthesis_execution_kind = synthesis_execution_kind or model_execution_kind
        self.verification_execution_kind = (
            verification_execution_kind or model_execution_kind
        )
        self.operation_store = operation_store
        self.operation_store_identity = operation_store_identity
        self.phase2_configuration = phase2_configuration
        self.phase2_runtime_dependencies = phase2_runtime_dependencies
        if phase2_runtime_dependencies is not None and phase2_configuration is None:
            raise ValueError("Phase 2 runtime dependencies require a configuration")
        self.fail_after_operation_outcome = fail_after_operation_outcome
        self.defer_operation_recovery = defer_operation_recovery

    def bind_phase2(
        self, configuration: ResearchRunConfig
    ) -> tuple[ResearchRunConfig, ResolvedPhase2Runtime | None]:
        """Resolve an explicit serializable profile selection to injected runtime objects."""
        if (
            configuration.phase2_profile_id is None
            and configuration.phase2_configuration_id is None
        ):
            if configuration.phase2_configuration_identity is not None:
                raise ValueError("Phase 2 fingerprint was supplied without a selection")
            return configuration, None
        if self.phase2_configuration is None:
            raise ValueError(
                "a Phase 2 profile was requested but no Phase 2 configuration is installed"
            )
        configured_operation_identity = (
            self.phase2_configuration.operation_store_identity
        )
        if (
            configuration.phase2_configuration_id is not None
            and configuration.phase2_configuration_id
            != self.phase2_configuration.configuration_id
        ):
            raise ValueError("requested Phase 2 configuration ID is not installed")
        if configured_operation_identity is not None and (
            configured_operation_identity != self.operation_store_identity
        ):
            raise ValueError(
                "configured durable operation store identity is unavailable or incompatible"
            )
        resolver = Phase2CapabilityResolver(
            self.phase2_configuration, self.phase2_runtime_dependencies
        )
        selection = (
            resolver.resolve(
                configuration.phase2_profile_id,
                configuration.phase2_configuration_identity,
            )
            if configuration.phase2_profile_id is not None
            else resolver.resolve_catalog(configuration.phase2_configuration_identity)
        )
        bound_configuration = configuration.model_copy(
            update={
                "phase2_configuration_id": self.phase2_configuration.configuration_id,
                "phase2_configuration_identity": self.phase2_configuration.configuration_identity,
            }
        )
        return bound_configuration, selection


def select_research_route(
    question: str,
    configuration: ResearchRunConfig,
    dependencies: ResearchDependencies,
) -> tuple[str, tuple[str, ...]]:
    """Apply AION's existing route selection and explicit-evidence override."""
    requested = configuration.response_path
    route = (
        dependencies.classify_route(question) if requested == "automatic" else requested
    )
    if route in {"direct", "conceptual"}:
        route = "direct_conceptual"
    elif route in {"evidence", "document", "numerical", "grounded_research"}:
        route = "research"
    limitations = ()
    if route == "direct_conceptual" and _has_explicit_research_requirement(question):
        route = "research"
        limitations = (
            "Routing conflict: an explicit external-evidence requirement overrode direct conceptual routing.",
        )
    return route, limitations


def investigation_budget_for_run(
    configuration: ResearchRunConfig, remaining_seconds: float
):
    """Apply the same shared-call and deadline budget used by ``run_research``."""
    inv_budget = min(
        configuration.investigation_budgets.model_invocations,
        max(
            0,
            configuration.model_call_budget
            - configuration.reserved_synthesis_calls
            - (
                configuration.reserved_verification_calls
                if configuration.verification_mode == "hybrid"
                else 0
            ),
        ),
    )
    return configuration.investigation_budgets.model_copy(
        update={
            "model_invocations": inv_budget,
            "overall_timeout_seconds": min(
                configuration.investigation_budgets.overall_timeout_seconds,
                max(0.001, remaining_seconds),
            ),
        }
    )


def invoke_direct_response(
    question: str, dependencies: ResearchDependencies
) -> tuple[str, dict[str, object] | None]:
    """Execute the existing injected direct-answer capability with its record."""
    if dependencies.direct_answer is None:
        return (
            "A direct conceptual responder was not configured; no research or source-grounded answer was generated.",
            None,
        )
    started = time.monotonic()
    try:
        value = dependencies.direct_answer(question, dependencies.model)
        if isinstance(value, AIMessage):
            usage = value.usage_metadata or {}
            answer = value.content
        elif isinstance(value, dict):
            usage = value.get("usage_metadata", value.get("usage", {})) or {}
            answer = value.get("text", value.get("response", value))
        else:
            usage = {}
            answer = value
        input_tokens = usage.get("input_tokens") if isinstance(usage, dict) else None
        output_tokens = usage.get("output_tokens") if isinstance(usage, dict) else None
        return str(answer), {
            "status": "completed",
            "execution": dependencies.model_execution_kind,
            "attempts": 1,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens
            if input_tokens is not None and output_tokens is not None
            else None,
            "elapsed_seconds": max(0.0, time.monotonic() - started),
        }
    except Exception as exc:  # noqa: BLE001 - preserve caller-visible failure
        return "Direct conceptual generation failed; no answer was produced.", {
            "status": "failed",
            "execution": dependencies.model_execution_kind,
            "attempts": 1,
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "error_type": type(exc).__name__,
            "error_message": str(exc)[:500],
            "elapsed_seconds": max(0.0, time.monotonic() - started),
        }


class _State(TypedDict, total=False):
    question: str
    route: str
    direct_response: str
    direct_invocation: dict[str, object]
    investigation: object
    investigation_runtime: object
    synthesis: SynthesisRunResult | None
    context: SynthesisContext | None
    fallback: DeterministicEvidenceReport | None
    response: ValidatedResearchResponse | None
    procedural_verification: ProceduralVerificationReport | None
    deterministic_verification: DeterministicVerificationRunResult | None
    semantic_verification: HybridVerificationRunResult | None
    verification_selection: tuple[dict[str, object], ...]
    decomposition: object | None
    verification_started_at: float
    rendered: str
    limitations: list[str]
    transitions: list[str]
    start_time: float
    failure: str | None
    failure_diagnostics: dict[str, object]


def _as_data(value):
    data = value.model_dump(mode="json") if isinstance(value, BaseModel) else value
    if not isinstance(data, dict):
        return data
    # ProgressiveResearchResult is an existing engine result with stable field
    # names of its own. Project it into the established synthesis and run
    # observation contract at this boundary instead of teaching downstream
    # consumers a second workspace/question vocabulary.
    if "question" in data and "original_question" not in data:
        data["original_question"] = data["question"]
    if "source_workspace_summary" in data and "source_workspace" not in data:
        data["source_workspace"] = data["source_workspace_summary"]
    resources = data.get("resources")
    if isinstance(resources, dict) and "action_dispatches" in resources:
        count = int(resources.get("action_dispatches", 0) or 0)
        execution_kind = data.get("model_execution_kind", "simulated")
        resources.setdefault(
            "actual_production_action_dispatches",
            count if execution_kind == "actual" else 0,
        )
        resources.setdefault(
            "simulated_production_action_dispatches",
            count if execution_kind != "actual" else 0,
        )
        resources.setdefault(
            "observed_external_http_requests", resources.get("http_requests")
        )
    return data


def _fallback(
    context: SynthesisContext,
    investigation,
    config: ResearchRunConfig,
    extra_limitations=(),
) -> DeterministicEvidenceReport:
    data = _as_data(investigation)
    evidence = data.get("evidence_ledger", {}).get("evidence", ())
    integrity_failure = any(
        x.startswith("Evidence context construction failed")
        for x in context.limitations
    )
    fallback_context = context
    if not integrity_failure:
        fallback_context = build_synthesis_context(
            investigation,
            limits=SynthesisLimits(
                max_passages=100,
                max_passage_characters=config.fallback_passage_characters,
                max_context_characters=100_000,
            ),
        )
    included = list(fallback_context.passages[: config.fallback_max_passages])
    omitted = list(fallback_context.omitted_evidence_ids)
    if len(fallback_context.passages) > config.fallback_max_passages:
        omitted.extend(
            x.evidence_id
            for x in fallback_context.passages[config.fallback_max_passages :]
        )
    rows = tuple(
        item.model_copy(
            update={
                "text": item.text[: config.fallback_passage_characters],
                "complete": item.complete
                and len(item.text) <= config.fallback_passage_characters,
            }
        )
        for item in included
    )
    limitations = list(context.limitations)
    status = (
        "integrity_failure"
        if integrity_failure
        else "none_registered"
        if not evidence
        else "all_omitted"
        if not rows
        else "registered"
    )
    if omitted:
        limitations.append(
            f"Evidence report omitted {len(omitted)} passage(s) under fallback rendering bounds."
        )
    return DeterministicEvidenceReport(
        question=context.original_question,
        passages=rows,
        numerical_results=context.numerical_results,
        source_metadata=tuple(data.get("source_workspace", {}).get("sources", ())),
        execution_failures=tuple(
            {
                "action": x.get("action"),
                "status": x.get("status"),
                "error_type": x.get("error_type"),
            }
            for x in data.get("execution_outcomes", ())
            if x.get("status") in {"failed", "transport_failure"}
        ),
        objectives=tuple(data.get("objectives", ())),
        unresolved_gaps=tuple(data.get("unresolved_gaps", ())),
        unsupported_objectives=tuple(data.get("unsupported_objectives", ())),
        limitations=tuple(
            dict.fromkeys(
                (*limitations, *data.get("limitations", ()), *extra_limitations)
            )
        ),
        omitted_evidence_ids=tuple(dict.fromkeys(omitted)),
        synthesis_omitted_evidence_ids=context.omitted_evidence_ids,
        termination_reason=data.get("termination_reason", "unknown"),
        evidence_status=status,
    )


def render_evidence_report(report: DeterministicEvidenceReport) -> str:
    lines = [
        "# Deterministic evidence report",
        "",
        f"**Question:** {report.question}",
        "",
        "This is an application-assembled evidence report, not a model-synthesised research answer.",
    ]
    if report.passages:
        lines.extend(["", "## Registered passages"])
        for p in report.passages:
            title = p.source_metadata.get("title", p.source_id)
            locator = (
                f"PDF page {p.page_number}"
                if p.page_number is not None
                else f"section {p.section_id}"
            )
            lines.extend(["", f"### {p.alias}: {title} ({locator})", "", p.text])
            lines.append(
                f"Source `{p.source_id}`; evidence `{p.evidence_id}`; acquisition level `{p.section_type}`."
            )
            if p.source_metadata.get("canonical_url"):
                lines.append(f"Source URL: {p.source_metadata['canonical_url']}")
            if p.source_metadata.get("doi"):
                lines.append(f"DOI: {p.source_metadata['doi']}")
            if p.source_metadata.get("revision_id"):
                lines.append(f"Source version: {p.source_metadata['revision_id']}")
            if not p.complete:
                lines.append("[Passage excerpt truncated by evidence report bounds.]")
    if report.numerical_results:
        lines.extend(["", "## Completed numerical operations"])
        for x in report.numerical_results:
            lines.append(
                f"- {x.get('result_id')}: {x.get('operation')}; inputs={x.get('inputs')}; output={x.get('value')}; dependencies={x.get('dependency_result_ids')}; units={x.get('units') or 'not recorded'}; status={x.get('status')}."
            )
    if report.execution_failures:
        lines.extend(["", "## Failed investigation actions"])
        lines.extend(
            f"- {x.get('action')}: {x.get('status')} ({x.get('error_type') or 'details unavailable'})."
            for x in report.execution_failures
        )
    metadata_only = [
        x
        for x in report.source_metadata
        if x.get("content_availability") == "metadata_only"
    ]
    if metadata_only:
        lines.extend(["", "## Source metadata only"])
        lines.extend(
            f"- {x.get('title', x.get('source_id'))}: metadata available; no registered passage is asserted from this record."
            for x in metadata_only
        )
    if report.objectives:
        lines.extend(["", "## Known objectives"])
        lines.extend(
            f"- {x.get('description', x.get('objective_id'))}"
            for x in report.objectives
        )
    unresolved_reasons = tuple(
        dict.fromkeys(
            x.get("reason", x.get("category", str(x))) for x in report.unresolved_gaps
        )
    )
    if report.unresolved_gaps or report.unsupported_objectives:
        lines.extend(["", "## Unresolved and unsupported requirements"])
        lines.extend(f"- {reason}" for reason in unresolved_reasons)
        lines.extend(
            f"- Unsupported objective: {x}" for x in report.unsupported_objectives
        )
    lines.extend(
        [
            "",
            "## Limitations",
            f"- Evidence status: {report.evidence_status}.",
            f"- Investigation termination: {report.termination_reason}.",
        ]
    )
    if report.evidence_status == "none_registered":
        lines.append("- No registered evidence passages were acquired.")
    if report.evidence_status == "all_omitted":
        lines.append(
            "- Evidence was acquired, but no passage fit the deterministic evidence report bounds."
        )
    if report.evidence_status == "integrity_failure":
        lines.append(
            "- Registered evidence failed context integrity checks and was withheld from excerpts."
        )
    if report.synthesis_omitted_evidence_ids:
        lines.append(
            f"- {len(report.synthesis_omitted_evidence_ids)} passage(s) were omitted from the model synthesis context; the report includes them only where fallback bounds allowed."
        )
    if not report.numerical_results:
        lines.append("- No completed numerical operations were recorded.")
    lines.extend(
        f"- {x}"
        for x in dict.fromkeys(report.limitations)
        if x not in unresolved_reasons
    )
    lines.extend(
        f"- {len(report.omitted_evidence_ids)} evidence passage(s) omitted by report bounds."
        for _ in [0]
        if report.omitted_evidence_ids
    )
    return "\n".join(lines) + "\n"


def _render_verification_summary(
    markdown,
    candidate,
    deterministic,
    semantic,
    procedural,
    mode,
):
    """Add concise status labels while leaving canonical candidate text intact."""
    if mode == "none":
        return markdown
    lines = ["", "## Verification status", ""]
    lines.append(f"Verification mode: **{mode}**.")
    if procedural is not None:
        lines.append(
            "Procedural outcomes describe recorded actions only; they do not establish scientific coverage."
        )
        lines.append(
            f"Known requirement inventory: **{procedural.requirement_inventory_status}**; outcomes: {procedural.counts}."
        )
        if procedural.requirement_inventory_status != "complete":
            lines.append(
                "Completeness of the original user request is not established by the known requirement inventory."
            )
        for row in procedural.requirements:
            if row.status != "satisfied":
                lines.append(
                    f"- **{row.status.replace('_', ' ')}:** {row.description} — {row.justification}"
                )
        for check in procedural.candidate_execution_claim_checks:
            if check.status != "consistent":
                lines.append(
                    f"- Candidate execution claim **{check.status}**: {check.justification}"
                )
    checks = deterministic.deterministic_checks if deterministic else ()
    model_outcomes = semantic.outcomes if semantic else ()
    findings = (
        semantic.findings
        if semantic
        else deterministic.findings
        if deterministic
        else ()
    )
    if candidate is None:
        lines.append(
            "No accepted candidate research finding was available for finding-level verification."
        )
        if deterministic is None:
            lines.append("No deterministic finding checks were completed.")
        elif deterministic.status == "context_failure":
            lines.append(
                "Deterministic finding checks were rejected because verification context validation failed."
            )
        elif deterministic.deterministic_checks:
            lines.append(
                f"Completed {len(deterministic.deterministic_checks)} deterministic finding check(s); these establish only their listed execution or reference facts."
            )
        if mode != "none":
            lines.append(
                "Semantic evidence support was not assessed; no independent scientific validation occurred."
            )
    elif not findings:
        lines.append(
            "No eligible finding-level target was available; finding-level verification is not applicable to this response."
        )
        if mode != "none":
            lines.append("Semantic evidence support was not assessed.")
    for finding in findings:
        semantic_rows = [
            row for row in model_outcomes if row.assertion_id == finding.finding_id
        ]
        det_rows = [row for row in checks if row.finding_id == finding.finding_id]
        adverse = next(
            (
                row.status
                for row in semantic_rows
                if row.status
                in {
                    "contradicted",
                    "numerical_inconsistency",
                    "attribution_error",
                    "scope_error",
                }
            ),
            None,
        )
        if adverse is None:
            adverse = next(
                (
                    row.status
                    for row in det_rows
                    if row.status
                    in {
                        "contradicted",
                        "numerical_inconsistency",
                        "attribution_error",
                        "scope_error",
                    }
                ),
                None,
            )
        if adverse:
            label = adverse.replace("_", " ").upper()
        elif any(row.status == "partially_supported" for row in semantic_rows):
            label = "PARTIALLY SUPPORTED (MODEL ASSESSMENT)"
        elif not semantic_rows or all(
            row.status == "unassessed" for row in semantic_rows
        ):
            label = "SEMANTICALLY UNASSESSED"
        else:
            label = "MODEL-ASSESSED"
        # Annotate the rendered occurrence, preserving the original finding text.
        bullet = f"- {finding.original_text}"
        if bullet in markdown:
            markdown = markdown.replace(
                bullet, f"- **[{label}]** {finding.original_text}", 1
            )
        lines.append(
            f"- `{finding.finding_alias}`: {label}; original candidate retained."
        )
        for row in det_rows:
            if row.dimension in {
                "numerical_consistency",
                "citation_provenance",
                "execution_consistency",
                "structural_reference_validity",
            }:
                lines.append(
                    f"  - Deterministic {row.dimension}: **{row.status}** — {row.justification}"
                )
        for row in semantic_rows:
            if row.status != "unassessed":
                lines.append(
                    f"  - Model-assisted {row.dimension}: **{row.status}** — {row.justification}"
                )
    if semantic and semantic.invocations:
        lines.append(
            "Model-assisted outcomes are not independent scientific verification."
        )
    if semantic and semantic.diagnostics:
        lines.append(
            f"Semantic verification diagnostics: {len(semantic.diagnostics)}; rejected proposals are excluded from findings."
        )
    if candidate is not None and not model_outcomes:
        lines.append(
            "Semantic evidence support was not assessed by a model; deterministic checks do not establish support for the complete finding."
        )
    if deterministic and deterministic.status == "context_failure":
        lines.append(
            "Deterministic finding checks were unavailable because verification context validation failed."
        )
    return markdown.rstrip() + "\n" + "\n".join(lines) + "\n"


def _has_uncertain_server_execution(investigation) -> bool:
    """Return true only for structured invocation outcomes with uncertain execution."""
    data = _as_data(investigation)
    resources = data.get("resources") or {}
    rows = [
        *resources.get("model_call_records", ()),
        *resources.get("invocation_outcomes", ()),
        *data.get("assessment_invocation_outcomes", ()),
    ]
    for row in rows:
        if not isinstance(row, dict):
            continue
        status = str(row.get("status", "")).casefold()
        server_status = str(
            row.get("server_generation_status", row.get("server_execution_status", ""))
        ).casefold()
        timed_out = bool(
            row.get("client_wait_expired") or row.get("caller_wait_timed_out")
        ) or status in {"timeout", "caller_wait_timeout", "interrupted"}
        error_type = str(row.get("error_type", "")).casefold()
        explicit_transport_timeout = (
            status in {"transport_timeout", "transport_failure", "invocation_failure"}
            and "timeout" in error_type
            and row.get("server_cancellation_confirmed") is not True
        )
        if timed_out and server_status in {"unknown", "not_reported", ""}:
            return True
        if explicit_transport_timeout:
            return True
    return False


def _synthesis_has_uncertain_server_execution(synthesis) -> bool:
    if synthesis is None:
        return False
    return synthesis.caller_wait_timed_out or (
        synthesis.error_type is not None
        and "timeout" in synthesis.error_type.casefold()
        and not synthesis.server_cancellation_confirmed
    )


def run_research(
    question: str,
    configuration: ResearchRunConfig,
    dependencies: ResearchDependencies,
    *,
    framework_config: RunnableConfig | None = None,
) -> ResearchRunResult:
    """Coordinate research, optionally propagating framework tags/metadata/callbacks.

    ``framework_config`` is an opt-in LangGraph configuration channel. It does
    not enable hosted tracing by itself and is not stored in the research result.
    """
    if not question.strip():
        raise ValueError("question must be nonempty")
    configuration, phase2_runtime = dependencies.bind_phase2(configuration)
    state: _State = {
        "question": question,
        "start_time": time.monotonic(),
        "transitions": [],
        "limitations": [],
    }

    def route_node(s):
        route, route_limitations = select_research_route(
            s["question"], configuration, dependencies
        )
        s["limitations"].extend(route_limitations)
        s["route"] = route
        s["transitions"].append("request_routed")
        return s

    def direct_node(s):
        s["direct_response"], s["direct_invocation"] = invoke_direct_response(
            s["question"], dependencies
        )
        if s["direct_invocation"] and s["direct_invocation"].get("status") == "failed":
            s["failure_diagnostics"] = {
                "direct_generation": {
                    "status": "failed",
                    "error_type": s["direct_invocation"].get("error_type"),
                    "message": s["direct_invocation"].get("error_message"),
                }
            }
        s["transitions"].append("direct_response_completed")
        return s

    def investigate_node(s):
        elapsed = time.monotonic() - s["start_time"]
        remaining = max(0.0, configuration.overall_timeout_seconds - elapsed)
        budgets = investigation_budget_for_run(configuration, remaining)
        runtime = None
        try:
            factory_arguments = {
                "question": s["question"],
                "run_id": configuration.run_id,
                "model": dependencies.model,
                "budgets": budgets,
                "model_execution_kind": dependencies.model_execution_kind,
                "overall_deadline": s["start_time"]
                + configuration.overall_timeout_seconds,
            }
            if phase2_runtime is not None:
                factory_arguments["phase2_runtime"] = phase2_runtime
            runtime = dependencies.investigation_factory(**factory_arguments)
            s["investigation_runtime"] = runtime
            s["transitions"].append("investigation_started")
            result = runtime.invoke()
            if hasattr(result, "source_workspace_summary"):
                result = _as_data(result)
            s["investigation"] = result
            s["transitions"].append("investigation_completed")
        except Exception as exc:  # noqa: BLE001 - preserve failure and shared runtime state
            s["failure"] = f"investigation {type(exc).__name__}: {exc}"
            production = getattr(runtime, "production", None)
            progressive = getattr(runtime, "_owned_progressive", None)
            invocation_records = [
                *(
                    getattr(progressive, "call_records", ())
                    if progressive is not None
                    else ()
                ),
                *(
                    getattr(production, "model_invocation_records", ())
                    if production
                    else ()
                ),
            ]
            initial_execution = getattr(runtime, "last_initial_execution", None)
            initial_data = (
                _as_data(initial_execution) if initial_execution is not None else {}
            )
            known_inputs = [
                row.get("input_tokens")
                for row in invocation_records
                if row.get("execution") == "actual"
            ]
            known_outputs = [
                row.get("output_tokens")
                for row in invocation_records
                if row.get("execution") == "actual"
            ]
            s["investigation"] = {
                "original_question": s["question"],
                "initial_execution": initial_data,
                "objectives": (),
                "unsupported_objectives": (),
                "evidence_ledger": production.ledger.snapshot().model_dump(mode="json")
                if production is not None
                else {"evidence": []},
                "source_workspace": production.workspace.summary()
                if production is not None
                else {"sources": []},
                "execution_outcomes": (),
                "action_history": (),
                "limitations": (s["failure"],),
                "unresolved_gaps": (),
                "termination_reason": "investigation_failure",
                "resources": {
                    "model_call_records": invocation_records,
                    "model_invocations": len(invocation_records),
                    "actual_model_invocations": sum(
                        row.get("execution") == "actual" for row in invocation_records
                    ),
                    "simulated_model_invocations": sum(
                        row.get("execution") == "simulated"
                        for row in invocation_records
                    ),
                    "input_tokens": None
                    if any(value is None for value in known_inputs)
                    else sum(known_inputs),
                    "output_tokens": None
                    if any(value is None for value in known_outputs)
                    else sum(known_outputs),
                    "token_usage_incomplete": any(
                        row.get("execution") == "actual"
                        and (
                            row.get("input_tokens") is None
                            or row.get("output_tokens") is None
                        )
                        for row in invocation_records
                    ),
                },
            }
            s["transitions"].append("investigation_failed")
        return s

    def synthesize_node(s):
        remaining = configuration.overall_timeout_seconds - (
            time.monotonic() - s["start_time"]
        )
        calls_used = _known_model_attempts(s.get("investigation"))
        remaining_calls = max(0, configuration.model_call_budget - calls_used)
        try:
            s["context"] = build_synthesis_context(
                s["investigation"], limits=configuration.synthesis_limits
            )
        except Exception as exc:  # noqa: BLE001 - preserve evidence identity and fail closed
            data = _as_data(s["investigation"])
            evidence_rows = data.get("evidence_ledger", {}).get("evidence", ())
            bad_ids = tuple(
                row.get("evidence_id", f"unidentified-{index + 1}")
                for index, row in enumerate(evidence_rows)
            )
            initial = data.get("initial_execution") or {}
            numerics = (
                tuple(initial.get("numerical_results", ()))
                if isinstance(initial, dict)
                else ()
            )
            s["context"] = SynthesisContext(
                original_question=s["question"],
                objectives=tuple(data.get("objectives", ())),
                evidence_aliases={},
                included_evidence_ids=(),
                omitted_evidence_ids=bad_ids,
                truncated_evidence_ids=(),
                numerical_results=numerics,
                assessment_status="unavailable",
                limitations=(
                    *data.get("limitations", ()),
                    f"Evidence context construction failed ({type(exc).__name__}); registered text was withheld.",
                ),
                estimated_characters=len(s["question"]),
                estimated_tokens=(len(s["question"]) + 3) // 4,
                selection_method="integrity_failure",
            )
            s["failure_diagnostics"] = {
                "context_construction": {
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
            }
            s["synthesis"] = None
            s["transitions"].append("synthesis_skipped_context_integrity_failure")
            return s
        if _has_uncertain_server_execution(s["investigation"]):
            diagnostic = (
                "Synthesis was not attempted because a preceding invocation has an "
                "uncertain server execution status. No cancellation is inferred."
            )
            s["limitations"].append(diagnostic)
            s["synthesis"] = SynthesisRunResult(
                status="skipped_uncertain_upstream_invocation",
                error_type="UncertainServerExecution",
                error_message=diagnostic,
                diagnostic={
                    "reason": "uncertain_upstream_server_execution",
                    "server_cancellation_confirmed": False,
                },
                actual_model_invocations=0,
                elapsed_ms=0,
                structured_output_status="not_attempted",
                structural_validation_status="not_attempted",
            )
            s["response"] = None
            s["transitions"].append("synthesis_skipped_uncertain_server_execution")
            return s
        if remaining <= 0 or remaining_calls < max(
            1, configuration.reserved_synthesis_calls
        ):
            s["limitations"].append(
                "Synthesis skipped because the shared run deadline or reserved model-call budget was unavailable."
            )
            s["synthesis"] = None
            s["transitions"].append("synthesis_skipped_budget_or_deadline")
        else:
            timeout = min(configuration.synthesis_timeout_seconds, remaining)
            _, result = synthesize(
                s["investigation"],
                dependencies.model,
                timeout_seconds=timeout,
                limits=configuration.synthesis_limits,
                context=s["context"],
            )
            s["synthesis"] = result
            s["response"] = result.response
            s["transitions"].append("synthesis_" + result.status)
            if result.error_message:
                s["limitations"].append(
                    "Synthesis did not produce an accepted grounded response: "
                    + result.status
                )
        return s

    def verify_node(s):
        if (
            configuration.verification_mode == "none"
            or s.get("route") == "direct_conceptual"
        ):
            s["transitions"].append("verification_skipped_mode_none_or_direct")
            return s
        s["verification_started_at"] = time.monotonic()
        investigation = s.get("investigation")
        response = s.get("response")
        s["procedural_verification"] = verify_procedural_requirements(
            investigation, response
        )
        s["transitions"].append("procedural_verification_completed")
        if response is None:
            s["transitions"].append("finding_verification_skipped_no_candidate")
            return s
        s["deterministic_verification"] = verify_response_deterministically(
            response,
            investigation,
            run_id=configuration.run_id,
            synthesis_context=s.get("context"),
            limits=configuration.verification_limits,
        )
        s["transitions"].append(
            "deterministic_finding_verification_"
            + s["deterministic_verification"].status
        )
        if configuration.verification_mode != "hybrid":
            return s

        used = _known_model_attempts(investigation)
        synthesis = s.get("synthesis")
        used += synthesis.actual_model_invocations if synthesis else 0
        remaining_calls = max(0, configuration.model_call_budget - used)
        verification_slots = min(
            configuration.reserved_verification_calls, remaining_calls
        )
        decomposition_slots = (
            min(configuration.decomposition_call_budget, max(0, verification_slots - 1))
            if configuration.decomposition_enabled
            else 0
        )
        semantic_slots = min(
            configuration.verification_model_call_budget,
            max(0, verification_slots - decomposition_slots),
        )
        selected_ids, selection = select_verification_findings(
            response,
            run_id=configuration.run_id,
            maximum=min(
                configuration.max_findings_for_model_verification, semantic_slots
            ),
        )
        s["verification_selection"] = selection
        if _synthesis_has_uncertain_server_execution(synthesis):
            selected_ids = ()
            s["limitations"].append(
                "Model-based verification was skipped after synthesis left server execution uncertain; cancellation is not inferred."
            )
        timeout = min(
            configuration.verification_timeout_seconds,
            max(
                0.0,
                configuration.overall_timeout_seconds
                - (time.monotonic() - s["start_time"]),
            ),
        )
        deadline = s["start_time"] + configuration.overall_timeout_seconds
        decomp_result = None
        semantic_skipped_after_decomposition_timeout = False
        if (
            configuration.decomposition_enabled
            and configuration.decomposition_call_budget > 0
            and selected_ids
            and timeout > 0
        ):
            decomp_budget = min(decomposition_slots, len(selected_ids))
            decomp_ids = selected_ids[:decomp_budget]
            if decomp_ids:
                decomp_result = decompose_response(
                    response,
                    investigation,
                    VerificationDependencies(
                        decomposition_model=dependencies.model,
                        execution_kind=dependencies.verification_execution_kind,
                    ),
                    run_id=configuration.run_id,
                    synthesis_context=s.get("context"),
                    limits=configuration.verification_limits,
                    timeout_seconds=timeout,
                    finding_ids=decomp_ids,
                    overall_deadline=deadline,
                )
                s["decomposition"] = decomp_result
                s["transitions"].append(
                    "optional_decomposition_" + decomp_result.status
                )
                if any(call.status == "timeout" for call in decomp_result.invocations):
                    selected_ids = ()
                    semantic_skipped_after_decomposition_timeout = True
                    s["limitations"].append(
                        "Semantic verification was skipped after decomposition caller timeout because server execution status is unknown."
                    )
        semantic_budget = min(
            len(selected_ids),
            max(
                0,
                configuration.model_call_budget
                - used
                - (len(decomp_result.invocations) if decomp_result else 0),
                semantic_slots,
            ),
        )
        selected_ids = selected_ids[:semantic_budget]
        s["semantic_verification"] = verify_response(
            response,
            investigation,
            dependencies.model,
            run_id=configuration.run_id,
            decomposition=decomp_result,
            synthesis_context=s.get("context"),
            limits=configuration.verification_limits,
            execution_kind=dependencies.verification_execution_kind,
            timeout_seconds=max(timeout, 0.001),
            finding_ids=selected_ids,
            overall_deadline=deadline,
        )
        s["transitions"].append(
            "semantic_finding_verification_skipped_after_uncertain_decomposition"
            if semantic_skipped_after_decomposition_timeout
            else "semantic_finding_verification_" + s["semantic_verification"].status
        )
        return s

    def assemble_node(s):
        s.setdefault("failure_diagnostics", {})
        response = s.get("response")
        has_research_content = bool(
            response
            and (
                response.content.findings
                or response.content.interpretations
                or response.numerical_results
            )
        )
        if response is not None and (
            has_research_content
            or response.investigation_outcome.get("registered_evidence_count", 0) > 0
        ):
            try:
                s["rendered"] = render_markdown(s["response"])
                s["rendered"] = _render_verification_summary(
                    s["rendered"],
                    response,
                    s.get("deterministic_verification"),
                    s.get("semantic_verification"),
                    s.get("procedural_verification"),
                    configuration.verification_mode,
                )
                s["transitions"].append("grounded_response_rendered")
                return s
            except Exception as exc:  # noqa: BLE001 - fallback must preserve investigation data
                s["failure_diagnostics"]["rendering"] = {
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
                s["limitations"].append(
                    "Grounded response rendering failed; deterministic evidence report used."
                )
                s["response"] = None
        context = s.get("context") or build_synthesis_context(
            s["investigation"], limits=configuration.synthesis_limits
        )
        s["fallback"] = _fallback(
            context, s["investigation"], configuration, s.get("limitations", ())
        )
        try:
            s["rendered"] = render_evidence_report(s["fallback"])
            s["rendered"] = _render_verification_summary(
                s["rendered"],
                None,
                None,
                None,
                s.get("procedural_verification"),
                configuration.verification_mode,
            )
            s["transitions"].append("deterministic_evidence_report_rendered")
        except Exception as exc:  # noqa: BLE001 - report rendering outcome is explicit
            s["failure_diagnostics"]["fallback_rendering"] = {
                "status": "failed",
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
            s["rendered"] = (
                "# Deterministic evidence report\n\nEvidence report rendering failed. Refer to the serialized investigation and evidence ledger.\n"
            )
            s["transitions"].append("fallback_rendering_failed")
        return s

    def is_research(s):
        return "investigate" if s["route"] != "direct_conceptual" else "direct"

    graph = StateGraph(_State)
    graph.add_node("route", route_node)
    graph.add_node("investigate", investigate_node)
    graph.add_node("synthesize", synthesize_node)
    graph.add_node("verify", verify_node)
    graph.add_node("assemble", assemble_node)
    graph.add_node("direct", direct_node)
    graph.add_edge(START, "route")
    graph.add_conditional_edges(
        "route", is_research, {"investigate": "investigate", "direct": "direct"}
    )
    graph.add_edge("investigate", "synthesize")
    graph.add_edge("synthesize", "verify")
    graph.add_edge("verify", "assemble")
    graph.add_edge("assemble", END)
    graph.add_edge("direct", END)
    graph_config = dict(framework_config or {})
    graph_config.setdefault("recursion_limit", 20)
    result = graph.compile().invoke(state, config=graph_config)

    investigation = result.get("investigation")
    data = _as_data(investigation) if investigation is not None else {}
    synth_result = result.get("synthesis")
    response = result.get("response")
    report = result.get("fallback")
    if result["route"] == "direct_conceptual":
        final_type = "direct_conceptual_response"
        path = "direct_conceptual"
    elif response and not (
        not response.content.findings
        and not response.content.interpretations
        and not response.numerical_results
        and response.investigation_outcome.get("registered_evidence_count", 0) == 0
    ):
        final_type = (
            "grounded_numerical_response"
            if response.content.findings
            and all(f.kind == "numerical" for f in response.content.findings)
            else "partial_evidence_backed_synthesis"
            if response.unresolved_gaps or response.unsupported_objectives
            else "evidence_backed_synthesis"
        )
        path = (
            "evidence_requirement_conflict"
            if any(x.startswith("Routing conflict") for x in result["limitations"])
            else "research"
        )
    else:
        final_type = (
            "no_evidence_limitation_report"
            if report.evidence_status == "none_registered"
            and not report.numerical_results
            else "deterministic_evidence_report"
        )
        path = (
            "evidence_requirement_conflict"
            if any(x.startswith("Routing conflict") for x in result["limitations"])
            else "research"
        )
    verification_result = result.get("semantic_verification")
    deterministic_result = result.get("deterministic_verification")
    decomposition_result = result.get("decomposition")
    verification_elapsed = (
        max(0.0, time.monotonic() - result["verification_started_at"])
        if result.get("verification_started_at")
        else 0.0
    )
    resources = _resource_summary(
        data,
        synth_result,
        configuration,
        time.monotonic() - state["start_time"],
        dependencies.model_execution_kind,
        dependencies.synthesis_execution_kind,
        verification_result,
        decomposition_result,
        deterministic_result,
        result.get("procedural_verification"),
        verification_elapsed,
        result.get("direct_invocation"),
    )
    limitations = tuple(
        dict.fromkeys(
            (
                *result.get("limitations", ()),
                *(
                    response.limitations
                    if response
                    else report.limitations
                    if report
                    else ()
                ),
            )
        )
    )
    if result["route"] == "direct_conceptual":
        rendered = (
            "# Direct conceptual response\n\n"
            + str(result.get("direct_response", ""))
            + "\n"
        )
    else:
        rendered = result["rendered"]
    runtime = result.get("investigation_runtime")
    if runtime is not None:
        try:
            runtime.close()
        finally:
            production = getattr(runtime, "production", None)
            if production is not None:
                production.close()
    return ResearchRunResult(
        run_id=configuration.run_id,
        original_question=question,
        response_path=path,
        investigation_outcome={
            k: data.get(k)
            for k in (
                "status",
                "termination_reason",
                "initial_execution",
                "objectives",
                "unsupported_objectives",
                "unresolved_gaps",
                "limitations",
                "source_workspace",
                "evidence_ledger",
                "execution_outcomes",
                "assessment_history",
                "phase2_executions",
                "resources",
            )
        }
        if data
        else None,
        synthesis_outcome=synth_result,
        verification_mode=configuration.verification_mode,
        procedural_verification=result.get("procedural_verification"),
        deterministic_finding_verification=deterministic_result,
        semantic_finding_verification=verification_result,
        verification_selection=result.get("verification_selection", ()),
        decomposition_outcome=(
            decomposition_result.model_dump(mode="json")
            if decomposition_result is not None
            else None
        ),
        final_response_type=final_type,
        grounded_response=response,
        evidence_report=report,
        direct_response=result.get("direct_response"),
        direct_invocation_outcome=result.get("direct_invocation"),
        rendered_markdown=rendered,
        limitations=limitations,
        resource_measurements=resources,
        termination_information={
            "investigation": data.get("termination_reason") if data else "not_started",
            "synthesis": synth_result.status if synth_result else "not_run",
            "verification": verification_result.status
            if verification_result
            else "not_run"
            if configuration.verification_mode == "none"
            else "deterministic_only"
            if deterministic_result
            else "procedural_only"
            if result.get("procedural_verification")
            else "not_applicable",
            "overall_deadline_seconds": configuration.overall_timeout_seconds,
        },
        graph_transitions=tuple(result.get("transitions", ())),
        failure_diagnostics={
            **result.get("failure_diagnostics", {}),
            **(
                {"synthesis": synth_result.diagnostic}
                if synth_result and synth_result.diagnostic
                else {}
            ),
            **(
                {"semantic_verification": list(verification_result.diagnostics)}
                if verification_result and verification_result.diagnostics
                else {}
            ),
            **(
                {"decomposition": list(decomposition_result.diagnostics)}
                if decomposition_result and decomposition_result.diagnostics
                else {}
            ),
        },
    )


def _known_model_attempts(investigation) -> int:
    data = _as_data(investigation)
    resources = data.get("resources", {})
    if "model_invocations" in resources:
        return int(resources.get("model_invocations", 0) or 0)
    return len(resources.get("model_call_records", ()))


def _resource_summary(
    investigation,
    synthesis,
    config,
    elapsed,
    model_execution_kind="actual",
    synthesis_execution_kind=None,
    verification=None,
    decomposition=None,
    deterministic=None,
    procedural=None,
    verification_elapsed=0.0,
    direct_invocation=None,
) -> ResearchRunResources:
    records = list(investigation.get("resources", {}).get("model_call_records", ()))
    synthesis_execution_kind = synthesis_execution_kind or model_execution_kind
    stage_counts: dict[str, int] = {}
    for call in records:
        purpose = call.get("purpose", "investigation_other")
        stage_counts[purpose] = stage_counts.get(purpose, 0) + int(
            call.get("model_invocations", 1)
        )
    for stage in (
        "classification",
        "initial_execution_decision",
        "research_assessment",
        "followup_proposal",
        "claim_generation",
        "synthesis",
        "semantic_verification",
        "claim_decomposition",
        "procedural_verification",
    ):
        stage_counts.setdefault(stage, 0)
    synth_attempts = synthesis.actual_model_invocations if synthesis else 0
    stage_counts["synthesis"] = synth_attempts
    verification_invocations = list(verification.invocations) if verification else []
    decomposition_invocations = list(decomposition.invocations) if decomposition else []
    semantic_attempts = len(verification_invocations)
    decomposition_attempts = len(decomposition_invocations)
    stage_counts["semantic_verification"] = semantic_attempts
    stage_counts["claim_decomposition"] = decomposition_attempts
    stage_counts["procedural_verification"] = 0
    direct_attempts = int((direct_invocation or {}).get("attempts", 0))
    if direct_attempts:
        stage_counts["direct_conceptual"] = direct_attempts
    resources = investigation.get("resources", {})
    if "model_invocations" in resources:
        total_attempts = int(resources.get("model_invocations", 0) or 0)
        actual = int(resources.get("actual_model_invocations", 0) or 0)
        simulated = int(resources.get("simulated_model_invocations", 0) or 0)
    else:
        total_attempts = sum(int(x.get("model_invocations", 1)) for x in records)
        actual = sum(
            int(x.get("model_invocations", 1))
            for x in records
            if x.get("execution") == "actual"
        )
        simulated = sum(
            int(x.get("model_invocations", 1))
            for x in records
            if x.get("execution") == "simulated"
        )
    if synthesis and synth_attempts and synthesis_execution_kind == "actual":
        actual += synth_attempts
    elif synthesis and synth_attempts:
        simulated += synth_attempts
    actual += sum(
        row.execution == "actual"
        for row in verification_invocations + decomposition_invocations
    )
    simulated += sum(
        row.execution == "simulated"
        for row in verification_invocations + decomposition_invocations
    )
    if direct_attempts and direct_invocation.get("execution") == "actual":
        actual += direct_attempts
    elif direct_attempts:
        simulated += direct_attempts
    input_values = [
        x.get("input_tokens") for x in records if x.get("execution") == "actual"
    ]
    output_values = [
        x.get("output_tokens") for x in records if x.get("execution") == "actual"
    ]
    if direct_attempts and direct_invocation.get("execution") == "actual":
        input_values.append(direct_invocation.get("input_tokens"))
        output_values.append(direct_invocation.get("output_tokens"))
    if synthesis and synth_attempts and synthesis_execution_kind == "actual":
        input_values.append(synthesis.input_tokens)
        output_values.append(synthesis.output_tokens)
    input_values.extend(
        row.input_tokens
        for row in verification_invocations + decomposition_invocations
        if row.execution == "actual"
    )
    output_values.extend(
        row.output_tokens
        for row in verification_invocations + decomposition_invocations
        if row.execution == "actual"
    )
    inputs = None if any(x is None for x in input_values) else sum(input_values)
    outputs = None if any(x is None for x in output_values) else sum(output_values)
    recorded_attempts = sum(int(row.get("model_invocations", 1)) for row in records)
    if total_attempts > recorded_attempts:
        stage_counts["investigation_unattributed"] = total_attempts - recorded_attempts
    if not input_values and total_attempts:
        inputs = None
    if not output_values and total_attempts:
        outputs = None
    return ResearchRunResources(
        model_calls_by_stage=stage_counts,
        actual_model_calls=actual,
        simulated_model_calls=simulated,
        model_call_attempts=total_attempts
        + synth_attempts
        + semantic_attempts
        + decomposition_attempts
        + direct_attempts,
        input_tokens=inputs,
        output_tokens=outputs,
        total_tokens=inputs + outputs
        if inputs is not None and outputs is not None
        else None,
        production_dispatches=int(
            resources.get("actual_production_action_dispatches", 0) or 0
        )
        + int(resources.get("simulated_production_action_dispatches", 0) or 0),
        actual_production_dispatches=int(
            resources.get("actual_production_action_dispatches", 0) or 0
        ),
        simulated_production_dispatches=int(
            resources.get("simulated_production_action_dispatches", 0) or 0
        ),
        external_provider_operations=resources.get("observed_external_http_requests"),
        elapsed_seconds=elapsed,
        synthesis_reservation=config.reserved_synthesis_calls,
        verification_model_calls=semantic_attempts,
        decomposition_model_calls=decomposition_attempts,
        deterministic_verification_operations=(
            len(deterministic.deterministic_checks if deterministic else ())
            + len(verification.deterministic_checks if verification else ())
        ),
        procedural_verification_requirements=(
            len(procedural.requirements) if procedural else 0
        ),
        verification_elapsed_seconds=verification_elapsed,
        remaining_model_budget=max(
            0,
            config.model_call_budget
            - total_attempts
            - synth_attempts
            - semantic_attempts
            - decomposition_attempts,
        ),
    )
