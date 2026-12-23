"""Validated next-step proposals from observed execution and assessment gaps.

This module proposes one bounded action. It does not dispatch tools or execute
follow-up research.
"""

from __future__ import annotations

import hashlib
import json
import queue
import re
import threading
import time
import unicodedata
from collections.abc import Mapping, Sequence
from concurrent.futures import CancelledError
from typing import Annotated, Literal

import httpx
from langchain_core.exceptions import LangChainException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import StructuredTool
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictInt,
    StringConstraints,
    ValidationError,
    model_validator,
)

from aion.research_assessment import ResearchAssessment, ResearchObjective

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
MAX_FOLLOWUP_INVOCATION_SECONDS = 180.0

ProposalAction = Literal[
    "search_general_information",
    "search_scholarly_literature",
    "inspect_source",
    "retrieve_document",
    "read_source_sections",
    "calculate_mean",
    "calculate_percentage_change",
    "calculate_accuracy",
    "leave_unsupported_unresolved",
    "no_useful_action",
]
GapProvenance = Literal["application_observed", "model_assessed"]


class FollowupGap(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    gap_id: NonEmpty
    objective_id: NonEmpty
    category: NonEmpty
    reason: NonEmpty
    priority: Literal["high", "medium", "low"]
    provenance: GapProvenance
    evidence_ids: tuple[NonEmpty, ...] = ()


class OperationObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    operation: NonEmpty
    objective_id: NonEmpty
    origin: Literal["explicit", "classification_derived", "unsupported"]
    supported: bool
    executed: bool


class SearchObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: Literal["wikipedia", "openalex"]
    query: NonEmpty
    result_count: StrictInt = Field(ge=0)
    succeeded: bool
    objective_id: NonEmpty


class SectionObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    section_alias: NonEmpty
    section_id: NonEmpty
    content_type: NonEmpty
    page_number: StrictInt | None = Field(default=None, ge=1)
    character_count: StrictInt | None = Field(default=None, ge=0)
    read: bool = False
    version_id: str | None = None
    start_offset: StrictInt = Field(default=0, ge=0)
    end_offset: StrictInt | None = Field(default=None, gt=0)
    potentially_relevant: bool = False


class SourceObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_alias: NonEmpty
    source_id: NonEmpty
    provider: Literal["wikipedia", "openalex"]
    title: NonEmpty
    objective_id: NonEmpty
    inspected: bool
    revision_id: str | None = None
    document_retrievable: bool = False
    document_retrieved: bool = False
    document_version_id: str | None = None
    document_failure: str | None = None
    sections: tuple[SectionObservation, ...] = ()
    inspection_required: bool = False
    document_required: bool = False
    page_read_required: bool = False


class ReadObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: NonEmpty
    section_id: NonEmpty
    version_id: str | None = None
    start_offset: StrictInt = Field(default=0, ge=0)
    end_offset: StrictInt | None = Field(default=None, gt=0)
    succeeded: bool


class BudgetObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model_invocations_remaining: StrictInt = Field(ge=0)
    action_dispatches_remaining: StrictInt = Field(ge=0)
    document_attempts_remaining: StrictInt = Field(ge=0)


class UnresolvedRequirementObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    objective_id: NonEmpty
    description: NonEmpty


class ApplicationResearchState(BaseModel):
    """Explicit execution facts; unset facts are not inferred as failures."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    research_question: NonEmpty
    objectives: tuple[ResearchObjective, ...]
    operations: tuple[OperationObservation, ...] = ()
    searches: tuple[SearchObservation, ...] = ()
    sources: tuple[SourceObservation, ...] = ()
    registered_evidence_count: StrictInt = Field(default=0, ge=0)
    evidence_required: bool = False
    unresolved_requirements: tuple[UnresolvedRequirementObservation, ...] = ()
    numeric_results: dict[str, FiniteFloat] = Field(default_factory=dict)
    authorized_numeric_inputs: tuple[FiniteFloat, ...] = ()
    evidence_required_objective_ids: tuple[NonEmpty, ...] = ()
    read_history: tuple[ReadObservation, ...] = ()
    budget: BudgetObservation = Field(
        default_factory=lambda: BudgetObservation(
            model_invocations_remaining=4,
            action_dispatches_remaining=6,
            document_attempts_remaining=2,
        )
    )
    action_history: tuple[str, ...] = ()
    known_limitations: tuple[NonEmpty, ...] = ()

    @model_validator(mode="after")
    def observations_are_grounded(self):
        objective_ids = {item.objective_id for item in self.objectives}
        if len(objective_ids) != len(self.objectives):
            raise ValueError("application objective IDs must be unique")
        for item in (
            *self.operations,
            *self.searches,
            *self.sources,
            *self.unresolved_requirements,
        ):
            if item.objective_id not in objective_ids:
                raise ValueError(
                    "execution observation references an unknown objective"
                )
        source_aliases = [item.source_alias for item in self.sources]
        if len(source_aliases) != len(set(source_aliases)):
            raise ValueError("source aliases must be unique")
        for source in self.sources:
            section_aliases = [item.section_alias for item in source.sections]
            if len(section_aliases) != len(set(section_aliases)):
                raise ValueError("section aliases must be unique within a source")
        if not set(self.evidence_required_objective_ids) <= objective_ids:
            raise ValueError("evidence requirements reference an unknown objective")
        return self


class GapInventory(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    research_question: NonEmpty
    objectives: tuple[ResearchObjective, ...]
    gaps: tuple[FollowupGap, ...]
    assessment_status: Literal["valid", "invalid", "unavailable", "cancelled"]
    assessment_limitation: str | None = None


class FollowupDecisionContext(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    research_question: NonEmpty
    objectives: tuple[ResearchObjective, ...]
    gaps: tuple[FollowupGap, ...]
    assessment_status: Literal["valid", "invalid", "unavailable", "cancelled"]
    assessment_limitation: str | None = None
    existing_evidence_context: str
    evidence_aliases: dict[str, str]
    sources: tuple[SourceObservation, ...]
    searches: tuple[SearchObservation, ...]
    numeric_results: dict[str, float]
    action_history: tuple[str, ...]
    budget: BudgetObservation
    supported_capabilities: tuple[str, ...]
    available_actions: tuple[str, ...]

    @model_validator(mode="after")
    def references_and_actions_are_unique(self):
        objective_ids = [item.objective_id for item in self.objectives]
        gap_ids = [item.gap_id for item in self.gaps]
        if len(objective_ids) != len(set(objective_ids)):
            raise ValueError("follow-up objective IDs must be unique")
        if len(gap_ids) != len(set(gap_ids)):
            raise ValueError("follow-up gap IDs must be unique")
        if not set(self.available_actions) <= {
            *SUPPORTED_CAPABILITIES,
            "leave_unsupported_unresolved",
            "no_useful_action",
        }:
            raise ValueError("follow-up context includes an unimplemented action")
        return self


class _CommonProposalArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    objective_ids: list[NonEmpty] = Field(min_length=1, max_length=8)
    gap_ids: list[NonEmpty] = Field(min_length=1, max_length=8)
    rationale: NonEmpty
    expected_information_contribution: NonEmpty
    limitations: list[NonEmpty] = Field(min_length=1, max_length=8)


class _SearchProposalArgs(_CommonProposalArgs):
    query: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
    ]


class _SourceProposalArgs(_CommonProposalArgs):
    source_alias: NonEmpty


class _ReadProposalArgs(_CommonProposalArgs):
    source_alias: NonEmpty
    section_alias: NonEmpty
    start_offset: StrictInt = Field(ge=0)
    max_characters: StrictInt = Field(ge=100, le=6000)


class _MeanProposalArgs(_CommonProposalArgs):
    values: list[FiniteFloat] = Field(min_length=1, max_length=100)


class _PercentageProposalArgs(_CommonProposalArgs):
    old_value_alias: NonEmpty
    new_value: FiniteFloat


class _AccuracyProposalArgs(_CommonProposalArgs):
    correct_predictions: StrictInt = Field(ge=0)
    total_predictions: StrictInt = Field(gt=0)


class _LeaveUnsupportedArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    objective_id: NonEmpty
    gap_ids: list[NonEmpty] = Field(min_length=1, max_length=8)
    rationale: NonEmpty
    limitations: list[NonEmpty] = Field(min_length=1, max_length=8)


class _NoActionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rationale: NonEmpty
    limitations: list[NonEmpty] = Field(min_length=1, max_length=8)


_ARGUMENT_MODELS: dict[str, type[BaseModel]] = {
    "search_general_information": _SearchProposalArgs,
    "search_scholarly_literature": _SearchProposalArgs,
    "inspect_source": _SourceProposalArgs,
    "retrieve_document": _SourceProposalArgs,
    "read_source_sections": _ReadProposalArgs,
    "calculate_mean": _MeanProposalArgs,
    "calculate_percentage_change": _PercentageProposalArgs,
    "calculate_accuracy": _AccuracyProposalArgs,
    "leave_unsupported_unresolved": _LeaveUnsupportedArgs,
    "no_useful_action": _NoActionArgs,
}


class FollowupProposal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action: ProposalAction
    arguments: dict[str, object]


class ValidatedFollowupProposal(FollowupProposal):
    status: Literal["proposed", "no_useful_action"]
    canonical_references: dict[str, str] = Field(default_factory=dict)
    semantic_usefulness: Literal["not_determined"] = "not_determined"


class FollowupProposalError(ValueError):
    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category


class InvocationOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal[
        "success",
        "budget_exhausted",
        "timeout",
        "cancelled",
        "transport_failure",
        "invalid_structured_output",
    ]
    proposal: FollowupProposal | None = None
    error_type: str | None = None
    error_message: str | None = None
    model_invocations: StrictInt = Field(ge=0)
    input_tokens: StrictInt | None = Field(default=None, ge=0)
    output_tokens: StrictInt | None = Field(default=None, ge=0)
    # Invocation latency may be unavailable after a caller-side deadline. It is
    # never inferred from the server's unknown execution duration.
    latency_ms: float | None = Field(default=None, ge=0)
    caller_wait_ms: float | None = Field(default=None, ge=0)
    server_execution_duration_ms: float | None = Field(default=None, ge=0)
    timeout_seconds: float = Field(gt=0)
    client_wait_expired: bool = False
    server_generation_status: Literal["unknown", "not_applicable"] = "unknown"


SUPPORTED_CAPABILITIES = (
    "search_general_information",
    "search_scholarly_literature",
    "inspect_source",
    "retrieve_document",
    "read_source_sections",
    "calculate_mean",
    "calculate_percentage_change",
    "calculate_accuracy",
)


def _gap_id(objective_id: str, category: str, reason: str, provenance: str) -> str:
    payload = "\0".join(
        (objective_id, category, " ".join(reason.casefold().split()), provenance)
    )
    return "gap:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def derive_application_gaps(state: ApplicationResearchState) -> tuple[FollowupGap, ...]:
    """Derive only explicit, observed workflow facts from application state."""
    gaps: list[FollowupGap] = []
    objective_ids = {item.objective_id for item in state.objectives}

    def add(objective_id, category, reason, priority="high"):
        if objective_id not in objective_ids:
            return
        gaps.append(
            FollowupGap(
                gap_id=_gap_id(objective_id, category, reason, "application_observed"),
                objective_id=objective_id,
                category=category,
                reason=reason,
                priority=priority,
                provenance="application_observed",
            )
        )

    for operation in state.operations:
        if operation.executed:
            continue
        if not operation.supported or operation.origin == "unsupported":
            add(
                operation.objective_id,
                "unsupported_capability",
                f"Requested operation {operation.operation} is not an implemented capability.",
            )
        else:
            add(
                operation.objective_id,
                "operation_not_executed",
                f"Required supported operation {operation.operation} was not executed.",
            )
    for search in state.searches:
        if not search.succeeded:
            add(
                search.objective_id,
                "search_failed",
                f"The recorded {search.provider} search failed.",
            )
        elif search.result_count == 0:
            add(
                search.objective_id,
                "search_no_results",
                f"{search.provider} search returned no results for the recorded query.",
            )
    for source in state.sources:
        objective_id = source.objective_id
        if source.inspection_required and not source.inspected:
            add(
                objective_id,
                "source_not_inspected",
                f"Available source {source.source_alias} has not been inspected.",
            )
        if source.document_required and not source.document_retrieved:
            reason = (
                source.document_failure or "required document has not been retrieved"
            )
            add(
                objective_id,
                "document_unavailable",
                f"Document acquisition for {source.source_alias} is incomplete: {reason}.",
            )
        if (
            source.page_read_required
            and source.document_retrieved
            and not any(
                section.read and section.page_number is not None
                for section in source.sections
            )
        ):
            add(
                objective_id,
                "required_page_not_read",
                f"Document pages for {source.source_alias} are available, but no actual PDF page has been read.",
            )
    if state.evidence_required and state.registered_evidence_count == 0:
        for target in state.evidence_required_objective_ids:
            add(
                target,
                "no_registered_passage",
                "No passage evidence is currently registered.",
            )
    for requirement in state.unresolved_requirements:
        add(requirement.objective_id, "requirement_unresolved", requirement.description)
    deduplicated = {item.gap_id: item for item in gaps}
    return tuple(deduplicated[key] for key in sorted(deduplicated))


def build_gap_inventory(
    state: ApplicationResearchState,
    *,
    assessment: ResearchAssessment | None = None,
    assessment_status: Literal[
        "valid", "invalid", "unavailable", "cancelled"
    ] = "unavailable",
    assessment_limitation: str | None = None,
) -> GapInventory:
    """Combine observed gaps with assessment gaps only after 60A validation."""
    observed = list(derive_application_gaps(state))
    if assessment is not None:
        if assessment_status != "valid":
            raise ValueError("assessment object requires assessment_status='valid'")
        if {item.objective_id for item in assessment.objectives} != {
            item.objective_id for item in state.objectives
        }:
            raise ValueError(
                "validated assessment objective IDs do not match current objectives"
            )
        for gap in assessment.research_gaps:
            observed.append(
                FollowupGap(
                    gap_id=_gap_id(
                        gap.objective_id, gap.category, gap.reason, "model_assessed"
                    ),
                    objective_id=gap.objective_id,
                    category=gap.category,
                    reason=gap.reason,
                    priority=gap.priority,
                    provenance="model_assessed",
                    evidence_ids=gap.evidence_ids,
                )
            )
    elif assessment_status == "valid":
        raise ValueError("valid assessment status requires a validated assessment")
    if (
        assessment_status in {"invalid", "unavailable", "cancelled"}
        and not assessment_limitation
    ):
        assessment_limitation = f"Semantic assessment is {assessment_status}; only application-observed gaps are retained."
    return GapInventory(
        research_question=state.research_question,
        objectives=state.objectives,
        gaps=tuple(observed),
        assessment_status=assessment_status,
        assessment_limitation=assessment_limitation,
    )


def _available_action_names(
    state: ApplicationResearchState, inventory: GapInventory
) -> tuple[str, ...]:
    names: list[str] = []
    gaps = inventory.gaps
    if state.budget.action_dispatches_remaining > 0:
        has_existing_unread = any(
            source.inspected
            and any(
                not section.read and section.potentially_relevant
                for section in source.sections
            )
            for source in state.sources
        )
        has_missing_external_dimension = any(
            gap.category
            in {
                "missing_dimension",
                "methodological_information",
                "comparability",
                "potential_conflict",
                "search_failed",
                "search_no_results",
                "no_registered_passage",
                "missing_variance",
                "insufficient_evidence",
            }
            for gap in gaps
        )
        if has_missing_external_dimension and not has_existing_unread:
            names.extend(("search_general_information", "search_scholarly_literature"))
        if any(
            source.inspection_required and not source.inspected
            for source in state.sources
        ):
            names.append("inspect_source")
        if (
            any(
                source.inspected
                and source.document_retrievable
                and not source.document_retrieved
                for source in state.sources
            )
            and state.budget.document_attempts_remaining > 0
        ):
            names.append("retrieve_document")
        if has_existing_unread:
            names.append("read_source_sections")
        if any(gap.category == "operation_not_executed" for gap in gaps):
            if any(
                item.operation == "calculate_mean"
                and not item.executed
                and item.supported
                for item in state.operations
            ):
                names.append("calculate_mean")
            if (
                any(
                    item.operation == "calculate_percentage_change"
                    and not item.executed
                    and item.supported
                    for item in state.operations
                )
                and state.numeric_results
            ):
                names.append("calculate_percentage_change")
            if any(
                item.operation == "calculate_accuracy"
                and not item.executed
                and item.supported
                for item in state.operations
            ):
                names.append("calculate_accuracy")
        if any(obj.unsupported for obj in state.objectives) and any(
            gap.category == "unsupported_capability" for gap in gaps
        ):
            names.append("leave_unsupported_unresolved")
    names.append("no_useful_action")
    return tuple(dict.fromkeys(names))


def build_followup_context(
    state: ApplicationResearchState,
    inventory: GapInventory,
    *,
    existing_evidence_context: str = "",
    evidence_aliases: Mapping[str, str] | None = None,
) -> FollowupDecisionContext:
    actions = _available_action_names(state, inventory)
    sources = tuple(state.sources)
    return FollowupDecisionContext(
        research_question=state.research_question,
        objectives=inventory.objectives,
        gaps=inventory.gaps,
        assessment_status=inventory.assessment_status,
        assessment_limitation=inventory.assessment_limitation,
        existing_evidence_context=existing_evidence_context,
        evidence_aliases=dict(evidence_aliases or {}),
        sources=sources,
        searches=state.searches,
        numeric_results=state.numeric_results,
        action_history=state.action_history,
        budget=state.budget,
        supported_capabilities=SUPPORTED_CAPABILITIES,
        available_actions=actions,
    )


def _proposal_tool(action: str) -> StructuredTool:
    return StructuredTool.from_function(
        func=lambda **_: None,
        name=action,
        description=f"Propose one {action} follow-up. This proposal will not be executed.",
        args_schema=_ARGUMENT_MODELS[action],
    )


def create_gap_decision_chain(
    model: BaseChatModel,
    context: FollowupDecisionContext,
) -> Runnable:
    """Bind only actions available in the supplied state and request one choice."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """Select one useful next research decision from the available action tools.
Use only supplied gap/objective IDs and grounded source/section/numerical aliases.
Prefer existing inspected content when it can address the gap; do not repeat an
identical successful provider query or unchanged source operation. A lexical
query difference does not prove information gain. Preserve application-owned
capabilities: missing evidence does not make a supported operation unsupported.
Never execute actions. If the capability is unsupported, leave it unresolved or
propose a separate supported evidence-gathering action for an appropriate supported
objective. Expected information contribution is qualitative, not probabilistic.
If no useful action is available choose no_useful_action.""",
            ),
            ("human", "Research decision context:\n{context}"),
        ]
    )
    bound = model.bind_tools(
        [_proposal_tool(name) for name in context.available_actions]
    )

    def invoke(inputs):
        raw = (prompt | bound).invoke(inputs)
        if not isinstance(raw, AIMessage) or len(raw.tool_calls) != 1:
            return {
                "raw": raw,
                "parsed": None,
                "parse_error": "expected exactly one action tool call",
            }
        call = raw.tool_calls[0]
        try:
            args = _ARGUMENT_MODELS[call["name"]].model_validate(call["args"])
        except (KeyError, ValidationError) as exc:
            return {"raw": raw, "parsed": None, "parse_error": type(exc).__name__}
        return {
            "raw": raw,
            "parsed": FollowupProposal(
                action=call["name"], arguments=args.model_dump(mode="json")
            ),
            "parse_error": None,
        }

    return RunnableLambda(invoke)


def _normalise_query(query: str) -> str:
    value = unicodedata.normalize("NFKC", query).casefold()
    return " ".join(re.findall(r"[\w]+", value, flags=re.UNICODE))


def _all_ids(values: Sequence[str], allowed: set[str], label: str):
    unknown = set(values) - allowed
    if unknown:
        raise FollowupProposalError(
            "invalid_reference",
            f"unknown {label}: {sorted(unknown)}; available identifiers: {sorted(allowed)}",
        )


def validate_followup_proposal(
    proposal: FollowupProposal,
    context: FollowupDecisionContext,
    state: ApplicationResearchState,
) -> ValidatedFollowupProposal:
    """Validate action shape, grounding, capability, budgets, and redundancy."""
    if proposal.action not in _ARGUMENT_MODELS:
        raise FollowupProposalError(
            "unsupported_action", f"action is not implemented: {proposal.action}"
        )
    if state.budget.model_invocations_remaining < 1:
        raise FollowupProposalError(
            "budget_exhausted", "no model invocation budget remains"
        )
    if (
        proposal.action not in {"no_useful_action", "leave_unsupported_unresolved"}
        and state.budget.action_dispatches_remaining < 1
    ):
        raise FollowupProposalError(
            "budget_exhausted", "no action dispatch budget remains"
        )
    try:
        args = _ARGUMENT_MODELS[proposal.action].model_validate(proposal.arguments)
    except ValidationError as exc:
        raise FollowupProposalError(
            "invalid_arguments", "required action arguments are missing or invalid"
        ) from exc
    values = args.model_dump(mode="json")
    objectives = {item.objective_id: item for item in context.objectives}
    gaps = {item.gap_id: item for item in context.gaps}
    if proposal.action == "no_useful_action":
        return ValidatedFollowupProposal(
            action=proposal.action,
            arguments=values,
            status="no_useful_action",
        )
    if proposal.action == "leave_unsupported_unresolved":
        objective = objectives.get(values["objective_id"])
        if objective is None:
            raise FollowupProposalError(
                "invalid_reference", "unknown unsupported objective"
            )
        if not objective.unsupported:
            raise FollowupProposalError(
                "unsupported_action",
                "only application-marked unsupported objectives may be left unresolved",
            )
        _all_ids(values["gap_ids"], set(gaps), "gap IDs")
        if not any(
            gaps[gap_id].objective_id == objective.objective_id
            and gaps[gap_id].category == "unsupported_capability"
            for gap_id in values["gap_ids"]
        ):
            raise FollowupProposalError(
                "invalid_reference",
                "unsupported objective has no observed unsupported-capability gap",
            )
        if proposal.action not in context.available_actions:
            raise FollowupProposalError(
                "unavailable_action", f"action is unavailable: {proposal.action}"
            )
        return ValidatedFollowupProposal(
            action=proposal.action,
            arguments=values,
            status="proposed",
        )
    _all_ids(values["objective_ids"], set(objectives), "objective IDs")
    _all_ids(values["gap_ids"], set(gaps), "gap IDs")
    if len(set(values["objective_ids"])) != len(values["objective_ids"]) or len(
        set(values["gap_ids"])
    ) != len(values["gap_ids"]):
        raise FollowupProposalError(
            "invalid_reference", "objective and gap references must be unique"
        )
    for gap_id in values["gap_ids"]:
        if gaps[gap_id].objective_id not in values["objective_ids"]:
            raise FollowupProposalError(
                "invalid_reference", "gap is not associated with a proposed objective"
            )
        if objectives[gaps[gap_id].objective_id].unsupported:
            raise FollowupProposalError(
                "unsupported_action",
                "unsupported objective cannot be turned into an executable follow-up",
            )
    if proposal.action not in context.available_actions:
        raise FollowupProposalError(
            "unavailable_action", f"action is unavailable: {proposal.action}"
        )
    if proposal.action in {"search_general_information", "search_scholarly_literature"}:
        provider = (
            "wikipedia"
            if proposal.action == "search_general_information"
            else "openalex"
        )
        query = values["query"]
        if any(
            item.provider == provider
            and _normalise_query(item.query) == _normalise_query(query)
            for item in state.searches
        ):
            raise FollowupProposalError(
                "redundant_action",
                f"identical normalised {provider} query already appears in history",
            )
    refs: dict[str, str] = {}
    if proposal.action in {
        "inspect_source",
        "retrieve_document",
        "read_source_sections",
    }:
        source = next(
            (
                item
                for item in context.sources
                if item.source_alias == values["source_alias"]
            ),
            None,
        )
        if source is None:
            raise FollowupProposalError("invalid_reference", "unknown source alias")
        refs["source_id"] = source.source_id
        if proposal.action == "inspect_source" and source.inspected:
            raise FollowupProposalError(
                "redundant_action",
                "source is already inspected at the supplied state/version",
            )
        if proposal.action == "retrieve_document":
            if source.document_retrieved:
                raise FollowupProposalError(
                    "redundant_action", "reusable document content already exists"
                )
            if not source.document_retrievable:
                raise FollowupProposalError(
                    "unavailable_action",
                    "source has no currently available document location",
                )
            if state.budget.document_attempts_remaining < 1:
                raise FollowupProposalError(
                    "budget_exhausted", "document acquisition budget is exhausted"
                )
        if proposal.action == "read_source_sections":
            section = next(
                (
                    item
                    for item in source.sections
                    if item.section_alias == values["section_alias"]
                ),
                None,
            )
            if section is None:
                raise FollowupProposalError(
                    "invalid_reference", "unknown section alias for source"
                )
            if not section.potentially_relevant:
                raise FollowupProposalError(
                    "unavailable_action",
                    "application context has not identified this section as a candidate for this gap",
                )
            refs["section_id"] = section.section_id
            if not source.inspected:
                raise FollowupProposalError(
                    "unavailable_action",
                    "section cannot be read before source inspection",
                )
            if (
                section.read
                and section.start_offset == values["start_offset"]
                and section.end_offset
                == min(
                    values["start_offset"] + values["max_characters"],
                    section.character_count
                    or values["start_offset"] + values["max_characters"],
                )
            ) or any(
                row.succeeded
                and row.source_id == source.source_id
                and row.section_id == section.section_id
                and row.version_id == section.version_id
                and row.start_offset == values["start_offset"]
                and row.end_offset
                == min(
                    values["start_offset"] + values["max_characters"],
                    section.character_count
                    or values["start_offset"] + values["max_characters"],
                )
                for row in state.read_history
            ):
                raise FollowupProposalError(
                    "redundant_action", "identical passage range has already been read"
                )
    if proposal.action == "calculate_percentage_change":
        alias = values["old_value_alias"]
        if alias not in state.numeric_results:
            raise FollowupProposalError(
                "invalid_reference", "unknown numerical dependency alias"
            )
        operation = next(
            (
                item
                for item in state.operations
                if item.operation == "calculate_percentage_change"
            ),
            None,
        )
        if operation is None or not operation.supported:
            raise FollowupProposalError(
                "unsupported_action",
                "percentage change is not application-supported in this state",
            )
        if operation.executed:
            raise FollowupProposalError(
                "redundant_action", "percentage change has already been executed"
            )
        refs["old_value"] = str(state.numeric_results[alias])
    elif proposal.action in {"calculate_mean", "calculate_accuracy"}:
        operation = next(
            (item for item in state.operations if item.operation == proposal.action),
            None,
        )
        if operation is None or not operation.supported:
            raise FollowupProposalError(
                "unsupported_action", f"{proposal.action} is not application-supported"
            )
        if operation.executed:
            raise FollowupProposalError(
                "redundant_action", f"{proposal.action} has already been executed"
            )
        if proposal.action == "calculate_mean" and not set(values["values"]) <= set(
            state.authorized_numeric_inputs
        ):
            raise FollowupProposalError(
                "invalid_arguments",
                "mean values are not grounded in application-authorized numerical inputs",
            )
        if proposal.action == "calculate_accuracy" and (
            values["correct_predictions"] not in state.authorized_numeric_inputs
            or values["total_predictions"] not in state.authorized_numeric_inputs
        ):
            raise FollowupProposalError(
                "invalid_arguments",
                "accuracy counts are not grounded in application-authorized numerical inputs",
            )
    return ValidatedFollowupProposal(
        action=proposal.action,
        arguments=values,
        status="proposed",
        canonical_references=refs,
    )


def _call_chain(model, context):
    chain = create_gap_decision_chain(model, context)
    reverse_evidence = {value: key for key, value in context.evidence_aliases.items()}
    rendered = {
        "research_question": context.research_question,
        "objectives": [item.model_dump(mode="json") for item in context.objectives],
        "gaps": [
            {
                "gap_id": item.gap_id,
                "objective_id": item.objective_id,
                "category": item.category,
                "reason": item.reason,
                "priority": item.priority,
                "provenance": item.provenance,
                "evidence_aliases": [
                    reverse_evidence[value]
                    for value in item.evidence_ids
                    if value in reverse_evidence
                ],
            }
            for item in context.gaps
        ],
        "assessment_status": context.assessment_status,
        "assessment_limitation": context.assessment_limitation,
        "existing_evidence_context": context.existing_evidence_context,
        "available_sources": [
            {
                "source_alias": item.source_alias,
                "provider": item.provider,
                "title": item.title,
                "inspected": item.inspected,
                "document_retrievable": item.document_retrievable,
                "document_retrieved": item.document_retrieved,
                "document_failure": item.document_failure,
                "sections": [
                    {
                        "section_alias": section.section_alias,
                        "content_type": section.content_type,
                        "page_number": section.page_number,
                        "character_count": section.character_count,
                        "read": section.read,
                        "potentially_relevant": section.potentially_relevant,
                    }
                    for section in item.sections
                ],
            }
            for item in context.sources
        ],
        "previous_searches": [
            item.model_dump(mode="json") for item in context.searches
        ],
        "numeric_results": context.numeric_results,
        "action_history": context.action_history,
        "budget": context.budget.model_dump(mode="json"),
        "supported_capabilities": context.supported_capabilities,
        "available_actions": context.available_actions,
    }
    return chain.invoke(
        {"context": json.dumps(rendered, ensure_ascii=False, sort_keys=True)}
    )


def invoke_gap_decision(
    model: BaseChatModel,
    context: FollowupDecisionContext,
    *,
    timeout_seconds: float = MAX_FOLLOWUP_INVOCATION_SECONDS,
    cancel_event: threading.Event | None = None,
) -> InvocationOutcome:
    """Wait at most the configured deadline; daemon worker may still finish server-side."""
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    if context.budget.model_invocations_remaining < 1:
        return InvocationOutcome(
            status="budget_exhausted",
            error_type="ModelInvocationBudgetExhausted",
            error_message="no model invocation budget remains; model was not called",
            model_invocations=0,
            latency_ms=0,
            timeout_seconds=timeout_seconds,
            server_generation_status="not_applicable",
        )
    result_queue: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=1)
    started = time.perf_counter()

    def run():
        try:
            result_queue.put(("response", _call_chain(model, context)))
        except Exception as exc:  # noqa: BLE001 - transfer the invocation outcome to the bounded caller
            result_queue.put(("error", exc))

    worker = threading.Thread(target=run, name="aion-gap-decision", daemon=True)
    worker.start()
    deadline = started + timeout_seconds
    while worker.is_alive() and time.perf_counter() < deadline:
        if cancel_event is not None and cancel_event.is_set():
            return InvocationOutcome(
                status="cancelled",
                error_type="InvocationCancelled",
                error_message="caller cancelled while waiting; server-side generation state is unknown",
                model_invocations=1,
                latency_ms=None,
                caller_wait_ms=(time.perf_counter() - started) * 1000,
                timeout_seconds=timeout_seconds,
                client_wait_expired=True,
                server_generation_status="unknown",
            )
        worker.join(min(0.05, max(0.0, deadline - time.perf_counter())))
    elapsed = (time.perf_counter() - started) * 1000
    if worker.is_alive():
        return InvocationOutcome(
            status="timeout",
            error_type="InvocationDeadlineExceeded",
            error_message="client wait exceeded the configured deadline; server-side generation state is unknown",
            model_invocations=1,
            latency_ms=None,
            caller_wait_ms=elapsed,
            timeout_seconds=timeout_seconds,
            client_wait_expired=True,
            server_generation_status="unknown",
        )
    kind, value = result_queue.get_nowait()
    if kind == "error":
        error = value
        if isinstance(error, (TimeoutError, httpx.TimeoutException)):
            status = "timeout"
        elif isinstance(error, CancelledError):
            status = "cancelled"
        else:
            expected_transport = (
                isinstance(
                    error, (LangChainException, httpx.HTTPError, ConnectionError)
                )
                or type(error).__module__.split(".", 1)[0] == "ollama"
            )
            status = (
                "transport_failure"
                if expected_transport
                else "invalid_structured_output"
            )
        return InvocationOutcome(
            status=status,
            error_type=type(error).__name__,
            error_message=str(error)[:500],
            model_invocations=1,
            latency_ms=(None if status in {"timeout", "cancelled"} else elapsed),
            caller_wait_ms=elapsed,
            timeout_seconds=timeout_seconds,
        )
    response = value
    tokens = {}
    raw = response.get("raw") if isinstance(response, Mapping) else None
    if isinstance(raw, AIMessage):
        tokens = raw.usage_metadata or {}
    parsed = response.get("parsed") if isinstance(response, Mapping) else None
    if parsed is None:
        return InvocationOutcome(
            status="invalid_structured_output",
            error_type="StructuredDecisionError",
            error_message=(
                response.get("parse_error")
                if isinstance(response, Mapping)
                else "chain response was not a mapping"
            ),
            model_invocations=1,
            input_tokens=tokens.get("input_tokens"),
            output_tokens=tokens.get("output_tokens"),
            latency_ms=elapsed,
            caller_wait_ms=elapsed,
            timeout_seconds=timeout_seconds,
        )
    return InvocationOutcome(
        status="success",
        proposal=FollowupProposal.model_validate(parsed),
        model_invocations=1,
        input_tokens=tokens.get("input_tokens"),
        output_tokens=tokens.get("output_tokens"),
        latency_ms=elapsed,
        caller_wait_ms=elapsed,
        timeout_seconds=timeout_seconds,
        server_generation_status="not_applicable",
    )
