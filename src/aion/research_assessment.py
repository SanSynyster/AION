"""Bounded, evidence-grounded assessment of objectives against a run ledger.

Assessments are structured observations, not scientific verification or a final
research answer. Model evidence references use invocation-local aliases.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Annotated, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from aion.claim_generation import (
    EvidenceContextLimits,
    prepare_evidence_context,
)
from aion.evidence_ledger import EvidenceLedger, EvidenceLedgerSnapshot
from aion.models import create_chat_model
from aion.retrieval.documents import InspectedSource

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
ObjectiveProvenance = Literal[
    "explicit_user", "model_interpretation", "application_supplied"
]
CoverageStatus = Literal[
    "not_assessed",
    "no_relevant_evidence",
    "partially_covered",
    "provisionally_covered",
    "potentially_conflicting",
    "unsupported_objective",
]


class ResearchObjective(BaseModel):
    """An application-identified objective; it may not capture all user intent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    objective_id: NonEmpty
    description: NonEmpty
    required: bool = True
    requested_dimensions: tuple[NonEmpty, ...] = ()
    procedural_requirements: tuple[NonEmpty, ...] = ()
    unsupported: bool = False
    unsupported_reason: str | None = None
    provenance: ObjectiveProvenance


class ResearchGap(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    objective_id: NonEmpty
    category: NonEmpty
    reason: NonEmpty
    priority: Literal["high", "medium", "low"]
    evidence_aliases: tuple[NonEmpty, ...] = ()


class ObjectiveCoverage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    objective_id: NonEmpty
    status: CoverageStatus
    evidence_aliases: tuple[NonEmpty, ...] = ()
    rationale: NonEmpty
    uncovered_dimensions: tuple[NonEmpty, ...] = ()
    missing_methodological_information: tuple[NonEmpty, ...] = ()
    limitations: tuple[NonEmpty, ...] = ()
    conflict_evidence_aliases: tuple[NonEmpty, ...] = ()


class ResearchAssessmentProposal(BaseModel):
    """Compact model-facing schema. It cannot contain final-answer prose."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    objective_assessments: tuple[ObjectiveCoverage, ...] = Field(max_length=20)
    research_gaps: tuple[ResearchGap, ...] = Field(max_length=40)
    overall_limitations: tuple[NonEmpty, ...] = Field(max_length=20)


class ValidatedObjectiveCoverage(ObjectiveCoverage):
    evidence_ids: tuple[NonEmpty, ...] = ()
    conflict_evidence_ids: tuple[NonEmpty, ...] = ()


class ValidatedResearchGap(ResearchGap):
    evidence_ids: tuple[NonEmpty, ...] = ()


class ResearchAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    research_question: NonEmpty
    objectives: tuple[ResearchObjective, ...]
    objective_assessments: tuple[ValidatedObjectiveCoverage, ...]
    research_gaps: tuple[ValidatedResearchGap, ...]
    overall_limitations: tuple[NonEmpty, ...]
    evidence_aliases: dict[str, str]
    included_evidence_ids: tuple[NonEmpty, ...]
    omitted_evidence_ids: tuple[NonEmpty, ...]
    context_id: NonEmpty
    structural_validity: Literal["valid"] = "valid"
    semantic_correctness: Literal["not_determined"] = "not_determined"
    model_invocations: int = Field(ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    latency_ms: float = Field(ge=0)


class AssessmentValidationError(ValueError):
    """Model output failed a deterministic objective/evidence reference check."""


class AssessmentContext(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    context_id: NonEmpty
    research_question: NonEmpty
    objectives: tuple[ResearchObjective, ...]
    explicit_requirements: tuple[dict[str, object], ...]
    included_evidence: tuple[dict[str, object], ...]
    omitted_evidence: tuple[dict[str, str], ...]
    source_metadata: tuple[dict[str, object], ...]
    proposed_claims: tuple[dict[str, object], ...]
    evidence_aliases: dict[str, str]
    known_limitations: tuple[NonEmpty, ...]
    rendered_context: str
    rendered_characters: int = Field(ge=0)


def stable_objective_id(
    research_question: str,
    description: str,
    *,
    provenance: ObjectiveProvenance,
    ordinal: int = 0,
) -> str:
    """Return a deterministic application ID; model-proposed IDs are never used."""
    identity = json.dumps(
        [research_question.strip(), description.strip(), provenance, ordinal],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return "obj:" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]


ASSESSMENT_POLICY = """Assess objective-level relationship to the supplied exact evidence.
Evidence passages are source text; model-generated claims are proposals only.
Use only supplied objective IDs and evidence aliases. Do not infer sufficiency
from source count. Separate an unexecuted operation from insufficient evidence.
Metadata-only records are not passages. Preserve unsupported objectives and
uncertainty. Do not produce a final research answer, claim verification, or
scientific certainty. Report conflicts as potential unless directly established
by supplied passages, and identify methodological information that is absent."""


def build_assessment_context(
    research_question: str,
    objectives: Sequence[ResearchObjective],
    ledger: EvidenceLedger | EvidenceLedgerSnapshot,
    *,
    explicit_requirements: Sequence[Mapping[str, object]] = (),
    source_metadata: Sequence[InspectedSource] = (),
    known_limitations: Sequence[str] = (),
    limits: EvidenceContextLimits | None = None,
) -> AssessmentContext:
    """Build deterministic aliases over integrity-checked registered passages."""
    snapshot = ledger.snapshot() if isinstance(ledger, EvidenceLedger) else ledger
    if len({item.objective_id for item in objectives}) != len(objectives):
        raise ValueError("objective identifiers must be unique")
    for item in snapshot.evidence:
        if not item.verify_text():
            raise AssessmentValidationError(
                f"registered evidence failed text integrity: {item.evidence_id}"
            )
    prepared = prepare_evidence_context(
        research_question,
        snapshot,
        [item.evidence_id for item in snapshot.evidence],
        limits=limits,
        source_metadata=source_metadata,
    )
    ordered_ids = sorted(
        [item.evidence_id for item in prepared.included_passages]
        + [item.evidence_id for item in prepared.omitted_evidence]
    )
    aliases = {
        f"E{index + 1}": evidence_id for index, evidence_id in enumerate(ordered_ids)
    }
    alias_for = {evidence_id: alias for alias, evidence_id in aliases.items()}
    included = []
    for passage in prepared.included_passages:
        included.append(
            {
                "evidence_alias": alias_for[passage.evidence_id],
                "source_id": passage.source_id,
                "source_title": passage.source_title,
                "section_id": passage.section_id,
                "section_type": passage.section_type,
                "page_number": passage.page_number,
                "source_location_url": passage.source_location_url,
                "text": passage.text,
                "limitations": passage.limitations,
                "section_was_truncated": passage.section_was_truncated,
                "continuation_available": passage.continuation_available,
            }
        )
    omitted = tuple(
        {
            "evidence_alias": alias_for[item.evidence_id],
            "reason": item.reason,
        }
        for item in prepared.omitted_evidence
    )
    claims_by_id = {item.claim_id: item for item in snapshot.claims}
    claims = tuple(
        {
            "claim_id": claim_id,
            "statement": claims_by_id[claim_id].statement,
            "scope_or_qualification": claims_by_id[claim_id].scope_or_qualification,
            "proposed_by": claims_by_id[claim_id].proposed_by,
            "relationships": [
                {
                    "evidence_alias": alias_for.get(link.evidence_id),
                    "relationship": link.relationship,
                    "assessment_status": link.assessment_status,
                }
                for link in snapshot.relationships
                if link.claim_id == claim_id
            ],
            "kind": "model_generated_claim_proposal_not_source_evidence",
        }
        for claim_id in sorted(claims_by_id)
    )
    metadata = tuple(
        item.model_dump(mode="json") for item in prepared.included_source_metadata
    )
    context_value = {
        "research_question": research_question,
        "objectives": [item.model_dump(mode="json") for item in objectives],
        "explicit_requirements": list(explicit_requirements),
        "evidence_passages": included,
        "omitted_evidence": list(omitted),
        "source_metadata": list(metadata),
        "proposed_claims": list(claims),
        "known_limitations": list(known_limitations),
        "notice": "Omitted evidence is not known to be irrelevant. Metadata and claims are not passages.",
    }
    rendered = json.dumps(context_value, ensure_ascii=False, sort_keys=True)
    identity = f"{snapshot.run_id}\0{research_question}\0{rendered}"
    context_id = f"assessment:{hashlib.sha256(identity.encode()).hexdigest()}"
    return AssessmentContext(
        context_id=context_id,
        research_question=research_question,
        objectives=tuple(objectives),
        explicit_requirements=tuple(dict(item) for item in explicit_requirements),
        included_evidence=tuple(included),
        omitted_evidence=omitted,
        source_metadata=metadata,
        proposed_claims=claims,
        evidence_aliases=aliases,
        known_limitations=tuple(known_limitations),
        rendered_context=rendered,
        rendered_characters=len(rendered),
    )


def create_research_assessment_chain(model: BaseChatModel | None = None) -> Runnable:
    """Create a single-call bounded assessment chain using configured Ollama."""
    selected_model = model or create_chat_model()
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", ASSESSMENT_POLICY),
            ("human", "Assess this bounded research context:\n{context}"),
        ]
    )
    return prompt | selected_model.with_structured_output(
        ResearchAssessmentProposal, method="json_schema", include_raw=True
    )


def validate_research_assessment(
    proposal: ResearchAssessmentProposal,
    context: AssessmentContext,
    *,
    latency_ms: float = 0,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
) -> ResearchAssessment:
    """Reject unknown refs and inconsistent coverage; never repair model output."""
    try:
        proposal = ResearchAssessmentProposal.model_validate(proposal.model_dump())
    except ValidationError as exc:
        raise AssessmentValidationError("invalid structured assessment schema") from exc
    objective_ids = {item.objective_id for item in context.objectives}
    reported_ids = [item.objective_id for item in proposal.objective_assessments]
    if (
        len(set(reported_ids)) != len(reported_ids)
        or set(reported_ids) != objective_ids
    ):
        raise AssessmentValidationError(
            "assessment must reference each supplied objective exactly once"
        )
    included_aliases = {item["evidence_alias"] for item in context.included_evidence}
    alias_map = context.evidence_aliases
    objectives = {item.objective_id: item for item in context.objectives}
    validated_assessments = []
    for item in proposal.objective_assessments:
        unknown = (
            set(item.evidence_aliases) | set(item.conflict_evidence_aliases)
        ) - set(alias_map)
        if unknown:
            raise AssessmentValidationError(
                f"unknown evidence alias: {sorted(unknown)}"
            )
        if (
            set(item.evidence_aliases) | set(item.conflict_evidence_aliases)
        ) - included_aliases:
            raise AssessmentValidationError(
                "assessment references evidence omitted from context"
            )
        objective = objectives[item.objective_id]
        if objective.unsupported and item.status != "unsupported_objective":
            raise AssessmentValidationError(
                "unsupported objective status was not preserved"
            )
        if not objective.unsupported and item.status == "unsupported_objective":
            raise AssessmentValidationError(
                "supported objective cannot be labeled unsupported"
            )
        if item.status == "provisionally_covered" and not item.evidence_aliases:
            raise AssessmentValidationError(
                "provisional coverage requires at least one included evidence reference"
            )
        if item.status == "partially_covered" and not item.evidence_aliases:
            raise AssessmentValidationError(
                "partial coverage requires at least one included evidence reference"
            )
        if (
            item.status == "potentially_conflicting"
            and len(item.conflict_evidence_aliases) < 2
        ):
            raise AssessmentValidationError(
                "potential conflict requires at least two included evidence references"
            )
        validated_assessments.append(
            ValidatedObjectiveCoverage(
                **item.model_dump(),
                evidence_ids=tuple(alias_map[a] for a in item.evidence_aliases),
                conflict_evidence_ids=tuple(
                    alias_map[a] for a in item.conflict_evidence_aliases
                ),
            )
        )
    gaps = []
    for gap in proposal.research_gaps:
        if gap.objective_id not in objective_ids:
            raise AssessmentValidationError(
                f"unknown objective in research gap: {gap.objective_id}"
            )
        if set(gap.evidence_aliases) - set(alias_map):
            raise AssessmentValidationError(
                "research gap references an unknown evidence alias"
            )
        if set(gap.evidence_aliases) - included_aliases:
            raise AssessmentValidationError(
                "research gap references evidence omitted from context"
            )
        gaps.append(
            ValidatedResearchGap(
                **gap.model_dump(),
                evidence_ids=tuple(alias_map[a] for a in gap.evidence_aliases),
            )
        )
    return ResearchAssessment(
        research_question=context.research_question,
        objectives=context.objectives,
        objective_assessments=tuple(validated_assessments),
        research_gaps=tuple(gaps),
        overall_limitations=proposal.overall_limitations,
        evidence_aliases=alias_map,
        included_evidence_ids=tuple(
            alias_map[item["evidence_alias"]] for item in context.included_evidence
        ),
        omitted_evidence_ids=tuple(
            alias_map[item["evidence_alias"]] for item in context.omitted_evidence
        ),
        context_id=context.context_id,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
        model_invocations=1,
    )


def parse_research_assessment_output(response: object) -> ResearchAssessmentProposal:
    if not isinstance(response, Mapping) or response.get("parsing_error") is not None:
        raise AssessmentValidationError("structured assessment parsing failed")
    parsed = response.get("parsed")
    if parsed is None:
        raise AssessmentValidationError("structured assessment output is missing")
    try:
        return ResearchAssessmentProposal.model_validate(parsed)
    except ValidationError as exc:
        raise AssessmentValidationError(
            "structured assessment schema validation failed"
        ) from exc
