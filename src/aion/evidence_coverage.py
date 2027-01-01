"""Query-bound evidence requirement coverage and sufficiency contracts.

These contracts describe assessment outcomes. They do not verify factual truth,
select retrieval actions, or imply that supplied passages support a requirement.
"""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from aion.evaluation.reference_spans import CanonicalReferenceSpan
from aion.query_understanding import EvidenceRequirement, OriginalQuery

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

RequirementProvenance = Literal[
    "explicitly_supplied",
    "deterministically_derived",
    "model_generated",
    "adapted_query_analysis",
    "unavailable_or_unverified",
]
ConstraintKind = Literal[
    "entity",
    "temporal",
    "numerical",
    "population",
    "intervention",
    "comparison",
    "outcome",
    "negation_or_exclusion",
    "other",
]
ConstraintProvenance = Literal[
    "explicit_user",
    "deterministic_lexical_observation",
    "model_interpretation",
    "application_supplied",
    "unavailable_or_unverified",
]
CoverageStatus = Literal[
    "not_assessed",
    "no_relevant_evidence",
    "candidate_evidence_identified",
    "partially_covered",
    "supported_coverage",
    "conflicting_evidence",
    "unresolved_assessment",
]
AssessmentBasis = Literal[
    "structural_observation",
    "deterministic_lexical_observation",
    "explicit_supplied_mapping",
    "injected_semantic_assessment",
    "unavailable_assessment",
]
EvidenceRelationship = Literal[
    "potential_relevance",
    "partial_support",
    "substantive_support",
    "contradiction",
    "contextual_information",
    "unresolved_relationship",
]
ConstraintStatus = Literal[
    "not_assessed",
    "addressed",
    "partially_addressed",
    "contradicted_or_incompatible",
    "unresolved",
]


def _identity(prefix: str, payload: object) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return f"{prefix}:{hashlib.sha256(encoded).hexdigest()}"


class RequirementConstraint(BaseModel):
    """One preserved constraint observation; lexical observations are advisory."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    constraint_id: NonEmpty | None = None
    kind: ConstraintKind
    original_text: NonEmpty
    provenance: ConstraintProvenance
    executable: bool = False

    @model_validator(mode="after")
    def identity_and_executability(self):
        expected = _identity(
            "constraint",
            {
                "kind": self.kind,
                "original_text": self.original_text,
                "provenance": self.provenance,
                "executable": self.executable,
            },
        )
        if self.constraint_id is not None and self.constraint_id != expected:
            raise ValueError("constraint_id does not match constraint content")
        object.__setattr__(self, "constraint_id", expected)
        if self.executable and self.provenance not in {
            "explicit_user",
            "application_supplied",
        }:
            raise ValueError(
                "only explicit or application-supplied constraints are executable"
            )
        return self


class RequirementEntry(BaseModel):
    """Compatible extension around the historical EvidenceRequirement identity."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    requirement: EvidenceRequirement
    required: bool = True
    requiredness_source: Literal[
        "explicit_user", "caller_policy", "compatibility_default"
    ] = "compatibility_default"
    provenance: RequirementProvenance = "adapted_query_analysis"
    dependencies: tuple[NonEmpty, ...] = ()
    constraints: tuple[RequirementConstraint, ...] = ()
    unresolved_ambiguities: tuple[NonEmpty, ...] = ()

    @model_validator(mode="after")
    def unique_extensions(self):
        if len(self.dependencies) != len(set(self.dependencies)):
            raise ValueError("requirement dependencies must be unique")
        constraint_ids = [item.constraint_id for item in self.constraints]
        if len(constraint_ids) != len(set(constraint_ids)):
            raise ValueError("requirement constraints must be unique")
        return self

    @property
    def requirement_id(self) -> str:
        assert self.requirement.requirement_id is not None
        return self.requirement.requirement_id


class EvidenceRequirementSet(BaseModel):
    """Immutable requirement set bound to normalized and exact query identity."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    original_query: OriginalQuery
    requirements: tuple[RequirementEntry, ...]
    provenance: RequirementProvenance
    completeness: Literal["declared_complete", "possibly_incomplete", "unavailable"] = (
        "possibly_incomplete"
    )
    requirement_set_id: str | None = None

    @model_validator(mode="after")
    def validate_graph_and_identity(self):
        ids = [item.requirement_id for item in self.requirements]
        if len(ids) != len(set(ids)):
            raise ValueError("requirement identifiers must be unique")
        by_id = {item.requirement_id: item for item in self.requirements}
        for item in self.requirements:
            for dependency in item.dependencies:
                if dependency not in by_id:
                    raise ValueError("requirement dependency references an unknown ID")
                if dependency == item.requirement_id:
                    raise ValueError("a requirement cannot depend on itself")
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(requirement_id: str) -> None:
            if requirement_id in visiting:
                raise ValueError("requirement dependencies contain a cycle")
            if requirement_id in visited:
                return
            visiting.add(requirement_id)
            for dependency in by_id[requirement_id].dependencies:
                visit(dependency)
            visiting.remove(requirement_id)
            visited.add(requirement_id)

        for requirement_id in sorted(ids):
            visit(requirement_id)
        expected = _identity(
            "requirement_set",
            {
                "query_id": self.original_query.query_id,
                "exact_input_id": self.original_query.exact_input_id,
                "provenance": self.provenance,
                "completeness": self.completeness,
                "requirements": [
                    item.model_dump(mode="json")
                    for item in sorted(
                        self.requirements, key=lambda row: row.requirement_id
                    )
                ],
            },
        )
        if self.requirement_set_id is not None and self.requirement_set_id != expected:
            raise ValueError("requirement_set_id does not match its bound contents")
        object.__setattr__(self, "requirement_set_id", expected)
        return self

    @property
    def topological_requirement_ids(self) -> tuple[str, ...]:
        """Stable prerequisite-first ordering for assessment consumers."""
        remaining = {
            item.requirement_id: set(item.dependencies) for item in self.requirements
        }
        ordered: list[str] = []
        while remaining:
            ready = sorted(
                requirement_id
                for requirement_id, dependencies in remaining.items()
                if dependencies <= set(ordered)
            )
            if not ready:  # Construction already validates acyclicity.
                raise ValueError("requirement dependency graph cannot be ordered")
            for requirement_id in ready:
                ordered.append(requirement_id)
                del remaining[requirement_id]
        return tuple(ordered)

    @property
    def query_id(self) -> str:
        assert self.original_query.query_id is not None
        return self.original_query.query_id

    @property
    def exact_input_id(self) -> str:
        return self.original_query.exact_input_id


class CanonicalEvidenceReference(BaseModel):
    """A canonical evidence ID anchored to an exact canonical reference span."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: NonEmpty
    span: CanonicalReferenceSpan
    chunk_id: NonEmpty | None = None
    provenance: NonEmpty


class AssessmentScope(BaseModel):
    """Separates corpus candidates from exact evidence supplied to assessment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_evidence: tuple[CanonicalEvidenceReference, ...] = ()
    selected_context_evidence_ids: tuple[NonEmpty, ...] = ()
    supplied_evidence_ids: tuple[NonEmpty, ...] = ()
    excluded_evidence_ids: tuple[NonEmpty, ...] = ()
    explicit_requirement_mappings: dict[str, tuple[NonEmpty, ...]] = Field(
        default_factory=dict
    )
    canonical_state_identity: NonEmpty | None = None
    retrieval_failures: tuple[NonEmpty, ...] = ()

    @model_validator(mode="after")
    def scope_is_closed(self):
        candidate_ids = [item.evidence_id for item in self.candidate_evidence]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("candidate evidence IDs must be unique")
        candidate_set = set(candidate_ids)
        if len(self.supplied_evidence_ids) != len(set(self.supplied_evidence_ids)):
            raise ValueError("supplied evidence IDs must be unique")
        if len(self.selected_context_evidence_ids) != len(
            set(self.selected_context_evidence_ids)
        ):
            raise ValueError("selected context evidence IDs must be unique")
        if not set(self.selected_context_evidence_ids) <= candidate_set:
            raise ValueError("selected context must refer to canonical candidates")
        if not set(self.supplied_evidence_ids) <= candidate_set:
            raise ValueError("supplied evidence must be in candidate evidence")
        if self.selected_context_evidence_ids and not set(
            self.supplied_evidence_ids
        ) <= set(self.selected_context_evidence_ids):
            raise ValueError("assessor-supplied evidence must be selected into context")
        if set(self.excluded_evidence_ids) & set(self.supplied_evidence_ids):
            raise ValueError("evidence cannot be both supplied and excluded")
        if not set(self.excluded_evidence_ids) <= candidate_set:
            raise ValueError("excluded evidence must be in candidate evidence")
        for evidence_ids in self.explicit_requirement_mappings.values():
            if not set(evidence_ids) <= candidate_set:
                raise ValueError(
                    "explicit mapping references unknown candidate evidence"
                )
        return self

    @property
    def candidate_ids(self) -> frozenset[str]:
        return frozenset(item.evidence_id for item in self.candidate_evidence)

    @property
    def supplied_ids(self) -> frozenset[str]:
        return frozenset(self.supplied_evidence_ids)


class ConstraintAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    constraint_id: NonEmpty
    status: ConstraintStatus
    evidence_ids: tuple[NonEmpty, ...] = ()
    rationale: NonEmpty

    @model_validator(mode="after")
    def status_references(self):
        if (
            self.status
            in {"addressed", "partially_addressed", "contradicted_or_incompatible"}
            and not self.evidence_ids
        ):
            raise ValueError(
                "addressed, partial or contradicted constraints need evidence"
            )
        if len(self.evidence_ids) != len(set(self.evidence_ids)):
            raise ValueError("constraint evidence references must be unique")
        return self


class RequirementCoverageAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    requirement_id: NonEmpty
    status: CoverageStatus
    basis: AssessmentBasis
    relationship: EvidenceRelationship = "unresolved_relationship"
    evidence_ids: tuple[NonEmpty, ...] = ()
    conflicting_evidence_ids: tuple[NonEmpty, ...] = ()
    constraint_assessments: tuple[ConstraintAssessment, ...] = ()
    resolved_dependency_ids: tuple[NonEmpty, ...] = ()
    unresolved_dependency_ids: tuple[NonEmpty, ...] = ()
    rationale: NonEmpty

    @model_validator(mode="after")
    def status_references(self):
        if self.status == "no_relevant_evidence" and self.evidence_ids:
            raise ValueError("no-relevant-evidence assessment cannot cite evidence")
        if self.status == "candidate_evidence_identified" and (
            not self.evidence_ids or self.relationship != "potential_relevance"
        ):
            raise ValueError(
                "candidate evidence status needs potential-relevance references"
            )
        if self.status == "supported_coverage":
            if not self.evidence_ids or self.relationship != "substantive_support":
                raise ValueError(
                    "supported coverage needs substantive evidence references"
                )
            if self.basis != "injected_semantic_assessment":
                raise ValueError(
                    "only injected semantic assessment can claim supported coverage"
                )
            if self.unresolved_dependency_ids:
                raise ValueError(
                    "supported coverage cannot have unresolved dependencies"
                )
        if self.status == "partially_covered" and (
            not self.evidence_ids or self.relationship != "partial_support"
        ):
            raise ValueError(
                "partial coverage needs partial-support evidence references"
            )
        if self.status == "conflicting_evidence" and (
            len(self.conflicting_evidence_ids) < 2
            or self.relationship != "contradiction"
        ):
            raise ValueError(
                "conflicting coverage needs at least two conflicting references"
            )
        if len(self.evidence_ids) != len(set(self.evidence_ids)):
            raise ValueError("coverage evidence references must be unique")
        if len(self.conflicting_evidence_ids) != len(
            set(self.conflicting_evidence_ids)
        ):
            raise ValueError("conflicting evidence references must be unique")
        if len(self.resolved_dependency_ids) != len(set(self.resolved_dependency_ids)):
            raise ValueError("resolved dependency IDs must be unique")
        if len(self.unresolved_dependency_ids) != len(
            set(self.unresolved_dependency_ids)
        ):
            raise ValueError("unresolved dependency IDs must be unique")
        if set(self.resolved_dependency_ids) & set(self.unresolved_dependency_ids):
            raise ValueError("dependency cannot be both resolved and unresolved")
        return self


class AssessmentFailure(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    category: Literal[
        "invalid_requirement_set",
        "incompatible_original_query",
        "invalid_canonical_evidence_reference",
        "evidence_scope_mismatch",
        "canonical_state_incompatibility",
        "assessment_execution_failure",
        "semantic_assessment_unavailable",
        "incomplete_assessment",
        "invalid_assessment_output",
    ]
    message: NonEmpty


class AssessmentResources(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    invocations: int | None = Field(default=None, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    elapsed_seconds: float | None = Field(default=None, ge=0)


class AssessmentProvenance(BaseModel):
    """Requested and observed assessor configuration, when available."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_identity: NonEmpty | None = None
    model_digest: NonEmpty | None = None
    prompt_version: NonEmpty | None = None
    schema_version: NonEmpty | None = None
    requested_configuration: dict[str, object] = Field(default_factory=dict)
    effective_configuration: dict[str, object] = Field(default_factory=dict)
    provider_configuration: dict[str, object] = Field(default_factory=dict)
    provider_invocation_status: Literal["started", "not_started", "unknown"] = "unknown"


class CoverageAssessmentResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    original_query: OriginalQuery
    requirement_set_id: NonEmpty
    scope_identity: NonEmpty
    status: Literal["complete", "incomplete", "failed", "unavailable"]
    assessor_id: NonEmpty
    policy_version: NonEmpty
    assessments: tuple[RequirementCoverageAssessment, ...] = ()
    failure: AssessmentFailure | None = None
    limitations: tuple[NonEmpty, ...] = ()
    resources: AssessmentResources = Field(default_factory=AssessmentResources)
    provenance: AssessmentProvenance | None = None
    assessment_id: NonEmpty | None = None

    @model_validator(mode="after")
    def result_state_and_identity(self):
        if self.status == "failed" and self.failure is None:
            raise ValueError("failed assessment requires a failure")
        if self.status != "failed" and self.failure is not None:
            raise ValueError("only failed assessments may carry failure")
        ids = [item.requirement_id for item in self.assessments]
        if len(ids) != len(set(ids)):
            raise ValueError("coverage result requirement IDs must be unique")
        expected = _identity(
            "coverage_assessment",
            {
                "query_id": self.original_query.query_id,
                "exact_input_id": self.original_query.exact_input_id,
                "requirement_set_id": self.requirement_set_id,
                "scope_identity": self.scope_identity,
                "status": self.status,
                "assessor_id": self.assessor_id,
                "policy_version": self.policy_version,
                "assessments": [
                    item.model_dump(mode="json") for item in self.assessments
                ],
                "failure": self.failure.model_dump(mode="json")
                if self.failure
                else None,
                "limitations": self.limitations,
                "provenance": self.provenance.model_dump(mode="json")
                if self.provenance
                else None,
            },
        )
        if self.assessment_id is not None and self.assessment_id != expected:
            raise ValueError("assessment_id does not match semantic assessment result")
        object.__setattr__(self, "assessment_id", expected)
        return self


class AssessmentInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    original_query: OriginalQuery
    requirement_set: EvidenceRequirementSet
    scope: AssessmentScope

    @model_validator(mode="after")
    def exact_query_match(self):
        if (
            self.original_query.query_id != self.requirement_set.query_id
            or self.original_query.exact_input_id != self.requirement_set.exact_input_id
        ):
            raise ValueError("assessment query does not exactly match requirement set")
        if set(self.scope.explicit_requirement_mappings) - {
            item.requirement_id for item in self.requirement_set.requirements
        }:
            raise ValueError("scope maps an unknown requirement")
        return self

    @property
    def scope_identity(self) -> str:
        return _identity(
            "assessment_scope",
            {
                "candidates": [
                    item.model_dump(mode="json")
                    for item in sorted(
                        self.scope.candidate_evidence, key=lambda row: row.evidence_id
                    )
                ],
                "selected_context": sorted(self.scope.selected_context_evidence_ids),
                "supplied": sorted(self.scope.supplied_ids),
                "excluded": sorted(self.scope.excluded_evidence_ids),
                "mappings": {
                    key: sorted(value)
                    for key, value in sorted(
                        self.scope.explicit_requirement_mappings.items()
                    )
                },
                "canonical_state_identity": self.scope.canonical_state_identity,
                "retrieval_failures": self.scope.retrieval_failures,
            },
        )


class CanonicalEvidenceResolver(Protocol):
    """Existing-store adapter used to authenticate scope references."""

    @property
    def canonical_state_identity(self) -> str: ...

    def resolve(self, evidence_id: str) -> CanonicalEvidenceReference: ...


def validate_assessment_input(
    assessment_input: AssessmentInput,
    resolver: CanonicalEvidenceResolver,
) -> AssessmentInput:
    """Reject scope references not resolved from the compatible canonical state."""
    state_identity = assessment_input.scope.canonical_state_identity
    if (
        state_identity is not None
        and state_identity != resolver.canonical_state_identity
    ):
        raise ValueError("assessment scope uses an incompatible canonical state")
    for supplied in assessment_input.scope.candidate_evidence:
        try:
            resolved = resolver.resolve(supplied.evidence_id)
        except (KeyError, LookupError) as error:
            raise ValueError(
                "assessment scope references missing canonical evidence"
            ) from error
        if resolved != supplied:
            raise ValueError(
                "assessment scope canonical evidence reference is fabricated or incompatible"
            )
    return assessment_input


class EvidenceCoverageAssessor(Protocol):
    """Injectable offline-compatible assessment boundary."""

    def assess(self, assessment_input: AssessmentInput) -> CoverageAssessmentResult: ...


def validate_assessment_result(
    assessment_input: AssessmentInput,
    result: CoverageAssessmentResult,
) -> CoverageAssessmentResult:
    """Validate query, requirement, evidence-scope and provenance references."""
    if (
        result.original_query.query_id != assessment_input.original_query.query_id
        or result.original_query.exact_input_id
        != assessment_input.original_query.exact_input_id
    ):
        raise ValueError("assessment result is bound to an incompatible original query")
    if result.requirement_set_id != assessment_input.requirement_set.requirement_set_id:
        raise ValueError("assessment result uses an incompatible requirement set")
    expected_requirements = {
        item.requirement_id: item
        for item in assessment_input.requirement_set.requirements
    }
    actual_ids = {item.requirement_id for item in result.assessments}
    if actual_ids - set(expected_requirements):
        raise ValueError("assessment covers an unknown requirement")
    if result.status == "complete" and actual_ids != set(expected_requirements):
        raise ValueError(
            "complete assessment must include each requirement exactly once"
        )
    if result.status == "incomplete" and actual_ids == set(expected_requirements):
        raise ValueError(
            "incomplete assessment must identify an unassessed requirement"
        )
    scope = assessment_input.scope
    supplied = scope.supplied_ids
    candidate_refs = {item.evidence_id: item for item in scope.candidate_evidence}
    requirement_entries = expected_requirements
    for assessment in result.assessments:
        entry = requirement_entries[assessment.requirement_id]
        if not set(assessment.evidence_ids) <= supplied:
            raise ValueError("assessment cites evidence not supplied to the assessor")
        if not set(assessment.conflicting_evidence_ids) <= supplied:
            raise ValueError("conflict cites evidence not supplied to the assessor")
        if not set(
            assessment.resolved_dependency_ids + assessment.unresolved_dependency_ids
        ) <= set(entry.dependencies):
            raise ValueError("assessment reports an undeclared requirement dependency")
        if assessment.status == "supported_coverage":
            for dependency_id in entry.dependencies:
                dep_assessment = next(
                    (
                        x
                        for x in result.assessments
                        if x.requirement_id == dependency_id
                    ),
                    None,
                )
                if (
                    dependency_id not in assessment.resolved_dependency_ids
                    or dep_assessment is None
                    or dep_assessment.status != "supported_coverage"
                ):
                    raise ValueError(
                        "dependent coverage requires supported prerequisite and resolved dependency"
                    )
        for constraint in assessment.constraint_assessments:
            declared = {item.constraint_id for item in entry.constraints}
            if constraint.constraint_id not in declared:
                raise ValueError("assessment references an undeclared constraint")
            if not set(constraint.evidence_ids) <= supplied:
                raise ValueError("constraint assessment cites unsupplied evidence")
        if assessment.basis != "injected_semantic_assessment" and assessment.status in {
            "partially_covered",
            "conflicting_evidence",
        }:
            raise ValueError(
                "structural or lexical assessment cannot establish semantic coverage"
            )
        if (
            assessment.status == "candidate_evidence_identified"
            and assessment.basis == "explicit_supplied_mapping"
        ):
            mapped = set(
                scope.explicit_requirement_mappings.get(assessment.requirement_id, ())
            )
            if not set(assessment.evidence_ids) <= mapped:
                raise ValueError(
                    "explicit mapping assessment cites unmapped candidate evidence"
                )
        for evidence_id in (
            assessment.evidence_ids + assessment.conflicting_evidence_ids
        ):
            if evidence_id not in candidate_refs:
                raise ValueError("assessment references unavailable canonical evidence")
    return result


class DeterministicStructuralAssessor:
    """Conservative baseline; records availability and explicit mappings only."""

    assessor_id = "aion_structural_coverage_v1"
    policy_version = "structural_coverage_policy_v1"

    def assess(self, assessment_input: AssessmentInput) -> CoverageAssessmentResult:
        scope = assessment_input.scope
        assessments: list[RequirementCoverageAssessment] = []
        entries = {
            item.requirement_id: item
            for item in assessment_input.requirement_set.requirements
        }
        for (
            requirement_id
        ) in assessment_input.requirement_set.topological_requirement_ids:
            entry = entries[requirement_id]
            rid = entry.requirement_id
            mapped = set(scope.explicit_requirement_mappings.get(rid, ()))
            supplied_mapped = tuple(sorted(mapped & scope.supplied_ids))
            unresolved_dependencies = tuple(
                dependency
                for dependency in entry.dependencies
                if not any(
                    row.requirement_id == dependency
                    and row.status == "supported_coverage"
                    for row in assessments
                )
            )
            constraints = tuple(
                ConstraintAssessment(
                    constraint_id=constraint.constraint_id,
                    status="unresolved" if constraint.executable else "not_assessed",
                    rationale=(
                        "Explicit constraint has not received semantic assessment."
                        if constraint.executable
                        else "Advisory constraint is not executable in structural assessment."
                    ),
                )
                for constraint in entry.constraints
            )
            if not scope.supplied_ids:
                status: CoverageStatus = (
                    "unresolved_assessment"
                    if scope.candidate_evidence
                    else "no_relevant_evidence"
                )
                basis: AssessmentBasis = "structural_observation"
                relation: EvidenceRelationship = "unresolved_relationship"
                evidence_ids: tuple[str, ...] = ()
                rationale = (
                    "Canonical candidates exist but no evidence text was supplied for assessment; semantic coverage is unavailable."
                    if scope.candidate_evidence
                    else "No canonical evidence was supplied in this assessment scope; corpus absence is not established."
                )
            elif supplied_mapped:
                status = "candidate_evidence_identified"
                basis = "explicit_supplied_mapping"
                relation = "potential_relevance"
                evidence_ids = supplied_mapped
                rationale = "Explicit mapping identifies supplied canonical candidates; semantic support is not established."
            else:
                status = "unresolved_assessment"
                basis = "structural_observation"
                relation = "unresolved_relationship"
                evidence_ids = ()
                rationale = "Candidates are available, but no requirement mapping or semantic judgment was supplied."
            if unresolved_dependencies:
                rationale += " Required prerequisite coverage remains unresolved."
            assessments.append(
                RequirementCoverageAssessment(
                    requirement_id=rid,
                    status=status,
                    basis=basis,
                    relationship=relation,
                    evidence_ids=evidence_ids,
                    constraint_assessments=constraints,
                    unresolved_dependency_ids=unresolved_dependencies,
                    rationale=rationale,
                )
            )
        result = CoverageAssessmentResult(
            original_query=assessment_input.original_query,
            requirement_set_id=assessment_input.requirement_set.requirement_set_id,
            scope_identity=assessment_input.scope_identity,
            status="complete",
            assessor_id=self.assessor_id,
            policy_version=self.policy_version,
            assessments=tuple(assessments),
            limitations=(
                "Structural availability and explicit mappings do not establish factual support.",
                "No supplied evidence does not establish absence from the corpus.",
            ),
        )
        return validate_assessment_result(assessment_input, result)


class SufficiencyAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    decision: Literal["sufficient", "insufficient", "unresolved", "assessment_failed"]
    policy_version: NonEmpty
    covered_mandatory_requirement_ids: tuple[NonEmpty, ...] = ()
    uncovered_mandatory_requirement_ids: tuple[NonEmpty, ...] = ()
    unresolved_mandatory_constraint_ids: tuple[NonEmpty, ...] = ()
    unresolved_dependency_ids: tuple[NonEmpty, ...] = ()
    conflicting_requirement_ids: tuple[NonEmpty, ...] = ()
    optional_requirement_gaps: tuple[NonEmpty, ...] = ()
    assessment_limitations: tuple[NonEmpty, ...] = ()
    failure: AssessmentFailure | None = None
    reasons: tuple[NonEmpty, ...]

    @model_validator(mode="after")
    def failure_matches_decision(self):
        if (self.decision == "assessment_failed") != (self.failure is not None):
            raise ValueError(
                "assessment_failed decision must carry exactly one failure"
            )
        return self


def evaluate_sufficiency(
    requirement_set: EvidenceRequirementSet,
    assessment: CoverageAssessmentResult,
) -> SufficiencyAssessment:
    """Apply a versioned conservative policy; does not select a next action."""
    if (
        assessment.original_query.query_id != requirement_set.query_id
        or assessment.original_query.exact_input_id != requirement_set.exact_input_id
        or assessment.requirement_set_id != requirement_set.requirement_set_id
    ):
        raise ValueError("assessment is incompatible with requirement set")
    if assessment.status == "failed":
        return SufficiencyAssessment(
            decision="assessment_failed",
            policy_version="retrieval_sufficiency_policy_v1",
            failure=assessment.failure,
            assessment_limitations=assessment.limitations,
            reasons=("Coverage assessment failed; failure is not evidence absence.",),
        )
    if not requirement_set.requirements:
        return SufficiencyAssessment(
            decision="unresolved",
            policy_version="retrieval_sufficiency_policy_v1",
            reasons=(
                "No evidence requirements were declared; sufficiency is not inferred by vacuous truth.",
            ),
        )
    coverage = {item.requirement_id: item for item in assessment.assessments}
    required = [item for item in requirement_set.requirements if item.required]
    optional = [item for item in requirement_set.requirements if not item.required]
    if not required:
        return SufficiencyAssessment(
            decision="unresolved",
            policy_version="retrieval_sufficiency_policy_v1",
            optional_requirement_gaps=tuple(
                item.requirement_id
                for item in optional
                if item.requirement_id not in coverage
                or coverage[item.requirement_id].status != "supported_coverage"
            ),
            assessment_limitations=assessment.limitations,
            reasons=(
                "No mandatory evidence requirements were declared; optional coverage cannot establish substantive sufficiency.",
            ),
        )
    covered = tuple(
        item.requirement_id
        for item in required
        if item.requirement_id in coverage
        and coverage[item.requirement_id].status == "supported_coverage"
    )
    uncovered = tuple(
        item.requirement_id for item in required if item.requirement_id not in covered
    )
    unresolved_constraint_ids: set[str] = set()
    for entry in required:
        assessed_constraints = {
            item.constraint_id: item
            for item in coverage.get(
                entry.requirement_id,
                RequirementCoverageAssessment(
                    requirement_id=entry.requirement_id,
                    status="not_assessed",
                    basis="unavailable_assessment",
                    rationale="Not assessed.",
                ),
            ).constraint_assessments
        }
        for constraint in entry.constraints:
            if not constraint.executable:
                continue
            status = assessed_constraints.get(constraint.constraint_id)
            if status is None or status.status in {
                "not_assessed",
                "unresolved",
                "partially_addressed",
                "contradicted_or_incompatible",
            }:
                unresolved_constraint_ids.add(constraint.constraint_id)
    unresolved_constraints = tuple(sorted(unresolved_constraint_ids))
    unresolved_dependencies = tuple(
        sorted(
            {
                dependency
                for entry in required
                for dependency in coverage.get(
                    entry.requirement_id,
                    RequirementCoverageAssessment(
                        requirement_id=entry.requirement_id,
                        status="not_assessed",
                        basis="unavailable_assessment",
                        rationale="Not assessed.",
                    ),
                ).unresolved_dependency_ids
            }
        )
    )
    conflicts = tuple(
        item.requirement_id
        for item in required
        if item.requirement_id in coverage
        and coverage[item.requirement_id].status == "conflicting_evidence"
    )
    optional_gaps = tuple(
        item.requirement_id
        for item in optional
        if item.requirement_id not in coverage
        or coverage[item.requirement_id].status != "supported_coverage"
    )
    limitations = assessment.limitations
    if assessment.status in {"incomplete", "unavailable"} or any(
        coverage.get(item.requirement_id) is None
        or coverage[item.requirement_id].status
        in {
            "not_assessed",
            "unresolved_assessment",
            "candidate_evidence_identified",
        }
        for item in required
    ):
        decision: Literal[
            "sufficient", "insufficient", "unresolved", "assessment_failed"
        ] = "unresolved"
        reasons = (
            "At least one mandatory requirement has an incomplete or unresolved assessment.",
        )
    elif conflicts or unresolved_constraints or unresolved_dependencies:
        decision = "unresolved"
        reasons = (
            "A mandatory conflict, constraint, or dependency remains unresolved.",
        )
    elif uncovered:
        decision = "insufficient"
        reasons = ("At least one mandatory requirement lacks supported coverage.",)
    else:
        decision = "sufficient"
        reasons = (
            "Every mandatory requirement has supported coverage and resolved executable constraints and dependencies.",
        )
    return SufficiencyAssessment(
        decision=decision,
        policy_version="retrieval_sufficiency_policy_v1",
        covered_mandatory_requirement_ids=covered,
        uncovered_mandatory_requirement_ids=uncovered,
        unresolved_mandatory_constraint_ids=unresolved_constraints,
        unresolved_dependency_ids=unresolved_dependencies,
        conflicting_requirement_ids=conflicts,
        optional_requirement_gaps=optional_gaps,
        assessment_limitations=limitations,
        reasons=reasons,
    )
