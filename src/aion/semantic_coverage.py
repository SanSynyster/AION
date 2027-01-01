"""Optional compact semantic evidence assessment for AION-016.

This component assesses supplied canonical passages against requirements. It
does not retrieve, synthesize an answer, verify objective truth, or select an
adaptive action. The existing deterministic sufficiency evaluator remains the
only sufficiency policy.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Annotated, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from aion.config import ModelConfig
from aion.evidence_coverage import (
    AssessmentFailure,
    AssessmentInput,
    AssessmentProvenance,
    AssessmentResources,
    ConstraintAssessment,
    CoverageAssessmentResult,
    RequirementCoverageAssessment,
    validate_assessment_input,
    validate_assessment_result,
)
from aion.models import create_chat_model

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
PROMPT_VERSION = "aion_semantic_coverage_prompt_v1"
SCHEMA_VERSION = "aion_semantic_coverage_schema_v1"
ASSESSOR_ID = "aion_optional_semantic_coverage_v1"


class CompactConstraintJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    constraint_id: NonEmpty
    status: Literal[
        "addressed", "partially_addressed", "contradicted_or_incompatible", "unresolved"
    ]
    evidence_aliases: tuple[NonEmpty, ...] = ()


class CompactRequirementJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    requirement_id: NonEmpty
    status: Literal[
        "no_relevant_evidence",
        "candidate_evidence_identified",
        "partially_covered",
        "supported_coverage",
        "conflicting_evidence",
        "unresolved_assessment",
    ]
    evidence_aliases: tuple[NonEmpty, ...] = ()
    contradictory_aliases: tuple[NonEmpty, ...] = ()
    constraints: tuple[CompactConstraintJudgment, ...] = ()
    rationale: NonEmpty


class CompactCoverageProposal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    assessments: tuple[CompactRequirementJudgment, ...] = Field(max_length=32)
    limitations: tuple[NonEmpty, ...] = Field(default=(), max_length=16)


ASSESSMENT_INSTRUCTIONS = """Judge only whether the supplied passages address each
specified information requirement. Evidence can be relevant without supporting
the requirement. Substantive support must address the requested relation and
all essential constraints. Do not infer support from entity overlap, matching
words, source count, or apparent plausibility. A mismatch in population, time,
comparison, outcome, number, or negation is not substantive support. Report
contradictions only when supplied passages conflict. Individually supported
facts do not establish a requested relationship unless the evidence states it.
Absence in this supplied context is not evidence of falsity or corpus absence.
Use only the supplied requirement, constraint, and evidence aliases. Do not
produce a research answer, retrieve evidence, or claim independent factual
verification. When uncertain, use unresolved_assessment."""


class SemanticAssessmentError(ValueError):
    """A semantic assessor call or conversion did not produce valid coverage."""


class SemanticCoverageAssessor:
    """Injectable one-call assessor over authenticated, explicitly supplied text."""

    assessor_id = ASSESSOR_ID
    policy_version = "aion_semantic_coverage_policy_v1"

    def __init__(
        self,
        *,
        resolver,
        text_for_reference: Callable[[object], str],
        model: BaseChatModel | None = None,
        model_config: ModelConfig | None = None,
        model_digest: str | None = None,
        output_token_cap: int = 384,
        effective_configuration: dict[str, object] | None = None,
        provider_configuration: dict[str, object] | None = None,
    ) -> None:
        if output_token_cap < 64:
            raise ValueError("output_token_cap must be at least 64")
        if model is not None and model_config is not None:
            raise ValueError("supply an injected model or model_config, not both")
        self.resolver = resolver
        self.text_for_reference = text_for_reference
        self.model_config = model_config or ModelConfig()
        self.model = model or create_chat_model(self.model_config)
        self.model_digest = model_digest
        self.output_token_cap = output_token_cap
        self.effective_configuration = dict(effective_configuration or {})
        self.provider_configuration = dict(provider_configuration or {})
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", ASSESSMENT_INSTRUCTIONS),
                ("human", "Assess this compact requirement/evidence packet:\n{packet}"),
            ]
        )
        self.last_raw_response: object | None = None
        self.last_packet: dict[str, object] | None = None
        self.last_effective_num_predict: int | None = None

    def _packet(self, assessment_input: AssessmentInput):
        aliases = {
            evidence_id: f"E{index + 1}"
            for index, evidence_id in enumerate(
                sorted(assessment_input.scope.supplied_ids)
            )
        }
        references = {
            item.evidence_id: item for item in assessment_input.scope.candidate_evidence
        }
        evidence = []
        for evidence_id, alias in aliases.items():
            text = self.text_for_reference(references[evidence_id])
            if not isinstance(text, str) or not text.strip():
                raise SemanticAssessmentError(
                    "supplied canonical evidence text is unavailable"
                )
            evidence.append({"alias": alias, "text": text})
        requirements = []
        for entry in assessment_input.requirement_set.requirements:
            requirements.append(
                {
                    "requirement_id": entry.requirement_id,
                    "information_need": entry.requirement.description,
                    "relationship": entry.requirement.relationship,
                    "required": entry.required,
                    "dependencies": list(entry.dependencies),
                    "constraints": [
                        {
                            "constraint_id": item.constraint_id,
                            "text": item.original_text,
                            "executable": item.executable,
                            "provenance": item.provenance,
                        }
                        for item in entry.constraints
                    ],
                }
            )
        return aliases, {
            "original_information_need": assessment_input.original_query.text,
            "requirements": requirements,
            "evidence": evidence,
            "notice": "Evidence aliases resolve only to the supplied canonical passages.",
        }

    def assess(self, assessment_input: AssessmentInput) -> CoverageAssessmentResult:
        validate_assessment_input(assessment_input, self.resolver)
        aliases, packet = self._packet(assessment_input)
        self.last_packet = packet
        expected = {
            item.requirement_id: item
            for item in assessment_input.requirement_set.requirements
        }
        supplied = set(aliases)
        started = time.perf_counter()
        invocation_started = False
        try:
            # ChatOllama maps its `num_predict` field into Ollama `options`.
            # Its structured-output wrapper rejects extra kwargs, so configure
            # the model field before creating the JSON-schema runnable.
            model_fields = getattr(type(self.model), "model_fields", {})
            if "num_predict" not in model_fields or not hasattr(
                self.model, "model_copy"
            ):
                raise SemanticAssessmentError(
                    "injected model does not expose an enforceable output-token cap"
                )
            configured_model = self.model.model_copy(
                update={"num_predict": self.output_token_cap}
            )
            self.last_effective_num_predict = configured_model.num_predict
            chain = self.prompt | configured_model.with_structured_output(
                CompactCoverageProposal,
                method="json_schema",
                include_raw=True,
            )
            invocation_started = True
            raw = chain.invoke(
                {"packet": json.dumps(packet, ensure_ascii=False, sort_keys=True)}
            )
            raw_message = raw.get("raw") if isinstance(raw, dict) else None
            self.last_raw_response = raw_message
            elapsed = time.perf_counter() - started
            if not isinstance(raw, dict) or raw.get("parsing_error") is not None:
                raise SemanticAssessmentError(
                    "structured assessment parsing failed or output was incomplete"
                )
            response_metadata = getattr(raw_message, "response_metadata", {})
            if (
                isinstance(response_metadata, dict)
                and response_metadata.get("done_reason") == "length"
            ):
                raise SemanticAssessmentError(
                    "assessment output-token cap was exhausted"
                )
            if raw.get("parsed") is None:
                raise SemanticAssessmentError(
                    "structured assessment output was empty or incomplete"
                )
            proposal = CompactCoverageProposal.model_validate(raw["parsed"])
            judgments = {item.requirement_id: item for item in proposal.assessments}
            ids = [item.requirement_id for item in proposal.assessments]
            if len(ids) != len(set(ids)) or set(ids) != set(expected):
                raise SemanticAssessmentError(
                    "assessment must cover every known requirement exactly once"
                )
            converted = []
            for (
                requirement_id
            ) in assessment_input.requirement_set.topological_requirement_ids:
                entry = expected[requirement_id]
                item = judgments[requirement_id]
                all_aliases = set(item.evidence_aliases) | set(
                    item.contradictory_aliases
                )
                if all_aliases - set(aliases.values()):
                    raise SemanticAssessmentError(
                        "assessment referenced an evidence alias outside supplied context"
                    )
                aliases_by_alias = {value: key for key, value in aliases.items()}
                evidence_ids = tuple(
                    aliases_by_alias[alias] for alias in item.evidence_aliases
                )
                conflicting_ids = tuple(
                    aliases_by_alias[alias] for alias in item.contradictory_aliases
                )
                constraint_ids = {
                    constraint.constraint_id for constraint in entry.constraints
                }
                reported_constraints = {
                    constraint.constraint_id for constraint in item.constraints
                }
                if reported_constraints - constraint_ids:
                    raise SemanticAssessmentError(
                        "assessment referenced an unknown constraint"
                    )
                constraints = tuple(
                    ConstraintAssessment(
                        constraint_id=constraint.constraint_id,
                        status=(
                            next(
                                (
                                    row.status
                                    for row in item.constraints
                                    if row.constraint_id == constraint.constraint_id
                                ),
                                "unresolved"
                                if constraint.executable
                                else "not_assessed",
                            )
                        ),
                        evidence_ids=tuple(
                            aliases_by_alias[alias]
                            for row in item.constraints
                            if row.constraint_id == constraint.constraint_id
                            for alias in row.evidence_aliases
                        ),
                        rationale=(
                            "Constraint assessment supplied by compact semantic assessor."
                            if any(
                                row.constraint_id == constraint.constraint_id
                                for row in item.constraints
                            )
                            else "Constraint was not assessed in the model output."
                        ),
                    )
                    for constraint in entry.constraints
                )
                unresolved_dependencies = tuple(
                    dependency
                    for dependency in entry.dependencies
                    if dependency
                    not in {
                        row.requirement_id
                        for row in converted
                        if row.status == "supported_coverage"
                    }
                )
                status = item.status
                relationship = {
                    "candidate_evidence_identified": "potential_relevance",
                    "partially_covered": "partial_support",
                    "supported_coverage": "substantive_support",
                    "conflicting_evidence": "contradiction",
                }.get(status, "unresolved_relationship")
                if status == "conflicting_evidence" and len(conflicting_ids) < 2:
                    raise SemanticAssessmentError(
                        "conflicting assessment needs at least two contradictory references"
                    )
                if status == "supported_coverage" and not evidence_ids:
                    raise SemanticAssessmentError(
                        "substantive support needs supplied evidence references"
                    )
                if any(set(row.evidence_ids) - supplied for row in constraints):
                    raise SemanticAssessmentError(
                        "constraint assessment cited unsupplied evidence"
                    )
                converted.append(
                    RequirementCoverageAssessment(
                        requirement_id=requirement_id,
                        status=status,
                        basis="injected_semantic_assessment",
                        relationship=relationship,
                        evidence_ids=evidence_ids,
                        conflicting_evidence_ids=conflicting_ids,
                        constraint_assessments=constraints,
                        resolved_dependency_ids=tuple(
                            dependency
                            for dependency in entry.dependencies
                            if dependency not in unresolved_dependencies
                        ),
                        unresolved_dependency_ids=unresolved_dependencies,
                        rationale=item.rationale,
                    )
                )
            usage = getattr(raw_message, "usage_metadata", None)
            usage = usage if isinstance(usage, dict) else {}
            response_metadata = getattr(raw_message, "response_metadata", {})
            if isinstance(response_metadata, dict):
                usage = {
                    "input_tokens": usage.get("input_tokens")
                    or response_metadata.get("prompt_eval_count"),
                    "output_tokens": usage.get("output_tokens")
                    or response_metadata.get("eval_count"),
                }
            result = CoverageAssessmentResult(
                original_query=assessment_input.original_query,
                requirement_set_id=assessment_input.requirement_set.requirement_set_id,
                scope_identity=assessment_input.scope_identity,
                status="complete",
                assessor_id=self.assessor_id,
                policy_version=self.policy_version,
                assessments=tuple(converted),
                limitations=proposal.limitations
                + (
                    "Model judgments assess supplied evidence only; they do not establish objective factual correctness.",
                ),
                resources=AssessmentResources(
                    invocations=1,
                    input_tokens=usage.get("input_tokens"),
                    output_tokens=usage.get("output_tokens"),
                    elapsed_seconds=elapsed,
                ),
                provenance=AssessmentProvenance(
                    model_identity=self.model_config.model_name,
                    model_digest=self.model_digest,
                    prompt_version=PROMPT_VERSION,
                    schema_version=SCHEMA_VERSION,
                    requested_configuration={
                        **self.model_config.model_dump(mode="json"),
                        "output_token_cap": self.output_token_cap,
                    },
                    effective_configuration={
                        **self.effective_configuration,
                        "num_predict": self.output_token_cap,
                    },
                    provider_configuration=self.provider_configuration,
                    provider_invocation_status="started"
                    if invocation_started
                    else "not_started",
                ),
            )
            return validate_assessment_result(assessment_input, result)
        except Exception as error:  # noqa: BLE001 - preserve failure as an assessment outcome
            elapsed = time.perf_counter() - started
            category = (
                "canonical_state_incompatibility"
                if "canonical state" in str(error).casefold()
                else "invalid_assessment_output"
                if isinstance(
                    error,
                    (SemanticAssessmentError, ValidationError, KeyError, TypeError),
                )
                else "assessment_execution_failure"
            )
            return CoverageAssessmentResult(
                original_query=assessment_input.original_query,
                requirement_set_id=assessment_input.requirement_set.requirement_set_id,
                scope_identity=assessment_input.scope_identity,
                status="failed",
                assessor_id=self.assessor_id,
                policy_version=self.policy_version,
                failure=AssessmentFailure(category=category, message=str(error)),
                limitations=(
                    "Semantic assessment did not return a validated complete judgment.",
                ),
                resources=AssessmentResources(
                    invocations=1 if invocation_started else 0,
                    elapsed_seconds=elapsed,
                ),
                provenance=AssessmentProvenance(
                    model_identity=self.model_config.model_name,
                    model_digest=self.model_digest,
                    prompt_version=PROMPT_VERSION,
                    schema_version=SCHEMA_VERSION,
                    requested_configuration={
                        **self.model_config.model_dump(mode="json"),
                        "output_token_cap": self.output_token_cap,
                    },
                    effective_configuration={
                        **self.effective_configuration,
                        "num_predict": self.output_token_cap,
                    },
                    provider_configuration=self.provider_configuration,
                    provider_invocation_status="started"
                    if invocation_started
                    else "not_started",
                ),
            )
