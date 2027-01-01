"""Bounded question decomposition and dependency-aware retrieval.

This is a retrieval-specific plan. It maps to a research plan as one
``retrieve_corpus`` action per subquestion, with ``OutputReference`` edges for
dependencies; it deliberately does not replace or execute the general research
plan DAG.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable
from typing import Annotated, Literal, Protocol

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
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

from aion.query_understanding import (
    EvidenceRequirement,
    OriginalQuery,
    QueryUnderstandingResult,
    _model_with_output_limit,
)
from aion.retrieval.multi_query import (
    MultiQueryRetrievalRequest,
    MultiQueryRetrievalResult,
    MultiQueryRetriever,
    multi_query_backend_operation_charge,
    multi_query_observed_backend_operation_count,
)

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
MAX_SUBQUESTIONS = 4
MAX_DEPENDENCY_DEPTH = 3
DECOMPOSITION_SCHEMA_VERSION = "question_decomposition_v1"
DECOMPOSITION_PROMPT_VERSION = "question_decomposition_prompt_v1"
_IDENTIFIER_PLACEHOLDER = re.compile(r"(?<!\{)\{([A-Za-z_][A-Za-z0-9_]*)\}(?!\})")


class InvalidDecompositionPlan(ValueError):
    """Parsed structured content did not satisfy the validated plan contract."""


class DecompositionBudgetExceeded(ValueError):
    """A pre-retrieval decomposition bound was reached."""


def _id(prefix: str, payload: object) -> str:
    data = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return f"{prefix}:" + hashlib.sha256(data.encode("utf-8")).hexdigest()


class DecompositionLimits(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    maximum_subquestions: StrictInt = Field(default=4, ge=1, le=4)
    maximum_dependency_depth: StrictInt = Field(default=3, ge=0, le=3)
    maximum_retrieval_operations: StrictInt = Field(default=4, ge=1, le=100)
    maximum_embedding_operations: StrictInt = Field(default=4, ge=0, le=100)
    maximum_total_candidate_budget: StrictInt = Field(default=40, ge=1, le=100_000)
    maximum_binding_characters: StrictInt = Field(default=300, ge=1, le=4000)


class DecompositionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    original_query: OriginalQuery
    evidence_requirements: tuple[EvidenceRequirement, ...] = ()
    analysis: QueryUnderstandingResult | None = None
    strategy_version: NonEmpty = "decomposition_strategy_v1"
    prompt_version: NonEmpty = DECOMPOSITION_PROMPT_VERSION
    schema_version: NonEmpty = DECOMPOSITION_SCHEMA_VERSION
    provider: str | None = None
    model_name: str | None = None
    model_revision: str | None = None
    reasoning: bool | None = None
    generation_options: dict[str, object] = Field(default_factory=dict)
    request_id: str | None = None

    @model_validator(mode="after")
    def validate_and_identify(self):
        if self.analysis is not None and (
            self.analysis.original_query.text != self.original_query.text
            or self.analysis.original_query.query_id != self.original_query.query_id
            or self.analysis.original_query.exact_input_id
            != self.original_query.exact_input_id
        ):
            raise ValueError("analysis is incompatible with the exact original query")
        expected = _id(
            "decomposition_request",
            {
                "query_id": self.original_query.query_id,
                "exact_input_id": self.original_query.exact_input_id,
                "requirements": [
                    r.model_dump(mode="json") for r in self.evidence_requirements
                ],
                "analysis": self.analysis.model_dump(mode="json")
                if self.analysis
                else None,
                "strategy": self.strategy_version,
                "prompt": self.prompt_version,
                "schema": self.schema_version,
                "provider": self.provider,
                "model_name": self.model_name,
                "model_revision": self.model_revision,
                "reasoning": self.reasoning,
                "options": self.generation_options,
            },
        )
        if self.request_id is not None and self.request_id != expected:
            raise ValueError("decomposition request identity mismatch")
        object.__setattr__(self, "request_id", expected)
        return self


class SubquestionIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    subquestion_id: NonEmpty
    ordinal: StrictInt = Field(ge=1)


class EvidenceRequirementReference(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    requirement_id: NonEmpty


class Dependency(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    prerequisite_subquestion_id: NonEmpty
    purpose: NonEmpty


class IntermediateBindingSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    binding_name: NonEmpty
    source_subquestion_id: NonEmpty
    extraction_instruction: NonEmpty
    placeholder: NonEmpty

    @model_validator(mode="after")
    def placeholder_is_named(self):
        if re.fullmatch(r"\{[A-Za-z_][A-Za-z0-9_]*\}", self.placeholder) is None:
            raise ValueError("placeholder must use {identifier} syntax")
        if self.placeholder != "{" + self.binding_name + "}":
            raise ValueError("placeholder must exactly match {binding_name}")
        return self


class Subquestion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    identity: SubquestionIdentity
    query_template: NonEmpty
    purpose: NonEmpty
    evidence_requirements: tuple[EvidenceRequirementReference, ...] = ()
    dependencies: tuple[Dependency, ...] = ()
    bindings: tuple[IntermediateBindingSpec, ...] = ()

    @model_validator(mode="after")
    def unique_refs(self):
        req = [x.requirement_id for x in self.evidence_requirements]
        dep = [x.prerequisite_subquestion_id for x in self.dependencies]
        names = [x.binding_name for x in self.bindings]
        if (
            len(req) != len(set(req))
            or len(dep) != len(set(dep))
            or len(names) != len(set(names))
        ):
            raise ValueError("subquestion references and binding names must be unique")
        return self


class DecompositionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    decomposition_needed: bool
    subquestions: tuple[Subquestion, ...] = Field(max_length=MAX_SUBQUESTIONS)
    evidence_requirements: tuple[EvidenceRequirement, ...] = ()
    rationale: NonEmpty
    unresolved_ambiguity: tuple[NonEmpty, ...] = ()
    identity_version: Literal["decomposition_plan_v1", "decomposition_plan_v2"] = (
        "decomposition_plan_v1"
    )
    original_query_id: str | None = None
    original_exact_input_id: str | None = None
    plan_id: str | None = None

    @model_validator(mode="after")
    def graph(self):
        if self.decomposition_needed and len(self.subquestions) < 2:
            raise ValueError("a decomposed plan requires at least two subquestions")
        if not self.decomposition_needed and len(self.subquestions) > 1:
            raise ValueError("a non-decomposed plan has at most one subquestion")
        ids = [q.identity.subquestion_id for q in self.subquestions]
        if len(ids) != len(set(ids)):
            raise ValueError("subquestion identities must be unique")
        requirements = {r.requirement_id for r in self.evidence_requirements}
        if len(requirements) != len(self.evidence_requirements):
            raise ValueError("evidence requirement identities must be unique")
        by_id = {q.identity.subquestion_id: q for q in self.subquestions}
        for q in self.subquestions:
            for ref in q.evidence_requirements:
                if ref.requirement_id not in requirements:
                    raise ValueError(
                        "subquestion references unknown evidence requirement"
                    )
            for edge in q.dependencies:
                if edge.prerequisite_subquestion_id not in by_id:
                    raise ValueError("dependency references unknown subquestion")
                if edge.prerequisite_subquestion_id == q.identity.subquestion_id:
                    raise ValueError("self dependency is invalid")
            deps = {d.prerequisite_subquestion_id for d in q.dependencies}
            placeholders = set(_IDENTIFIER_PLACEHOLDER.findall(q.query_template))
            binding_names = {binding.binding_name for binding in q.bindings}
            if placeholders != binding_names:
                raise ValueError(
                    "identifier placeholders must exactly match declared bindings"
                )
            for binding in q.bindings:
                if binding.source_subquestion_id not in deps:
                    raise ValueError("binding source must be a declared dependency")
                if binding.source_subquestion_id not in by_id:
                    raise ValueError("binding source references unknown subquestion")
                if binding.placeholder not in q.query_template:
                    raise ValueError(
                        "binding placeholder is absent from query template"
                    )
        order = self.topological_order()
        depth: dict[str, int] = {}
        for sid in order:
            depth[sid] = max(
                (
                    depth[d.prerequisite_subquestion_id] + 1
                    for d in by_id[sid].dependencies
                ),
                default=0,
            )
        if max(depth.values(), default=0) > MAX_DEPENDENCY_DEPTH:
            raise ValueError("dependency depth exceeds maximum of three")
        if (
            not self.decomposition_needed
            and self.subquestions
            and self.subquestions[0].dependencies
        ):
            raise ValueError("non-decomposed plan cannot have dependencies")
        if self.identity_version == "decomposition_plan_v1":
            if (
                self.original_query_id is not None
                or self.original_exact_input_id is not None
            ):
                raise ValueError("legacy plan identity cannot include query binding")
            expected = _id(
                "decomposition_plan",
                self.model_dump(
                    mode="json",
                    exclude={
                        "plan_id",
                        "identity_version",
                        "original_query_id",
                        "original_exact_input_id",
                    },
                ),
            )
        else:
            if not self.original_query_id or not self.original_exact_input_id:
                raise ValueError("v2 plan identity requires original query identities")
            expected = _id(
                "decomposition_plan_v2",
                self.model_dump(mode="json", exclude={"plan_id"}),
            )
        if self.plan_id is not None and self.plan_id != expected:
            raise ValueError("decomposition plan identity mismatch")
        object.__setattr__(self, "plan_id", expected)
        return self

    def bind_to_query(self, query: OriginalQuery) -> DecompositionPlan:
        """Return a plan identity bound to normalized and exact query identity."""
        return DecompositionPlan.model_validate(
            self.model_dump(mode="json", exclude={"plan_id"})
            | {
                "identity_version": "decomposition_plan_v2",
                "original_query_id": query.query_id,
                "original_exact_input_id": query.exact_input_id,
            }
        )

    def topological_order(self) -> tuple[str, ...]:
        by_id = {q.identity.subquestion_id: q for q in self.subquestions}
        remaining = set(by_id)
        ordered: list[str] = []
        while remaining:
            ready = [
                q.identity.subquestion_id
                for q in self.subquestions
                if q.identity.subquestion_id in remaining
                and all(
                    d.prerequisite_subquestion_id in ordered for d in q.dependencies
                )
            ]
            if not ready:
                raise ValueError("dependency graph contains a cycle")
            ordered.extend(ready)
            remaining.difference_update(ready)
        return tuple(ordered)


class DecompositionGeneration(BaseModel):
    """Structured model output; factual answers and intermediate values are forbidden."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    decomposition_needed: bool
    subquestions: tuple[Subquestion, ...] = Field(max_length=MAX_SUBQUESTIONS)
    evidence_requirements: tuple[EvidenceRequirement, ...] = ()
    rationale: NonEmpty
    unresolved_ambiguity: tuple[NonEmpty, ...] = ()


class CompactBinding(BaseModel):
    """Minimal model-authored binding edge; placeholder and instructions derive in Python."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    binding_name: NonEmpty
    source_subquestion_id: NonEmpty


class CompactSubquestion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    subquestion_id: NonEmpty
    query_template: NonEmpty
    dependencies: tuple[NonEmpty, ...] = ()
    bindings: tuple[CompactBinding, ...] = ()
    evidence_requirement_ids: tuple[NonEmpty, ...] = ()


class CompactDecompositionGeneration(BaseModel):
    """Generation-only representation that omits deterministic plan metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    decomposition_needed: bool
    subquestions: tuple[CompactSubquestion, ...] = Field(max_length=MAX_SUBQUESTIONS)
    unresolved_ambiguity: tuple[NonEmpty, ...] = ()


def compact_generation_to_plan(
    generation: CompactDecompositionGeneration,
    original_query: OriginalQuery,
    evidence_requirements: tuple[EvidenceRequirement, ...] = (),
) -> DecompositionPlan:
    """Convert compact output into the existing executable and validated plan."""
    available = {item.requirement_id: item for item in evidence_requirements}
    converted: list[Subquestion] = []
    for ordinal, subquestion in enumerate(generation.subquestions, 1):
        unknown = set(subquestion.evidence_requirement_ids) - set(available)
        if unknown:
            raise InvalidDecompositionPlan(
                "compact generation referenced evidence requirements not supplied by the request"
            )
        dependencies = tuple(
            Dependency(
                prerequisite_subquestion_id=source,
                purpose=f"Prerequisite required by subquestion {subquestion.subquestion_id}.",
            )
            for source in subquestion.dependencies
        )
        bindings = tuple(
            IntermediateBindingSpec(
                binding_name=binding.binding_name,
                source_subquestion_id=binding.source_subquestion_id,
                extraction_instruction=(
                    f"Resolve the intermediate value named {binding.binding_name} "
                    f"from evidence retrieved for {binding.source_subquestion_id}."
                ),
                placeholder="{" + binding.binding_name + "}",
            )
            for binding in subquestion.bindings
        )
        converted.append(
            Subquestion(
                identity=SubquestionIdentity(
                    subquestion_id=subquestion.subquestion_id, ordinal=ordinal
                ),
                query_template=subquestion.query_template,
                purpose="Retrieve evidence for this compactly generated subquestion.",
                evidence_requirements=tuple(
                    EvidenceRequirementReference(requirement_id=requirement_id)
                    for requirement_id in subquestion.evidence_requirement_ids
                ),
                dependencies=dependencies,
                bindings=bindings,
            )
        )
    if not generation.decomposition_needed:
        if len(converted) > 1:
            raise InvalidDecompositionPlan(
                "compact non-decomposed output has multiple subquestions"
            )
        requirement_ids = (
            tuple(ref.requirement_id for ref in converted[0].evidence_requirements)
            if converted
            else tuple(available)
        )
        converted = [
            Subquestion(
                identity=SubquestionIdentity(subquestion_id="original", ordinal=1),
                query_template=original_query.text,
                purpose="Retrieve evidence for the original question without decomposition.",
                evidence_requirements=tuple(
                    EvidenceRequirementReference(requirement_id=item)
                    for item in requirement_ids
                ),
            )
        ]
    return DecompositionPlan(
        decomposition_needed=generation.decomposition_needed,
        subquestions=tuple(converted),
        evidence_requirements=tuple(evidence_requirements),
        rationale="Validated plan derived from compact decomposition generation.",
        unresolved_ambiguity=generation.unresolved_ambiguity,
    ).bind_to_query(original_query)


COMPACT_DECOMPOSITION_PROMPT = """Decide whether this question needs distinct evidence searches. Return a compact plan. Use short unique subquestion IDs, concise query templates, dependency IDs, binding names and their source IDs, and only the supplied evidence requirement IDs. Do not answer the question or invent requirement IDs, entities, values, sources, or factual conclusions. Preserve explicit numbers, dates, comparisons, negation and exclusions. Record unresolved ambiguity briefly. If decomposition is unnecessary, return no subquestions. Return only the requested JSON schema.
<question>{question}</question>
<provided_requirement_ids>{requirement_ids}</provided_requirement_ids>"""


def create_compact_decomposition_chain(
    model: BaseChatModel, *, max_output_tokens: int = 768
) -> Runnable:
    if not 16 <= max_output_tokens <= 2048:
        raise ValueError("max_output_tokens must be between 16 and 2048")
    configured = _model_with_output_limit(model, max_output_tokens)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", COMPACT_DECOMPOSITION_PROMPT),
            ("human", "Return the compact plan."),
        ]
    )
    return prompt | configured.with_structured_output(
        CompactDecompositionGeneration, method="json_schema", include_raw=True
    )


DECOMPOSITION_PROMPT = """Decide whether the question needs distinct evidence searches. Same-intent reformulations are not subquestions. If simple, set decomposition_needed false and return zero subquestions. Otherwise return two to four concise subquestions, evidence requirements, and explicit prerequisite bindings. Do not answer the question, state factual results, fill intermediate values, or invent entities. Every requirement marked inferred must remain explicitly inferred. Preserve numeric, temporal, comparison, negation, and exclusion constraints. Record unresolved ambiguity. Return only the requested schema.
<question>{question}</question>
<context>{context}</context>
<provided_requirements>{requirements}</provided_requirements>
<advisory_analysis>{analysis}</advisory_analysis>"""


def create_decomposition_chain(
    model: BaseChatModel, *, max_output_tokens: int = 768
) -> Runnable:
    if not 16 <= max_output_tokens <= 2048:
        raise ValueError("max_output_tokens must be between 16 and 2048")
    configured = _model_with_output_limit(model, max_output_tokens)
    prompt = ChatPromptTemplate.from_messages(
        [("system", DECOMPOSITION_PROMPT), ("human", "Decompose only when needed.")]
    )
    return prompt | configured.with_structured_output(
        DecompositionGeneration, method="json_schema", include_raw=True
    )


class DecompositionFailure(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    category: Literal[
        "model_invocation",
        "model_parse",
        "invalid_plan",
        "retrieval",
        "resolution",
        "budget",
        "incompatible_state",
    ]
    message: NonEmpty
    subquestion_id: str | None = None


class DecompositionGenerationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    request: DecompositionRequest
    plan: DecompositionPlan | None
    status: Literal["succeeded", "failed"]
    failure: DecompositionFailure | None = None
    elapsed_seconds: FiniteFloat = Field(ge=0)
    raw_output: str | None = None
    response_metadata: dict[str, object] = Field(default_factory=dict)
    model_rationale: str | None = None
    input_tokens: StrictInt | None = Field(default=None, ge=0)
    output_tokens: StrictInt | None = Field(default=None, ge=0)
    model_call_count: StrictInt = Field(default=1, ge=0, le=1)


def generate_decomposition(
    request: DecompositionRequest, chain: Runnable
) -> DecompositionGenerationResult:
    started = time.perf_counter()
    raw_text: str | None = None
    metadata: dict[str, object] = {}
    usage: dict[str, object] = {}
    output: object | None = None
    try:
        output = chain.invoke(
            {
                "question": request.original_query.text,
                "context": request.original_query.conversational_context or "",
                "requirements": json.dumps(
                    [
                        r.model_dump(mode="json")
                        for r in (
                            request.evidence_requirements
                            or (
                                request.analysis.interpretation.evidence_requirements
                                if request.analysis and request.analysis.interpretation
                                else ()
                            )
                        )
                    ]
                ),
                "analysis": request.analysis.model_dump_json()
                if request.analysis
                else "not supplied",
            }
        )
        raw_message = output.get("raw") if isinstance(output, dict) else None
        raw_content = getattr(raw_message, "content", None)
        if isinstance(raw_content, str):
            raw_text = raw_content
        elif raw_content is not None:
            raw_text = json.dumps(raw_content, ensure_ascii=False, default=str)
        usage = getattr(raw_message, "usage_metadata", None) or {}
        metadata = {
            "response_metadata": getattr(raw_message, "response_metadata", {}) or {},
            "usage_metadata": usage,
        }
        if not isinstance(output, dict):
            raise TypeError("structured decomposition chain returned a non-object")
        if output.get("parsed") is None or output.get("parsing_error") is not None:
            parsing_error = output.get("parsing_error")
            detail = (
                f"{type(parsing_error).__name__}: {parsing_error}"
                if parsing_error
                else "parsed output is empty"
            )
            raise ValueError(
                f"structured decomposition output was not parsed: {detail}"
            )
        parsed = output["parsed"]
        generation = (
            parsed
            if isinstance(parsed, DecompositionGeneration)
            else DecompositionGeneration.model_validate(parsed)
        )
        inherited_requirements = request.evidence_requirements
        if (
            not inherited_requirements
            and request.analysis
            and request.analysis.interpretation
        ):
            inherited_requirements = (
                request.analysis.interpretation.evidence_requirements
            )
        requirement_by_id = {
            requirement.requirement_id: requirement
            for requirement in (
                *inherited_requirements,
                *generation.evidence_requirements,
            )
        }
        requirements = tuple(requirement_by_id.values())
        subquestions = generation.subquestions
        if not generation.decomposition_needed and len(subquestions) > 1:
            raise InvalidDecompositionPlan(
                "model marked decomposition unnecessary but supplied multiple subquestions"
            )
        if not generation.decomposition_needed:
            generated_refs = (
                subquestions[0].evidence_requirements
                if subquestions
                else tuple(
                    EvidenceRequirementReference(requirement_id=r.requirement_id or "")
                    for r in requirements
                )
            )
            subquestions = (
                Subquestion(
                    identity=SubquestionIdentity(subquestion_id="original", ordinal=1),
                    query_template=request.original_query.text,
                    purpose="Retrieve evidence for the original question without decomposition.",
                    evidence_requirements=generated_refs,
                ),
            )
        plan = DecompositionPlan(
            decomposition_needed=generation.decomposition_needed,
            subquestions=subquestions,
            evidence_requirements=requirements,
            # Keep model-authored rationale separate: it can contain an answer
            # despite the prompt prohibition, so it is never used as a plan step.
            rationale=(
                "The generated plan represents distinct evidence needs."
                if generation.decomposition_needed
                else "The original question is represented as one retrieval step."
            ),
            unresolved_ambiguity=generation.unresolved_ambiguity,
        ).bind_to_query(request.original_query)
        return DecompositionGenerationResult(
            request=request,
            plan=plan,
            status="succeeded",
            elapsed_seconds=time.perf_counter() - started,
            raw_output=raw_text,
            response_metadata=metadata,
            model_rationale=generation.rationale,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
        )
    except Exception as exc:  # noqa: BLE001 - preserve provider and parser failures
        category = (
            "invalid_plan"
            if isinstance(exc, (ValidationError, InvalidDecompositionPlan))
            else "model_parse"
            if isinstance(output, dict)
            else "model_invocation"
        )
        return DecompositionGenerationResult(
            request=request,
            plan=None,
            status="failed",
            failure=DecompositionFailure(
                category=category, message=f"{type(exc).__name__}: {exc}"
            ),
            elapsed_seconds=time.perf_counter() - started,
            raw_output=raw_text,
            response_metadata=metadata,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
        )


class IntermediateBinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    binding_name: NonEmpty
    value: NonEmpty
    source_subquestion_id: NonEmpty
    supporting_candidate_ids: tuple[NonEmpty, ...] = Field(min_length=1)
    provenance_identity: NonEmpty


class IntermediateResolution(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    status: Literal[
        "resolved",
        "multiple_plausible",
        "insufficient_evidence",
        "conflicting_evidence",
        "failed",
    ]
    value: NonEmpty | None = None
    supporting_candidate_ids: tuple[NonEmpty, ...] = ()
    message: str | None = None
    elapsed_seconds: FiniteFloat | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def shape(self):
        if self.status == "resolved" and (
            self.value is None or not self.supporting_candidate_ids
        ):
            raise ValueError(
                "resolved values require a value and supporting candidates"
            )
        if self.status != "resolved" and self.value is not None:
            raise ValueError("unresolved outcomes cannot contain a binding value")
        return self


class IntermediateResolver(Protocol):
    def resolve(
        self, spec: IntermediateBindingSpec, result: MultiQueryRetrievalResult
    ) -> IntermediateResolution: ...


class SubquestionProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    subquestion_id: NonEmpty
    requirement_ids: tuple[NonEmpty, ...]
    original_template: NonEmpty
    resolved_query: NonEmpty | None = None
    resolved_query_identity: str | None = None
    bindings: tuple[IntermediateBinding, ...] = ()
    retrieval_request_id: str | None = None
    retrieval_result_id: str | None = None
    candidate_identities: tuple[NonEmpty, ...] = ()
    canonical_state_identity: str | None = None


class SubquestionExecutionOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    subquestion_id: NonEmpty
    status: Literal[
        "succeeded",
        "partial",
        "empty",
        "unresolved",
        "ambiguous",
        "failed",
        "skipped",
        "budget_exhausted",
    ]
    provenance: SubquestionProvenance
    retrieval: MultiQueryRetrievalResult | None = None
    resolution_statuses: tuple[str, ...] = ()
    failure: DecompositionFailure | None = None
    elapsed_seconds: FiniteFloat = Field(ge=0)
    planned_budget: StrictInt = Field(ge=0)
    allocated_budget: StrictInt = Field(ge=0)
    consumed_budget: StrictInt = Field(ge=0)
    unused_budget: StrictInt = Field(ge=0)
    returned_candidate_count: StrictInt = Field(ge=0)
    unique_candidate_count: StrictInt = Field(ge=0)
    intermediate_resolution_call_count: StrictInt = Field(default=0, ge=0)
    intermediate_resolution_seconds: FiniteFloat | None = Field(default=None, ge=0)


class DecompositionExecutionResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    plan: DecompositionPlan
    status: Literal["completed", "incomplete", "failed"]
    failure: DecompositionFailure | None = None
    outcomes: tuple[SubquestionExecutionOutcome, ...]
    requirement_assignments: dict[str, tuple[str, ...]]
    requirement_candidate_identities: dict[str, tuple[str, ...]]
    unresolved_requirement_ids: tuple[str, ...]
    global_candidate_identities: tuple[str, ...]
    canonical_state_identity: str | None = None
    retrieval_operation_count: StrictInt | None = Field(default=None, ge=0)
    retrieval_operation_charge: StrictInt = Field(ge=0)
    total_allocated_budget: StrictInt = Field(ge=0)
    total_consumed_budget: StrictInt = Field(ge=0)
    total_unused_budget: StrictInt = Field(ge=0)
    total_retrieval_seconds: FiniteFloat = Field(ge=0)
    intermediate_resolution_call_count: StrictInt = Field(ge=0)
    intermediate_resolution_seconds: FiniteFloat | None = Field(default=None, ge=0)
    total_elapsed_seconds: FiniteFloat = Field(ge=0)
    result_id: str


RequestFactory = Callable[[Subquestion, str, int], MultiQueryRetrievalRequest]


def execute_decomposition(
    plan: DecompositionPlan,
    retriever: MultiQueryRetriever,
    request_factory: RequestFactory,
    resolver: IntermediateResolver,
    *,
    original_query: OriginalQuery | None = None,
    limits: DecompositionLimits | None = None,
    candidate_budget_mode: Literal[
        "fixed_per_subquestion", "equal_total"
    ] = "equal_total",
    fixed_depth: int = 5,
    total_candidate_budget: int = 20,
) -> DecompositionExecutionResult:
    started = time.perf_counter()
    if plan.identity_version == "decomposition_plan_v2":
        if original_query is None:
            raise ValueError(
                "query-bound decomposition execution requires original_query"
            )
        if (
            plan.original_query_id != original_query.query_id
            or plan.original_exact_input_id != original_query.exact_input_id
        ):
            raise ValueError("decomposition plan is bound to a different exact query")
    elif original_query is not None:
        raise ValueError("legacy unbound decomposition plan cannot be query-verified")
    limits = limits or DecompositionLimits()
    if len(plan.subquestions) > limits.maximum_subquestions:
        raise ValueError("plan exceeds configured subquestion limit")
    order = plan.topological_order()
    if not order:
        raise ValueError("decomposition plan has no retrieval step")
    depth_by_id: dict[str, int] = {}
    by_id = {q.identity.subquestion_id: q for q in plan.subquestions}
    for sid in order:
        depth_by_id[sid] = max(
            (
                depth_by_id[d.prerequisite_subquestion_id] + 1
                for d in by_id[sid].dependencies
            ),
            default=0,
        )
    if max(depth_by_id.values(), default=0) > limits.maximum_dependency_depth:
        raise ValueError("plan exceeds configured dependency depth")
    if len(order) > limits.maximum_retrieval_operations:
        raise ValueError("plan exceeds configured retrieval operation limit")
    if candidate_budget_mode == "fixed_per_subquestion":
        if (
            fixed_depth < 1
            or fixed_depth * len(order) > limits.maximum_total_candidate_budget
        ):
            raise ValueError("fixed candidate budget exceeds configured limits")
        budgets = {sid: fixed_depth for sid in order}
    else:
        if (
            total_candidate_budget < len(order)
            or total_candidate_budget > limits.maximum_total_candidate_budget
        ):
            raise ValueError("equal candidate budget is outside configured limits")
        base, rem = divmod(total_candidate_budget, len(order))
        budgets = {sid: base + int(i < rem) for i, sid in enumerate(order)}
    outcomes: dict[str, SubquestionExecutionOutcome] = {}
    resolved_values: dict[tuple[str, str], IntermediateBinding] = {}
    failed_resolutions: dict[tuple[str, str], IntermediateResolution] = {}
    requirement_to_sq = {r.requirement_id or "": [] for r in plan.evidence_requirements}
    states: set[str] = set()
    for sid in order:
        q = by_id[sid]
        for ref in q.evidence_requirements:
            requirement_to_sq.setdefault(ref.requirement_id, []).append(sid)
        prereq_bad = any(
            outcomes[d.prerequisite_subquestion_id].status not in {"succeeded", "empty"}
            for d in q.dependencies
        )
        if prereq_bad:
            outcomes[sid] = SubquestionExecutionOutcome(
                subquestion_id=sid,
                status="skipped",
                provenance=SubquestionProvenance(
                    subquestion_id=sid,
                    requirement_ids=tuple(
                        r.requirement_id for r in q.evidence_requirements
                    ),
                    original_template=q.query_template,
                ),
                elapsed_seconds=0,
                planned_budget=budgets[sid],
                allocated_budget=budgets[sid],
                consumed_budget=0,
                unused_budget=budgets[sid],
                returned_candidate_count=0,
                unique_candidate_count=0,
                failure=DecompositionFailure(
                    category="resolution",
                    message="A required prerequisite did not resolve.",
                ),
            )
            continue
        bindings: list[IntermediateBinding] = []
        query = q.query_template
        unresolved_binding: IntermediateResolution | None = None
        for spec in q.bindings:
            binding = resolved_values.get((sid, spec.binding_name))
            if binding is None:
                unresolved_binding = failed_resolutions.get((sid, spec.binding_name))
                query = ""
                break
            if len(binding.value) > limits.maximum_binding_characters:
                query = ""
                break
            query = query.replace(spec.placeholder, binding.value)
            bindings.append(binding)
        if query and _IDENTIFIER_PLACEHOLDER.search(query):
            query = ""
        if not query:
            outcomes[sid] = SubquestionExecutionOutcome(
                subquestion_id=sid,
                status=(
                    "ambiguous"
                    if unresolved_binding
                    and unresolved_binding.status
                    in {"multiple_plausible", "conflicting_evidence"}
                    else "skipped"
                ),
                provenance=SubquestionProvenance(
                    subquestion_id=sid,
                    requirement_ids=tuple(
                        r.requirement_id for r in q.evidence_requirements
                    ),
                    original_template=q.query_template,
                ),
                elapsed_seconds=0,
                planned_budget=budgets[sid],
                allocated_budget=budgets[sid],
                consumed_budget=0,
                unused_budget=budgets[sid],
                returned_candidate_count=0,
                unique_candidate_count=0,
                failure=DecompositionFailure(
                    category="resolution",
                    message=(
                        unresolved_binding.message
                        if unresolved_binding and unresolved_binding.message
                        else "Required intermediate binding is unavailable or too long."
                    ),
                ),
                resolution_statuses=(unresolved_binding.status,)
                if unresolved_binding
                else (),
            )
            continue
        t0 = time.perf_counter()
        try:
            request = request_factory(q, query, budgets[sid])
            if request.original_query.text != query:
                raise ValueError("request factory changed resolved query text")
            participant_count = len(request.participating_queries())
            backend_calls_per_stream = 2 if request.backend == "hybrid" else 1
            embedding_calls_per_stream = int(request.backend in {"dense", "hybrid"})
            stream_depths = request.allocated_depths_for_count(participant_count)
            request_depth = sum(stream_depths) * backend_calls_per_stream
            prior_operations = sum(
                multi_query_backend_operation_charge(outcome.retrieval)
                for outcome in outcomes.values()
                if outcome.retrieval is not None
            )
            if (
                prior_operations + participant_count * backend_calls_per_stream
                > limits.maximum_retrieval_operations
            ):
                raise DecompositionBudgetExceeded(
                    "multi-query request exceeds total retrieval operation limit"
                )
            prior_embedding_values = tuple(
                outcome.retrieval.diagnostics.embedding_call_count
                for outcome in outcomes.values()
                if outcome.retrieval is not None
            )
            if embedding_calls_per_stream and any(
                value is None for value in prior_embedding_values
            ):
                raise DecompositionBudgetExceeded(
                    "prior embedding consumption is unavailable"
                )
            prior_embeddings = sum(value or 0 for value in prior_embedding_values)
            if (
                prior_embeddings + participant_count * embedding_calls_per_stream
                > limits.maximum_embedding_operations
            ):
                raise DecompositionBudgetExceeded(
                    "multi-query request exceeds total embedding operation limit"
                )
            if request_depth > budgets[sid]:
                raise DecompositionBudgetExceeded(
                    "request candidate allocation exceeds subquestion budget"
                )
            retrieval = retriever.retrieve(request)
        except Exception as exc:  # noqa: BLE001 - retrieval adapters expose provider-specific errors
            budget_exhausted = isinstance(exc, DecompositionBudgetExceeded)
            outcomes[sid] = SubquestionExecutionOutcome(
                subquestion_id=sid,
                status="budget_exhausted" if budget_exhausted else "failed",
                provenance=SubquestionProvenance(
                    subquestion_id=sid,
                    requirement_ids=tuple(
                        r.requirement_id for r in q.evidence_requirements
                    ),
                    original_template=q.query_template,
                    resolved_query=query,
                ),
                failure=DecompositionFailure(
                    category="budget" if budget_exhausted else "retrieval",
                    message=f"{type(exc).__name__}: {exc}",
                    subquestion_id=sid,
                ),
                elapsed_seconds=time.perf_counter() - t0,
                planned_budget=budgets[sid],
                allocated_budget=budgets[sid],
                consumed_budget=0,
                unused_budget=budgets[sid],
                returned_candidate_count=0,
                unique_candidate_count=0,
            )
            continue
        if retrieval.status == "failed":
            outcomes[sid] = SubquestionExecutionOutcome(
                subquestion_id=sid,
                status="failed",
                provenance=SubquestionProvenance(
                    subquestion_id=sid,
                    requirement_ids=tuple(
                        r.requirement_id for r in q.evidence_requirements
                    ),
                    original_template=q.query_template,
                    resolved_query=query,
                    retrieval_request_id=request.request_id,
                    retrieval_result_id=retrieval.result_identity,
                ),
                retrieval=retrieval,
                failure=DecompositionFailure(
                    category="retrieval",
                    message="Multi-query retrieval failed.",
                    subquestion_id=sid,
                ),
                elapsed_seconds=time.perf_counter() - t0,
                planned_budget=budgets[sid],
                allocated_budget=budgets[sid],
                consumed_budget=retrieval.diagnostics.effective_allocated_candidate_budget,
                unused_budget=max(
                    0,
                    budgets[sid]
                    - retrieval.diagnostics.effective_allocated_candidate_budget,
                ),
                returned_candidate_count=retrieval.diagnostics.returned_candidate_occurrences,
                unique_candidate_count=retrieval.diagnostics.unique_canonical_candidate_count,
            )
            continue
        states.add(retrieval.canonical_state_identity or "")
        resolution_calls = 0
        resolution_seconds = 0.0
        status: Literal[
            "succeeded",
            "partial",
            "empty",
            "unresolved",
            "ambiguous",
            "failed",
            "skipped",
            "budget_exhausted",
        ] = (
            "partial"
            if retrieval.status == "partial"
            else "succeeded"
            if retrieval.candidates
            else "empty"
        )
        for child in plan.subquestions:
            for spec in child.bindings:
                if spec.source_subquestion_id != sid:
                    continue
                resolution_started = time.perf_counter()
                try:
                    resolution = resolver.resolve(spec, retrieval)
                except Exception as exc:  # noqa: BLE001 - resolver provider errors are persisted as structured outcomes
                    resolution = IntermediateResolution(
                        status="failed",
                        message=f"{type(exc).__name__}: {exc}",
                    )
                resolution_calls += 1
                resolution_seconds += time.perf_counter() - resolution_started
                valid_ids = {c.identity for c in retrieval.candidates}
                if any(
                    ref not in valid_ids for ref in resolution.supporting_candidate_ids
                ):
                    resolution = IntermediateResolution(
                        status="failed",
                        message="Resolver cited a candidate outside supplied retrieval results.",
                    )
                if resolution.status == "resolved" and resolution.value is not None:
                    provenance_id = _id(
                        "binding",
                        {
                            "source": sid,
                            "value": resolution.value,
                            "refs": resolution.supporting_candidate_ids,
                            "retrieval": retrieval.result_identity,
                        },
                    )
                    resolved_values[
                        (child.identity.subquestion_id, spec.binding_name)
                    ] = IntermediateBinding(
                        binding_name=spec.binding_name,
                        value=resolution.value,
                        source_subquestion_id=sid,
                        supporting_candidate_ids=resolution.supporting_candidate_ids,
                        provenance_identity=provenance_id,
                    )
                else:
                    failed_resolutions[
                        (child.identity.subquestion_id, spec.binding_name)
                    ] = resolution
        prov = SubquestionProvenance(
            subquestion_id=sid,
            requirement_ids=tuple(r.requirement_id for r in q.evidence_requirements),
            original_template=q.query_template,
            resolved_query=query,
            resolved_query_identity=_id(
                "resolved_query",
                {
                    "text": query,
                    "bindings": [b.model_dump(mode="json") for b in bindings],
                },
            ),
            bindings=tuple(bindings),
            retrieval_request_id=request.request_id,
            retrieval_result_id=retrieval.result_identity,
            candidate_identities=tuple(c.identity for c in retrieval.candidates),
            canonical_state_identity=retrieval.canonical_state_identity,
        )
        outcomes[sid] = SubquestionExecutionOutcome(
            subquestion_id=sid,
            status=status,
            provenance=prov,
            retrieval=retrieval,
            resolution_statuses=(),
            elapsed_seconds=time.perf_counter() - t0,
            planned_budget=budgets[sid],
            allocated_budget=budgets[sid],
            consumed_budget=(
                retrieval.diagnostics.effective_allocated_candidate_budget
                * (2 if request.backend == "hybrid" else 1)
            ),
            unused_budget=max(
                0,
                budgets[sid]
                - retrieval.diagnostics.effective_allocated_candidate_budget,
            ),
            returned_candidate_count=retrieval.diagnostics.returned_candidate_occurrences,
            unique_candidate_count=retrieval.diagnostics.unique_canonical_candidate_count,
            intermediate_resolution_call_count=resolution_calls,
            intermediate_resolution_seconds=resolution_seconds
            if resolution_calls
            else None,
        )
    ordered_outcomes = tuple(outcomes[sid] for sid in order)
    incompatible_state = len(states) > 1 or "" in states
    global_ids = tuple(
        dict.fromkeys(
            identity
            for out in ordered_outcomes
            if out.retrieval
            for c in out.retrieval.candidates
            for identity in (c.identity,)
        )
    )
    unresolved = tuple(
        rid
        for rid, assigned in requirement_to_sq.items()
        if not assigned
        or not any(outcomes[sid].status == "succeeded" for sid in assigned)
    )
    requirement_candidates = {
        rid: tuple(
            dict.fromkeys(
                candidate
                for sid in assigned
                if outcomes[sid].retrieval is not None
                for candidate in outcomes[sid].provenance.candidate_identities
            )
        )
        for rid, assigned in requirement_to_sq.items()
    }
    complete = (
        all(o.status in {"succeeded", "empty"} for o in ordered_outcomes)
        and not unresolved
        and not incompatible_state
    )
    result_data = {
        "plan_id": plan.plan_id,
        "outcomes": [o.model_dump(mode="json") for o in ordered_outcomes],
        "unresolved": unresolved,
        "states": sorted(states),
    }
    return DecompositionExecutionResult(
        plan=plan,
        status="failed"
        if incompatible_state
        else "completed"
        if complete
        else "incomplete",
        failure=(
            DecompositionFailure(
                category="incompatible_state",
                message="Subquestion retrievals observed incompatible canonical states.",
            )
            if incompatible_state
            else None
        ),
        outcomes=ordered_outcomes,
        requirement_assignments={k: tuple(v) for k, v in requirement_to_sq.items()},
        requirement_candidate_identities=requirement_candidates,
        unresolved_requirement_ids=unresolved,
        global_candidate_identities=() if incompatible_state else global_ids,
        canonical_state_identity=next(iter(states)) if len(states) == 1 else None,
        retrieval_operation_count=(
            None
            if any(
                multi_query_observed_backend_operation_count(o.retrieval) is None
                for o in ordered_outcomes
                if o.retrieval is not None
            )
            else sum(
                multi_query_observed_backend_operation_count(o.retrieval) or 0
                for o in ordered_outcomes
                if o.retrieval is not None
            )
        ),
        retrieval_operation_charge=sum(
            multi_query_backend_operation_charge(o.retrieval)
            for o in ordered_outcomes
            if o.retrieval is not None
        ),
        total_allocated_budget=sum(o.allocated_budget for o in ordered_outcomes),
        total_consumed_budget=sum(o.consumed_budget for o in ordered_outcomes),
        total_unused_budget=sum(o.unused_budget for o in ordered_outcomes),
        total_retrieval_seconds=sum(
            outcome.retrieval.timings.retrieval_wall_seconds
            for outcome in ordered_outcomes
            if outcome.retrieval is not None
        ),
        intermediate_resolution_call_count=sum(
            outcome.intermediate_resolution_call_count for outcome in ordered_outcomes
        ),
        intermediate_resolution_seconds=(
            sum(
                outcome.intermediate_resolution_seconds or 0.0
                for outcome in ordered_outcomes
            )
            if any(
                outcome.intermediate_resolution_call_count
                for outcome in ordered_outcomes
            )
            else None
        ),
        total_elapsed_seconds=time.perf_counter() - started,
        result_id=_id("decomposition_result", result_data),
    )
