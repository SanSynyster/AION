"""Capability-aware structured compilation into canonical executable plans."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from time import perf_counter
from typing import Annotated, Literal

from langchain_core.exceptions import LangChainException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from aion.graphs import extract_usage
from aion.research_plans import (
    Action,
    ExecutableResearchPlan,
    ExecutableStep,
    OutputReference,
    action_input_model,
    action_primary_output,
    supported_action_contracts,
)
from aion.retrieval.documents import SourceReference
from aion.schemas import QuestionAnalysis, ResearchPlan

NonEmpty = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
]

PLAN_COMPILATION_POLICY = """Compile the supplied research objective into a plan using only listed actions.

Return a canonical executable plan when at least one meaningful supported action can be
performed. Keep unsupported objectives and unresolved requirements explicit. Do not invent
source, section, or evidence identifiers. Use dependency output references for values that
will only exist at runtime. Use explicit_id only for supplied known source IDs. Use first_result
only as deterministic ordering, never as relevance or quality ranking. Use unresolved when
selection requires judgment not represented by an available capability. For PDF reading,
include retrieval, section inventory, and a read action; extraction alone is not reading.

Supported action names and typed inputs:
-- search_general_information / search_scholarly_literature: {{query, limit 1..5}}
-- inspect_source / retrieve_document: {{source_id: literal known ID or OutputReference}}
-- list_source_sections: {{source_id, limit, offset}}
-- read_source_sections: {{source_id, section_ids (1..3 IDs or inventory reference), max_characters 100..6000}}
-- calculate_mean: {{values: numbers and/or numerical_result references}}
-- calculate_percentage_change: {{old_value, new_value: numbers and/or numerical_result references}}
-- calculate_accuracy: {{correct_predictions, total_predictions}}
-- generate_structured_claims: {{research_question, evidence_ids from read-step registered_evidence_ids}}

Each step needs unique step_id, action, concise description, typed inputs, declared dependencies,
expected output_type, and required flag. At most 12 steps. Do not propose arbitrary code,
arbitrary browsing, unsupported analysis, semantic verification, or final synthesis. A parsed
plan is only a proposal; coverage is not semantically verified.
"""


class ObjectiveCoverage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    objective: NonEmpty
    status: Literal["proposed", "partial", "unsupported", "unresolved"]
    step_ids: tuple[NonEmpty, ...] = Field(default_factory=tuple, max_length=12)
    limitation: NonEmpty | None = None


class ExecutablePlanProposal(BaseModel):
    """Model proposal; the embedded canonical plan is still deterministically checked."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    plan: ExecutableResearchPlan | None = None
    coverage: tuple[ObjectiveCoverage, ...] = Field(
        default_factory=tuple, max_length=12
    )
    unsupported_objectives: tuple[NonEmpty, ...] = Field(
        default_factory=tuple, max_length=12
    )
    unresolved_requirements: tuple[NonEmpty, ...] = Field(
        default_factory=tuple, max_length=12
    )
    limitations: tuple[NonEmpty, ...] = Field(default_factory=tuple, max_length=12)
    no_plan_reason: NonEmpty | None = None

    @model_validator(mode="after")
    def plan_outcome_is_coherent(self):
        if self.plan is None and not self.no_plan_reason:
            raise ValueError(
                "no_plan_reason is required when no executable plan is proposed"
            )
        if self.plan is not None and self.no_plan_reason is not None:
            raise ValueError("no_plan_reason is only valid when plan is absent")
        return self


class CompactPlanStep(BaseModel):
    """Shallow model-facing step; action arguments are canonically typed later."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    step_id: NonEmpty
    action: Literal[
        "search_general_information",
        "search_scholarly_literature",
        "inspect_source",
        "retrieve_document",
        "list_source_sections",
        "read_source_sections",
        "calculate_mean",
        "calculate_percentage_change",
        "calculate_accuracy",
        "generate_structured_claims",
    ]
    description: NonEmpty
    args: dict[str, object]
    required: bool = True


class CompactExecutablePlanProposal(BaseModel):
    """Compact JSON proposal. A sole ``$ref`` argument value creates a dependency."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["executable", "partial", "unsupported"]
    objective: NonEmpty | None = None
    steps: tuple[CompactPlanStep, ...] = Field(default_factory=tuple, max_length=12)
    unsupported_objectives: tuple[NonEmpty, ...] = Field(
        default_factory=tuple, max_length=12
    )
    unresolved_requirements: tuple[NonEmpty, ...] = Field(
        default_factory=tuple, max_length=12
    )
    limitations: tuple[NonEmpty, ...] = Field(default_factory=tuple, max_length=12)
    no_plan_reason: NonEmpty | None = None

    @model_validator(mode="after")
    def status_matches_steps(self):
        if self.status == "unsupported" and self.steps:
            raise ValueError("unsupported outcome cannot contain executable steps")
        if self.status != "unsupported" and not self.steps:
            raise ValueError(
                "executable and partial outcomes require at least one step"
            )
        if self.status == "unsupported" and not self.no_plan_reason:
            raise ValueError("unsupported outcome requires no_plan_reason")
        if self.status != "unsupported" and self.no_plan_reason is not None:
            raise ValueError("no_plan_reason is only valid for unsupported outcome")
        if self.status == "partial" and not (
            self.unsupported_objectives
            or self.unresolved_requirements
            or self.limitations
        ):
            raise ValueError("partial outcome must preserve a limitation")
        return self


class PlanCompilationLimits(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_steps: int = Field(default=12, ge=1, le=12)
    max_plan_actions: int = Field(default=12, ge=1, le=12)
    max_document_attempts: int = Field(default=2, ge=0, le=2)


class PlanCompilationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    question: NonEmpty
    classification: QuestionAnalysis
    high_level_plan: ResearchPlan | None = None
    proposal: ExecutablePlanProposal | CompactExecutablePlanProposal | None = None
    validated_plan: ExecutableResearchPlan | None = None
    status: Literal[
        "valid",
        "partial",
        "unsupported",
        "parse_failed",
        "invalid",
        "invocation_failed",
        "missing_visible_output",
        "json_parse_failed",
        "model_schema_invalid",
        "translation_failed",
        "canonical_validation_failed",
    ]
    unsupported_objectives: tuple[NonEmpty, ...] = ()
    unresolved_requirements: tuple[NonEmpty, ...] = ()
    diagnostics: tuple[NonEmpty, ...] = ()
    model_invocations: int = Field(default=0, ge=0, le=1)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    elapsed_ms: float = Field(default=0, ge=0)
    representation: Literal["canonical", "compact"] = "canonical"
    model_visible_output: str | None = Field(default=None, max_length=40000)
    visible_output_truncated: bool = False
    completion_metadata: dict[str, str | int | float | bool | None] = Field(
        default_factory=dict
    )
    parser_error_message: str | None = Field(default=None, max_length=1000)
    prompt_characters: int | None = Field(default=None, ge=0)
    schema_characters: int | None = Field(default=None, ge=0)


def create_plan_compilation_chain(model: BaseChatModel) -> Runnable:
    """Create the model-independent LCEL compiler chain."""
    prompt = ChatPromptTemplate.from_messages(
        [("system", PLAN_COMPILATION_POLICY), ("human", "{context}")]
    )
    structured = model.with_structured_output(
        ExecutablePlanProposal, method="json_schema", include_raw=True
    )
    return prompt | structured


COMPACT_PLAN_COMPILATION_POLICY = """Compile the supplied objective using only the listed action types.
Return the requested structured object and no extra fields. Use `partial` when useful supported
steps cannot cover every requirement and retain every unsupported/unresolved objective. Use
`unsupported` with zero steps if no meaningful supported action exists.

Actions/argument keys: general or scholarly search(query, optional limit 1..5); inspect or
retrieve(source_id); inventory(source_id, optional limit/offset); read(source_id, section_ids,
optional max_characters 100..6000); mean(values); percentage change(old_value,new_value);
accuracy(correct_predictions,total_predictions); claims(research_question,evidence_ids).

An argument reference is exactly {{"$ref":"step_id.first"}}, {{"$ref":"step_id.all"}}, or
{{"$ref":"step_id.unresolved"}}; references create dependencies. `all` is only for evidence IDs.
The canonical source/section/evidence ID may not be invented: source literals must be supplied,
section IDs come from an inventory, and evidence IDs from a read. First means deterministic
provider output order, not scientific ranking. An unresolved choice stays unresolved.
For PDF-page reading, include retrieval, inventory and an actual read step. Do not substitute
an abstract. No arbitrary URLs/code, statistical meta-analysis, semantic verification or final
synthesis. Maximum 12 steps. A structurally valid plan is not proof of objective coverage.
"""


def create_compact_plan_compilation_chain(model: BaseChatModel) -> Runnable:
    """Structured output with a shallow schema translated to canonical types locally."""
    prompt = ChatPromptTemplate.from_messages(
        [("system", COMPACT_PLAN_COMPILATION_POLICY), ("human", "{context}")]
    )
    structured = model.with_structured_output(
        CompactExecutablePlanProposal, method="json_schema", include_raw=True
    )
    return prompt | structured


def compiler_context(
    question: str,
    classification: QuestionAnalysis,
    high_level_plan: ResearchPlan | None,
    known_sources: Sequence[SourceReference],
    limits: PlanCompilationLimits,
    *,
    compact: bool = False,
) -> str:
    """Serialize capability and source context without mutable runtime state."""
    payload = {
        "question": question,
        "classification": classification.model_dump(mode="json"),
        "high_level_plan": high_level_plan.model_dump(mode="json")
        if high_level_plan
        else None,
        "capabilities": (
            {
                action: {
                    "input_keys": list(contract["inputs"]["properties"]),
                    "required": contract["inputs"].get("required", []),
                    "output": contract["primary_output"],
                    "additional_outputs": contract["additional_outputs"],
                }
                for action, contract in supported_action_contracts().items()
            }
            if compact
            else supported_action_contracts()
        ),
        "unsupported_capabilities": [
            "arbitrary_web_browsing",
            "arbitrary_code",
            "statistical_meta_analysis",
            "semantic_verification",
            "final_evidence_backed_synthesis",
        ],
        "known_source_references": [
            item.model_dump(mode="json") for item in known_sources
        ],
        "limits": limits.model_dump(mode="json"),
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _reference_output_type(
    producer_action: Action, consumer_action: Action, field: str
):
    """Infer only the canonical output category permitted for this input position."""
    if consumer_action == "read_source_sections" and field == "section_ids":
        return "section_inventory"
    if consumer_action == "generate_structured_claims" and field == "evidence_ids":
        return "registered_evidence_ids"
    if consumer_action in {"calculate_mean", "calculate_percentage_change"}:
        return "numerical_result"
    return action_primary_output(producer_action)


def _translate_argument(
    value: object,
    *,
    consumer: CompactPlanStep,
    field: str,
    by_id: dict[str, CompactPlanStep],
):
    if isinstance(value, dict):
        if set(value) != {"$ref"} or not isinstance(value["$ref"], str):
            raise ValueError("reference argument must contain only a string $ref")
        pieces = value["$ref"].rsplit(".", 1)
        if len(pieces) != 2 or not all(pieces):
            raise ValueError("reference must use step_id.selection syntax")
        step_id, selected = pieces
        selection_map = {
            "first": "first_result",
            "all": "all",
            "unresolved": "unresolved",
        }
        if selected not in selection_map:
            raise ValueError(f"unsupported reference selection: {selected}")
        producer = by_id.get(step_id)
        if producer is None:
            raise ValueError(f"reference names unknown step {step_id}")
        output_type = _reference_output_type(producer.action, consumer.action, field)
        if selected == "all" and output_type != "registered_evidence_ids":
            raise ValueError(
                "all selection is only supported for registered evidence IDs"
            )
        return OutputReference(
            step_id=step_id, output_type=output_type, selection=selection_map[selected]
        )
    if isinstance(value, list):
        return tuple(
            _translate_argument(item, consumer=consumer, field=field, by_id=by_id)
            for item in value
        )
    return value


def translate_compact_proposal(
    proposal: CompactExecutablePlanProposal,
    *,
    question: str,
    high_level_plan: ResearchPlan | None = None,
    known_sources: Sequence[SourceReference] = (),
    limits: PlanCompilationLimits | None = None,
) -> tuple[ExecutableResearchPlan | None, tuple[str, ...], str]:
    """Translate compact args into typed canonical inputs, then apply strict validation."""
    if proposal.status == "unsupported":
        return None, proposal.limitations + (proposal.no_plan_reason,), "unsupported"
    if len(proposal.steps) > (limits or PlanCompilationLimits()).max_steps:
        return None, ("Plan exceeds configured step limit.",), "translation_failed"
    by_id = {step.step_id: step for step in proposal.steps}
    if len(by_id) != len(proposal.steps):
        return None, ("Duplicate step identifiers.",), "translation_failed"
    translated: list[ExecutableStep] = []
    unresolved: list[str] = list(proposal.unresolved_requirements)
    try:
        for compact_step in proposal.steps:
            values: dict[str, object] = {}
            dependencies: list[str] = []
            for field, value in compact_step.args.items():
                converted = _translate_argument(
                    value, consumer=compact_step, field=field, by_id=by_id
                )
                values[field] = converted
                refs = (
                    (converted,)
                    if isinstance(converted, OutputReference)
                    else converted
                    if isinstance(converted, tuple)
                    else ()
                )
                for ref in refs:
                    if (
                        isinstance(ref, OutputReference)
                        and ref.step_id not in dependencies
                    ):
                        dependencies.append(ref.step_id)
                    if (
                        isinstance(ref, OutputReference)
                        and ref.selection == "unresolved"
                    ):
                        unresolved.append(
                            f"Step {compact_step.step_id} requires unresolved {field} selection from {ref.step_id}."
                        )
            typed_inputs = action_input_model(compact_step.action).model_validate(
                values
            )
            translated.append(
                ExecutableStep(
                    step_id=compact_step.step_id,
                    action=compact_step.action,
                    description=compact_step.description,
                    inputs=typed_inputs,
                    dependencies=tuple(dependencies),
                    expected_output_type=action_primary_output(compact_step.action),
                    required=compact_step.required,
                )
            )
        identity = json.dumps(
            proposal.model_dump(mode="json"),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        plan_hash = hashlib.sha256(f"{question}\0{identity}".encode()).hexdigest()[:16]
        plan = ExecutableResearchPlan(
            plan_id=f"compiled-{plan_hash}",
            objective=proposal.objective or question,
            steps=tuple(translated),
            limitations=proposal.limitations,
            high_level_plan=high_level_plan,
        )
    except (ValueError, ValidationError, KeyError) as exc:
        return None, (f"{type(exc).__name__}: {str(exc)[:400]}",), "translation_failed"
    canonical_proposal = ExecutablePlanProposal(
        plan=plan,
        unsupported_objectives=proposal.unsupported_objectives,
        unresolved_requirements=tuple(unresolved),
        limitations=proposal.limitations,
    )
    validated, diagnostics, status = validate_proposal(
        canonical_proposal,
        question=question,
        known_sources=known_sources,
        limits=limits,
    )
    if status == "invalid":
        return None, diagnostics, "canonical_validation_failed"
    if proposal.status == "partial" or status == "partial":
        return validated, diagnostics + proposal.limitations, "partial"
    return validated, diagnostics, "valid"


def _visible_output(raw: object) -> str | None:
    if not isinstance(raw, AIMessage):
        return None
    content = raw.content
    if isinstance(content, str):
        return content[:40000]
    return (
        json.dumps(content, ensure_ascii=False, default=str)[:40000]
        if content
        else None
    )


def _visible_output_truncated(raw: object) -> bool:
    if not isinstance(raw, AIMessage):
        return False
    content = raw.content
    rendered = (
        content
        if isinstance(content, str)
        else json.dumps(content, ensure_ascii=False, default=str)
        if content
        else ""
    )
    return len(rendered) > 40000


def _safe_completion_metadata(
    raw: object,
) -> dict[str, str | int | float | bool | None]:
    """Retain only non-sensitive generation/runtime counters when present."""
    if not isinstance(raw, AIMessage):
        return {}
    allowed = {
        "model",
        "created_at",
        "done_reason",
        "total_duration",
        "load_duration",
        "prompt_eval_count",
        "prompt_eval_duration",
        "eval_count",
        "eval_duration",
    }
    return {
        key: value
        for key, value in raw.response_metadata.items()
        if key in allowed and (value is None or type(value) in {str, int, float, bool})
    }


def _failure_kind(raw: object, error: object) -> tuple[str, str]:
    visible = _visible_output(raw)
    if not visible or not visible.strip():
        return (
            "missing_visible_output",
            "No visible structured response content was present.",
        )
    try:
        json.loads(visible)
    except json.JSONDecodeError as exc:
        return (
            "json_parse_failed",
            f"Visible output was not complete valid JSON ({exc.msg}, char {exc.pos}).",
        )
    causes = [error]
    seen: set[int] = set()
    while causes:
        item = causes.pop()
        if item is None or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, ValidationError):
            fields = sorted(
                {
                    ".".join(str(part) for part in entry["loc"])
                    for entry in item.errors()
                }
            )
            return (
                "model_schema_invalid",
                "JSON parsed but failed model schema validation at: "
                + ", ".join(fields[:12]),
            )
        causes.extend(
            (getattr(item, "__cause__", None), getattr(item, "__context__", None))
        )
    return "model_schema_invalid", type(
        error
    ).__name__ if error else "Structured output parser returned no parsed object."


def _json_aware_canonical_proposal(
    raw: object,
) -> tuple[ExecutablePlanProposal | None, ValidationError | None]:
    """Validate visible JSON directly so JSON arrays can populate tuple fields.

    LangChain's PydanticOutputParser first decodes JSON to Python containers and
    then calls ``model_validate``. Strict tuple-valued canonical fields reject
    those decoded lists. Pydantic's JSON validation path handles JSON arrays for
    tuple annotations while retaining every canonical constraint.
    """
    visible = _visible_output(raw)
    if visible is None:
        return None, None
    try:
        return ExecutablePlanProposal.model_validate_json(visible), None
    except ValidationError as exc:
        return None, exc


def validate_proposal(
    proposal: ExecutablePlanProposal,
    *,
    question: str,
    known_sources: Sequence[SourceReference] = (),
    limits: PlanCompilationLimits | None = None,
) -> tuple[ExecutableResearchPlan | None, tuple[str, ...], str]:
    """Apply canonical structure and literal-identifier boundary checks."""
    limit = limits or PlanCompilationLimits()
    if proposal.plan is None:
        return None, proposal.limitations, "unsupported"
    plan = proposal.plan
    errors: list[str] = []
    if len(plan.steps) > limit.max_steps:
        errors.append(f"plan exceeds {limit.max_steps} step limit")
    known = {
        f"{source.provider}:{source.provider_source_id}" for source in known_sources
    }
    known.update(source.provider_source_id for source in known_sources)
    for step in plan.steps:
        if step.action in {
            "inspect_source",
            "retrieve_document",
            "list_source_sections",
            "read_source_sections",
        }:
            value = step.inputs.source_id
            if isinstance(value, str) and value not in known:
                errors.append(
                    f"step {step.step_id} contains an unsupplied literal source identifier"
                )
        if step.action == "read_source_sections" and isinstance(
            step.inputs.section_ids, tuple
        ):
            errors.append(
                f"step {step.step_id} contains literal section identifiers; section IDs must come from an inventory"
            )
        if step.action == "generate_structured_claims":
            values = (
                step.inputs.evidence_ids
                if isinstance(step.inputs.evidence_ids, tuple)
                else (step.inputs.evidence_ids,)
            )
            if any(isinstance(value, str) for value in values):
                errors.append(
                    f"step {step.step_id} contains literal evidence identifiers"
                )
    if errors:
        return None, tuple(errors), "invalid"
    if (
        proposal.unsupported_objectives
        or proposal.unresolved_requirements
        or any(item.status != "proposed" for item in proposal.coverage)
    ):
        return plan, proposal.limitations, "partial"
    return plan, proposal.limitations, "valid"


def compile_executable_plan(
    chain: Runnable,
    *,
    question: str,
    classification: QuestionAnalysis,
    high_level_plan: ResearchPlan | None = None,
    known_sources: Sequence[SourceReference] = (),
    limits: PlanCompilationLimits | None = None,
) -> PlanCompilationResult:
    """Invoke once, validate against canonical contracts, preserve failure class."""
    limit = limits or PlanCompilationLimits()
    started = perf_counter()
    context = compiler_context(
        question, classification, high_level_plan, known_sources, limit
    )
    prompt_characters = len(
        ChatPromptTemplate.from_messages(
            [("system", PLAN_COMPILATION_POLICY), ("human", "{context}")]
        )
        .format_prompt(context=context)
        .to_string()
    )
    schema_characters = len(json.dumps(ExecutablePlanProposal.model_json_schema()))
    try:
        response = chain.invoke({"context": context})
    except (LangChainException, ValueError, TimeoutError, ConnectionError) as exc:
        return PlanCompilationResult(
            question=question,
            classification=classification,
            high_level_plan=high_level_plan,
            status="invocation_failed",
            diagnostics=(type(exc).__name__,),
            model_invocations=1 if getattr(exc, "dispatch_admitted", True) else 0,
            elapsed_ms=(perf_counter() - started) * 1000,
            representation="canonical",
            prompt_characters=prompt_characters,
            schema_characters=schema_characters,
        )
    raw = response.get("raw") if isinstance(response, dict) else None
    parsed = response.get("parsed") if isinstance(response, dict) else None
    json_aware_fallback = False
    json_validation_error = None
    if not isinstance(parsed, ExecutablePlanProposal):
        parsed, json_validation_error = _json_aware_canonical_proposal(raw)
        json_aware_fallback = isinstance(parsed, ExecutablePlanProposal)
    in_tokens, out_tokens, _ = (
        extract_usage(raw) if isinstance(raw, AIMessage) else (None, None, False)
    )
    common = {
        "question": question,
        "classification": classification,
        "high_level_plan": high_level_plan,
        "proposal": parsed if isinstance(parsed, ExecutablePlanProposal) else None,
        "model_invocations": 1,
        "input_tokens": in_tokens,
        "output_tokens": out_tokens,
        "elapsed_ms": (perf_counter() - started) * 1000,
        "representation": "canonical",
        "model_visible_output": _visible_output(raw),
        "visible_output_truncated": _visible_output_truncated(raw),
        "completion_metadata": _safe_completion_metadata(raw),
        "prompt_characters": prompt_characters,
        "schema_characters": schema_characters,
    }
    if not isinstance(parsed, ExecutablePlanProposal):
        err = json_validation_error or (
            response.get("parsing_error") if isinstance(response, dict) else None
        )
        status, message = _failure_kind(raw, err)
        return PlanCompilationResult(
            **common,
            status=status,
            diagnostics=(
                type(err).__name__ if err else "structured output was not parsed",
            ),
            parser_error_message=message,
        )
    plan, diagnostics, status = validate_proposal(
        parsed, question=question, known_sources=known_sources, limits=limit
    )
    return PlanCompilationResult(
        **common,
        validated_plan=plan,
        status="canonical_validation_failed" if status == "invalid" else status,
        unsupported_objectives=parsed.unsupported_objectives,
        unresolved_requirements=parsed.unresolved_requirements,
        diagnostics=(
            *diagnostics,
            "Parsed from visible JSON using JSON-aware Pydantic validation.",
        )
        if json_aware_fallback
        else diagnostics,
    )


def compile_compact_executable_plan(
    chain: Runnable,
    *,
    question: str,
    classification: QuestionAnalysis,
    high_level_plan: ResearchPlan | None = None,
    known_sources: Sequence[SourceReference] = (),
    limits: PlanCompilationLimits | None = None,
) -> PlanCompilationResult:
    """Invoke compact schema once, translate deterministically, then validate canonically."""
    limit = limits or PlanCompilationLimits()
    started = perf_counter()
    context = compiler_context(
        question, classification, high_level_plan, known_sources, limit, compact=True
    )
    prompt_characters = len(
        ChatPromptTemplate.from_messages(
            [("system", COMPACT_PLAN_COMPILATION_POLICY), ("human", "{context}")]
        )
        .format_prompt(context=context)
        .to_string()
    )
    schema_characters = len(
        json.dumps(CompactExecutablePlanProposal.model_json_schema())
    )
    try:
        response = chain.invoke({"context": context})
    except (LangChainException, ValueError, TimeoutError, ConnectionError) as exc:
        return PlanCompilationResult(
            question=question,
            classification=classification,
            high_level_plan=high_level_plan,
            status="invocation_failed",
            diagnostics=(type(exc).__name__,),
            parser_error_message=str(exc)[:1000],
            model_invocations=1 if getattr(exc, "dispatch_admitted", True) else 0,
            elapsed_ms=(perf_counter() - started) * 1000,
            representation="compact",
            prompt_characters=prompt_characters,
            schema_characters=schema_characters,
        )
    raw = response.get("raw") if isinstance(response, dict) else None
    parsed = response.get("parsed") if isinstance(response, dict) else None
    err = response.get("parsing_error") if isinstance(response, dict) else None
    in_tokens, out_tokens, _ = (
        extract_usage(raw) if isinstance(raw, AIMessage) else (None, None, False)
    )
    common = {
        "question": question,
        "classification": classification,
        "high_level_plan": high_level_plan,
        "proposal": parsed
        if isinstance(parsed, CompactExecutablePlanProposal)
        else None,
        "model_invocations": 1,
        "input_tokens": in_tokens,
        "output_tokens": out_tokens,
        "elapsed_ms": (perf_counter() - started) * 1000,
        "representation": "compact",
        "model_visible_output": _visible_output(raw),
        "visible_output_truncated": _visible_output_truncated(raw),
        "completion_metadata": _safe_completion_metadata(raw),
        "prompt_characters": prompt_characters,
        "schema_characters": schema_characters,
    }
    if not isinstance(parsed, CompactExecutablePlanProposal):
        status, message = _failure_kind(raw, err)
        return PlanCompilationResult(
            **common,
            status=status,
            diagnostics=(
                type(err).__name__ if err else "structured output was not parsed",
            ),
            parser_error_message=message,
        )
    plan, diagnostics, status = translate_compact_proposal(
        parsed,
        question=question,
        high_level_plan=high_level_plan,
        known_sources=known_sources,
        limits=limit,
    )
    return PlanCompilationResult(
        **common,
        validated_plan=plan,
        status=status,
        unsupported_objectives=parsed.unsupported_objectives,
        unresolved_requirements=parsed.unresolved_requirements,
        diagnostics=diagnostics,
    )
