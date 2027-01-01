"""Small post-execution diagnostics for authored decomposition cases."""

from __future__ import annotations

from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from aion.retrieval.decomposition import DecompositionExecutionResult, DecompositionPlan


class DecompositionEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    structurally_valid: bool
    decomposition_needed: bool
    expected_decomposition_needed: bool | None = None
    assigned_requirement_count: StrictInt = Field(ge=0)
    unresolved_requirement_count: StrictInt = Field(ge=0)
    dependency_count: StrictInt = Field(ge=0)
    successful_dependency_count: StrictInt = Field(ge=0)
    recovered_candidate_count: StrictInt = Field(ge=0)
    unique_candidate_union_count: StrictInt = Field(ge=0)
    allocated_candidate_budget: StrictInt = Field(ge=0)
    consumed_candidate_budget: StrictInt = Field(ge=0)
    budget_utilization: float | None = Field(default=None, ge=0, le=1)
    model_calls: StrictInt | None = Field(default=None, ge=0)
    model_tokens: StrictInt | None = Field(default=None, ge=0)


def evaluate_decomposition(
    plan: DecompositionPlan,
    execution: DecompositionExecutionResult | None = None,
    *,
    expected_decomposition_needed: bool | None = None,
    required_candidate_ids: Iterable[str] = (),
    model_calls: int | None = None,
    model_tokens: int | None = None,
) -> DecompositionEvaluation:
    """Score structural/retrieval observations; semantic usefulness stays human reviewed."""
    order = plan.topological_order()
    dependencies = sum(len(q.dependencies) for q in plan.subquestions)
    successful_dependencies = 0
    recovered: set[str] = set()
    if execution is not None:
        by_id = {o.subquestion_id: o for o in execution.outcomes}
        successful_dependencies = sum(
            by_id[d.prerequisite_subquestion_id].status in {"succeeded", "empty"}
            and by_id[q.identity.subquestion_id].status in {"succeeded", "empty"}
            for q in plan.subquestions
            for d in q.dependencies
        )
        recovered = set(execution.global_candidate_identities) & set(
            required_candidate_ids
        )
    allocated = execution.total_allocated_budget if execution else 0
    consumed = execution.total_consumed_budget if execution else 0
    return DecompositionEvaluation(
        structurally_valid=len(order) == len(plan.subquestions),
        decomposition_needed=plan.decomposition_needed,
        expected_decomposition_needed=expected_decomposition_needed,
        assigned_requirement_count=sum(
            len(q.evidence_requirements) for q in plan.subquestions
        ),
        unresolved_requirement_count=len(execution.unresolved_requirement_ids)
        if execution
        else 0,
        dependency_count=dependencies,
        successful_dependency_count=successful_dependencies,
        recovered_candidate_count=len(recovered),
        unique_candidate_union_count=len(execution.global_candidate_identities)
        if execution
        else 0,
        allocated_candidate_budget=allocated,
        consumed_candidate_budget=consumed,
        budget_utilization=consumed / allocated if allocated else None,
        model_calls=model_calls,
        model_tokens=model_tokens,
    )
