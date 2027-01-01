"""Small reusable mechanics for the controlled AION chunking experiment."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from itertools import product
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from aion.retrieval.corpus import ChunkingConfig
from aion.retrieval.results import RetrievalResult

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def experimental_chunking_configurations() -> tuple[ChunkingConfig, ...]:
    """Return the fixed balanced 3 strategy x 3 size x 2 overlap matrix."""
    output = []
    for strategy, maximum, overlap_fraction in product(
        (
            "fixed_characters_v1",
            "recursive_characters_v1",
            "structure_aware_v1",
        ),
        (256, 512, 1024),
        (0, 0.25),
    ):
        kwargs = {
            "strategy": strategy,
            "max_characters": maximum,
            "overlap_characters": int(maximum * overlap_fraction),
        }
        if strategy == "recursive_characters_v1":
            kwargs["separator_hierarchy"] = (
                "paragraph",
                "line",
                "sentence",
                "whitespace",
            )
        output.append(ChunkingConfig(**kwargs))
    return tuple(output)


class CharacterBudgetPrefix(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    requested_budget_characters: int = Field(gt=0)
    utilized_characters: int = Field(ge=0)
    selected_candidate_count: int = Field(ge=0)
    ranked_candidate_ids: tuple[NonEmpty, ...]
    budget_utilization: float = Field(ge=0, le=1)
    depth_limited: bool


def select_character_budget_prefix(
    result: RetrievalResult, budget_characters: int
) -> CharacterBudgetPrefix:
    """Select the longest fitting ranked prefix without skipping or truncating.

    If every captured candidate fits and the retrieval result indicates more
    matches existed beyond top-k, remaining budget capacity is depth-limited.
    Otherwise an oversized next candidate ends selection with a known boundary.
    """
    if (
        not isinstance(budget_characters, int)
        or isinstance(budget_characters, bool)
        or budget_characters <= 0
    ):
        raise ValueError("character budget must be a positive integer")
    used = 0
    ids = []
    stopped_on_oversized = False
    for hit in result.hits:
        cost = hit.chunk.end_offset - hit.chunk.start_offset
        if used + cost > budget_characters:
            stopped_on_oversized = True
            break
        used += cost
        ids.append(hit.chunk.chunk_id)
    depth_limited = bool(
        not stopped_on_oversized
        and len(result.hits) == result.request.top_k
        and result.candidate_count > len(result.hits)
        and used < budget_characters
    )
    return CharacterBudgetPrefix(
        requested_budget_characters=budget_characters,
        utilized_characters=used,
        selected_candidate_count=len(ids),
        ranked_candidate_ids=tuple(ids),
        budget_utilization=used / budget_characters,
        depth_limited=depth_limited,
    )


def nondominated_keys(
    rows: Iterable[Mapping[str, object]], *, value_key: str, cost_key: str
) -> tuple[str, ...]:
    """Return rows not dominated when value is maximized and cost minimized.

    Rows need a unique ``key``. Exact ties are retained as nondominated so the
    caller can report equivalent configurations rather than select a winner.
    """
    values = tuple(rows)
    output = []
    for candidate in values:
        value = candidate[value_key]
        cost = candidate[cost_key]
        if value is None or cost is None:
            continue
        dominated = any(
            other is not candidate
            and other[value_key] is not None
            and other[cost_key] is not None
            and other[value_key] >= value
            and other[cost_key] <= cost
            and (other[value_key] > value or other[cost_key] < cost)
            for other in values
        )
        if not dominated:
            output.append(str(candidate["key"]))
    return tuple(sorted(output))


def paired_difference_summary(
    left: Mapping[str, float | None], right: Mapping[str, float | None]
) -> dict[str, int | float]:
    """Summarize right-minus-left paired values on a common eligible set."""
    deltas = [
        right[case_id] - left[case_id]
        for case_id in left.keys() & right.keys()
        if left[case_id] is not None and right[case_id] is not None
    ]
    if not deltas:
        return {
            "eligible_cases": 0,
            "mean_difference": 0.0,
            "median_difference": 0.0,
            "improved": 0,
            "tied": 0,
            "worsened": 0,
        }
    ordered = sorted(deltas)
    middle = len(ordered) // 2
    median = (
        ordered[middle]
        if len(ordered) % 2
        else (ordered[middle - 1] + ordered[middle]) / 2
    )
    return {
        "eligible_cases": len(deltas),
        "mean_difference": sum(deltas) / len(deltas),
        "median_difference": median,
        "improved": sum(delta > 1e-12 for delta in deltas),
        "tied": sum(abs(delta) <= 1e-12 for delta in deltas),
        "worsened": sum(delta < -1e-12 for delta in deltas),
    }
