"""Lightweight, stable configuration contracts for canonical context work."""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ContextExpansionConfig(BaseModel):
    """Stable strategy parameters; output span identity is strategy-independent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    strategy: Literal["child_only", "neighbours", "bounded_parent", "full_section"]
    neighbours_before: int = Field(default=0, ge=0, le=20)
    neighbours_after: int = Field(default=0, ge=0, le=20)
    maximum_characters: int | None = Field(default=None, ge=1, le=100_000)
    boundary_policy: Literal["none", "whitespace_inward"] = "none"
    full_section_overflow: Literal["fail", "bounded_parent"] = "fail"
    algorithm_version: Literal["canonical-span-expansion-v1"] = (
        "canonical-span-expansion-v1"
    )

    @model_validator(mode="after")
    def validate_strategy(self):
        if self.strategy == "neighbours":
            if not (self.neighbours_before or self.neighbours_after):
                raise ValueError("neighbour expansion needs at least one neighbour")
            if self.maximum_characters is not None:
                raise ValueError("neighbour expansion does not use a character limit")
        elif self.neighbours_before or self.neighbours_after:
            raise ValueError("neighbour counts apply only to neighbour expansion")
        if self.strategy == "bounded_parent" and self.maximum_characters is None:
            raise ValueError("bounded parent expansion requires maximum_characters")
        if self.strategy != "bounded_parent" and self.boundary_policy != "none":
            raise ValueError("boundary alignment applies only to bounded parent spans")
        if self.strategy == "full_section" and self.maximum_characters is None:
            raise ValueError("full-section expansion requires a section size limit")
        if self.strategy != "full_section" and self.full_section_overflow != "fail":
            raise ValueError(
                "full-section overflow policy applies only to full_section"
            )
        if self.strategy in {"child_only", "neighbours"} and self.maximum_characters:
            raise ValueError("this strategy does not use maximum_characters")
        return self

    @property
    def configuration_identity(self) -> str:
        encoded = json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
        )
        return "ctxcfg:" + hashlib.sha256(encoded.encode()).hexdigest()


class ContextSelectionConfig(BaseModel):
    """Semantic configuration; timing and observed outputs are excluded."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    policy: Literal[
        "strict_prefix",
        "skip_to_fit",
        "exact_dedupe",
        "overlap_greedy",
        "child_preserving",
    ]
    budget: int = Field(ge=0, le=1_000_000)
    budget_unit: Literal["canonical_characters", "serialized_characters"] = (
        "canonical_characters"
    )
    candidate_depth: int = Field(ge=0, le=100_000)
    merge_adjacent: bool = False
    preserve_child: bool = True
    candidate_order: Literal["ranked_input", "provided_order"] = "ranked_input"
    serialization_version: Literal["source_header_v1", "source_header_v2"] = (
        "source_header_v2"
    )
    tie_breaking: Literal["rank_then_span_id_v1"] = "rank_then_span_id_v1"

    @model_validator(mode="after")
    def child_policy_requires_preservation(self):
        if self.policy == "child_preserving" and not self.preserve_child:
            raise ValueError("child_preserving policy requires preserve_child=true")
        return self

    @property
    def configuration_identity(self) -> str:
        encoded = json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
        )
        return "ctxsel:" + hashlib.sha256(encoded.encode()).hexdigest()
