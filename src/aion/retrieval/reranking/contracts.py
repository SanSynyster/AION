"""Provider-independent contracts for query/candidate pair scoring."""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StringConstraints,
    model_validator,
)

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
ScoreSemantics = Literal[
    "raw_scalar_logit_v1",
    "raw_yes_minus_no_logit_v1",
    "sigmoid_of_yes_minus_no_logit_v1",
    "ranking_only_v1",
]
RerankerScoreSemantics = ScoreSemantics


class RerankerModelIdentity(BaseModel):
    """Immutable upstream and file-level identity for a model installation."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    model_id: NonEmpty
    revision: NonEmpty
    architecture: NonEmpty
    license: NonEmpty
    config_sha256: str
    tokenizer_identity: NonEmpty
    tokenizer_files_sha256: tuple[tuple[str, str], ...] = ()
    weight_files: tuple[tuple[str, int], ...] = ()
    config_summary: tuple[tuple[str, str], ...] = ()
    parameter_count: int | None = Field(default=None, ge=1)


class RerankerConfiguration(BaseModel):
    """Semantic input/scoring settings; excludes volatile execution details."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    model: RerankerModelIdentity
    scoring_algorithm: Literal[
        "sequence_classification_scalar_v1", "qwen3_yes_no_next_token_v1"
    ]
    formatting_id: NonEmpty
    instruction: str | None = None
    max_sequence_length: int = Field(ge=8, le=32768)
    truncation_policy: Literal[
        "reject_if_truncated_v1", "preserve_query_truncate_document_v1"
    ]
    output_semantics: ScoreSemantics
    precision: Literal["float32", "float16", "bfloat16"] = "float32"

    @property
    def configuration_identity(self) -> str:
        payload = self.model_dump(mode="json")
        encoded = json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        return "rrcfg:" + hashlib.sha256(encoded.encode()).hexdigest()


class RuntimeExecutionIdentity(BaseModel):
    """Execution provenance kept separate from semantic model settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    backend: NonEmpty
    device: NonEmpty
    precision: NonEmpty
    torch_version: NonEmpty
    transformers_version: NonEmpty
    sentence_transformers_version: str | None = None

    @property
    def identity(self) -> str:
        encoded = json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
        )
        return "rrexec:" + hashlib.sha256(encoded.encode()).hexdigest()


class CanonicalCandidateReference(BaseModel):
    """Optional canonical provenance; fixture candidates need no database."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    document_id: NonEmpty
    revision_id: NonEmpty | None = None
    chunk_id: NonEmpty | None = None
    section_id: NonEmpty | None = None
    start_offset: int | None = Field(default=None, ge=0)
    end_offset: int | None = Field(default=None, gt=0)


class RerankingCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    candidate_id: NonEmpty
    text: str
    text_sha256: str | None = None
    original_rank: int | None = Field(default=None, ge=1)
    ranking_level: Literal["document", "passage", "unknown"] = "unknown"
    canonical_provenance: CanonicalCandidateReference | None = None
    text_representation_id: NonEmpty = "raw_text_v1"

    @model_validator(mode="after")
    def fingerprint_matches(self):
        digest = hashlib.sha256(self.text.encode("utf-8")).hexdigest()
        if self.text_sha256 is not None and self.text_sha256 != digest:
            raise ValueError("candidate text fingerprint does not match exact text")
        object.__setattr__(self, "text_sha256", digest)
        return self


class PairScoringRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    query: NonEmpty
    candidates: tuple[RerankingCandidate, ...]
    configuration: RerankerConfiguration
    batch_size: int = Field(default=8, ge=1, le=256)

    @model_validator(mode="after")
    def unique_candidate_ids(self):
        ids = [candidate.candidate_id for candidate in self.candidates]
        if len(ids) != len(set(ids)):
            raise ValueError("candidate IDs must be unique within a scoring request")
        return self


class TruncationObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    original_input_tokens: int = Field(ge=0)
    effective_input_tokens: int = Field(ge=0)
    sequence_limit: int = Field(ge=1)
    truncated: bool
    query_tokens: int = Field(ge=0)
    document_tokens_before: int = Field(ge=0)
    document_tokens_after: int = Field(ge=0)
    policy: str


class RuntimeObservations(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    device: str
    backend: str
    precision: str
    batch_size: int = Field(ge=1)
    pair_count: int = Field(ge=0)
    model_load_seconds: FiniteFloat | None = Field(default=None, ge=0)
    torch_version: str | None = None
    transformers_version: str | None = None
    sentence_transformers_version: str | None = None
    input_formatting_seconds: FiniteFloat = Field(ge=0)
    tokenization_seconds: FiniteFloat = Field(ge=0)
    device_transfer_seconds: FiniteFloat | None = Field(default=None, ge=0)
    forward_seconds: FiniteFloat = Field(ge=0)
    output_conversion_seconds: FiniteFloat = Field(ge=0)
    total_seconds: FiniteFloat = Field(ge=0)
    process_rss_before_bytes: int | None = Field(default=None, ge=0)
    process_rss_after_bytes: int | None = Field(default=None, ge=0)
    mps_allocated_before_bytes: int | None = Field(default=None, ge=0)
    mps_allocated_after_bytes: int | None = Field(default=None, ge=0)
    mps_driver_allocated_after_bytes: int | None = Field(default=None, ge=0)


class PairScore(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    candidate: RerankingCandidate
    score: FiniteFloat
    score_semantics: ScoreSemantics
    score_rank: int = Field(ge=1)
    truncation: TruncationObservation


class ScoringFailure(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    category: Literal[
        "missing_dependency",
        "model_load_failure",
        "backend_unavailable",
        "invalid_input",
        "tokenization_failure",
        "scoring_failure",
        "invalid_output",
        "truncation_rejected",
    ]
    message: NonEmpty
    exception_type: str | None = None


class RerankingResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    status: Literal["succeeded", "failed"]
    query: NonEmpty
    model_identity: RerankerModelIdentity
    configuration_identity: NonEmpty
    scores: tuple[PairScore, ...] = ()
    runtime: RuntimeObservations | None = None
    failure: ScoringFailure | None = None

    @model_validator(mode="after")
    def status_is_consistent(self):
        if (self.status == "failed") != (self.failure is not None):
            raise ValueError("failure details must match result status")
        if self.status == "failed" and self.scores:
            raise ValueError("failed scoring results cannot contain partial scores")
        return self


def pair_score_identity(
    query: str,
    candidate: RerankingCandidate,
    configuration: RerankerConfiguration,
    execution_identity: RuntimeExecutionIdentity,
) -> str:
    """Stable identity for reusable pair scores; candidate rank is intentionally absent."""
    payload = {
        "query": query,
        "candidate_text": candidate.text,
        "text_representation_id": candidate.text_representation_id,
        "configuration_identity": configuration.configuration_identity,
        "execution_identity": execution_identity.identity,
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return "rrpair:" + hashlib.sha256(encoded.encode()).hexdigest()
