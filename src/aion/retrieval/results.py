"""Typed contracts for independently executed lexical retrieval."""

import hashlib
import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_serializer

from aion.retrieval.corpus import CorpusChunk, Identity

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class RetrievalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    query: NonEmpty
    collection_id: Identity
    top_k: int = Field(default=5, ge=1, le=100)
    configuration_id: NonEmpty = "sqlite-fts5-bm25-literal-v1"
    chunking_configuration_id: Identity | None = None
    expected_index_identity: NonEmpty | None = None
    query_policy_id: Literal["literal_and_v1", "unicode_alnum_or_exact_dedup_v1"] = (
        "literal_and_v1"
    )
    document_top_k: int | None = Field(default=None, ge=1, le=1000)

    @model_serializer(mode="wrap")
    def preserve_historical_request_shape(self, handler):
        payload = handler(self)
        if self.query_policy_id == "literal_and_v1":
            payload.pop("query_policy_id", None)
        if self.document_top_k is None:
            payload.pop("document_top_k", None)
        return payload


class RankedRetrievalHit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    rank: int = Field(ge=1)
    chunk: CorpusChunk
    score: float
    score_semantics: Literal[
        "sqlite_fts5_bm25_lower_is_better",
        "cosine_equivalent_normalized_dot_product_higher_is_better_v1",
    ] = "sqlite_fts5_bm25_lower_is_better"
    retrieval_method: Literal["sqlite_fts5_bm25_literal_v1", "numpy_exact_dense_v1"] = (
        "sqlite_fts5_bm25_literal_v1"
    )


class RankedDocumentHit(BaseModel):
    """Unique document ranked by its best eligible component passage."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    rank: int = Field(ge=1)
    document_id: NonEmpty
    canonical_document_id: NonEmpty
    score: float
    best_chunk: RankedRetrievalHit


class RetrievalStageTimings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    query_embedding_seconds: float = Field(ge=0)
    candidate_loading_seconds: float = Field(ge=0)
    similarity_seconds: float = Field(ge=0)
    ranking_seconds: float = Field(ge=0)
    provider_query_inference_seconds: float | None = Field(default=None, ge=0)
    provider_model_load_seconds: float | None = Field(default=None, ge=0)
    snapshot_build_seconds: float | None = Field(default=None, ge=0)
    eligibility_seconds: float | None = Field(default=None, ge=0)
    snapshot_reused: bool | None = None
    snapshot_memory_bytes: int | None = Field(default=None, ge=0)
    document_aggregation_seconds: float | None = Field(default=None, ge=0)
    result_construction_seconds: float | None = Field(default=None, ge=0)
    freshness_check_seconds: float | None = Field(default=None, ge=0)


class LexicalRetrievalTimings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    query_preparation_seconds: float = Field(ge=0)
    descriptor_and_freshness_seconds: float = Field(ge=0)
    matching_and_ranking_seconds: float = Field(ge=0)
    candidate_count_seconds: float | None = Field(default=None, ge=0)
    passage_ranking_seconds: float | None = Field(default=None, ge=0)
    document_aggregation_seconds: float | None = Field(default=None, ge=0)
    result_construction_seconds: float = Field(ge=0)
    total_seconds: float = Field(ge=0)


class RetrievalResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    request: RetrievalRequest
    hits: tuple[RankedRetrievalHit, ...]
    candidate_count: int = Field(ge=0)
    elapsed_seconds: float = Field(ge=0)
    index_identity: NonEmpty
    query_terms: tuple[str, ...]
    chunking_configuration_id: Identity | None = None
    freshness_validation: Literal[
        "legacy_digest", "generation_match", "dense_generation_match"
    ] = "legacy_digest"
    embedding_space_identity: str | None = None
    stage_timings: RetrievalStageTimings | None = None
    document_hits: tuple[RankedDocumentHit, ...] = ()
    document_candidate_count: int | None = Field(default=None, ge=0)
    retrieval_configuration_id: str | None = None
    lexical_index_configuration_id: str | None = None
    query_policy_id: str | None = None
    query_policy_identity: str | None = None
    lexical_timings: LexicalRetrievalTimings | None = None

    @model_serializer(mode="wrap")
    def preserve_lexical_result_representation(self, handler):
        payload = handler(self)
        if self.embedding_space_identity is None:
            payload.pop("embedding_space_identity", None)
        if self.stage_timings is None:
            payload.pop("stage_timings", None)
        if not self.document_hits:
            payload.pop("document_hits", None)
        if self.document_candidate_count is None:
            payload.pop("document_candidate_count", None)
        if self.retrieval_configuration_id is None:
            payload.pop("retrieval_configuration_id", None)
        if self.lexical_index_configuration_id is None:
            payload.pop("lexical_index_configuration_id", None)
        if self.query_policy_id is None:
            payload.pop("query_policy_id", None)
        if self.query_policy_identity is None:
            payload.pop("query_policy_identity", None)
        if self.lexical_timings is None:
            payload.pop("lexical_timings", None)
        return payload


class LexicalQueryPolicy(BaseModel):
    """Versioned query-time behavior, independent of the physical FTS index."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    policy_id: Literal["literal_and_v1", "unicode_alnum_or_exact_dedup_v1"]
    normalization_policy: Literal[
        "historical_unicode_alnum_preserve_duplicates_v1",
        "unicode_alnum_exact_codepoint_dedup_v1",
    ]
    match_policy: Literal["strict_and_v1", "literal_or_v1"]
    ranking_policy: Literal["sqlite_fts5_bm25_ascending_v1"] = (
        "sqlite_fts5_bm25_ascending_v1"
    )
    score_direction: Literal["lower_is_better"] = "lower_is_better"
    tie_break_policy: Literal[
        "historical_chunk_id_ascending_v1", "canonical_provenance_ascending_v1"
    ]
    candidate_eligibility: Literal["selected_collection_revision_v1"] = (
        "selected_collection_revision_v1"
    )

    @property
    def configuration_id(self) -> str:
        encoded = json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
        )
        return "lqp:" + hashlib.sha256(encoded.encode()).hexdigest()


HISTORICAL_LITERAL_AND_POLICY = LexicalQueryPolicy(
    policy_id="literal_and_v1",
    normalization_policy="historical_unicode_alnum_preserve_duplicates_v1",
    match_policy="strict_and_v1",
    tie_break_policy="historical_chunk_id_ascending_v1",
)
COMPETITIVE_LITERAL_OR_POLICY = LexicalQueryPolicy(
    policy_id="unicode_alnum_or_exact_dedup_v1",
    normalization_policy="unicode_alnum_exact_codepoint_dedup_v1",
    match_policy="literal_or_v1",
    tie_break_policy="canonical_provenance_ascending_v1",
)
