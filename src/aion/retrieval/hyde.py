"""Optional hypothetical-document generation over AION's canonical dense index.

Generated text is a transient embedding input. It is never ingested, cited or
registered as evidence. Actual retrieval results remain canonical passages or
documents from ``DenseIndexManager``.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Annotated, Literal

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
    model_validator,
)

from aion.config import ModelConfig
from aion.query_understanding import OriginalQuery
from aion.retrieval.dense import (
    DenseIndexError,
    DenseIndexManager,
    EmbeddingInputIdentity,
    PreparedDenseQuery,
)
from aion.retrieval.embeddings import EmbeddingFailure
from aion.retrieval.multi_query import EqualTotalCandidateBudget, FixedPerQueryBudget
from aion.retrieval.results import (
    RankedDocumentHit,
    RankedRetrievalHit,
    RetrievalRequest,
    RetrievalResult,
)

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
ExactText = Annotated[str, StringConstraints(min_length=1)]
MAX_HYDE_DOCUMENTS = 3
MAX_HYDE_CHARACTERS = 8000
MAX_HYDE_TOTAL_CHARACTERS = 16000
MAX_HYDE_TOKENS = 2048
RRF_RANK_CONSTANT = 60.0


def _stable_id(prefix: str, payload: object) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return f"{prefix}:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class HyDEGenerationConfiguration(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    number_of_documents: StrictInt = Field(default=1, ge=1, le=MAX_HYDE_DOCUMENTS)
    maximum_characters_per_document: StrictInt = Field(
        default=1800, ge=64, le=MAX_HYDE_CHARACTERS
    )
    maximum_total_characters: StrictInt = Field(
        default=2400, ge=64, le=MAX_HYDE_TOTAL_CHARACTERS
    )
    maximum_generation_tokens: StrictInt = Field(default=256, ge=16, le=MAX_HYDE_TOKENS)
    runtime_context: StrictInt = Field(default=4096, ge=512, le=131072)


class HyDEGenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    original_query: OriginalQuery
    model_configuration: ModelConfig = Field(
        default_factory=lambda: ModelConfig(reasoning=False)
    )
    generation: HyDEGenerationConfiguration = Field(
        default_factory=HyDEGenerationConfiguration
    )
    prompt_version: NonEmpty = "hyde_plain_text_prompt_v1"
    model_revision: str | None = None
    request_id: str | None = None

    @model_validator(mode="after")
    def validate_and_identify(self):
        if (
            self.generation.maximum_total_characters
            < self.generation.maximum_characters_per_document
        ):
            raise ValueError("total generated character bound must cover one document")
        expected = _stable_id(
            "hyde_generation_request",
            {
                "query_id": self.original_query.query_id,
                "exact_input_id": self.original_query.exact_input_id,
                "model_configuration": self.model_configuration.model_dump(mode="json"),
                "model_revision": self.model_revision,
                "generation": self.generation.model_dump(mode="json"),
                "prompt_version": self.prompt_version,
            },
        )
        if self.request_id is not None and self.request_id != expected:
            raise ValueError("HyDE generation request identity mismatch")
        object.__setattr__(self, "request_id", expected)
        return self


class HyDEGenerationFailure(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    category: Literal[
        "invalid_generation_configuration",
        "empty_hypothetical_document",
        "incomplete_hypothetical_document",
        "generation_cap_exhausted",
        "generation_provider_failure",
        "embedding_provider_failure",
        "incompatible_embedding_space",
        "missing_dense_index",
        "stale_dense_index",
        "invalid_retrieval_ranking",
        "incompatible_canonical_state",
        "fusion_failure",
        "budget_invalid",
    ]
    message: NonEmpty
    stream_identity: str | None = None


class HyDEGenerationProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    request_id: NonEmpty
    provider: str | None = None
    model_name: str | None = None
    model_revision: str | None = None
    reasoning: bool | None = None
    runtime_context: StrictInt = Field(ge=1)
    maximum_generation_tokens: StrictInt = Field(ge=1)
    input_tokens: StrictInt | None = Field(default=None, ge=0)
    output_tokens: StrictInt | None = Field(default=None, ge=0)
    elapsed_seconds: FiniteFloat = Field(ge=0)
    response_metadata: dict[str, object] = Field(default_factory=dict)
    raw_output: str | None = None


class HypotheticalDocument(BaseModel):
    """Generated retrieval representation; explicitly not a canonical document."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    hypothetical_document_id: NonEmpty
    generation_request_id: NonEmpty
    original_query_id: NonEmpty
    exact_input_id: NonEmpty
    ordinal: StrictInt = Field(ge=1, le=MAX_HYDE_DOCUMENTS)
    text: ExactText
    character_count: StrictInt = Field(ge=1)
    generation_provenance: HyDEGenerationProvenance
    canonical_document_id: None = None
    source_reference: None = None
    is_evidence: Literal[False] = False

    @model_validator(mode="after")
    def exact_text_identity(self):
        if self.character_count != len(self.text):
            raise ValueError("hypothetical document character count mismatch")
        expected = _stable_id(
            "hypdoc",
            {
                "generation_request_id": self.generation_request_id,
                "original_query_id": self.original_query_id,
                "ordinal": self.ordinal,
                "text": self.text,
            },
        )
        if self.hypothetical_document_id != expected:
            raise ValueError("hypothetical document identity mismatch")
        return self


class HyDEGenerationAttempt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    ordinal: StrictInt = Field(ge=1, le=MAX_HYDE_DOCUMENTS)
    status: Literal[
        "generated", "empty", "incomplete", "cap_exhausted", "provider_failed"
    ]
    attempted_text: str | None = None
    document: HypotheticalDocument | None = None
    provenance: HyDEGenerationProvenance
    failure: HyDEGenerationFailure | None = None


class HyDEGenerationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    request: HyDEGenerationRequest
    status: Literal["succeeded", "empty", "incomplete", "cap_exhausted", "failed"]
    attempts: tuple[HyDEGenerationAttempt, ...]
    documents: tuple[HypotheticalDocument, ...]
    failure: HyDEGenerationFailure | None = None
    model_call_count: StrictInt = Field(ge=0)
    total_generated_characters: StrictInt = Field(ge=0)
    total_input_tokens: StrictInt | None = Field(default=None, ge=0)
    total_output_tokens: StrictInt | None = Field(default=None, ge=0)
    elapsed_seconds: FiniteFloat = Field(ge=0)


HYDE_PROMPT = """Write one short hypothetical passage that could plausibly appear in a source relevant to the question. Preserve explicit entities, comparison direction, numbers, dates, negation and exclusions where possible. The passage is hypothetical and may be wrong. Do not include citations, source names, author names, publication details, prefatory text, or a final answer outside the passage. Return plain passage text only, no headings or markdown. Stay within {maximum_characters} characters.
<question>{question}</question>
<context>{context}</context>"""


def _model_with_generation_bounds(
    model: BaseChatModel, *, tokens: int, context: int
) -> BaseChatModel:
    fields = getattr(type(model), "model_fields", {})
    updates: dict[str, object] = {}
    if "num_predict" in fields:
        updates["num_predict"] = tokens
    if "num_ctx" in fields:
        updates["num_ctx"] = context
    return model.model_copy(update=updates) if updates else model


def create_hyde_generation_chain(
    model: BaseChatModel,
    *,
    maximum_generation_tokens: int = 256,
    runtime_context: int = 4096,
) -> Runnable:
    if not 16 <= maximum_generation_tokens <= MAX_HYDE_TOKENS:
        raise ValueError("maximum_generation_tokens is outside supported bounds")
    if not 512 <= runtime_context <= 131072:
        raise ValueError("runtime_context is outside supported bounds")
    configured = _model_with_generation_bounds(
        model, tokens=maximum_generation_tokens, context=runtime_context
    )
    prompt = ChatPromptTemplate.from_messages(
        [("system", HYDE_PROMPT), ("human", "Generate one hypothetical passage.")]
    )
    return prompt | configured


def _message_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(block.get("text", ""))
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""


def generate_hypothetical_documents(
    request: HyDEGenerationRequest, chain: Runnable
) -> HyDEGenerationResult:
    started = time.perf_counter()
    attempts: list[HyDEGenerationAttempt] = []
    documents: list[HypotheticalDocument] = []
    total_chars = 0
    total_attempted_chars = 0
    total_in: int | None = 0
    total_out: int | None = 0
    overall_failure: HyDEGenerationFailure | None = None
    final_status: Literal[
        "succeeded", "empty", "incomplete", "cap_exhausted", "failed"
    ] = "succeeded"
    for ordinal in range(1, request.generation.number_of_documents + 1):
        remaining = request.generation.maximum_total_characters - total_chars
        if remaining <= 0:
            break
        call_started = time.perf_counter()
        try:
            message = chain.invoke(
                {
                    "question": request.original_query.text,
                    "context": request.original_query.conversational_context or "",
                    "maximum_characters": min(
                        request.generation.maximum_characters_per_document, remaining
                    ),
                }
            )
            text = _message_text(getattr(message, "content", message))
            total_attempted_chars += len(text)
            usage = getattr(message, "usage_metadata", None) or {}
            metadata = getattr(message, "response_metadata", {}) or {}
            in_tokens, out_tokens = (
                usage.get("input_tokens"),
                usage.get("output_tokens"),
            )
            if total_in is not None:
                total_in = total_in + in_tokens if isinstance(in_tokens, int) else None
            if total_out is not None:
                total_out = (
                    total_out + out_tokens if isinstance(out_tokens, int) else None
                )
            provenance = HyDEGenerationProvenance(
                request_id=request.request_id or "",
                provider=request.model_configuration.provider,
                model_name=request.model_configuration.model_name,
                model_revision=request.model_revision,
                reasoning=request.model_configuration.reasoning,
                runtime_context=request.generation.runtime_context,
                maximum_generation_tokens=request.generation.maximum_generation_tokens,
                input_tokens=in_tokens if isinstance(in_tokens, int) else None,
                output_tokens=out_tokens if isinstance(out_tokens, int) else None,
                elapsed_seconds=time.perf_counter() - call_started,
                response_metadata=metadata,
                raw_output=text,
            )
            done_reason = str(metadata.get("done_reason", "")).casefold()
            cap_hit = done_reason in {"length", "max_tokens", "token_limit"} or (
                isinstance(out_tokens, int)
                and out_tokens >= request.generation.maximum_generation_tokens
            )
            if cap_hit:
                final_status = "cap_exhausted"
                overall_failure = HyDEGenerationFailure(
                    category="generation_cap_exhausted",
                    message="Provider output reached the configured generation cap.",
                )
                attempts.append(
                    HyDEGenerationAttempt(
                        ordinal=ordinal,
                        status="cap_exhausted",
                        attempted_text=text,
                        provenance=provenance,
                        failure=overall_failure,
                    )
                )
                break
            if not text.strip():
                final_status = "empty"
                overall_failure = HyDEGenerationFailure(
                    category="empty_hypothetical_document",
                    message="Provider returned empty text.",
                )
                attempts.append(
                    HyDEGenerationAttempt(
                        ordinal=ordinal,
                        status="empty",
                        attempted_text=text,
                        provenance=provenance,
                        failure=overall_failure,
                    )
                )
                break
            if (
                len(text) > request.generation.maximum_characters_per_document
                or len(text) > remaining
            ):
                final_status = "incomplete"
                overall_failure = HyDEGenerationFailure(
                    category="incomplete_hypothetical_document",
                    message="Generated text exceeded a configured character bound; it was not truncated.",
                )
                attempts.append(
                    HyDEGenerationAttempt(
                        ordinal=ordinal,
                        status="incomplete",
                        attempted_text=text,
                        provenance=provenance,
                        failure=overall_failure,
                    )
                )
                break
            document_id = _stable_id(
                "hypdoc",
                {
                    "generation_request_id": request.request_id,
                    "original_query_id": request.original_query.query_id,
                    "ordinal": ordinal,
                    "text": text,
                },
            )
            document = HypotheticalDocument(
                hypothetical_document_id=document_id,
                generation_request_id=request.request_id or "",
                original_query_id=request.original_query.query_id or "",
                exact_input_id=request.original_query.exact_input_id,
                ordinal=ordinal,
                text=text,
                character_count=len(text),
                generation_provenance=provenance,
            )
            documents.append(document)
            attempts.append(
                HyDEGenerationAttempt(
                    ordinal=ordinal,
                    status="generated",
                    attempted_text=text,
                    document=document,
                    provenance=provenance,
                )
            )
            total_chars += len(text)
        except Exception as exc:  # noqa: BLE001 - provider output is preserved as a structured attempt
            final_status = "failed"
            overall_failure = HyDEGenerationFailure(
                category="generation_provider_failure",
                message=f"{type(exc).__name__}: {exc}",
            )
            provenance = HyDEGenerationProvenance(
                request_id=request.request_id or "",
                provider=request.model_configuration.provider,
                model_name=request.model_configuration.model_name,
                model_revision=request.model_revision,
                reasoning=request.model_configuration.reasoning,
                runtime_context=request.generation.runtime_context,
                maximum_generation_tokens=request.generation.maximum_generation_tokens,
                elapsed_seconds=time.perf_counter() - call_started,
            )
            attempts.append(
                HyDEGenerationAttempt(
                    ordinal=ordinal,
                    status="provider_failed",
                    provenance=provenance,
                    failure=overall_failure,
                )
            )
            break
    if (
        final_status == "succeeded"
        and len(documents) != request.generation.number_of_documents
    ):
        final_status = "incomplete"
        overall_failure = HyDEGenerationFailure(
            category="incomplete_hypothetical_document",
            message="Requested document count was not completed within the total content bound.",
        )
    return HyDEGenerationResult(
        request=request,
        status=final_status,
        attempts=tuple(attempts),
        documents=tuple(documents),
        failure=overall_failure,
        model_call_count=len(attempts),
        total_generated_characters=total_attempted_chars,
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        elapsed_seconds=time.perf_counter() - started,
    )


class HyDERetrievalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    original_query: OriginalQuery
    collection_id: NonEmpty
    dense_configuration_id: NonEmpty
    expected_index_identity: NonEmpty | None = None
    granularity: Literal["document", "passage"] = "passage"
    mode: Literal["original_only", "hyde_only", "original_anchored"] = (
        "original_anchored"
    )
    model_configuration: ModelConfig = Field(
        default_factory=lambda: ModelConfig(reasoning=False)
    )
    model_revision: str | None = None
    embedding_role: Literal["query", "document"] = "document"
    generation: HyDEGenerationConfiguration = Field(
        default_factory=HyDEGenerationConfiguration
    )
    candidate_budget: FixedPerQueryBudget | EqualTotalCandidateBudget = Field(
        default_factory=lambda: EqualTotalCandidateBudget(total_budget=20),
        discriminator="mode",
    )
    final_result_depth: StrictInt = Field(default=10, ge=1, le=1000)
    rank_constant: FiniteFloat = Field(default=RRF_RANK_CONSTANT, gt=0)
    request_id: str | None = None

    @model_validator(mode="after")
    def identify(self):
        count = (
            self.generation.number_of_documents if self.mode != "original_only" else 0
        )
        participants = int(self.mode in {"original_only", "original_anchored"}) + count
        if (
            isinstance(self.candidate_budget, EqualTotalCandidateBudget)
            and self.candidate_budget.total_budget < participants
        ):
            raise ValueError(
                "equal candidate budget must allocate at least one per ranking"
            )
        planned_depths = self.participant_depths(
            self.generation.number_of_documents if self.mode != "original_only" else 0
        )
        maximum_depth = 100 if self.granularity == "passage" else 1000
        if any(depth > maximum_depth for depth in planned_depths):
            raise ValueError(
                "candidate allocation exceeds dense retrieval depth limits"
            )
        expected = _stable_id(
            "hyde_retrieval_request",
            {
                "query": self.original_query.query_id,
                "exact_input": self.original_query.exact_input_id,
                "collection": self.collection_id,
                "dense_configuration": self.dense_configuration_id,
                "expected_index": self.expected_index_identity,
                "granularity": self.granularity,
                "mode": self.mode,
                "model_configuration": self.model_configuration.model_dump(mode="json"),
                "model_revision": self.model_revision,
                "embedding_role": self.embedding_role,
                "generation": self.generation.model_dump(mode="json"),
                "budget": self.candidate_budget.model_dump(mode="json"),
                "final_depth": self.final_result_depth,
                "rank_constant": self.rank_constant,
            },
        )
        if self.request_id is not None and self.request_id != expected:
            raise ValueError("HyDE retrieval request identity mismatch")
        object.__setattr__(self, "request_id", expected)
        return self

    def participant_depths(self, document_count: int) -> tuple[int, ...]:
        count = int(self.mode in {"original_only", "original_anchored"}) + (
            0 if self.mode == "original_only" else document_count
        )
        if count < 1:
            return ()
        if isinstance(self.candidate_budget, FixedPerQueryBudget):
            return (self.candidate_budget.depth,) * count
        total = self.candidate_budget.total_budget
        base, remainder = divmod(total, count)
        return tuple(base + int(index < remainder) for index in range(count))


class HyDERetrievalContribution(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    stream_identity: NonEmpty
    stream_kind: Literal["original_query", "hypothetical_document"]
    hypothetical_document_id: str | None = None
    embedding_role: Literal["query", "document"]
    embedding_space_identity: NonEmpty
    retrieval_configuration_id: NonEmpty
    index_identity: NonEmpty
    rank: StrictInt = Field(ge=1)
    backend_score: FiniteFloat
    score_semantics: NonEmpty
    score_direction: Literal["higher_is_better", "lower_is_better"]
    rrf_contribution: FiniteFloat = Field(gt=0)
    passage: RankedRetrievalHit | None = None
    document: RankedDocumentHit | None = None


class HyDEFusedCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    rank: StrictInt = Field(ge=1)
    identity: NonEmpty
    granularity: Literal["document", "passage"]
    canonical_document_id: NonEmpty
    revision_id: NonEmpty
    fused_score: FiniteFloat = Field(gt=0)
    contributions: tuple[HyDERetrievalContribution, ...] = Field(min_length=1)


class HyDERankingResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    stream_identity: NonEmpty
    stream_kind: Literal["original_query", "hypothetical_document"]
    hypothetical_document: HypotheticalDocument | None = None
    embedding_role: Literal["query", "document"]
    embedding_space_identity: NonEmpty
    prepared_embedding_input_identity: NonEmpty | None = None
    result: RetrievalResult


class HyDERetrievalResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    request: HyDERetrievalRequest
    status: Literal["succeeded", "partial", "failed"]
    result_identity: NonEmpty
    generation: HyDEGenerationResult | None = None
    rankings: tuple[HyDERankingResult, ...] = ()
    candidates: tuple[HyDEFusedCandidate, ...] = ()
    canonical_state_identity: NonEmpty | None = None
    allocated_depths: tuple[StrictInt, ...] = ()
    requested_candidate_budget: StrictInt = Field(ge=0)
    actual_returned_candidates: StrictInt = Field(ge=0)
    unique_canonical_candidates: StrictInt = Field(ge=0)
    generation_calls: StrictInt = Field(ge=0)
    generation_seconds: FiniteFloat | None = Field(default=None, ge=0)
    generation_input_tokens: StrictInt | None = Field(default=None, ge=0)
    generation_output_tokens: StrictInt | None = Field(default=None, ge=0)
    embedding_calls: StrictInt = Field(ge=0)
    embedding_seconds: FiniteFloat | None = Field(default=None, ge=0)
    retrieval_seconds: FiniteFloat | None = Field(default=None, ge=0)
    fusion_seconds: FiniteFloat | None = Field(default=None, ge=0)
    total_seconds: FiniteFloat = Field(ge=0)
    failure: HyDEGenerationFailure | None = None


def _collection_state_identity(
    dense: DenseIndexManager, collection_id: str, index_identity: str
) -> str:
    store = dense.store
    if store.connection.in_transaction:
        raise DenseIndexError("HyDE retrieval requires an idle SQLite connection")
    collection = store.get_collection(collection_id)
    rows = store.connection.execute(
        "SELECT cm.document_id, cm.revision_id, d.current_metadata_snapshot_id "
        "FROM collection_membership cm JOIN documents d ON d.document_id=cm.document_id "
        "WHERE cm.collection_id=? ORDER BY cm.document_id",
        (collection_id,),
    ).fetchall()
    return _stable_id(
        "hyde_canonical_state",
        {
            "collection": collection.model_dump(mode="json"),
            "memberships": [tuple(row) for row in rows],
            "index_identity": index_identity,
        },
    )


def _prepare_hypothetical_vector(
    dense: DenseIndexManager,
    configuration_id: str,
    document: HypotheticalDocument,
    role: Literal["query", "document"],
) -> PreparedDenseQuery:
    descriptor = dense.get_descriptor(configuration_id)
    config = descriptor.configuration
    row = dense.store.connection.execute(
        "SELECT space_json FROM embedding_spaces WHERE embedding_space_id=?",
        (config.embedding_space_id,),
    ).fetchone()
    if row is None:
        raise DenseIndexError("dense index embedding space is missing")
    from aion.retrieval.embeddings import EmbeddingSpaceConfig

    space = EmbeddingSpaceConfig.model_validate_json(row[0])
    provider = dense._provider_for_space(space)
    started = time.perf_counter()
    batch = (
        provider.embed_query_result(document.text)
        if role == "query"
        else provider.embed_document_batch((document.text,))
    )
    elapsed = time.perf_counter() - started
    expected_mode = "query" if role == "query" else "documents"
    if batch.embedding_space_id != space.identity or batch.mode != expected_mode:
        raise EmbeddingFailure(
            "incompatible_embedding_space",
            "Embedding result mode or space does not match the selected dense index.",
        )
    if len(batch.vectors) != 1 or len(batch.vectors[0]) != space.dimensions:
        raise EmbeddingFailure(
            "incompatible_embedding_space",
            "Embedding result dimension does not match the selected dense index.",
        )
    prefix = space.query_prefix if role == "query" else space.document_prefix
    input_identity = EmbeddingInputIdentity.create(
        space.identity, role, prefix + document.text
    )
    if batch.encoded_input_sha256[0] != input_identity.encoded_input_sha256:
        raise EmbeddingFailure(
            "incompatible_embedding_space", "Provider used an unexpected role encoding."
        )
    return PreparedDenseQuery(
        space_identity=space.identity,
        embedding_input=input_identity,
        encoding_role=role,
        vectors=batch.vectors,
        dimensions=space.dimensions,
        elapsed_seconds=elapsed,
        provider_duration_seconds=batch.observation.provider_duration_seconds,
        model_load_duration_seconds=batch.observation.model_load_duration_seconds,
    )


def _candidate_rows(ranking: HyDERankingResult, granularity: str):
    if granularity == "passage":
        for hit in ranking.result.hits:
            chunk = hit.chunk
            yield (
                chunk.chunk_id,
                chunk.document_id,
                chunk.revision_id,
                hit.rank,
                hit.score,
                hit.score_semantics,
                "higher_is_better",
                hit,
                None,
            )
    else:
        for hit in ranking.result.document_hits:
            yield (
                hit.canonical_document_id,
                hit.canonical_document_id,
                hit.best_chunk.chunk.revision_id,
                hit.rank,
                hit.score,
                hit.best_chunk.score_semantics,
                "higher_is_better",
                None,
                hit,
            )


def fuse_hyde_rankings(
    rankings: tuple[HyDERankingResult, ...],
    *,
    granularity: Literal["document", "passage"],
    rank_constant: float = RRF_RANK_CONSTANT,
    final_depth: int = 10,
) -> tuple[HyDEFusedCandidate, ...]:
    if (
        not rankings
        or not math.isfinite(rank_constant)
        or rank_constant <= 0
        or final_depth < 1
    ):
        raise ValueError("fusion needs rankings and positive finite bounds")
    candidate_map: dict[str, dict[str, object]] = {}
    for ranking in rankings:
        for (
            identity,
            doc_id,
            revision_id,
            rank,
            score,
            semantics,
            direction,
            passage,
            document,
        ) in _candidate_rows(ranking, granularity):
            current = candidate_map.setdefault(
                identity,
                {
                    "document_id": doc_id,
                    "revision_id": revision_id,
                    "score": 0.0,
                    "contributions": [],
                },
            )
            if (current["document_id"], current["revision_id"]) != (
                doc_id,
                revision_id,
            ):
                raise ValueError("rankings disagree on canonical revision")
            rrf = 1.0 / (rank_constant + rank)
            current["score"] = float(current["score"]) + rrf
            current["contributions"].append(
                HyDERetrievalContribution(
                    stream_identity=ranking.stream_identity,
                    stream_kind=ranking.stream_kind,
                    hypothetical_document_id=(
                        ranking.hypothetical_document.hypothetical_document_id
                        if ranking.hypothetical_document
                        else None
                    ),
                    embedding_role=ranking.embedding_role,
                    embedding_space_identity=ranking.embedding_space_identity,
                    retrieval_configuration_id=ranking.result.retrieval_configuration_id
                    or "unknown",
                    index_identity=ranking.result.index_identity,
                    rank=rank,
                    backend_score=score,
                    score_semantics=semantics,
                    score_direction=direction,
                    rrf_contribution=rrf,
                    passage=passage,
                    document=document,
                )
            )
    ordered = sorted(
        candidate_map.items(), key=lambda item: (-float(item[1]["score"]), item[0])
    )[:final_depth]
    return tuple(
        HyDEFusedCandidate(
            rank=rank,
            identity=identity,
            granularity=granularity,
            canonical_document_id=str(data["document_id"]),
            revision_id=str(data["revision_id"]),
            fused_score=float(data["score"]),
            contributions=tuple(data["contributions"]),
        )
        for rank, (identity, data) in enumerate(ordered, 1)
    )


def execute_hyde(
    request: HyDERetrievalRequest,
    dense: DenseIndexManager,
    *,
    generation_chain: Runnable | None = None,
) -> HyDERetrievalResult:
    started = time.perf_counter()
    generation: HyDEGenerationResult | None = None
    documents: tuple[HypotheticalDocument, ...] = ()
    if request.mode != "original_only":
        if generation_chain is None:
            return _failed_result(
                request,
                started,
                HyDEGenerationFailure(
                    category="generation_provider_failure",
                    message="HyDE generation chain was not supplied.",
                ),
            )
        generation_request = HyDEGenerationRequest(
            original_query=request.original_query,
            model_configuration=request.model_configuration,
            generation=request.generation,
            model_revision=request.model_revision,
        )
        generation = generate_hypothetical_documents(
            generation_request, generation_chain
        )
        if generation.status != "succeeded":
            return _failed_result(
                request,
                started,
                generation.failure
                or HyDEGenerationFailure(
                    category="generation_provider_failure",
                    message="HyDE generation did not complete.",
                ),
                generation=generation,
            )
        documents = generation.documents
    depths = request.participant_depths(len(documents))
    participants: list[tuple[str, HypotheticalDocument | None, int]] = []
    depth_index = 0
    if request.mode in {"original_only", "original_anchored"}:
        participants.append(("original", None, depths[depth_index]))
        depth_index += 1
    if request.mode != "original_only":
        for doc in documents:
            participants.append(("hyde", doc, depths[depth_index]))
            depth_index += 1
    try:
        descriptor = dense.get_descriptor(request.dense_configuration_id)
    except DenseIndexError as exc:
        category = (
            "missing_dense_index"
            if "missing" in str(exc).casefold()
            else "stale_dense_index"
        )
        return _failed_result(
            request,
            started,
            HyDEGenerationFailure(category=category, message=str(exc)),
            generation=generation,
        )
    if (
        request.expected_index_identity
        and descriptor.index_identity != request.expected_index_identity
    ):
        return _failed_result(
            request,
            started,
            HyDEGenerationFailure(
                category="stale_dense_index",
                message="Expected dense index identity does not match.",
            ),
            generation=generation,
        )
    try:
        from aion.retrieval.embeddings import EmbeddingSpaceConfig

        space_row = dense.store.connection.execute(
            "SELECT space_json FROM embedding_spaces WHERE embedding_space_id=?",
            (descriptor.configuration.embedding_space_id,),
        ).fetchone()
        if space_row is None:
            raise DenseIndexError("dense index embedding space is missing")
        embedding_space = EmbeddingSpaceConfig.model_validate_json(space_row[0])
        original_input_identity = EmbeddingInputIdentity.create(
            embedding_space.identity,
            "query",
            embedding_space.query_prefix + request.original_query.text,
        )
    except (DenseIndexError, ValueError) as exc:
        return _failed_result(
            request,
            started,
            HyDEGenerationFailure(
                category="incompatible_embedding_space", message=str(exc)
            ),
            generation=generation,
        )
    try:
        state_before = _collection_state_identity(
            dense, request.collection_id, descriptor.index_identity
        )
    except DenseIndexError as exc:
        return _failed_result(
            request,
            started,
            HyDEGenerationFailure(
                category="incompatible_canonical_state", message=str(exc)
            ),
            generation=generation,
        )
    rankings: list[HyDERankingResult] = []
    embedding_seconds = 0.0
    retrieval_seconds = 0.0
    actual_candidates = 0
    embedding_call_count = 0
    try:
        for kind, document, depth in participants:
            prepared = None
            role: Literal["query", "document"] = "query"
            if document is not None:
                role = request.embedding_role
                embedding_call_count += 1
                prepared = _prepare_hypothetical_vector(
                    dense, request.dense_configuration_id, document, role
                )
            retrieval_request = RetrievalRequest(
                query=(
                    document.text
                    if document is not None
                    else request.original_query.text
                ),
                collection_id=request.collection_id,
                top_k=min(depth, 100),
                configuration_id=request.dense_configuration_id,
                expected_index_identity=request.expected_index_identity,
                document_top_k=depth if request.granularity == "document" else None,
            )
            retrieve_started = time.perf_counter()
            result = dense.retrieve(
                retrieval_request,
                document_top_k=depth if request.granularity == "document" else None,
                prepared_query=prepared,
            )
            retrieval_seconds += time.perf_counter() - retrieve_started
            embedding_call_count += int(document is None)
            if result.stage_timings is not None:
                embedding_seconds += result.stage_timings.query_embedding_seconds
            if (
                result.index_identity != descriptor.index_identity
                or result.embedding_space_identity
                != descriptor.configuration.embedding_space_id
            ):
                raise DenseIndexError("dense result index or embedding space changed")
            if request.granularity == "document":
                if [hit.rank for hit in result.document_hits] != list(
                    range(1, len(result.document_hits) + 1)
                ):
                    raise ValueError("dense document ranking is invalid")
                actual_candidates += len(result.document_hits)
            else:
                if [hit.rank for hit in result.hits] != list(
                    range(1, len(result.hits) + 1)
                ):
                    raise ValueError("dense passage ranking is invalid")
                actual_candidates += len(result.hits)
            stream_id = (
                request.original_query.query_id
                if document is None
                else document.hypothetical_document_id
            )
            rankings.append(
                HyDERankingResult(
                    stream_identity=stream_id or "",
                    stream_kind="original_query"
                    if document is None
                    else "hypothetical_document",
                    hypothetical_document=document,
                    embedding_role=role,
                    embedding_space_identity=result.embedding_space_identity or "",
                    prepared_embedding_input_identity=(
                        prepared.embedding_input.input_identity
                        if prepared
                        else original_input_identity.input_identity
                    ),
                    result=result,
                )
            )
    except EmbeddingFailure as exc:
        return _failed_result(
            request,
            started,
            HyDEGenerationFailure(
                category="incompatible_embedding_space"
                if exc.category == "incompatible_embedding_space"
                else "embedding_provider_failure",
                message=str(exc),
            ),
            generation=generation,
            rankings=tuple(rankings),
            embedding_seconds=embedding_seconds,
            retrieval_seconds=retrieval_seconds,
            embedding_call_count=embedding_call_count,
        )
    except DenseIndexError as exc:
        category = (
            "stale_dense_index"
            if "stale" in str(exc).casefold() or "changed" in str(exc).casefold()
            else "embedding_provider_failure"
            if "provider" in str(exc).casefold()
            else "missing_dense_index"
        )
        return _failed_result(
            request,
            started,
            HyDEGenerationFailure(category=category, message=str(exc)),
            generation=generation,
            rankings=tuple(rankings),
            embedding_seconds=embedding_seconds,
            retrieval_seconds=retrieval_seconds,
            embedding_call_count=embedding_call_count,
        )
    except ValueError as exc:
        return _failed_result(
            request,
            started,
            HyDEGenerationFailure(
                category="invalid_retrieval_ranking", message=str(exc)
            ),
            generation=generation,
            rankings=tuple(rankings),
            embedding_seconds=embedding_seconds,
            retrieval_seconds=retrieval_seconds,
            embedding_call_count=embedding_call_count,
        )
    try:
        state_after = _collection_state_identity(
            dense, request.collection_id, descriptor.index_identity
        )
    except DenseIndexError as exc:
        return _failed_result(
            request,
            started,
            HyDEGenerationFailure(
                category="incompatible_canonical_state", message=str(exc)
            ),
            generation=generation,
            rankings=tuple(rankings),
            embedding_seconds=embedding_seconds,
            retrieval_seconds=retrieval_seconds,
            embedding_call_count=embedding_call_count,
        )
    if state_before != state_after:
        return _failed_result(
            request,
            started,
            HyDEGenerationFailure(
                category="incompatible_canonical_state",
                message="Canonical collection state changed across HyDE retrieval streams.",
            ),
            generation=generation,
            rankings=tuple(rankings),
            embedding_seconds=embedding_seconds,
            retrieval_seconds=retrieval_seconds,
            embedding_call_count=embedding_call_count,
        )
    fusion_started = time.perf_counter()
    try:
        candidates = fuse_hyde_rankings(
            tuple(rankings),
            granularity=request.granularity,
            rank_constant=request.rank_constant,
            final_depth=request.final_result_depth,
        )
    except ValueError as exc:
        return _failed_result(
            request,
            started,
            HyDEGenerationFailure(category="fusion_failure", message=str(exc)),
            generation=generation,
            rankings=tuple(rankings),
            embedding_seconds=embedding_seconds,
            retrieval_seconds=retrieval_seconds,
            embedding_call_count=embedding_call_count,
        )
    fusion_seconds = time.perf_counter() - fusion_started
    unique = len(
        {
            identity
            for ranking in rankings
            for row in _candidate_rows(ranking, request.granularity)
            for identity in (row[0],)
        }
    )
    return HyDERetrievalResult(
        request=request,
        status="succeeded",
        result_identity=_stable_id(
            "hyde_result",
            {
                "request_id": request.request_id,
                "generation_request_id": generation.request.request_id
                if generation
                else None,
                "ranking_ids": [
                    ranking.result.model_dump(mode="json") for ranking in rankings
                ],
                "candidate_ids": [candidate.identity for candidate in candidates],
            },
        ),
        generation=generation,
        rankings=tuple(rankings),
        candidates=candidates,
        canonical_state_identity=state_before,
        allocated_depths=depths,
        requested_candidate_budget=sum(depths),
        actual_returned_candidates=actual_candidates,
        unique_canonical_candidates=unique,
        generation_calls=generation.model_call_count if generation else 0,
        generation_seconds=generation.elapsed_seconds if generation else None,
        generation_input_tokens=generation.total_input_tokens if generation else None,
        generation_output_tokens=generation.total_output_tokens if generation else None,
        embedding_calls=embedding_call_count,
        embedding_seconds=embedding_seconds if embedding_call_count else None,
        retrieval_seconds=retrieval_seconds,
        fusion_seconds=fusion_seconds,
        total_seconds=time.perf_counter() - started,
    )


def _failed_result(
    request: HyDERetrievalRequest,
    started: float,
    failure: HyDEGenerationFailure,
    *,
    generation: HyDEGenerationResult | None = None,
    rankings: tuple[HyDERankingResult, ...] = (),
    embedding_seconds: float = 0.0,
    retrieval_seconds: float = 0.0,
    embedding_call_count: int = 0,
) -> HyDERetrievalResult:
    planned_depths = request.participant_depths(
        request.generation.number_of_documents if request.mode != "original_only" else 0
    )
    return HyDERetrievalResult(
        request=request,
        status="failed",
        result_identity=_stable_id(
            "hyde_failed_result",
            {
                "request_id": request.request_id,
                "category": failure.category,
                "rankings": [item.stream_identity for item in rankings],
            },
        ),
        generation=generation,
        rankings=rankings,
        allocated_depths=planned_depths,
        requested_candidate_budget=sum(planned_depths),
        actual_returned_candidates=sum(
            len(item.result.document_hits)
            if request.granularity == "document"
            else len(item.result.hits)
            for item in rankings
        ),
        unique_canonical_candidates=len(
            {
                row[0]
                for item in rankings
                for row in _candidate_rows(item, request.granularity)
            }
        ),
        generation_calls=generation.model_call_count if generation else 0,
        generation_seconds=generation.elapsed_seconds if generation else None,
        generation_input_tokens=generation.total_input_tokens if generation else None,
        generation_output_tokens=generation.total_output_tokens if generation else None,
        embedding_calls=embedding_call_count,
        embedding_seconds=embedding_seconds if embedding_call_count else None,
        retrieval_seconds=retrieval_seconds if retrieval_seconds else None,
        fusion_seconds=None,
        total_seconds=time.perf_counter() - started,
        failure=failure,
    )
