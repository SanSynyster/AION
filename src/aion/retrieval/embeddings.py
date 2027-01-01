"""Typed embedding-space and local Ollama provider contracts.

The public methods accept raw canonical text. The configured role-specific
prefix/instruction is applied exactly once by this adapter before dispatch.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Mapping, Sequence
from numbers import Real
from time import perf_counter
from typing import Annotated, Literal, Protocol

import httpx
from langchain_core.embeddings import Embeddings
from ollama import Client, ResponseError
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class EmbeddingSpaceConfig(BaseModel):
    """Output-affecting embedding configuration, independent of chat models."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    provider: Literal["ollama"] = "ollama"
    model_name: NonEmpty
    model_digest: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
    runtime_identity: NonEmpty
    dimensions: int = Field(gt=0)
    numeric_representation: Literal["float32"] = "float32"
    normalization_policy: Literal["l2_after_float32_v1"] = "l2_after_float32_v1"
    document_policy_id: NonEmpty
    document_prefix: str = ""
    query_policy_id: NonEmpty
    query_prefix: str = ""
    preprocessing_policy: Literal["raw_unicode_text_v1"] = "raw_unicode_text_v1"
    maximum_input_tokens: int = Field(gt=0)
    input_limit_policy: Literal["provider_reject_no_truncation_v1"] = (
        "provider_reject_no_truncation_v1"
    )
    provider_options: tuple[tuple[str, str | int | float | bool], ...] = ()

    @property
    def identity(self) -> str:
        payload = self.model_dump(mode="json")
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(f"aion-embedding-space-v1:{encoded}".encode()).hexdigest()


class EmbeddingFailure(RuntimeError):
    """Expected, structured failure from an embedding provider."""

    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category


class EmbeddingObservation(BaseModel):
    """Measured AION-side inference facts; absent provider data stays unknown."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    mode: Literal["query", "documents"]
    requested_input_count: int = Field(ge=0)
    returned_vector_count: int = Field(ge=0)
    batch_count: int = Field(ge=0)
    input_character_count: int = Field(ge=0)
    output_dimensions: int = Field(gt=0)
    approximate_raw_vector_bytes: int = Field(ge=0)
    wall_duration_seconds: FiniteFloat = Field(ge=0)
    provider_duration_seconds: FiniteFloat | None = Field(default=None, ge=0)
    model_load_duration_seconds: FiniteFloat | None = Field(default=None, ge=0)
    provider_token_count: int | None = Field(default=None, ge=0)
    provider_resource_status: Literal["reported", "unavailable"] = "unavailable"


class EmbeddingBatchResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    embedding_space_id: NonEmpty
    mode: Literal["query", "documents"]
    vectors: tuple[tuple[FiniteFloat, ...], ...]
    encoded_input_sha256: tuple[NonEmpty, ...]
    raw_vector_norms: tuple[FiniteFloat, ...]
    final_vector_norms: tuple[FiniteFloat, ...]
    observation: EmbeddingObservation


class EmbeddingProvider(Protocol):
    """A bound model space that embeds one query or a document batch."""

    @property
    def space(self) -> EmbeddingSpaceConfig: ...

    def embed_query_result(self, text: str) -> EmbeddingBatchResult: ...

    def embed_document_batch(self, texts: Sequence[str]) -> EmbeddingBatchResult: ...


def _norm(values: Sequence[float]) -> float:
    return math.sqrt(math.fsum(value * value for value in values))


def _float32(value: float) -> float:
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except (OverflowError, struct.error) as error:
        raise EmbeddingFailure(
            "invalid_vector", "vector cannot be represented as float32"
        ) from error


class OllamaEmbeddingProvider(Embeddings):
    """LangChain-compatible adapter with typed AION result methods.

    The direct Ollama client is used because LangChain's Ollama wrapper does
    not expose ``truncate=False`` or the provider response metadata required
    for truthful observations.
    """

    def __init__(self, space: EmbeddingSpaceConfig, client: Client | None = None):
        self._space = space
        self._client = client or Client()

    @property
    def space(self) -> EmbeddingSpaceConfig:
        return self._space

    def embed_query_result(self, text: str) -> EmbeddingBatchResult:
        return self._embed((text,), "query")

    def embed_document_batch(self, texts: Sequence[str]) -> EmbeddingBatchResult:
        values = tuple(texts)
        if not values:
            return self._result((), (), (), "documents", 0, 0.0)
        return self._embed(values, "documents")

    def embed_query(self, text: str) -> list[float]:
        return list(self.embed_query_result(text).vectors[0])

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(vector) for vector in self.embed_document_batch(texts).vectors]

    def _encode(self, text: str, mode: Literal["query", "documents"]) -> str:
        if (
            not isinstance(text, str)
            or not text
            or (mode == "query" and not text.strip())
        ):
            raise EmbeddingFailure(
                "invalid_input", "embedding input must be nonempty text"
            )
        prefix = (
            self._space.query_prefix if mode == "query" else self._space.document_prefix
        )
        return f"{prefix}{text}"

    def _embed(
        self, texts: tuple[str, ...], mode: Literal["query", "documents"]
    ) -> EmbeddingBatchResult:
        encoded = tuple(self._encode(text, mode) for text in texts)
        self._verify_model_digest()
        started = perf_counter()
        try:
            response = self._client.embed(
                model=self._space.model_name,
                input=list(encoded),
                dimensions=self._space.dimensions,
                truncate=False,
                options=dict(self._space.provider_options),
            )
        except ResponseError as error:
            status = getattr(error, "status_code", None)
            category = "model_unavailable" if status == 404 else "inference_failed"
            if status == 413:
                category = "input_limit_exceeded"
            elif status == 400:
                message = str(getattr(error, "error", "")).casefold()
                input_limit_markers = (
                    "context length",
                    "context window",
                    "input length",
                    "input too long",
                    "too many tokens",
                    "token limit",
                    "maximum context",
                    "max context",
                    "exceeds the context",
                    "exceeds maximum input",
                )
                category = (
                    "input_limit_exceeded"
                    if any(marker in message for marker in input_limit_markers)
                    else "invalid_request"
                )
            raise EmbeddingFailure(
                category, f"Ollama embedding request failed ({status})"
            ) from error
        except httpx.ConnectError as error:
            raise EmbeddingFailure(
                "runtime_unavailable", "Ollama is not reachable"
            ) from error
        except httpx.HTTPError as error:
            raise EmbeddingFailure(
                "inference_failed", "Ollama HTTP request failed"
            ) from error
        duration = perf_counter() - started
        raw_vectors = (
            response.get("embeddings")
            if isinstance(response, Mapping)
            else getattr(response, "embeddings", None)
        )
        if not isinstance(raw_vectors, Sequence) or isinstance(
            raw_vectors, (str, bytes)
        ):
            raise EmbeddingFailure(
                "invalid_vector_count", "provider omitted embedding vectors"
            )
        if len(raw_vectors) != len(encoded):
            raise EmbeddingFailure(
                "invalid_vector_count", "provider returned the wrong vector count"
            )

        vectors: list[tuple[float, ...]] = []
        raw_norms: list[float] = []
        final_norms: list[float] = []
        for raw in raw_vectors:
            if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
                raise EmbeddingFailure(
                    "invalid_vector", "provider returned a non-vector value"
                )
            if len(raw) != self._space.dimensions:
                raise EmbeddingFailure(
                    "dimension_mismatch", "provider vector dimension changed"
                )
            if any(
                not isinstance(value, Real) or isinstance(value, bool) for value in raw
            ):
                raise EmbeddingFailure(
                    "invalid_vector", "provider returned a nonnumeric value"
                )
            values = tuple(float(value) for value in raw)
            if any(not math.isfinite(value) for value in values):
                raise EmbeddingFailure(
                    "invalid_vector", "provider returned a nonfinite value"
                )
            raw_norm = _norm(values)
            if not math.isfinite(raw_norm) or raw_norm == 0:
                raise EmbeddingFailure(
                    "zero_norm", "provider returned a zero-norm vector"
                )
            converted = tuple(_float32(value) for value in values)
            converted_norm = _norm(converted)
            if not math.isfinite(converted_norm) or converted_norm == 0:
                raise EmbeddingFailure(
                    "zero_norm", "float32 conversion produced a zero-norm vector"
                )
            normalized = tuple(_float32(value / converted_norm) for value in converted)
            vectors.append(normalized)
            raw_norms.append(raw_norm)
            final_norms.append(_norm(normalized))

        return self._result(
            tuple(vectors),
            tuple(hashlib.sha256(item.encode("utf-8")).hexdigest() for item in encoded),
            tuple(raw_norms),
            mode,
            sum(len(text) for text in texts),
            duration,
            tuple(final_norms),
            response,
        )

    def _verify_model_digest(self) -> None:
        """Reject a moved model tag when the client can inspect local tags."""
        list_models = getattr(self._client, "list", None)
        if list_models is None:
            return
        try:
            response = list_models()
        except ResponseError as error:
            status = getattr(error, "status_code", None)
            raise EmbeddingFailure(
                "runtime_unavailable", f"Ollama model identity check failed ({status})"
            ) from error
        except httpx.HTTPError as error:
            raise EmbeddingFailure(
                "runtime_unavailable",
                "Ollama is not reachable for model identity check",
            ) from error
        models = getattr(response, "models", ())
        row = next(
            (
                item
                for item in models
                if getattr(item, "model", None) == self._space.model_name
                or (
                    isinstance(item, Mapping)
                    and item.get("name") == self._space.model_name
                )
            ),
            None,
        )
        digest = getattr(row, "digest", None) if row is not None else None
        if isinstance(row, Mapping):
            digest = row.get("digest")
        if digest is None:
            raise EmbeddingFailure(
                "model_unavailable", "configured Ollama model tag is not installed"
            )
        if digest != self._space.model_digest:
            raise EmbeddingFailure(
                "model_identity_mismatch",
                "Ollama model tag no longer matches its configured digest",
            )

    def _result(
        self,
        vectors: tuple[tuple[float, ...], ...],
        fingerprints: tuple[str, ...],
        raw_norms: tuple[float, ...],
        mode: Literal["query", "documents"],
        character_count: int,
        duration: float,
        final_norms: tuple[float, ...] | None = None,
        provider_response: object | None = None,
    ) -> EmbeddingBatchResult:
        count = len(vectors)
        if isinstance(provider_response, Mapping):
            provider_values = provider_response
        else:
            provider_values = {
                name: getattr(provider_response, name, None)
                for name in (
                    "total_duration",
                    "load_duration",
                    "prompt_eval_count",
                )
            }
        provider_total = provider_values.get("total_duration")
        provider_load = provider_values.get("load_duration")
        provider_tokens = provider_values.get("prompt_eval_count")
        has_provider_observation = any(
            value is not None
            for value in (provider_total, provider_load, provider_tokens)
        )
        return EmbeddingBatchResult(
            embedding_space_id=self._space.identity,
            mode=mode,
            vectors=vectors,
            encoded_input_sha256=fingerprints,
            raw_vector_norms=raw_norms,
            final_vector_norms=final_norms or (),
            observation=EmbeddingObservation(
                mode=mode,
                requested_input_count=count,
                returned_vector_count=count,
                batch_count=int(count > 0),
                input_character_count=character_count,
                output_dimensions=self._space.dimensions,
                approximate_raw_vector_bytes=count * self._space.dimensions * 4,
                wall_duration_seconds=duration,
                provider_duration_seconds=(
                    float(provider_total) / 1_000_000_000
                    if provider_total is not None
                    else None
                ),
                model_load_duration_seconds=(
                    float(provider_load) / 1_000_000_000
                    if provider_load is not None
                    else None
                ),
                provider_token_count=(
                    int(provider_tokens) if provider_tokens is not None else None
                ),
                provider_resource_status=(
                    "reported" if has_provider_observation else "unavailable"
                ),
            ),
        )
