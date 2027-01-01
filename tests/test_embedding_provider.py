from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
from ollama import ResponseError

from aion.retrieval.embeddings import (
    EmbeddingFailure,
    EmbeddingSpaceConfig,
    OllamaEmbeddingProvider,
)

DIGEST = "1" * 64


def space(**changes):
    values = {
        "model_name": "synthetic-embed:tag",
        "model_digest": DIGEST,
        "runtime_identity": "ollama-test",
        "dimensions": 3,
        "document_policy_id": "doc-prefix-v1",
        "document_prefix": "document: ",
        "query_policy_id": "query-prefix-v1",
        "query_prefix": "query: ",
        "maximum_input_tokens": 100,
    }
    return EmbeddingSpaceConfig(**(values | changes))


class FakeClient:
    def __init__(self, vectors=None, error=None):
        self.vectors = vectors or [[3.0, 4.0, 0.0]]
        self.error = error
        self.calls = []

    def embed(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return {"embeddings": self.vectors}


def test_embedding_space_identity_is_stable_and_output_sensitive():
    first = space()
    assert first.identity == space().identity
    assert first.identity != space(model_digest="2" * 64).identity
    assert first.identity != space(dimensions=2).identity
    assert first.identity != space(query_prefix="query-v2: ").identity
    assert first.identity != space(provider_options=(("num_ctx", 100),)).identity


def test_embedding_identity_does_not_depend_on_chat_model_configuration():
    first = space()
    from aion.config import ModelConfig

    ModelConfig(model_name="qwen3:14b")
    assert first.identity == space().identity


def test_document_batch_and_query_apply_policy_once_and_keep_order():
    client = FakeClient(vectors=[[3.0, 4.0, 0.0], [0.0, 0.0, 2.0]])
    provider = OllamaEmbeddingProvider(space(), client)
    result = provider.embed_document_batch(("alpha", "beta"))
    assert client.calls[0]["input"] == ["document: alpha", "document: beta"]
    assert client.calls[0]["truncate"] is False
    assert client.calls[0]["options"] == {}
    assert result.mode == "documents"
    assert len(result.vectors) == 2
    assert result.vectors[0] == pytest.approx((0.6, 0.8, 0.0))
    assert result.vectors[1] == pytest.approx((0.0, 0.0, 1.0))
    client.vectors = [[3.0, 4.0, 0.0]]
    query = provider.embed_query_result("alpha")
    assert client.calls[1]["input"] == ["query: alpha"]
    assert query.observation.requested_input_count == 1
    assert result.observation.batch_count == 1
    assert result.observation.approximate_raw_vector_bytes == 24
    assert result.observation.provider_resource_status == "unavailable"
    assert provider.embed_query("alpha") == pytest.approx((0.6, 0.8, 0.0))
    assert provider.embed_documents(["alpha"]) == [pytest.approx((0.6, 0.8, 0.0))]


def test_empty_batch_is_noop_blank_query_rejected_and_whitespace_document_preserved():
    client = FakeClient()
    provider = OllamaEmbeddingProvider(space(), client)
    empty = provider.embed_document_batch(())
    assert empty.vectors == ()
    assert empty.observation.batch_count == 0
    assert not client.calls
    with pytest.raises(EmbeddingFailure) as error:
        provider.embed_query_result("  ")
    assert error.value.category == "invalid_input"
    result = provider.embed_document_batch(("\n",))
    assert result.encoded_input_sha256
    assert client.calls[-1]["input"] == ["document: \n"]


@pytest.mark.parametrize(
    ("vectors", "category"),
    [
        ([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], "invalid_vector_count"),
        ([[1.0, 2.0]], "dimension_mismatch"),
        ([[1.0, math.nan, 2.0]], "invalid_vector"),
        ([[1.0, math.inf, 2.0]], "invalid_vector"),
        ([[0.0, 0.0, 0.0]], "zero_norm"),
        ([["1", 0.0, 0.0]], "invalid_vector"),
    ],
)
def test_invalid_provider_vectors_fail_structurally(vectors, category):
    provider = OllamaEmbeddingProvider(space(), FakeClient(vectors=vectors))
    with pytest.raises(EmbeddingFailure) as error:
        provider.embed_query_result("query")
    assert error.value.category == category


def test_provider_errors_are_structured_without_exposing_raw_error_text():
    class Broken:
        def embed(self, **kwargs):
            raise OSError("private host path or details")

    # Unexpected programming errors are not hidden behind an unqualified catch.
    with pytest.raises(OSError):
        OllamaEmbeddingProvider(space(), Broken()).embed_query_result("hello")

    class MissingModel(FakeClient):
        def embed(self, **kwargs):
            raise ResponseError("model missing", status_code=404)

    with pytest.raises(EmbeddingFailure) as error:
        OllamaEmbeddingProvider(space(), MissingModel()).embed_query_result("hello")
    assert error.value.category == "model_unavailable"
    assert "model missing" not in str(error.value)


def test_result_serializes_and_revalidates():
    result = OllamaEmbeddingProvider(space(), FakeClient()).embed_query_result("hello")
    restored = type(result).model_validate_json(result.model_dump_json())
    assert restored == result


def test_provider_digest_is_checked_when_client_can_list_models():
    class ListingFake(FakeClient):
        def list(self):
            return SimpleNamespace(
                models=[SimpleNamespace(model="synthetic-embed:tag", digest="2" * 64)]
            )

    with pytest.raises(EmbeddingFailure) as error:
        OllamaEmbeddingProvider(space(), ListingFake()).embed_query_result("hello")
    assert error.value.category == "model_identity_mismatch"


def test_provider_response_duration_and_token_count_are_reported_when_present():
    class MeasuredFake(FakeClient):
        def embed(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(
                embeddings=[[1.0, 0.0, 0.0]],
                total_duration=2_000_000_000,
                load_duration=500_000_000,
                prompt_eval_count=7,
            )

    result = OllamaEmbeddingProvider(space(), MeasuredFake()).embed_query_result(
        "hello"
    )
    assert result.observation.provider_duration_seconds == 2.0
    assert result.observation.model_load_duration_seconds == 0.5
    assert result.observation.provider_token_count == 7
    assert result.observation.provider_resource_status == "reported"


@pytest.mark.parametrize(
    ("message", "category"),
    [
        ("input exceeds context length of 2048 tokens", "input_limit_exceeded"),
        ("invalid option: dimensions must be supported", "invalid_request"),
        ("request could not be processed", "invalid_request"),
    ],
)
def test_http_400_error_categories_are_specific_without_exposing_request_text(
    message, category
):
    client = FakeClient(error=ResponseError(message, status_code=400))
    with pytest.raises(EmbeddingFailure) as error:
        OllamaEmbeddingProvider(space(), client).embed_query_result("private query")
    assert error.value.category == category
    assert "private query" not in str(error.value)
