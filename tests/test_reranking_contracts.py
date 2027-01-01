from __future__ import annotations

import builtins
import hashlib

import pytest
from pydantic import ValidationError

from aion.retrieval.reranking.contracts import (
    PairScore,
    PairScoringRequest,
    RerankerConfiguration,
    RerankerModelIdentity,
    RerankingCandidate,
    RerankingResult,
    RuntimeExecutionIdentity,
    TruncationObservation,
    pair_score_identity,
)
from aion.retrieval.reranking.providers import MiniLMCrossEncoder, Qwen3Reranker


def _configuration():
    model = RerankerModelIdentity(
        model_id="test/model",
        revision="a" * 40,
        architecture="test sequence classifier",
        license="apache-2.0",
        config_sha256="b" * 64,
        tokenizer_identity="test-tokenizer-v1",
    )
    return RerankerConfiguration(
        model=model,
        scoring_algorithm="sequence_classification_scalar_v1",
        formatting_id="tokenizer_pair_query_preserved_v1",
        max_sequence_length=512,
        truncation_policy="reject_if_truncated_v1",
        output_semantics="raw_scalar_logit_v1",
    )


def test_candidate_fingerprint_is_exact_text_and_validated():
    text = "A scientific passage."
    candidate = RerankingCandidate(candidate_id="c1", text=text)
    assert candidate.text_sha256 == hashlib.sha256(text.encode()).hexdigest()
    with pytest.raises(ValidationError, match="fingerprint"):
        RerankingCandidate(candidate_id="c1", text=text, text_sha256="0" * 64)


def test_configuration_identity_is_stable_and_semantic():
    config = _configuration()
    assert config.configuration_identity == _configuration().configuration_identity
    changed = config.model_copy(update={"instruction": "new instruction"})
    assert changed.configuration_identity != config.configuration_identity


def test_pair_score_identity_ignores_candidate_rank_and_id_but_keeps_text():
    config = _configuration()
    one = RerankingCandidate(candidate_id="one", text="same", original_rank=1)
    two = RerankingCandidate(candidate_id="two", text="same", original_rank=99)
    execution = RuntimeExecutionIdentity(
        backend="pytorch",
        device="cpu",
        precision="float32",
        torch_version="2.16",
        transformers_version="4.57.6",
    )
    key = pair_score_identity("q", one, config, execution)
    assert key == pair_score_identity("q", two, config, execution)
    assert key != pair_score_identity("different", one, config, execution)
    assert key != pair_score_identity(
        "q", one.model_copy(update={"text": "other"}), config, execution
    )
    assert key != pair_score_identity(
        "q", one, config, execution.model_copy(update={"device": "mps"})
    )


def test_request_rejects_duplicate_candidate_ids_and_invalid_batch():
    config = _configuration()
    with pytest.raises(ValidationError, match="unique"):
        PairScoringRequest(
            query="q",
            candidates=(
                RerankingCandidate(candidate_id="x", text="a"),
                RerankingCandidate(candidate_id="x", text="b"),
            ),
            configuration=config,
        )
    with pytest.raises(ValidationError):
        PairScoringRequest(query="q", candidates=(), configuration=config, batch_size=0)


def test_empty_scoring_pool_succeeds_without_loading_optional_runtime():
    provider = MiniLMCrossEncoder()
    result = provider.score(
        PairScoringRequest(
            query="claim", candidates=(), configuration=provider.configuration
        )
    )
    assert result.status == "succeeded"
    assert result.scores == ()
    assert provider._model is None


def test_failed_result_cannot_contain_partial_scores():
    provider = Qwen3Reranker()
    score = PairScore(
        candidate=RerankingCandidate(candidate_id="c", text="text"),
        score=0.2,
        score_semantics="raw_yes_minus_no_logit_v1",
        score_rank=1,
        truncation=TruncationObservation(
            original_input_tokens=4,
            effective_input_tokens=4,
            sequence_limit=512,
            truncated=False,
            query_tokens=1,
            document_tokens_before=1,
            document_tokens_after=1,
            policy="preserve_query_truncate_document_v1",
        ),
    )
    with pytest.raises(ValidationError, match="partial"):
        RerankingResult(
            status="failed",
            query="fixture query",
            model_identity=provider.identity,
            configuration_identity=provider.configuration.configuration_identity,
            scores=(score,),
            failure={"category": "scoring_failure", "message": "failed"},
        )


def test_providers_default_to_explicit_cpu_and_model_score_semantics():
    mini = MiniLMCrossEncoder()
    qwen = Qwen3Reranker(max_sequence_length=512)
    assert mini.device == "cpu"
    assert mini.configuration.output_semantics == "raw_scalar_logit_v1"
    assert qwen.configuration.output_semantics == "raw_yes_minus_no_logit_v1"
    assert qwen.configuration.instruction


class _Ids:
    def __init__(self, text):
        self.ids = [
            3 if word == "yes" else 4 if word == "no" else index + 10
            for index, word in enumerate(text.split())
        ]


class _Mask:
    def long(self):
        return self


class _Matrix:
    def __init__(self, rows):
        self.rows = rows

    def __ne__(self, _value):
        return _Mask()


class _FakeTokenizer:
    pad_token_id = 0
    unk_token_id = 999

    def __init__(self):
        self.backend_tokenizer = None
        self.padding_side = "right"

    def encode(self, text, add_special_tokens=False):
        return _Ids(text).ids

    def __call__(self, text, add_special_tokens=False, truncation=False):
        return {"input_ids": self.encode(text, add_special_tokens=add_special_tokens)}

    def pad(self, batch, padding=True, return_tensors=None):
        width = max(map(len, batch["input_ids"]))
        rows = [[0] * (width - len(row)) + row for row in batch["input_ids"]]
        return {"input_ids": _Matrix(rows)}

    def convert_tokens_to_ids(self, token):
        return 3 if token == "yes" else 4


def test_qwen_instruction_format_truncation_and_yes_no_token_ids():
    provider = Qwen3Reranker(max_sequence_length=512)
    provider._tokenizer = _FakeTokenizer()
    candidate = RerankingCandidate(candidate_id="long", text="result " * 700)
    encoded, observations, formatting_seconds = provider._qwen_encode(
        "Does it work?", (candidate,)
    )
    assert "input_ids" in encoded
    assert provider._tokenizer.padding_side == "right"  # set by score, not formatter
    assert observations[0].truncated is True
    assert observations[0].effective_input_tokens == 512
    assert (
        observations[0].document_tokens_after < observations[0].document_tokens_before
    )
    assert formatting_seconds >= 0
    assert provider._yes_no_ids() == (3, 4)


def test_qwen_strict_truncation_fails_before_model_scoring():
    provider = Qwen3Reranker(
        max_sequence_length=512, truncation_policy="reject_if_truncated_v1"
    )
    provider._tokenizer = _FakeTokenizer()
    candidate = RerankingCandidate(candidate_id="long", text="result " * 700)
    with pytest.raises(Exception, match="requires .* tokens"):
        provider._qwen_encode("Does it work?", (candidate,))


def test_missing_optional_dependency_is_a_structured_failure(monkeypatch):
    original_import = builtins.__import__

    def without_torch(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("blocked for test")
        return original_import(name, *args, **kwargs)

    provider = MiniLMCrossEncoder()
    monkeypatch.setattr(builtins, "__import__", without_torch)
    result = provider.score(
        PairScoringRequest(
            query="q",
            candidates=(RerankingCandidate(candidate_id="c", text="passage"),),
            configuration=provider.configuration,
        )
    )
    assert result.status == "failed"
    assert result.failure.category == "missing_dependency"
    assert "uv sync --extra rerank" in result.failure.message
