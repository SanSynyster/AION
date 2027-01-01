"""Lazy local PyTorch providers for MiniLM and Qwen3 reranking."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Literal

from aion.retrieval.reranking.contracts import (
    PairScore,
    PairScoringRequest,
    RerankerConfiguration,
    RerankerModelIdentity,
    RerankingResult,
    RuntimeObservations,
    ScoringFailure,
    TruncationObservation,
)

MINILM_MODEL_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"
MINILM_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
QWEN_MODEL_ID = "Qwen/Qwen3-Reranker-0.6B"
QWEN_REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
QWEN_DEFAULT_INSTRUCTION = "Given a scientific claim, retrieve passages that provide evidence relevant to assessing the claim, including supporting or contradicting evidence."


def _digest(value: object) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _rss_bytes() -> int | None:
    try:
        value = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(os.getpid())], text=True
        )
        return int(value.strip()) * 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _mps_memory(torch, device: str) -> tuple[int | None, int | None]:
    if device != "mps" or not hasattr(torch, "mps"):
        return None, None
    try:
        return int(torch.mps.current_allocated_memory()), int(
            torch.mps.driver_allocated_memory()
        )
    except (AttributeError, RuntimeError):
        return None, None


def _plain_token_ids(tokenizer, text: str) -> list[int]:
    """Count raw tokens without triggering the tokenizer's max-length warning."""
    previous_limit = getattr(tokenizer, "model_max_length", None)
    if previous_limit is not None:
        tokenizer.model_max_length = 1_000_000_000
    try:
        return list(
            tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        )
    finally:
        if previous_limit is not None:
            tokenizer.model_max_length = previous_limit


def _model_identity(
    model_id: str, revision: str, architecture: str, license: str
) -> RerankerModelIdentity:
    """Read the pinned local snapshot without contacting the Hub."""
    try:
        from huggingface_hub import snapshot_download

        root = Path(
            snapshot_download(model_id, revision=revision, local_files_only=True)
        )
    except (ImportError, OSError, RuntimeError, ValueError):
        # Providers can still be constructed in offline contract tests. The load
        # step gives the structured actionable missing-snapshot error.
        root = Path()
    config_path = root / "config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    tokenizer_files = []
    weight_files = []
    if root.is_dir():
        for name in sorted(
            (
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "vocab.txt",
                "merges.txt",
                "vocab.json",
            )
        ):
            path = root / name
            if path.is_file():
                raw = path.read_bytes()
                tokenizer_files.append((name, hashlib.sha256(raw).hexdigest()))
        for path in sorted((*root.glob("*.safetensors"), *root.glob("*.bin"))):
            weight_files.append((path.name, path.stat().st_size))
    return RerankerModelIdentity(
        model_id=model_id,
        revision=revision,
        architecture=(config.get("architectures") or [architecture])[0],
        license=license,
        config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest()
        if config_path.is_file()
        else _digest({"model": model_id, "revision": revision}),
        tokenizer_identity=_digest(tokenizer_files)
        if tokenizer_files
        else f"{model_id}@{revision}:tokenizer-pending",
        tokenizer_files_sha256=tuple(tokenizer_files),
        weight_files=tuple(weight_files),
        config_summary=tuple(
            (key, str(config[key]))
            for key in (
                "model_type",
                "num_labels",
                "max_position_embeddings",
                "max_sequence_length",
                "hidden_size",
                "num_hidden_layers",
                "vocab_size",
            )
            if key in config
        ),
        parameter_count=(
            sum(config.get("num_parameters", {}).values())
            if isinstance(config.get("num_parameters"), dict)
            else config.get("num_parameters")
        ),
    )


class LocalRerankerProvider:
    """Shared request validation, batching and all-or-nothing result policy."""

    model_id: str
    revision: str
    architecture: str
    license: str = "apache-2.0"

    def __init__(
        self,
        *,
        device: Literal["cpu", "mps"] = "cpu",
        max_sequence_length: int = 512,
        truncation_policy: Literal[
            "reject_if_truncated_v1", "preserve_query_truncate_document_v1"
        ] = "preserve_query_truncate_document_v1",
        precision: Literal["float32", "float16", "bfloat16"] = "float32",
        output_transform: Literal["raw", "sigmoid"] = "raw",
        instruction: str | None = None,
        model=None,
        tokenizer=None,
        torch_module=None,
    ) -> None:
        if self.model_id != QWEN_MODEL_ID and output_transform != "raw":
            raise ValueError(
                "output_transform is only supported by the Qwen yes/no scoring path"
            )
        self.device = device
        self.max_sequence_length = max_sequence_length
        self.truncation_policy = truncation_policy
        self.precision = precision
        self.output_transform = output_transform
        self.instruction = instruction
        self._model = model
        self._tokenizer = tokenizer
        self._torch = torch_module
        self._load_seconds: float | None = None
        self._load_reported = False
        self._rss_before_load_bytes: int | None = None
        self._rss_after_load_bytes: int | None = None
        self._mps_allocated_before_load_bytes: int | None = None
        self._mps_allocated_after_load_bytes: int | None = None
        self.identity = _model_identity(
            self.model_id, self.revision, self.architecture, self.license
        )
        algorithm = (
            "qwen3_yes_no_next_token_v1"
            if self.model_id == QWEN_MODEL_ID
            else "sequence_classification_scalar_v1"
        )
        fmt = (
            "qwen3_scientific_instruction_chat_v1"
            if self.model_id == QWEN_MODEL_ID
            else "tokenizer_pair_query_preserved_v1"
        )
        self.configuration = RerankerConfiguration(
            model=self.identity,
            scoring_algorithm=algorithm,
            formatting_id=fmt,
            instruction=(instruction or QWEN_DEFAULT_INSTRUCTION)
            if self.model_id == QWEN_MODEL_ID
            else None,
            max_sequence_length=max_sequence_length,
            truncation_policy=truncation_policy,
            output_semantics=(
                "raw_yes_minus_no_logit_v1"
                if output_transform == "raw" and self.model_id == QWEN_MODEL_ID
                else "sigmoid_of_yes_minus_no_logit_v1"
                if self.model_id == QWEN_MODEL_ID
                else "raw_scalar_logit_v1"
            ),
            precision=precision,
        )

    def _load(self) -> None:
        if (
            self._model is not None
            and self._tokenizer is not None
            and self._torch is not None
        ):
            return
        started = time.perf_counter()
        self._rss_before_load_bytes = _rss_bytes()
        try:
            import torch
            from huggingface_hub import snapshot_download
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise _ProviderError(
                "missing_dependency",
                "Install local reranking dependencies with `uv sync --extra rerank`.",
                exc,
            ) from exc
        if self.device == "mps" and not torch.backends.mps.is_available():
            raise _ProviderError(
                "backend_unavailable", "PyTorch MPS is unavailable in this environment."
            )
        self._mps_allocated_before_load_bytes, _ = _mps_memory(torch, self.device)
        try:
            model_path = snapshot_download(
                self.model_id, revision=self.revision, local_files_only=True
            )
        except (
            RuntimeError,
            ValueError,
            TypeError,
            IndexError,
            KeyError,
            OSError,
        ) as exc:
            raise _ProviderError(
                "model_load_failure",
                f"Pinned model snapshot is unavailable locally: {self.model_id}@{self.revision}",
                exc,
            ) from exc
        try:
            self._torch = torch
            self._tokenizer = AutoTokenizer.from_pretrained(
                model_path, local_files_only=True, trust_remote_code=False
            )
            if self.model_id == QWEN_MODEL_ID:
                from transformers import AutoModelForCausalLM

                dtype = {
                    "float32": torch.float32,
                    "float16": torch.float16,
                    "bfloat16": torch.bfloat16,
                }[self.precision]
                self._model = (
                    AutoModelForCausalLM.from_pretrained(
                        model_path,
                        dtype=dtype,
                        local_files_only=True,
                        trust_remote_code=False,
                    )
                    .to(self.device)
                    .eval()
                )
            else:
                from sentence_transformers import CrossEncoder

                dtype = {
                    "float32": torch.float32,
                    "float16": torch.float16,
                    "bfloat16": torch.bfloat16,
                }[self.precision]
                self._model = CrossEncoder(
                    model_path,
                    device=self.device,
                    max_length=self.max_sequence_length,
                    activation_fn=torch.nn.Identity(),
                    model_kwargs={"dtype": dtype},
                    local_files_only=True,
                    trust_remote_code=False,
                )
                self._tokenizer = self._model.tokenizer
            model_config = (
                self._model.config
                if self.model_id == QWEN_MODEL_ID
                else self._model.model.config
            )
            supported_limit = getattr(
                model_config,
                "max_position_embeddings",
                getattr(model_config, "max_sequence_length", self.max_sequence_length),
            )
            if self.max_sequence_length > supported_limit:
                raise _ProviderError(
                    "invalid_input",
                    f"Configured sequence limit {self.max_sequence_length} exceeds model limit {supported_limit}.",
                )
        except _ProviderError:
            raise
        except ImportError as exc:
            raise _ProviderError(
                "missing_dependency",
                "Install local reranking dependencies with `uv sync --extra rerank`.",
                exc,
            ) from exc
        except Exception as exc:
            raise _ProviderError(
                "model_load_failure",
                f"Could not load {self.model_id} on {self.device}.",
                exc,
            ) from exc
        self.identity = self.identity.model_copy(
            update={
                "parameter_count": sum(
                    parameter.numel() for parameter in self._parameters()
                )
            }
        )
        self._load_seconds = time.perf_counter() - started
        self._rss_after_load_bytes = _rss_bytes()
        self._mps_allocated_after_load_bytes, _ = _mps_memory(torch, self.device)

    def _parameters(self):
        if self.model_id == QWEN_MODEL_ID:
            return self._model.parameters()
        return self._model.model.parameters()

    def score(self, request: PairScoringRequest) -> RerankingResult:
        if (
            request.configuration.configuration_identity
            != self.configuration.configuration_identity
        ):
            return self._failed(
                "invalid_input",
                "Request configuration does not match this provider instance.",
                query=request.query,
            )
        if not request.candidates:
            return RerankingResult(
                status="succeeded",
                query=request.query,
                model_identity=self.identity,
                configuration_identity=self.configuration.configuration_identity,
                scores=(),
                runtime=RuntimeObservations(
                    device=self.device,
                    backend="pytorch",
                    precision=self.precision,
                    batch_size=request.batch_size,
                    pair_count=0,
                    input_formatting_seconds=0,
                    tokenization_seconds=0,
                    forward_seconds=0,
                    output_conversion_seconds=0,
                    total_seconds=0,
                ),
            )
        started_all = time.perf_counter()
        try:
            self._load()
        except _ProviderError as exc:
            return self._failed(exc.category, str(exc), exc.cause, query=request.query)
        torch = self._torch
        rss_before = _rss_bytes()
        mps_before, _ = _mps_memory(torch, self.device)
        observations: list[TruncationObservation] = []
        values: list[float] = []
        formatting_seconds = tokenization_seconds = forward_seconds = output_seconds = (
            transfer_seconds
        ) = 0.0
        try:
            if self.model_id == QWEN_MODEL_ID:
                self._tokenizer.padding_side = "left"
            for start in range(0, len(request.candidates), request.batch_size):
                batch = request.candidates[start : start + request.batch_size]
                t0 = time.perf_counter()
                try:
                    if self.model_id == QWEN_MODEL_ID:
                        encoded, batch_observations, batch_formatting = (
                            self._qwen_encode(request.query, batch)
                        )
                    else:
                        encoded, batch_observations, batch_formatting = (
                            self._minilm_encode(request.query, batch)
                        )
                except _ProviderError:
                    raise
                except Exception as exc:
                    raise _ProviderError(
                        "tokenization_failure",
                        f"Could not tokenize query/candidates: {exc}",
                        exc,
                    ) from exc
                batch_elapsed = time.perf_counter() - t0
                formatting_seconds += batch_formatting
                tokenization_seconds += max(0.0, batch_elapsed - batch_formatting)
                observations.extend(batch_observations)
                t1 = time.perf_counter()
                encoded = {key: value.to(self.device) for key, value in encoded.items()}
                self._sync()
                transfer_seconds += time.perf_counter() - t1
                t2 = time.perf_counter()
                with torch.inference_mode():
                    if self.model_id == QWEN_MODEL_ID:
                        logits = self._model(**encoded).logits[:, -1, :]
                        yes_id, no_id = self._yes_no_ids()
                        raw = logits[:, yes_id] - logits[:, no_id]
                        if self.output_transform == "sigmoid":
                            raw = torch.sigmoid(raw)
                    else:
                        # The wrapper applies the configured Identity activation
                        # here; unlike predict(), this avoids label conversion.
                        raw = self._model(encoded)["scores"]
                        if raw.ndim == 2:
                            raw = raw[:, 0]
                self._sync()
                forward_seconds += time.perf_counter() - t2
                t3 = time.perf_counter()
                chunk_values = raw.detach().float().cpu().tolist()
                if len(chunk_values) != len(batch) or any(
                    not torch.isfinite(torch.tensor(x)).item() for x in chunk_values
                ):
                    raise _ProviderError(
                        "invalid_output",
                        "Model returned a non-finite score or incorrect score count.",
                    )
                values.extend(float(x) for x in chunk_values)
                output_seconds += time.perf_counter() - t3
            if len(values) != len(request.candidates):
                raise _ProviderError(
                    "invalid_output",
                    "Model output count did not match candidate count.",
                )
        except _ProviderError as exc:
            return self._failed(exc.category, str(exc), exc.cause, query=request.query)
        except ValueError as exc:
            category = (
                "truncation_rejected"
                if "truncat" in str(exc).lower()
                else "tokenization_failure"
            )
            return self._failed(category, str(exc), exc, query=request.query)
        # Backend-specific exceptions are not stable across supported torch releases.
        except Exception as exc:  # noqa: BLE001
            return self._failed(
                "scoring_failure",
                f"Pair scoring failed on {self.device}: {exc}",
                exc,
                query=request.query,
            )
        semantics = self.configuration.output_semantics
        order = sorted(
            range(len(values)),
            key=lambda idx: (
                -values[idx],
                request.candidates[idx].original_rank or idx + 1,
                request.candidates[idx].candidate_id,
            ),
        )
        ranks = {idx: rank for rank, idx in enumerate(order, 1)}
        scores = tuple(
            PairScore(
                candidate=candidate,
                score=values[idx],
                score_semantics=semantics,
                score_rank=ranks[idx],
                truncation=observations[idx],
            )
            for idx, candidate in enumerate(request.candidates)
        )
        mps_after, mps_driver = _mps_memory(torch, self.device)
        runtime = RuntimeObservations(
            device=self.device,
            backend="sentence-transformers-cross-encoder"
            if self.model_id != QWEN_MODEL_ID
            else "transformers-causal-lm",
            precision=self.precision,
            batch_size=request.batch_size,
            pair_count=len(request.candidates),
            model_load_seconds=(
                self._load_seconds if not self._load_reported else None
            ),
            torch_version=torch.__version__,
            transformers_version=__import__("transformers").__version__,
            sentence_transformers_version=(
                __import__("sentence_transformers").__version__
                if self.model_id != QWEN_MODEL_ID
                else None
            ),
            input_formatting_seconds=formatting_seconds,
            tokenization_seconds=tokenization_seconds,
            device_transfer_seconds=transfer_seconds,
            forward_seconds=forward_seconds,
            output_conversion_seconds=output_seconds,
            total_seconds=time.perf_counter() - started_all,
            process_rss_before_bytes=rss_before,
            process_rss_after_bytes=_rss_bytes(),
            mps_allocated_before_bytes=mps_before,
            mps_allocated_after_bytes=mps_after,
            mps_driver_allocated_after_bytes=mps_driver,
        )
        self._load_reported = True
        return RerankingResult(
            status="succeeded",
            query=request.query,
            model_identity=self.identity,
            configuration_identity=self.configuration.configuration_identity,
            scores=scores,
            runtime=runtime,
        )

    def _sync(self) -> None:
        if self.device == "mps":
            self._torch.mps.synchronize()

    def _minilm_encode(self, query: str, candidates):
        tokenizer = self._tokenizer
        limit = self.max_sequence_length
        format_started = time.perf_counter()
        queries = [query] * len(candidates)
        documents = [candidate.text for candidate in candidates]
        formatting_seconds = time.perf_counter() - format_started
        query_only = _plain_token_ids(tokenizer, query)
        query_only_count = len(query_only) + tokenizer.num_special_tokens_to_add(
            pair=True
        )
        if query_only_count > limit:
            raise _ProviderError(
                "invalid_input",
                f"Query with pair special tokens needs {query_only_count} tokens but limit is {limit}; queries are never truncated.",
            )
        doc_counts = [len(_plain_token_ids(tokenizer, c.text)) for c in candidates]
        encoded = tokenizer(
            queries,
            documents,
            add_special_tokens=True,
            truncation="only_second",
            max_length=limit,
            padding=True,
            return_tensors="pt",
        )
        special = tokenizer.num_special_tokens_to_add(pair=True)
        qcount = len(_plain_token_ids(tokenizer, query))
        effective = encoded["attention_mask"].sum(dim=1).tolist()
        obs = []
        for i, total in enumerate(effective):
            after = max(0, int(total) - qcount - special)
            original_input_tokens = qcount + doc_counts[i] + special
            truncated = original_input_tokens > limit
            if truncated and self.truncation_policy == "reject_if_truncated_v1":
                raise _ProviderError(
                    "truncation_rejected",
                    f"Candidate {candidates[i].candidate_id} requires {original_input_tokens} tokens; configured limit is {limit}.",
                )
            obs.append(
                TruncationObservation(
                    original_input_tokens=original_input_tokens,
                    effective_input_tokens=int(total),
                    sequence_limit=limit,
                    truncated=truncated,
                    query_tokens=qcount,
                    document_tokens_before=doc_counts[i],
                    document_tokens_after=min(doc_counts[i], after),
                    policy=self.truncation_policy,
                )
            )
        return encoded, obs, formatting_seconds

    def _qwen_encode(self, query: str, candidates):
        tokenizer = self._tokenizer
        limit = self.max_sequence_length
        format_started = time.perf_counter()
        prefix = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        instruction = self.instruction or QWEN_DEFAULT_INSTRUCTION
        lead = f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: "
        formatting_seconds = time.perf_counter() - format_started
        pre = tokenizer.encode(prefix + lead, add_special_tokens=False)
        tail = tokenizer.encode(suffix, add_special_tokens=False)
        query_tokens = _plain_token_ids(tokenizer, query)
        if len(pre) + len(tail) > limit:
            raise _ProviderError(
                "invalid_input",
                f"Qwen system/instruction/query tokens require {len(pre) + len(tail)} tokens; limit is {limit}.",
            )
        budget = limit - len(pre) - len(tail)
        input_ids = []
        obs = []
        for candidate in candidates:
            doc = _plain_token_ids(tokenizer, candidate.text)
            was_truncated = len(doc) > budget
            if was_truncated and self.truncation_policy == "reject_if_truncated_v1":
                raise _ProviderError(
                    "truncation_rejected",
                    f"Candidate {candidate.candidate_id} requires {len(pre) + len(doc) + len(tail)} Qwen tokens; limit is {limit}.",
                )
            used = doc[:budget]
            row = pre + used + tail
            input_ids.append(row)
            obs.append(
                TruncationObservation(
                    original_input_tokens=len(pre) + len(doc) + len(tail),
                    effective_input_tokens=len(row),
                    sequence_limit=limit,
                    truncated=was_truncated,
                    query_tokens=len(query_tokens),
                    document_tokens_before=len(doc),
                    document_tokens_after=len(used),
                    policy=self.truncation_policy,
                )
            )
        encoded = tokenizer.pad(
            {"input_ids": input_ids}, padding=True, return_tensors="pt"
        )
        encoded["attention_mask"] = (
            encoded["input_ids"] != tokenizer.pad_token_id
        ).long()
        return encoded, obs, formatting_seconds

    def _yes_no_ids(self):
        tokenizer = self._tokenizer
        yes_id = tokenizer.convert_tokens_to_ids("yes")
        no_id = tokenizer.convert_tokens_to_ids("no")
        if (
            yes_id is None
            or no_id is None
            or yes_id == tokenizer.unk_token_id
            or no_id == tokenizer.unk_token_id
        ):
            raise _ProviderError(
                "model_load_failure",
                "Tokenizer does not expose the expected single-token yes/no IDs.",
            )
        if tokenizer.encode("yes", add_special_tokens=False) != [
            yes_id
        ] or tokenizer.encode("no", add_special_tokens=False) != [no_id]:
            raise _ProviderError(
                "model_load_failure",
                "Qwen yes/no labels are not single tokenizer tokens.",
            )
        return yes_id, no_id

    def _failed(self, category, message, cause=None, *, query):
        return RerankingResult(
            status="failed",
            query=query,
            model_identity=self.identity,
            configuration_identity=self.configuration.configuration_identity,
            failure=ScoringFailure(
                category=category,
                message=message,
                exception_type=type(cause).__name__ if cause is not None else None,
            ),
        )


class _ProviderError(Exception):
    def __init__(self, category, message, cause=None):
        super().__init__(message)
        self.category = category
        self.cause = cause


class MiniLMCrossEncoder(LocalRerankerProvider):
    model_id = MINILM_MODEL_ID
    revision = MINILM_REVISION
    architecture = "MiniLM-L6 sequence-classification cross-encoder"


class Qwen3Reranker(LocalRerankerProvider):
    model_id = QWEN_MODEL_ID
    revision = QWEN_REVISION
    architecture = "Qwen3-0.6B causal-LM yes/no reranker"
