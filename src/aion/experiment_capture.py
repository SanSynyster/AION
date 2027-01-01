"""Small append-only JSONL capture helper for local generation diagnostics."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def token_counts(value: object) -> tuple[int | None, int | None]:
    """Read token counts from the response contract that actually exposes them."""
    if isinstance(value, Mapping) and "raw" in value:
        value = value["raw"]
    usage = getattr(value, "usage_metadata", None)
    if isinstance(usage, Mapping):
        return usage.get("input_tokens"), usage.get("output_tokens")
    observations = getattr(value, "observations", None)
    if observations is not None:
        return (
            getattr(observations, "input_tokens", None),
            getattr(observations, "output_tokens", None),
        )
    metadata = (
        value.get("response_metadata")
        if isinstance(value, Mapping)
        else getattr(value, "response_metadata", None)
    )
    if isinstance(metadata, Mapping):
        return metadata.get("prompt_eval_count"), metadata.get("eval_count")
    return None, None


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


class JsonlCapture:
    """Append one durable call record and reject duplicate IDs on resume."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.completed_ids: set[str] = set()
        if self.path.exists():
            for line_number, line in enumerate(self.path.read_text().splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    self.completed_ids.add(row["call_id"])
                except (ValueError, KeyError, TypeError) as error:
                    raise ValueError(
                        f"invalid capture row at line {line_number}"
                    ) from error

    def append(
        self,
        call_id: str,
        *,
        result: object = None,
        error: BaseException | None = None,
        provider_invocation_started: bool | None = None,
        provider_response_received: bool | None = None,
        failure_stage_detail: str | None = None,
        **fields: object,
    ) -> None:
        if call_id in self.completed_ids:
            raise ValueError(f"call ID already captured: {call_id}")
        input_tokens, output_tokens = (
            token_counts(result) if result is not None else (None, None)
        )
        raw_result = result.get("raw") if isinstance(result, Mapping) else result
        raw = getattr(raw_result, "content", None) if raw_result is not None else None
        metadata = (
            getattr(raw_result, "response_metadata", None)
            if raw_result is not None
            else None
        )
        if error is None:
            status = "returned"
            failure_stage = None
        elif failure_stage_detail is not None:
            status_by_stage = {
                "local_preparation": "local_failed",
                "provider_invocation": "provider_failed",
                "retrieval_backend": "retrieval_failed",
                "post_response_processing": "post_response_failed",
                "result_serialization": "result_serialization_failed",
                "capture_persistence": "capture_persistence_failed",
                "unknown": "failed_stage_unknown",
            }
            if failure_stage_detail not in status_by_stage:
                raise ValueError(f"unsupported failure stage: {failure_stage_detail}")
            status = status_by_stage[failure_stage_detail]
            failure_stage = failure_stage_detail
        elif provider_invocation_started is False:
            status = "local_failed"
            failure_stage = "pre_invocation"
        elif result is not None:
            status = "post_response_failed"
            failure_stage = "post_response"
        elif provider_invocation_started is True:
            status = "provider_failed"
            failure_stage = "provider_invocation"
        else:
            # Historical callers that do not report call-boundary state cannot
            # establish whether an exception came from local work or the provider.
            status = "failed_stage_unknown"
            failure_stage = "unavailable"
        row = {
            **_jsonable(fields),
            "call_id": call_id,
            "status": status,
            "failure_stage": failure_stage,
            "failure_stage_detail": failure_stage_detail or failure_stage,
            "provider_invocation_started": provider_invocation_started,
            "provider_response_received": provider_response_received,
            "failure_type": type(error).__name__ if error is not None else None,
            "failure_message": str(error) if error is not None else None,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "raw_content": _jsonable(raw),
            "response_metadata": _jsonable(metadata),
            "result": _jsonable(result),
        }
        encoded = json.dumps(
            row, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(encoded + "\n")
            stream.flush()
        self.completed_ids.add(call_id)
