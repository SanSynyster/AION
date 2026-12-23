"""Explicit optional LangSmith configuration; credentials are never model fields."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, field_validator

ObservabilityMode = Literal["local_only", "hosted", "disabled"]
PayloadCapturePolicy = Literal["hide_inputs_outputs"]


class ObservabilityConfig(BaseModel):
    """Per-execution configuration; hosted tracing is never ambiently enabled."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    mode: ObservabilityMode = "local_only"
    project_name: str | None = None
    api_endpoint: str | None = None
    workspace_id: str | None = None
    tags: tuple[str, ...] = ()
    payload_capture: PayloadCapturePolicy = "hide_inputs_outputs"

    @field_validator("project_name", "workspace_id")
    @classmethod
    def compact_identifier(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"[A-Za-z0-9._:-]{1,120}", value):
            raise ValueError("value must be a compact identifier")
        return value

    @field_validator("tags")
    @classmethod
    def safe_tags(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not re.fullmatch(r"[A-Za-z0-9._:-]{1,80}", tag) for tag in value):
            raise ValueError("tags must be compact identifiers")
        if len(value) != len(set(value)):
            raise ValueError("tags must be unique")
        return value

    @field_validator("api_endpoint")
    @classmethod
    def valid_api_endpoint(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("api_endpoint must be an absolute HTTP(S) URL")
        if parsed.username or parsed.password:
            raise ValueError("api_endpoint must not contain credentials")
        return value.rstrip("/")


class ResolvedObservabilityConfig(BaseModel):
    """Non-secret resolved view. It intentionally has no credential field."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    requested_mode: ObservabilityMode
    effective_mode: Literal["local_only", "hosted", "disabled"]
    project_name: str | None = None
    api_endpoint: str | None = None
    workspace_id: str | None = None
    configuration_fallback: str | None = None


def _first(environment: Mapping[str, str], *names: str) -> str | None:
    return next((environment[name] for name in names if environment.get(name)), None)


def _hosted_api_key(environment: Mapping[str, str]) -> str | None:
    """Return a key only to the call site constructing an explicitly requested client."""
    return _first(environment, "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY")


def resolve_observability(
    config: ObservabilityConfig,
    *,
    environment: Mapping[str, str] | None = None,
) -> ResolvedObservabilityConfig:
    """Apply explicit app config, then relevant SDK env defaults, without ambient activation."""
    if config.mode == "disabled":
        return ResolvedObservabilityConfig(
            requested_mode="disabled", effective_mode="disabled"
        )
    if config.mode == "local_only":
        return ResolvedObservabilityConfig(
            requested_mode="local_only", effective_mode="local_only"
        )

    env = os.environ if environment is None else environment
    project = config.project_name or _first(
        env, "LANGSMITH_PROJECT", "LANGCHAIN_PROJECT"
    )
    endpoint = config.api_endpoint or _first(
        env, "LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT"
    )
    workspace = config.workspace_id or _first(env, "LANGSMITH_WORKSPACE_ID")
    reason = (
        "missing_api_key"
        if _hosted_api_key(env) is None
        else "missing_project_name"
        if project is None
        else None
    )
    return ResolvedObservabilityConfig(
        requested_mode="hosted",
        effective_mode="local_only" if reason else "hosted",
        project_name=project,
        api_endpoint=endpoint,
        workspace_id=workspace,
        configuration_fallback=reason,
    )


def hosted_api_key_for_explicit_request(
    config: ObservabilityConfig,
    resolved: ResolvedObservabilityConfig,
    *,
    environment: Mapping[str, str] | None = None,
) -> str:
    """Retrieve the credential only after hosted activation and validation."""
    if config.mode != "hosted" or resolved.effective_mode != "hosted":
        raise ValueError(
            "hosted credentials are available only after explicit activation"
        )
    env = os.environ if environment is None else environment
    key = _hosted_api_key(env)
    if key is None:  # Defensive against the environment changing after resolution.
        raise ValueError("hosted API key is unavailable")
    return key
