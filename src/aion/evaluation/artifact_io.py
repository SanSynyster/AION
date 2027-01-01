"""Read compact compressed scientific JSON while preserving logical artifact paths."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any


def artifact_path(path: Path) -> Path:
    """Resolve an uncompressed logical path to its tracked gzip form if needed."""
    if path.exists():
        return path
    compressed = path.with_name(path.name + ".gz")
    if compressed.exists():
        return compressed
    raise FileNotFoundError(path)


def artifact_exists(path: Path) -> bool:
    """Whether a logical artifact exists in raw or compressed form."""
    return path.exists() or path.with_name(path.name + ".gz").exists()


def artifact_bytes(path: Path) -> bytes:
    resolved = artifact_path(path)
    if resolved.suffix == ".gz":
        with gzip.open(resolved, "rb") as stream:
            return stream.read()
    return resolved.read_bytes()


def load_json(path: Path) -> Any:
    return json.loads(artifact_bytes(path))


def artifact_sha256(path: Path) -> str:
    return hashlib.sha256(artifact_bytes(path)).hexdigest()
