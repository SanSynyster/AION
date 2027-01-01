"""Small append-only store for resumable experimental pair scores.

This is deliberately an artifact helper, not a corpus database or a general
experiment manager. Records are successful, execution-compatible pair scores;
canonical candidate provenance belongs to the calling experiment.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from aion.retrieval.reranking.contracts import (
    PairScore,
    RuntimeExecutionIdentity,
    pair_score_identity,
)


class StoredPairScore(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    pair_identity: str
    score: FiniteFloat
    score_semantics: str
    truncation: dict
    original_execution_identity: RuntimeExecutionIdentity
    original_runtime: dict
    original_provider_seconds: float = Field(ge=0)


class PairScoreStore:
    """Append-only JSONL score store with protocol-bound resume semantics."""

    HEADER = "aion_pair_score_store_v1"

    def __init__(self, path: str | Path, *, protocol_identity: str):
        if not protocol_identity:
            raise ValueError("protocol identity is required")
        self.path = Path(path)
        self.protocol_identity = protocol_identity
        self._records: dict[str, StoredPairScore] = {}
        self._lookup_seconds = 0.0
        self._hits = 0
        self._new = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self._read_existing()
        else:
            header = {
                "record_type": "header",
                "schema": self.HEADER,
                "protocol_identity": protocol_identity,
            }
            descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(json.dumps(header, sort_keys=True) + "\n")
                stream.flush()
                os.fsync(stream.fileno())

    def _read_existing(self) -> None:
        try:
            with self.path.open(encoding="utf-8") as stream:
                header = json.loads(next(stream))
                if header != {
                    "record_type": "header",
                    "schema": self.HEADER,
                    "protocol_identity": self.protocol_identity,
                }:
                    raise ValueError("score store protocol/schema is incompatible")
                for number, line in enumerate(stream, 2):
                    if not line.strip():
                        continue
                    raw = json.loads(line)
                    if raw.get("record_type") != "score":
                        raise ValueError(f"invalid score record at line {number}")
                    item = StoredPairScore.model_validate(raw["score_record"])
                    if item.pair_identity != raw.get("pair_identity"):
                        raise ValueError(f"pair identity mismatch at line {number}")
                    previous = self._records.get(item.pair_identity)
                    if previous is not None and previous != item:
                        raise ValueError(
                            f"conflicting duplicate score record at line {number}"
                        )
                    self._records[item.pair_identity] = item
        except (StopIteration, json.JSONDecodeError, KeyError) as exc:
            raise ValueError("score store is malformed or incomplete") from exc

    @property
    def lookup_seconds(self) -> float:
        return self._lookup_seconds

    @property
    def hit_count(self) -> int:
        return self._hits

    @property
    def new_count(self) -> int:
        return self._new

    @property
    def record_count(self) -> int:
        return len(self._records)

    def get(self, identity: str) -> StoredPairScore | None:
        started = perf_counter()
        result = self._records.get(identity)
        self._lookup_seconds += perf_counter() - started
        if result is not None:
            self._hits += 1
        return result

    def append(
        self,
        pair: PairScore,
        *,
        query: str,
        configuration,
        execution_identity: RuntimeExecutionIdentity,
        runtime,
        provider_seconds: float,
    ) -> str:
        identity = pair_score_identity(
            query, pair.candidate, configuration, execution_identity
        )
        record = StoredPairScore(
            pair_identity=identity,
            score=pair.score,
            score_semantics=pair.score_semantics,
            truncation=pair.truncation.model_dump(mode="json"),
            original_execution_identity=execution_identity,
            original_runtime=runtime.model_dump(mode="json"),
            original_provider_seconds=provider_seconds,
        )
        previous = self._records.get(identity)
        if previous is not None:
            if previous != record:
                raise ValueError("new score conflicts with an existing pair score")
            return identity
        line = {
            "record_type": "score",
            "pair_identity": identity,
            "score_record": record.model_dump(mode="json"),
        }
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self._records[identity] = record
        self._new += 1
        return identity

    def compatible_score(
        self,
        query: str,
        candidate,
        configuration,
        execution_identity: RuntimeExecutionIdentity,
    ) -> StoredPairScore | None:
        identity = pair_score_identity(
            query, candidate, configuration, execution_identity
        )
        return self.get(identity)

    def import_compatible_records(
        self,
        records: list[StoredPairScore] | tuple[StoredPairScore, ...],
        *,
        expected_identities: set[str],
    ) -> int:
        """Copy successful records whose complete pair identity was requested.

        This supports a new versioned experiment store reusing immutable records
        from an older protocol-bound store. Compatibility is established by the
        caller computing ``expected_identities`` with the current query, text,
        model/configuration and execution identity. Records outside that exact
        set are ignored; no source store is modified.
        """
        imported = 0
        for record in records:
            if record.pair_identity not in expected_identities:
                continue
            if record.original_execution_identity is None:
                raise ValueError("score record has no execution identity")
            previous = self._records.get(record.pair_identity)
            if previous is not None:
                if previous != record:
                    raise ValueError("conflicting duplicate score record during import")
                continue
            line = {
                "record_type": "score",
                "pair_identity": record.pair_identity,
                "score_record": record.model_dump(mode="json"),
            }
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(
                    json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n"
                )
                stream.flush()
                os.fsync(stream.fileno())
            self._records[record.pair_identity] = record
            imported += 1
        return imported


def pair_identity_fingerprint(identities: list[str] | tuple[str, ...]) -> str:
    """Compact deterministic manifest fingerprint for a set of requested pairs."""
    payload = "\n".join(sorted(identities)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
