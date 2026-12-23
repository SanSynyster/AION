"""Read-only, provenance-preserving imports of historical evaluation artifacts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from aion.evaluation.evaluators import (
    ExecutionObservations,
    ExecutionOutcome,
    OperationObservation,
    OperationStatus,
)


def _canonical(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


class HistoricalCriterionRecord(BaseModel):
    """A criterion value exactly as recorded by a historical artifact."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    criterion_id: str
    recorded_value: JsonValue
    historical_evaluator_id: str | None = None
    reference_limitations: tuple[str, ...] = ()


class HistoricalObservation(BaseModel):
    """Imported record envelope; it is not a new execution or reassessment."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    schema_version: int = Field(default=1, ge=1, le=1)
    observation_id: str
    artifact_id: str
    artifact_path: str
    artifact_record_ordinal: int = Field(ge=1)
    historical_experiment_id: str
    benchmark_id: str | None = None
    case_id: str | None = None
    architecture_id: str | None = None
    trial_or_pairing_id: str | None = None
    record_kind: str = "historical_execution_or_assessment"
    historical: bool = True
    original_record: JsonValue
    criterion_records: tuple[HistoricalCriterionRecord, ...] = ()
    limitations: tuple[str, ...] = ()


class HistoricalImport(BaseModel):
    """Deterministic import result over one immutable source artifact."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    schema_version: int = Field(default=1, ge=1, le=1)
    artifact_id: str
    artifact_path: str
    artifact_sha256: str
    historical_experiment_id: str
    observations: tuple[HistoricalObservation, ...]


def to_execution_observations(
    historical: HistoricalObservation,
) -> ExecutionObservations | None:
    """Project only explicit historical answer/tool facts into evaluator input.

    The stable `historical:` reference is an import projection identity, not a
    source-system execution ID. Missing tool history stays incomplete/unknown.
    """
    raw = historical.original_record
    if not isinstance(raw, dict) or historical.architecture_id is None:
        return None
    status_text = str(
        raw.get("terminal_status", raw.get("termination_status", "unknown"))
    ).casefold()
    execution_outcome = {
        "completed": ExecutionOutcome.SUCCEEDED,
        "succeeded": ExecutionOutcome.SUCCEEDED,
        "failed": ExecutionOutcome.FAILED,
        "error": ExecutionOutcome.FAILED,
        "pending": ExecutionOutcome.PENDING,
        "interrupted": ExecutionOutcome.INTERRUPTED,
        "uncertain": ExecutionOutcome.UNCERTAIN,
    }.get(status_text, ExecutionOutcome.UNKNOWN)
    operation_rows: object = raw.get("tool_calls", raw.get("tool_execution_trace", ()))
    operations: list[OperationObservation] = []
    if isinstance(operation_rows, list):
        for index, item in enumerate(operation_rows, start=1):
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                continue
            outcome = str(item.get("status", "unknown")).casefold()
            operation_status = {
                "success": OperationStatus.COMPLETED,
                "succeeded": OperationStatus.COMPLETED,
                "completed": OperationStatus.COMPLETED,
                "failed": OperationStatus.FAILED,
                "error": OperationStatus.FAILED,
                "rejected": OperationStatus.REJECTED,
                "pending": OperationStatus.PENDING,
                "unresolved": OperationStatus.UNRESOLVED,
            }.get(outcome, OperationStatus.UNKNOWN)
            operation_id = item.get(
                "id", item.get("tool_call_id", item.get("result_call_id"))
            )
            operations.append(
                OperationObservation(
                    operation_id=(
                        str(operation_id)
                        if operation_id is not None
                        else f"historical-operation-{index}"
                    ),
                    operation=item["name"],
                    status=operation_status,
                    arguments=item.get("arguments")
                    if isinstance(item.get("arguments"), dict)
                    else None,
                    result=item.get("result"),
                    source_record_id=str(operation_id)
                    if operation_id is not None
                    else None,
                )
            )
    completeness = raw.get("trace_complete")
    if not isinstance(completeness, bool):
        completeness = None
    answer = raw.get("final_answer")
    return ExecutionObservations(
        architecture_id=historical.architecture_id,
        execution_reference=f"historical:{historical.observation_id}",
        execution_outcome=execution_outcome,
        answer=answer if isinstance(answer, str) else None,
        operation_observations=tuple(operations),
        operation_history_complete=completeness,
        authoritative_record_ids=(str(raw["record_id"]),)
        if raw.get("record_id") is not None
        else (),
    )


def import_jsonl_artifact(
    path: str | Path,
    *,
    historical_experiment_id: str,
    benchmark_id: str | None = None,
    case_field: str = "case_id",
    architecture_field: str = "architecture_id",
    trial_fields: tuple[str, ...] = (
        "trial_id",
        "pairing_id",
        "pair_order",
        "execution_order",
    ),
    criterion_field: str | None = None,
    criterion_id_field: str | None = None,
    criterion_value_field: str | None = None,
    historical_evaluator_id_field: str | None = None,
    limitations: tuple[str, ...] = (),
) -> HistoricalImport:
    """Import JSONL without modifying it; IDs include content and row position."""
    source = Path(path)
    content = source.read_bytes()
    text = content.decode("utf-8")
    artifact_sha256 = hashlib.sha256(content).hexdigest()
    try:
        artifact_path = source.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        artifact_path = source.as_posix()
    artifact_id = hashlib.sha256(
        f"{historical_experiment_id}\0{artifact_path}\0{artifact_sha256}".encode()
    ).hexdigest()
    observations: list[HistoricalObservation] = []
    for ordinal, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"malformed JSONL record at {source}:{ordinal}") from error
        if not isinstance(raw, dict):
            raise TypeError(
                f"historical JSONL record at {source}:{ordinal} is not an object"
            )
        trial_or_pairing_id = next(
            (str(raw[key]) for key in trial_fields if raw.get(key) is not None), None
        )
        criteria: list[HistoricalCriterionRecord] = []
        if criterion_field is not None and isinstance(
            raw.get(criterion_field), Mapping
        ):
            criteria = [
                HistoricalCriterionRecord(criterion_id=str(key), recorded_value=value)
                for key, value in sorted(raw[criterion_field].items())
            ]
        elif (
            criterion_id_field is not None
            and criterion_value_field is not None
            and raw.get(criterion_id_field) is not None
            and criterion_value_field in raw
        ):
            criteria = [
                HistoricalCriterionRecord(
                    criterion_id=str(raw[criterion_id_field]),
                    recorded_value=raw[criterion_value_field],
                    historical_evaluator_id=(
                        str(raw[historical_evaluator_id_field])
                        if historical_evaluator_id_field is not None
                        and raw.get(historical_evaluator_id_field) is not None
                        else None
                    ),
                    reference_limitations=tuple(
                        item
                        for item in raw.get("limitations", ())
                        if isinstance(item, str)
                    ),
                )
            ]
        row_digest = hashlib.sha256(_canonical(raw).encode("utf-8")).hexdigest()
        observation_id = hashlib.sha256(
            f"{artifact_id}\0{ordinal}\0{row_digest}".encode()
        ).hexdigest()
        observations.append(
            HistoricalObservation(
                observation_id=observation_id,
                artifact_id=artifact_id,
                artifact_path=artifact_path,
                artifact_record_ordinal=ordinal,
                historical_experiment_id=historical_experiment_id,
                benchmark_id=benchmark_id,
                case_id=str(raw[case_field])
                if raw.get(case_field) is not None
                else None,
                architecture_id=(
                    str(raw[architecture_field])
                    if raw.get(architecture_field) is not None
                    else str(raw["configuration_label"])
                    if raw.get("configuration_label") is not None
                    else None
                ),
                trial_or_pairing_id=trial_or_pairing_id,
                original_record=raw,
                criterion_records=tuple(criteria),
                limitations=limitations,
            )
        )
    return HistoricalImport(
        artifact_id=artifact_id,
        artifact_path=artifact_path,
        artifact_sha256=artifact_sha256,
        historical_experiment_id=historical_experiment_id,
        observations=tuple(observations),
    )


def deduplicate_historical_imports(
    imports: Iterable[HistoricalImport],
) -> tuple[HistoricalObservation, ...]:
    """Collapse repeated imports by stable observation identity, preserving order."""
    unique: dict[str, HistoricalObservation] = {}
    for imported in imports:
        for observation in imported.observations:
            unique.setdefault(observation.observation_id, observation)
    return tuple(unique.values())


def serialize_historical_import(imported: HistoricalImport) -> str:
    """Return deterministic JSON for a historical import envelope."""
    return _canonical(imported.model_dump(mode="json")) + "\n"


def deserialize_historical_import(value: str) -> HistoricalImport:
    try:
        raw = json.loads(value)
    except json.JSONDecodeError as error:
        raise ValueError("historical import JSON is malformed") from error
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ValueError("unsupported or malformed historical import schema")
    return HistoricalImport.model_validate_json(value)
