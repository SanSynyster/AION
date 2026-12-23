"""Small local runner for reproducible case/architecture evaluation."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from aion.evaluation.contracts import (
    BenchmarkDefinition,
    RuntimeTaskInput,
    benchmark_content_fingerprint,
)
from aion.evaluation.evaluators import (
    DeterministicEvaluator,
    EvaluationReport,
    EvaluatorExecutionStatus,
    ExecutionObservations,
    SemanticEvaluator,
)
from aion.observability.contracts import ExecutionTrace
from aion.observability.metrics import ResourceSummary
from aion.observability.timing import LatencySummary


def _digest(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


class CapturedExecutionStatus(StrEnum):
    COMPLETED = "completed"
    PARTIAL = "partial"
    SETUP_FAILURE = "setup_failure"
    EXECUTION_FAILURE = "execution_failure"
    INTERRUPTED = "interrupted"
    UNCERTAIN = "uncertain"
    UNSUPPORTED = "unsupported"


class AdapterExecution(BaseModel):
    """Execution adapter result; it never contains evaluator-only case data."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    status: CapturedExecutionStatus
    observations: ExecutionObservations | None = None
    trace: ExecutionTrace | None = None
    diagnostic_code: str | None = None
    diagnostic_message: str | None = None


class ArchitectureAdapter(Protocol):
    architecture_id: str
    execution_configuration_id: str

    def execute(
        self,
        runtime_input: RuntimeTaskInput,
        execution_configuration: Mapping[str, JsonValue],
        dependencies: Mapping[str, object],
    ) -> AdapterExecution: ...


class CallableArchitectureAdapter:
    """Thin adapter for an existing architecture function or production wrapper."""

    def __init__(
        self,
        architecture_id: str,
        execution_configuration_id: str,
        execute: Callable[
            [RuntimeTaskInput, Mapping[str, JsonValue], Mapping[str, object]],
            AdapterExecution,
        ],
    ):
        self.architecture_id = architecture_id
        self.execution_configuration_id = execution_configuration_id
        self._execute = execute

    def execute(
        self,
        runtime_input: RuntimeTaskInput,
        execution_configuration: Mapping[str, JsonValue],
        dependencies: Mapping[str, object],
    ) -> AdapterExecution:
        return self._execute(runtime_input, execution_configuration, dependencies)


class ExplicitScheduleEntry(BaseModel):
    """One caller-approved case/architecture/trial position."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    case_id: str = Field(min_length=1)
    architecture_id: str = Field(min_length=1)
    trial_id: str = Field(min_length=1)


class EvaluationRunConfig(BaseModel):
    """Frozen run description, excluding credentials and runtime dependencies."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    run_id: str = Field(min_length=1)
    benchmark_id: str = Field(min_length=1)
    benchmark_content_version: str | None = None
    benchmark_fingerprint: str = Field(min_length=1)
    selected_case_ids: tuple[str, ...]
    architecture_ids: tuple[str, ...]
    execution_configuration_ids: dict[str, str]
    execution_configurations: dict[str, dict[str, JsonValue]] = Field(
        default_factory=dict
    )
    evaluator_configuration_id: str = "aion-deterministic-v1"
    evaluator_configuration: dict[str, JsonValue] = Field(default_factory=dict)
    architecture_order: tuple[str, ...] | None = None
    explicit_schedule: tuple[ExplicitScheduleEntry, ...] | None = None
    repetitions: tuple[str, ...] = ("trial-1",)
    deterministic_fixture: bool = True
    configuration_provenance: tuple[str, ...] = ()
    relevant_model_provider_ids: dict[str, str] = Field(default_factory=dict)
    resource_limits: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def no_credential_fields(self) -> EvaluationRunConfig:
        prohibited = {
            "api_key",
            "access_token",
            "refresh_token",
            "password",
            "secret",
            "credentials",
            "authorization",
            "bearer_token",
            "private_key",
        }

        def inspect(value: object) -> None:
            if isinstance(value, Mapping):
                for key, nested in value.items():
                    normalized = str(key).casefold().replace("-", "_")
                    if normalized in prohibited or normalized.endswith("_api_key"):
                        raise ValueError(
                            "credentials must not be stored in evaluation configuration"
                        )
                    inspect(nested)
            elif isinstance(value, (tuple, list)):
                for nested in value:
                    inspect(nested)

        inspect(self.execution_configurations)
        inspect(self.evaluator_configuration)
        inspect(self.resource_limits)
        return self

    def validate_against(self, benchmark: BenchmarkDefinition) -> None:
        if self.benchmark_id != benchmark.benchmark_id:
            raise ValueError("run benchmark ID does not match supplied benchmark")
        if self.benchmark_content_version != benchmark.content_version:
            raise ValueError("run benchmark version does not match supplied benchmark")
        if self.benchmark_fingerprint != benchmark_content_fingerprint(benchmark):
            raise ValueError(
                "run benchmark fingerprint does not match supplied benchmark"
            )
        available = {case.case_id for case in benchmark.cases}
        if not self.selected_case_ids or len(set(self.selected_case_ids)) != len(
            self.selected_case_ids
        ):
            raise ValueError("selected case IDs must be non-empty and unique")
        if set(self.selected_case_ids) - available:
            raise ValueError("run selects case IDs absent from the benchmark")
        if not self.architecture_ids or len(set(self.architecture_ids)) != len(
            self.architecture_ids
        ):
            raise ValueError("architecture IDs must be non-empty and unique")
        if any(
            not item.strip()
            for item in (
                *self.selected_case_ids,
                *self.architecture_ids,
                *self.repetitions,
            )
        ):
            raise ValueError(
                "case, architecture and trial identifiers must not be blank"
            )
        if set(self.execution_configuration_ids) != set(self.architecture_ids):
            raise ValueError("each selected architecture needs a configuration ID")
        if any(
            not value.strip() for value in self.execution_configuration_ids.values()
        ):
            raise ValueError("execution configuration IDs must not be blank")
        if self.architecture_order is not None and set(self.architecture_order) != set(
            self.architecture_ids
        ):
            raise ValueError("architecture order must contain selected architectures")
        if not self.repetitions or len(set(self.repetitions)) != len(self.repetitions):
            raise ValueError("trial identities must be non-empty and unique")
        if self.explicit_schedule is not None:
            identities = [
                (row.case_id, row.architecture_id, row.trial_id)
                for row in self.explicit_schedule
            ]
            expected = {
                (case_id, architecture_id, trial_id)
                for case_id in self.selected_case_ids
                for architecture_id in self.architecture_ids
                for trial_id in self.repetitions
            }
            if len(identities) != len(set(identities)):
                raise ValueError("explicit schedule contains duplicate execution slots")
            if set(identities) != expected or len(identities) != len(expected):
                raise ValueError(
                    "explicit schedule must contain every selected case/architecture/trial exactly once"
                )

    def fingerprint(self) -> str:
        return _digest(self.model_dump(mode="json"))


class ScheduleSlot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    run_id: str
    case_id: str
    architecture_id: str
    trial_id: str
    order: int = Field(ge=0)
    capture_kind: str = "independent_execution"

    @property
    def slot_id(self) -> str:
        return _digest(
            (
                self.run_id,
                self.case_id,
                self.architecture_id,
                self.trial_id,
                self.capture_kind,
            )
        )[:24]


def deterministic_schedule(config: EvaluationRunConfig) -> tuple[ScheduleSlot, ...]:
    """Interleave architectures by case with an explicit, stable order."""
    if config.explicit_schedule is not None:
        return tuple(
            ScheduleSlot(
                run_id=config.run_id,
                case_id=row.case_id,
                architecture_id=row.architecture_id,
                trial_id=row.trial_id,
                order=order,
            )
            for order, row in enumerate(config.explicit_schedule)
        )
    architecture_order = config.architecture_order or config.architecture_ids
    rows = []
    for case_index, case_id in enumerate(config.selected_case_ids):
        for trial_index, trial_id in enumerate(config.repetitions):
            offset = (case_index + trial_index) % len(architecture_order)
            rotated = architecture_order[offset:] + architecture_order[:offset]
            for architecture_id in rotated:
                rows.append((case_id, trial_id, architecture_id))
    return tuple(
        ScheduleSlot(
            run_id=config.run_id,
            case_id=case_id,
            architecture_id=architecture_id,
            trial_id=trial_id,
            order=order,
        )
        for order, (case_id, trial_id, architecture_id) in enumerate(rows)
    )


class ExecutionCapture(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    record_type: str = "execution_capture"
    run_id: str
    config_fingerprint: str
    benchmark_fingerprint: str
    execution_configuration_id: str
    slot: ScheduleSlot
    capture_id: str
    status: CapturedExecutionStatus
    execution_reference: str
    observations: ExecutionObservations | None = None
    execution_trace: ExecutionTrace | None = None
    incremental_verification_trace: ExecutionTrace | None = None
    diagnostic_code: str | None = None
    diagnostic_message: str | None = None
    source_capture_id: str | None = None
    paired_from_execution_reference: str | None = None
    research_resource_summary: ResourceSummary | None = None
    research_latency_summary: LatencySummary | None = None
    incremental_verification_latency_summary: LatencySummary | None = None
    incremental_verification_resource_summary: ResourceSummary | None = None


class EvaluationRunManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    record_type: str = "run_manifest"
    schema_version: int = 1
    run_id: str
    config_fingerprint: str
    benchmark_fingerprint: str
    config: EvaluationRunConfig
    validated_schedule: tuple[ScheduleSlot, ...] = ()


class EvaluationJournalRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    record_type: str = "evaluation_result"
    run_id: str
    config_fingerprint: str
    benchmark_fingerprint: str
    slot_id: str
    capture_id: str
    report: EvaluationReport | None = None
    evaluator_status: EvaluatorExecutionStatus
    evaluator_diagnostic: str | None = None


def build_manual_review_packet(
    benchmark: BenchmarkDefinition,
    captures: Sequence[ExecutionCapture],
    evaluation_records: Sequence[EvaluationJournalRecord] = (),
) -> dict[str, JsonValue]:
    """Build a compact review view from durable captures without executing work.

    This is a projection only: it does not rerun an architecture or evaluator,
    and benchmark reference data remains separate from runtime observations.
    """
    cases = {case.case_id: case for case in benchmark.cases}
    evaluations: dict[str, EvaluationJournalRecord] = {}
    for row in evaluation_records:
        if row.capture_id in evaluations:
            raise ValueError(
                "multiple evaluation records reference one capture; select an explicit evaluation before packet generation"
            )
        evaluations[row.capture_id] = row
    rows: list[dict[str, JsonValue]] = []
    for capture in captures:
        case = cases.get(capture.slot.case_id)
        if case is None:
            raise ValueError(
                f"capture references case absent from benchmark: {capture.slot.case_id}"
            )
        observation = capture.observations
        evaluation = evaluations.get(capture.capture_id)
        rows.append(
            {
                "review_id": f"{capture.slot.case_id}:{capture.slot.architecture_id}:{capture.slot.trial_id}",
                "case_id": capture.slot.case_id,
                "architecture_id": capture.slot.architecture_id,
                "trial_id": capture.slot.trial_id,
                "capture_id": capture.capture_id,
                "execution_reference": capture.execution_reference,
                "question": case.runtime_input.question,
                "candidate_answer": observation.answer if observation else None,
                "execution_status": capture.status.value,
                "diagnostic_code": capture.diagnostic_code,
                "criteria": [row.model_dump(mode="json") for row in case.criteria],
                "reference_status": (
                    case.expected_outcome.reference_status.value
                    if case.expected_outcome
                    else None
                ),
                "known_reference_limitations": list(case.known_reference_limitations),
                "deterministic_assessments": (
                    [
                        item.model_dump(mode="json")
                        for item in evaluation.report.assessments
                    ]
                    if evaluation and evaluation.report
                    else []
                ),
                "evaluator_status": (
                    evaluation.evaluator_status.value if evaluation else None
                ),
                "evaluator_diagnostic": (
                    evaluation.evaluator_diagnostic if evaluation else None
                ),
                "evidence_passages": (
                    [
                        item.model_dump(mode="json")
                        for item in observation.evidence_passages
                    ]
                    if observation and observation.evidence_passages is not None
                    else None
                ),
                "citations": (
                    [item.model_dump(mode="json") for item in observation.citations]
                    if observation and observation.citations is not None
                    else None
                ),
                "manual_assessment": "pending",
            }
        )
    return {
        "run_ids": sorted({capture.run_id for capture in captures}),
        "benchmark_id": benchmark.benchmark_id,
        "benchmark_content_version": benchmark.content_version,
        "benchmark_fingerprint": benchmark_content_fingerprint(benchmark),
        "candidates": rows,
    }


JournalRecord = EvaluationRunManifest | ExecutionCapture | EvaluationJournalRecord


class EvaluationJournal:
    """Append-only local JSONL capture/result journal, using existing AION style."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def append(self, record: JournalRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(record.model_dump_json() + "\n")
            stream.flush()

    def load(self) -> tuple[JournalRecord, ...]:
        if not self.path.exists():
            return ()
        records: list[JournalRecord] = []
        for line_number, line in enumerate(
            self.path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                record: JournalRecord
                if payload.get("record_type") == "execution_capture":
                    record = ExecutionCapture.model_validate_json(line)
                elif payload.get("record_type") == "evaluation_result":
                    record = EvaluationJournalRecord.model_validate_json(line)
                elif payload.get("record_type") == "run_manifest":
                    record = EvaluationRunManifest.model_validate_json(line)
                else:
                    raise ValueError("unknown journal record type")
            except (ValueError, TypeError, KeyError) as error:
                raise ValueError(
                    f"invalid evaluation journal row {line_number}"
                ) from error
            records.append(record)
        return tuple(records)


class ReproducibleEvaluationRunner:
    def __init__(
        self,
        benchmark: BenchmarkDefinition,
        config: EvaluationRunConfig,
        adapters: Mapping[str, ArchitectureAdapter],
        journal: EvaluationJournal,
        *,
        evaluator: DeterministicEvaluator | None = None,
        semantic_evaluator: SemanticEvaluator | None = None,
        runtime_dependencies: Mapping[str, object] | None = None,
        experiment_budget=None,
    ):
        config.validate_against(benchmark)
        if set(config.architecture_ids) != set(adapters):
            raise ValueError("adapter IDs must exactly match selected architectures")
        for architecture_id, adapter in adapters.items():
            if adapter.architecture_id != architecture_id:
                raise ValueError("adapter mapping key does not match adapter identity")
            if (
                adapter.execution_configuration_id
                != config.execution_configuration_ids[architecture_id]
            ):
                raise ValueError("adapter execution configuration ID mismatch")
        self.benchmark = benchmark
        self.config = config
        self.adapters = dict(adapters)
        self.journal = journal
        self.evaluator = evaluator or DeterministicEvaluator()
        self.semantic_evaluator = semantic_evaluator
        self.runtime_dependencies = dict(runtime_dependencies or {})
        self.experiment_budget = experiment_budget
        self._validate_existing_journal()
        if not self.journal.load():
            self.journal.append(
                EvaluationRunManifest(
                    run_id=self.config.run_id,
                    config_fingerprint=self.config_fingerprint,
                    benchmark_fingerprint=self.config.benchmark_fingerprint,
                    config=self.config,
                    validated_schedule=deterministic_schedule(self.config),
                )
            )

    @property
    def config_fingerprint(self) -> str:
        return self.config.fingerprint()

    def _validate_existing_journal(self) -> None:
        records = self.journal.load()
        manifests = [row for row in records if isinstance(row, EvaluationRunManifest)]
        if records and len(manifests) != 1:
            raise ValueError("journal must contain exactly one run manifest")
        if manifests and (
            manifests[0].config != self.config
            or manifests[0].config_fingerprint != self.config_fingerprint
        ):
            raise ValueError("journal manifest configuration mismatch")
        if (
            manifests
            and manifests[0].validated_schedule
            and (manifests[0].validated_schedule != deterministic_schedule(self.config))
        ):
            raise ValueError("journal manifest validated schedule mismatch")
        capture_records = [row for row in records if isinstance(row, ExecutionCapture)]
        captures = {row.capture_id: row for row in capture_records}
        if len(captures) != len(capture_records):
            raise ValueError("journal contains duplicate capture identities")
        capture_slots = [row.slot.slot_id for row in capture_records]
        if len(capture_slots) != len(set(capture_slots)):
            raise ValueError("journal contains duplicate execution captures")
        scheduled = {row.slot_id: row for row in deterministic_schedule(self.config)}
        for record in records:
            if isinstance(record, EvaluationRunManifest):
                if (
                    record.run_id != self.config.run_id
                    or record.benchmark_fingerprint != self.config.benchmark_fingerprint
                ):
                    raise ValueError("journal manifest identity mismatch")
                continue
            if record.run_id != self.config.run_id:
                raise ValueError("journal belongs to a different evaluation run")
            if record.config_fingerprint != self.config_fingerprint:
                raise ValueError("journal evaluation configuration mismatch")
            if record.benchmark_fingerprint != self.config.benchmark_fingerprint:
                raise ValueError("journal benchmark fingerprint mismatch")
            if (
                isinstance(record, ExecutionCapture)
                and record.slot.slot_id != record.capture_id
            ):
                raise ValueError("journal capture identity is inconsistent")
            if isinstance(record, ExecutionCapture):
                if record.slot.capture_kind == "independent_execution":
                    if scheduled.get(record.slot.slot_id) != record.slot:
                        raise ValueError(
                            "journal contains a capture outside the run schedule"
                        )
                elif (
                    record.source_capture_id not in captures
                    or record.paired_from_execution_reference is None
                ):
                    raise ValueError("journal paired capture has no source execution")
            if isinstance(record, EvaluationJournalRecord):
                source = captures.get(record.capture_id)
                if source is None or source.slot.slot_id != record.slot_id:
                    raise ValueError(
                        "journal evaluation has no matching execution capture"
                    )

    def _records(self) -> tuple[JournalRecord, ...]:
        return self.journal.load()

    def captures(self) -> tuple[ExecutionCapture, ...]:
        return tuple(
            row for row in self._records() if isinstance(row, ExecutionCapture)
        )

    def evaluations(self) -> tuple[EvaluationJournalRecord, ...]:
        return tuple(
            row for row in self._records() if isinstance(row, EvaluationJournalRecord)
        )

    def _case_map(self):
        return {case.case_id: case for case in self.benchmark.cases}

    def _capture(
        self, slot: ScheduleSlot, execution: AdapterExecution
    ) -> ExecutionCapture:
        observation = execution.observations
        reference = (
            observation.execution_reference
            if observation is not None
            else f"capture:{slot.slot_id}"
        )
        return ExecutionCapture(
            run_id=self.config.run_id,
            config_fingerprint=self.config_fingerprint,
            benchmark_fingerprint=self.config.benchmark_fingerprint,
            execution_configuration_id=self.config.execution_configuration_ids[
                slot.architecture_id
            ],
            slot=slot,
            capture_id=slot.slot_id,
            status=execution.status,
            execution_reference=reference,
            observations=observation,
            execution_trace=execution.trace,
            diagnostic_code=execution.diagnostic_code,
            diagnostic_message=execution.diagnostic_message,
            research_resource_summary=(
                observation.resource_summary if observation is not None else None
            ),
            research_latency_summary=(
                observation.latency_summary if observation is not None else None
            ),
        )

    def _run_adapter(self, slot: ScheduleSlot) -> ExecutionCapture:
        case = self._case_map()[slot.case_id]
        adapter = self.adapters[slot.architecture_id]
        try:
            scope = (
                self.experiment_budget.execution_scope(
                    f"{self.config.run_id}:{slot.slot_id}"
                )
                if self.experiment_budget is not None
                else nullcontext()
            )
            with scope:
                result = adapter.execute(
                    self.benchmark.runtime_input(slot.case_id),
                    self.config.execution_configurations.get(slot.architecture_id, {}),
                    self.runtime_dependencies,
                )
            return self._capture(slot, result)
        except Exception as error:  # noqa: BLE001 - adapter boundary must be journalled
            result = AdapterExecution(
                status=CapturedExecutionStatus.EXECUTION_FAILURE,
                diagnostic_code="adapter_exception",
                diagnostic_message=type(error).__name__,
            )
            capture = self._capture(slot, result)
            if (
                case.applicable_architectures is not None
                and slot.architecture_id not in case.applicable_architectures
            ):
                return capture.model_copy(
                    update={"status": CapturedExecutionStatus.UNSUPPORTED}
                )
            return capture

    def _evaluate_capture(self, capture: ExecutionCapture) -> EvaluationJournalRecord:
        case = self._case_map()[capture.slot.case_id]
        observation = capture.observations
        if observation is None:
            return EvaluationJournalRecord(
                run_id=self.config.run_id,
                config_fingerprint=self.config_fingerprint,
                benchmark_fingerprint=self.config.benchmark_fingerprint,
                slot_id=capture.slot.slot_id,
                capture_id=capture.capture_id,
                report=None,
                evaluator_status=EvaluatorExecutionStatus.UNAVAILABLE,
                evaluator_diagnostic="execution observations unavailable",
            )
        try:
            report = self.evaluator.evaluate(
                case, observation, semantic_evaluator=self.semantic_evaluator
            )
            return EvaluationJournalRecord(
                run_id=self.config.run_id,
                config_fingerprint=self.config_fingerprint,
                benchmark_fingerprint=self.config.benchmark_fingerprint,
                slot_id=capture.slot.slot_id,
                capture_id=capture.capture_id,
                report=report,
                evaluator_status=report.evaluator_status,
            )
        except Exception as error:  # noqa: BLE001 - preserve already journalled capture
            return EvaluationJournalRecord(
                run_id=self.config.run_id,
                config_fingerprint=self.config_fingerprint,
                benchmark_fingerprint=self.config.benchmark_fingerprint,
                slot_id=capture.slot.slot_id,
                capture_id=capture.capture_id,
                report=None,
                evaluator_status=EvaluatorExecutionStatus.FAILED,
                evaluator_diagnostic=type(error).__name__,
            )

    def run(
        self,
        *,
        max_new_captures: int | None = None,
        reevaluate_slot_ids: Sequence[str] = (),
        evaluate_captures: bool = True,
    ) -> None:
        """Execute missing slots, durably capture, then evaluate missing captures."""
        if max_new_captures is not None and max_new_captures < 0:
            raise ValueError("max_new_captures must be non-negative")
        captures = {row.slot.slot_id: row for row in self.captures()}
        scheduled_ids = {row.slot_id for row in deterministic_schedule(self.config)}
        new_count = 0
        for slot in deterministic_schedule(self.config):
            if slot.slot_id in captures:
                continue
            if (
                self.experiment_budget is not None
                and self.experiment_budget.should_stop_scheduling
            ):
                break
            if max_new_captures is not None and new_count >= max_new_captures:
                break
            capture = self._run_adapter(slot)
            self.journal.append(capture)
            captures[slot.slot_id] = capture
            new_count += 1
        if not evaluate_captures:
            return
        evaluated = {row.slot_id for row in self.evaluations()}
        explicitly_reevaluated = set(reevaluate_slot_ids)
        if explicitly_reevaluated - scheduled_ids or explicitly_reevaluated - set(
            captures
        ):
            raise ValueError(
                "reevaluation requires a scheduled independent execution capture"
            )
        for slot in deterministic_schedule(self.config):
            capture = captures.get(slot.slot_id)
            if capture is None or (
                slot.slot_id in evaluated and slot.slot_id not in explicitly_reevaluated
            ):
                continue
            self.journal.append(self._evaluate_capture(capture))

    def record_paired_verification(
        self,
        source_capture_id: str,
        verifier_id: str,
        observations: ExecutionObservations,
        verification_trace: ExecutionTrace | None = None,
    ) -> ExecutionCapture:
        """Capture a verifier projection linked to, not rerun from, one execution."""
        source = next(
            (row for row in self.captures() if row.capture_id == source_capture_id),
            None,
        )
        if source is None or source.observations is None:
            raise ValueError("paired verification requires an existing source capture")
        if observations.paired_from_execution_reference != source.execution_reference:
            raise ValueError("paired observations must point to the source execution")
        if observations.answer != source.observations.answer:
            raise ValueError(
                "paired verification must preserve the source candidate answer"
            )
        slot = ScheduleSlot(
            run_id=self.config.run_id,
            case_id=source.slot.case_id,
            architecture_id=f"paired:{verifier_id}:{source.capture_id}",
            trial_id=source.slot.trial_id,
            order=source.slot.order,
            capture_kind="paired_verification",
        )
        existing = next(
            (row for row in self.captures() if row.slot.slot_id == slot.slot_id),
            None,
        )
        if existing is not None:
            return existing
        paired_observations = observations.model_copy(
            update={
                "resource_summary": source.research_resource_summary,
                "latency_summary": source.research_latency_summary,
            }
        )
        capture = ExecutionCapture(
            run_id=self.config.run_id,
            config_fingerprint=self.config_fingerprint,
            benchmark_fingerprint=self.config.benchmark_fingerprint,
            execution_configuration_id=source.execution_configuration_id,
            slot=slot,
            capture_id=slot.slot_id,
            status=CapturedExecutionStatus.COMPLETED,
            execution_reference=observations.execution_reference,
            observations=paired_observations,
            execution_trace=source.execution_trace,
            incremental_verification_trace=verification_trace,
            source_capture_id=source.capture_id,
            paired_from_execution_reference=source.execution_reference,
            research_resource_summary=source.research_resource_summary,
            research_latency_summary=source.research_latency_summary,
            incremental_verification_latency_summary=observations.latency_summary,
            incremental_verification_resource_summary=observations.resource_summary,
        )
        self.journal.append(capture)
        result = self._evaluate_capture(capture)
        self.journal.append(result)
        return capture

    def aggregate(self) -> EvaluationAggregate:
        schedule = deterministic_schedule(self.config)
        captures = {row.slot.slot_id: row for row in self.captures()}
        evaluations = {row.slot_id: row for row in self.evaluations()}
        schedule_ids = {row.slot_id for row in schedule}
        groups: dict[str, list[EvaluationJournalRecord]] = defaultdict(list)
        for row in evaluations.values():
            # Paired verifier rows are intentionally excluded from architecture arms.
            capture = captures.get(row.slot_id)
            if (
                capture is not None
                and capture.slot.capture_kind == "independent_execution"
            ):
                groups[capture.slot.architecture_id].append(row)
        arm_rows = []
        for architecture_id in self.config.architecture_ids:
            slots = [row for row in schedule if row.architecture_id == architecture_id]
            rows = groups.get(architecture_id, [])
            reports = [row.report for row in rows if row.report is not None]
            criterion_totals: dict[str, dict[str, int]] = defaultdict(
                lambda: defaultdict(int)
            )
            case_map = self._case_map()
            result_by_slot = {row.slot_id: row for row in evaluations.values()}
            for slot in slots:
                case = case_map[slot.case_id]
                evaluation = result_by_slot.get(slot.slot_id)
                assessments = (
                    {item.criterion_id: item for item in evaluation.report.assessments}
                    if evaluation is not None and evaluation.report is not None
                    else {}
                )
                for criterion in case.criteria:
                    applicable = criterion.applicable_architectures is None or (
                        architecture_id in criterion.applicable_architectures
                    )
                    if not applicable:
                        continue
                    total = criterion_totals[criterion.criterion_id]
                    total["applicable"] += 1
                    item = assessments.get(criterion.criterion_id)
                    outcome = item.outcome.value if item is not None else "unassessed"
                    total[outcome] += 1
            criterion_counts = {
                criterion_id: CriterionDenominator(
                    applicable=counts["applicable"],
                    assessed=counts["pass"] + counts["fail"] + counts["partial"],
                    passed=counts["pass"],
                    failed=counts["fail"],
                    unknown=counts["unknown"],
                    unassessed=counts["unassessed"],
                    not_applicable=counts["not_applicable"],
                )
                for criterion_id, counts in criterion_totals.items()
            }
            arm_rows.append(
                ArchitectureAggregate(
                    architecture_id=architecture_id,
                    scheduled=len(slots),
                    captured=len([slot for slot in slots if slot.slot_id in captures]),
                    completed_executions=sum(
                        captures[slot.slot_id].status
                        == CapturedExecutionStatus.COMPLETED
                        for slot in slots
                        if slot.slot_id in captures
                    ),
                    successfully_evaluated=sum(
                        row.evaluator_status == EvaluatorExecutionStatus.COMPLETED
                        for row in rows
                    ),
                    evaluator_failures=sum(
                        row.evaluator_status == EvaluatorExecutionStatus.FAILED
                        for row in rows
                    ),
                    evaluator_unavailable=sum(
                        row.evaluator_status == EvaluatorExecutionStatus.UNAVAILABLE
                        for row in rows
                    ),
                    strict_success_known=sum(
                        report.strict_success is not None for report in reports
                    ),
                    strict_success=sum(
                        report.strict_success is True for report in reports
                    ),
                    strict_success_failed=sum(
                        report.strict_success is False for report in reports
                    ),
                    partial_evaluations=sum(
                        row.evaluator_status == EvaluatorExecutionStatus.PARTIAL
                        for row in rows
                    ),
                    criteria=criterion_counts,
                )
            )
        return EvaluationAggregate(
            run_id=self.config.run_id,
            scheduled_slots=len(schedule),
            captured_slots=sum(slot_id in captures for slot_id in schedule_ids),
            evaluated_slots=sum(slot_id in evaluations for slot_id in schedule_ids),
            not_executed_slots=len(schedule_ids - captures.keys()),
            architectures=tuple(arm_rows),
        )


class CriterionDenominator(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    applicable: int = Field(ge=0)
    assessed: int = Field(ge=0)
    passed: int = Field(ge=0)
    failed: int = Field(ge=0)
    unknown: int = Field(ge=0)
    unassessed: int = Field(ge=0)
    not_applicable: int = Field(ge=0)


class ArchitectureAggregate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    architecture_id: str
    scheduled: int = Field(ge=0)
    captured: int = Field(ge=0)
    completed_executions: int = Field(ge=0)
    successfully_evaluated: int = Field(ge=0)
    evaluator_failures: int = Field(ge=0)
    evaluator_unavailable: int = Field(ge=0)
    partial_evaluations: int = Field(ge=0)
    strict_success_known: int = Field(ge=0)
    strict_success: int = Field(ge=0)
    strict_success_failed: int = Field(ge=0)
    criteria: dict[str, CriterionDenominator]


class EvaluationAggregate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    run_id: str
    scheduled_slots: int = Field(ge=0)
    captured_slots: int = Field(ge=0)
    evaluated_slots: int = Field(ge=0)
    not_executed_slots: int = Field(ge=0)
    architectures: tuple[ArchitectureAggregate, ...]


def matched_comparison(
    captures: Sequence[ExecutionCapture],
    evaluations: Sequence[EvaluationJournalRecord],
    architecture_a: str,
    architecture_b: str,
) -> dict[str, JsonValue]:
    """Return explicit case denominators and outcome differences for matched arms."""
    identities = {
        (row.run_id, row.config_fingerprint, row.benchmark_fingerprint)
        for row in captures
    }
    if len(identities) > 1:
        raise ValueError(
            "matched comparison cannot mix incompatible journal identities"
        )
    if identities:
        run_id, config_fingerprint, benchmark_fingerprint = next(iter(identities))
        capture_ids = {row.capture_id for row in captures}
        if any(
            row.run_id != run_id
            or row.config_fingerprint != config_fingerprint
            or row.benchmark_fingerprint != benchmark_fingerprint
            or row.capture_id not in capture_ids
            for row in evaluations
        ):
            raise ValueError("matched comparison evaluations do not match captures")
    eval_by_capture = {row.capture_id: row for row in evaluations}
    independent = [
        row for row in captures if row.slot.capture_kind == "independent_execution"
    ]
    left = {
        (row.slot.case_id, row.slot.trial_id): row
        for row in independent
        if row.slot.architecture_id == architecture_a
    }
    right = {
        (row.slot.case_id, row.slot.trial_id): row
        for row in independent
        if row.slot.architecture_id == architecture_b
    }
    matched = sorted(set(left) & set(right))
    rows = []
    for case_id, trial_id in matched:
        left_capture, right_capture = (
            left[(case_id, trial_id)],
            right[(case_id, trial_id)],
        )
        left_eval = eval_by_capture.get(left_capture.capture_id)
        right_eval = eval_by_capture.get(right_capture.capture_id)
        left_criteria = (
            {
                item.criterion_id: item.outcome.value
                for item in left_eval.report.assessments
            }
            if left_eval is not None and left_eval.report is not None
            else {}
        )
        right_criteria = (
            {
                item.criterion_id: item.outcome.value
                for item in right_eval.report.assessments
            }
            if right_eval is not None and right_eval.report is not None
            else {}
        )
        rows.append(
            {
                "case_id": case_id,
                "trial_id": trial_id,
                "a_execution_configuration_id": left_capture.execution_configuration_id,
                "b_execution_configuration_id": right_capture.execution_configuration_id,
                "left_execution_status": left_capture.status.value,
                "right_execution_status": right_capture.status.value,
                "left_evaluator_status": left_eval.evaluator_status.value
                if left_eval
                else "not_evaluated",
                "right_evaluator_status": right_eval.evaluator_status.value
                if right_eval
                else "not_evaluated",
                "left_strict_success": left_eval.report.strict_success
                if left_eval and left_eval.report
                else None,
                "right_strict_success": right_eval.report.strict_success
                if right_eval and right_eval.report
                else None,
                "criterion_outcomes": {
                    criterion_id: {
                        "a": left_criteria.get(criterion_id),
                        "b": right_criteria.get(criterion_id),
                    }
                    for criterion_id in sorted(set(left_criteria) | set(right_criteria))
                },
                "comparable_resources": _compare_resources(left_capture, right_capture),
                "comparable_latency": _compare_latency(left_capture, right_capture),
            }
        )
    return {
        "architecture_a": architecture_a,
        "architecture_b": architecture_b,
        "available_a": len(left),
        "available_b": len(right),
        "matched_case_count": len(matched),
        "unmatched_a": [
            f"{case}/{trial}" for case, trial in sorted(set(left) - set(right))
        ],
        "unmatched_b": [
            f"{case}/{trial}" for case, trial in sorted(set(right) - set(left))
        ],
        "matched": rows,
    }


def _compare_resources(
    left: ExecutionCapture, right: ExecutionCapture
) -> list[dict[str, JsonValue]]:
    left_metrics = (
        {metric.name: metric for metric in left.research_resource_summary.metrics}
        if left.research_resource_summary
        else {}
    )
    right_metrics = (
        {metric.name: metric for metric in right.research_resource_summary.metrics}
        if right.research_resource_summary
        else {}
    )
    comparisons = []
    for name in sorted(set(left_metrics) | set(right_metrics)):
        a, b = left_metrics.get(name), right_metrics.get(name)
        eligible = (
            a is not None
            and b is not None
            and a.unit == b.unit
            and a.basis == b.basis
            and a.completeness == b.completeness == "complete"
        )
        comparisons.append(
            {
                "metric": name,
                "compatible": eligible,
                "a_known_subtotal": a.known_subtotal if a is not None else None,
                "b_known_subtotal": b.known_subtotal if b is not None else None,
                "a_total": a.complete_total if a is not None else None,
                "b_total": b.complete_total if b is not None else None,
                "completeness_a": a.completeness if a is not None else "unavailable",
                "completeness_b": b.completeness if b is not None else "unavailable",
                "reason": "same unit/basis and complete"
                if eligible
                else "missing, incomplete, or incompatible measurement",
            }
        )
    return comparisons


def _compare_latency(
    left: ExecutionCapture, right: ExecutionCapture
) -> list[dict[str, JsonValue]]:
    left_metrics = (
        {metric.name: metric for metric in left.research_latency_summary.metrics}
        if left.research_latency_summary
        else {}
    )
    right_metrics = (
        {metric.name: metric for metric in right.research_latency_summary.metrics}
        if right.research_latency_summary
        else {}
    )
    comparisons = []
    for name in sorted(set(left_metrics) | set(right_metrics)):
        a, b = left_metrics.get(name), right_metrics.get(name)
        eligible = (
            a is not None
            and b is not None
            and a.scope == b.scope
            and a.unit == b.unit
            and a.basis == b.basis
            and a.completeness == b.completeness == "complete"
        )
        comparisons.append(
            {
                "metric": name,
                "compatible": eligible,
                "scope": a.scope
                if a is not None and b is not None and a.scope == b.scope
                else None,
                "a_known_subtotal": a.known_subtotal if a is not None else None,
                "b_known_subtotal": b.known_subtotal if b is not None else None,
                "a_total": a.complete_total if a is not None else None,
                "b_total": b.complete_total if b is not None else None,
                "completeness_a": a.completeness if a is not None else "unavailable",
                "completeness_b": b.completeness if b is not None else "unavailable",
                "reason": "same scope/unit/basis and complete"
                if eligible
                else "missing, incomplete, or incompatible timing scope",
            }
        )
    return comparisons
