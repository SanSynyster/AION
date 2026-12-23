from __future__ import annotations

from pathlib import Path

import pytest

from aion.evaluation import (
    AdapterExecution,
    BenchmarkDefinition,
    CallableArchitectureAdapter,
    CapturedExecutionStatus,
    CriterionOutcome,
    DeterministicEvaluator,
    EvaluationCase,
    EvaluationJournal,
    EvaluationJournalRecord,
    EvaluationRunConfig,
    ExecutionCapture,
    ExecutionObservations,
    ExecutionOutcome,
    ExplicitScheduleEntry,
    OperationObservation,
    OperationStatus,
    ReproducibleEvaluationRunner,
    ScheduleSlot,
    SemanticAssessment,
    benchmark_content_fingerprint,
    build_manual_review_packet,
    deterministic_schedule,
    matched_comparison,
)
from aion.observability.contracts import ExecutionTrace
from aion.observability.metrics import ResourceMetric, ResourceSummary
from aion.observability.timing import LatencyMetric, LatencySummary

ROOT = Path(__file__).parents[1]


def _cases() -> tuple[BenchmarkDefinition, EvaluationCase, EvaluationCase]:
    benchmark = BenchmarkDefinition.model_validate_json(
        (ROOT / "tests/fixtures/public-evaluation-v1.json").read_text()
    )
    numerical = next(
        case for case in benchmark.cases if case.case_id == "demo-procedure-01"
    )
    conceptual = next(
        case for case in benchmark.cases if case.case_id == "demo-concept-01"
    )
    benchmark = benchmark.model_copy(update={"cases": (numerical, conceptual)})
    return benchmark, numerical, conceptual


def _config(benchmark, architectures=("direct", "tools"), *, run_id="run-test"):
    return EvaluationRunConfig(
        run_id=run_id,
        benchmark_id=benchmark.benchmark_id,
        benchmark_content_version=benchmark.content_version,
        benchmark_fingerprint=benchmark_content_fingerprint(benchmark),
        selected_case_ids=tuple(case.case_id for case in benchmark.cases),
        architecture_ids=architectures,
        execution_configuration_ids={arch: f"{arch}-cfg-1" for arch in architectures},
        execution_configurations={arch: {"fixture": True} for arch in architectures},
        architecture_order=architectures,
        repetitions=("trial-1",),
        deterministic_fixture=True,
        configuration_provenance=("unit-test-fixture",),
    )


def _e04_observations(architecture_id: str, reference: str, *, with_tools=True):
    operations = (
        (
            OperationObservation(
                operation_id="mean-op",
                operation="calculator.add",
                operation_kind="numerical",
                status=OperationStatus.COMPLETED,
                arguments={"left": 2, "right": 3},
                result=5.0,
                source_record_id="mean-source",
            ),
            OperationObservation(
                operation_id="change-op",
                operation="calculate_percentage_change",
                operation_kind="numerical",
                status=OperationStatus.COMPLETED,
                arguments={"old_value": 60, "new_value": 75},
                result=25.0,
                source_record_id="change-source",
                dependency_record_ids=("mean-op",),
                used_dependency_result=True,
            ),
        )
        if with_tools
        else ()
    )
    return ExecutionObservations(
        architecture_id=architecture_id,
        execution_reference=reference,
        execution_outcome=ExecutionOutcome.SUCCEEDED,
        answer="The result is 5.",
        operation_history_complete=True,
        operation_observations=operations,
        authoritative_record_ids=(reference,),
    )


def test_manual_review_packet_uses_durable_capture_and_actual_reference_field():
    benchmark, _, evidence_case = _cases()
    capture = ExecutionCapture(
        run_id="review-run",
        config_fingerprint="config",
        benchmark_fingerprint=benchmark_content_fingerprint(benchmark),
        execution_configuration_id="A-cfg",
        slot=ScheduleSlot(
            run_id="review-run",
            case_id=evidence_case.case_id,
            architecture_id="A",
            trial_id="trial-1",
            order=0,
        ),
        capture_id="capture-1",
        status=CapturedExecutionStatus.COMPLETED,
        execution_reference="execution-1",
        observations=ExecutionObservations(
            architecture_id="A",
            execution_reference="execution-1",
            execution_outcome=ExecutionOutcome.SUCCEEDED,
            answer="Candidate answer from durable capture.",
        ),
    )
    packet = build_manual_review_packet(benchmark, (capture,))

    assert packet["candidates"][0]["candidate_answer"] == (
        "Candidate answer from durable capture."
    )
    assert packet["candidates"][0]["known_reference_limitations"] == list(
        evidence_case.known_reference_limitations
    )
    assert packet["candidates"][0]["architecture_id"] == "A"
    assert packet["candidates"][0]["execution_reference"] == "execution-1"


def test_manual_review_packet_attaches_recorded_evaluation_without_execution():
    benchmark, _, evidence_case = _cases()
    capture = ExecutionCapture(
        run_id="review-run",
        config_fingerprint="config",
        benchmark_fingerprint=benchmark_content_fingerprint(benchmark),
        execution_configuration_id="A-cfg",
        slot=ScheduleSlot(
            run_id="review-run",
            case_id=evidence_case.case_id,
            architecture_id="A",
            trial_id="trial-1",
            order=0,
        ),
        capture_id="capture-1",
        status=CapturedExecutionStatus.COMPLETED,
        execution_reference="execution-1",
        observations=ExecutionObservations(
            architecture_id="A",
            execution_reference="execution-1",
            execution_outcome=ExecutionOutcome.SUCCEEDED,
            answer="Candidate answer.",
        ),
    )
    report = DeterministicEvaluator().evaluate(evidence_case, capture.observations)
    row = EvaluationJournalRecord(
        run_id="review-run",
        config_fingerprint="config",
        benchmark_fingerprint=benchmark_content_fingerprint(benchmark),
        slot_id=capture.slot.slot_id,
        capture_id=capture.capture_id,
        report=report,
        evaluator_status=report.evaluator_status,
    )
    packet = build_manual_review_packet(benchmark, (capture,), (row,))

    assert packet["candidates"][0]["deterministic_assessments"]


def test_manual_packet_preserves_unavailable_empty_and_present_evidence_and_citations():
    benchmark, _, case = _cases()

    def capture(capture_id, observations):
        return ExecutionCapture(
            run_id="review-run",
            config_fingerprint="config",
            benchmark_fingerprint=benchmark_content_fingerprint(benchmark),
            execution_configuration_id="A-cfg",
            slot=ScheduleSlot(
                run_id="review-run",
                case_id=case.case_id,
                architecture_id="A",
                trial_id=capture_id,
                order=0,
            ),
            capture_id=capture_id,
            status=CapturedExecutionStatus.COMPLETED,
            execution_reference=capture_id,
            observations=observations,
        )

    from aion.evaluation.evaluators import (
        CitationObservation,
        EvidencePassageObservation,
    )

    rows = (
        capture(
            "unavailable",
            ExecutionObservations(architecture_id="A", execution_reference="u"),
        ),
        capture(
            "empty",
            ExecutionObservations(
                architecture_id="A",
                execution_reference="e",
                evidence_passages=(),
                citations=(),
            ),
        ),
        capture(
            "present",
            ExecutionObservations(
                architecture_id="A",
                execution_reference="p",
                evidence_passages=(
                    EvidencePassageObservation(
                        evidence_id="E1",
                        source_id="S1",
                        text="Recorded passage.",
                        source_record_id="p",
                    ),
                ),
                citations=(
                    CitationObservation(
                        citation_ref="1",
                        resolved_evidence_id="E1",
                        source_id="S1",
                        source_record_id="p",
                    ),
                ),
            ),
        ),
    )
    packet = build_manual_review_packet(benchmark, rows)
    candidates = {row["capture_id"]: row for row in packet["candidates"]}
    assert candidates["unavailable"]["evidence_passages"] is None
    assert candidates["unavailable"]["citations"] is None
    assert candidates["empty"]["evidence_passages"] == []
    assert candidates["empty"]["citations"] == []
    assert candidates["present"]["evidence_passages"][0]["text"] == "Recorded passage."
    assert candidates["present"]["citations"][0]["resolved_evidence_id"] == "E1"


def test_manual_packet_rejects_ambiguous_multiple_evaluations_for_capture():
    benchmark, _, case = _cases()
    capture = ExecutionCapture(
        run_id="review-run",
        config_fingerprint="config",
        benchmark_fingerprint=benchmark_content_fingerprint(benchmark),
        execution_configuration_id="A-cfg",
        slot=ScheduleSlot(
            run_id="review-run",
            case_id=case.case_id,
            architecture_id="A",
            trial_id="trial-1",
            order=0,
        ),
        capture_id="capture-1",
        status=CapturedExecutionStatus.COMPLETED,
        execution_reference="execution-1",
        observations=ExecutionObservations(
            architecture_id="A", execution_reference="execution-1", answer="Candidate."
        ),
    )
    report = DeterministicEvaluator().evaluate(case, capture.observations)
    row = EvaluationJournalRecord(
        run_id="review-run",
        config_fingerprint="config",
        benchmark_fingerprint=benchmark_content_fingerprint(benchmark),
        slot_id=capture.slot.slot_id,
        capture_id=capture.capture_id,
        report=report,
        evaluator_status=report.evaluator_status,
    )
    with pytest.raises(ValueError, match="multiple evaluation records"):
        build_manual_review_packet(benchmark, (capture,), (row, row))


class FixedSemantic:
    evaluator_id = "scripted-runner-semantic"
    evaluator_version = "1"
    provenance = "scripted_test_fixture"

    def assess(self, case, criteria, observations):
        return tuple(
            SemanticAssessment(
                criterion_id=criterion.criterion_id,
                outcome=CriterionOutcome.PASS,
                explanation="scripted fixture result",
            )
            for criterion in criteria
        )


def _adapters(config, result_factory):
    return {
        architecture: CallableArchitectureAdapter(
            architecture,
            config.execution_configuration_ids[architecture],
            lambda runtime_input, execution_configuration, dependencies, arch=architecture: (
                result_factory(
                    arch, runtime_input, execution_configuration, dependencies
                )
            ),
        )
        for architecture in config.architecture_ids
    }


def test_schedule_and_runtime_input_do_not_expose_evaluator_only_fields(tmp_path):
    benchmark, case, _ = _cases()
    config = _config(benchmark)
    rows = deterministic_schedule(config)
    assert [(row.case_id, row.architecture_id, row.order) for row in rows[:2]] == [
        (case.case_id, "direct", 0),
        (case.case_id, "tools", 1),
    ]
    received = []

    def execute(architecture, runtime_input, execution_config, dependencies):
        received.append(runtime_input)
        assert not hasattr(runtime_input, "expected_outcome")
        assert not hasattr(runtime_input, "criteria")
        assert "expected_output" not in runtime_input.model_dump_json()
        return AdapterExecution(
            status=CapturedExecutionStatus.COMPLETED,
            observations=_e04_observations(
                architecture, architecture + ":e04", with_tools=architecture == "tools"
            ),
            trace=ExecutionTrace(
                trace_id=architecture + ":trace",
                execution_id=architecture + ":e04",
                events=(),
            ),
        )

    runner = ReproducibleEvaluationRunner(
        benchmark,
        config,
        _adapters(config, execute),
        EvaluationJournal(tmp_path / "run.jsonl"),
        semantic_evaluator=FixedSemantic(),
    )
    runner.run()
    assert len(received) == 4
    assert len(runner.captures()) == 4
    assert len(runner.evaluations()) == 4
    assert all(capture.execution_trace is not None for capture in runner.captures())


def test_explicit_public_schedule_is_preserved(tmp_path):
    benchmark, first_case, second_case = _cases()
    config = _config(benchmark)
    pairs = (
        (first_case.case_id, "tools"),
        (second_case.case_id, "direct"),
        (first_case.case_id, "direct"),
        (second_case.case_id, "tools"),
    )
    explicit = config.model_copy(
        update={
            "explicit_schedule": tuple(
                ExplicitScheduleEntry(
                    case_id=case_id, architecture_id=architecture, trial_id="trial-1"
                )
                for case_id, architecture in pairs
            )
        }
    )
    explicit.validate_against(benchmark)
    slots = deterministic_schedule(explicit)
    assert [(slot.case_id, slot.architecture_id) for slot in slots] == list(pairs)
    runner = ReproducibleEvaluationRunner(
        benchmark,
        explicit,
        _adapters(
            explicit,
            lambda *_: AdapterExecution(status=CapturedExecutionStatus.UNSUPPORTED),
        ),
        EvaluationJournal(tmp_path / "public-schedule.jsonl"),
    )
    assert runner.journal.load()[0].validated_schedule == slots


def test_explicit_schedule_mismatch_is_rejected_before_dispatch(tmp_path):
    benchmark, _, _ = _cases()
    base = _config(benchmark, ("direct",))
    invalid = base.model_copy(
        update={
            "explicit_schedule": (
                ExplicitScheduleEntry(
                    case_id=base.selected_case_ids[0],
                    architecture_id="direct",
                    trial_id="trial-1",
                ),
            )
        }
    )
    dispatched = []
    adapter = CallableArchitectureAdapter(
        "direct",
        "direct-cfg-1",
        lambda *_: dispatched.append(True),
    )
    with pytest.raises(ValueError, match="explicit schedule"):
        ReproducibleEvaluationRunner(
            benchmark,
            invalid,
            {"direct": adapter},
            EvaluationJournal(tmp_path / "invalid.jsonl"),
        )
    assert not dispatched


def test_capture_is_persisted_before_evaluation_and_resume_does_not_execute_again(
    tmp_path,
):
    benchmark, _, _ = _cases()
    config = _config(benchmark, architectures=("tools",))
    calls = []

    def execute(architecture, runtime_input, execution_config, dependencies):
        calls.append(runtime_input.question)
        return AdapterExecution(
            status=CapturedExecutionStatus.COMPLETED,
            observations=_e04_observations(architecture, f"source:{len(calls)}"),
        )

    path = tmp_path / "journal.jsonl"
    first = ReproducibleEvaluationRunner(
        benchmark, config, _adapters(config, execute), EvaluationJournal(path)
    )
    first.run(max_new_captures=1, evaluate_captures=False)
    journal_records = EvaluationJournal(path).load()
    assert journal_records[0].record_type == "run_manifest"
    assert journal_records[1].execution_configuration_id == "tools-cfg-1"
    assert len(first.captures()) == 1
    assert first.evaluations() == ()

    restored = ReproducibleEvaluationRunner(
        benchmark, config, _adapters(config, execute), EvaluationJournal(path)
    )
    original_reference = restored.captures()[0].execution_reference
    restored.run(max_new_captures=0)
    assert len(calls) == 1
    assert len(restored.captures()) == 1
    assert len(restored.evaluations()) == 1
    assert restored.captures()[0].execution_reference == original_reference

    restored.run()
    assert len(calls) == len(benchmark.cases)
    assert len(restored.captures()) == len(benchmark.cases)
    assert len(restored.evaluations()) == len(benchmark.cases)
    assert restored.aggregate().not_executed_slots == 0


def test_incompatible_benchmark_or_configuration_is_rejected_on_resume(tmp_path):
    benchmark, _, _ = _cases()
    config = _config(benchmark, architectures=("tools",))

    def execute(architecture, runtime_input, execution_config, dependencies):
        return AdapterExecution(
            status=CapturedExecutionStatus.COMPLETED,
            observations=_e04_observations(architecture, "source:one"),
        )

    journal = EvaluationJournal(tmp_path / "journal.jsonl")
    runner = ReproducibleEvaluationRunner(
        benchmark, config, _adapters(config, execute), journal
    )
    runner.run(max_new_captures=1)
    changed = config.model_copy(update={"evaluator_configuration_id": "changed"})
    with pytest.raises(ValueError, match="configuration mismatch"):
        ReproducibleEvaluationRunner(
            benchmark, changed, _adapters(changed, execute), journal
        )
    changed_benchmark = benchmark.model_copy(update={"description": "changed"})
    with pytest.raises(ValueError, match="fingerprint"):
        ReproducibleEvaluationRunner(
            changed_benchmark, config, _adapters(config, execute), journal
        )


def test_evaluator_failure_does_not_change_or_erase_execution_capture(tmp_path):
    benchmark, _, _ = _cases()
    config = _config(benchmark, architectures=("tools",))

    class CrashingEvaluator(DeterministicEvaluator):
        def evaluate(self, case, observations, *, semantic_evaluator=None):
            raise RuntimeError("evaluator fixture failure")

    def execute(architecture, runtime_input, execution_config, dependencies):
        return AdapterExecution(
            status=CapturedExecutionStatus.COMPLETED,
            observations=_e04_observations(architecture, "original-run"),
        )

    runner = ReproducibleEvaluationRunner(
        benchmark,
        config,
        _adapters(config, execute),
        EvaluationJournal(tmp_path / "journal.jsonl"),
        evaluator=CrashingEvaluator(),
    )
    runner.run(max_new_captures=1)
    assert runner.captures()[0].status == CapturedExecutionStatus.COMPLETED
    assert runner.captures()[0].observations.execution_reference == "original-run"
    assert runner.evaluations()[0].evaluator_status.value == "failed"
    assert runner.evaluations()[0].report is None


def test_setup_failure_interruption_uncertainty_and_unexecuted_slots_are_distinct(
    tmp_path,
):
    benchmark, _, _ = _cases()
    config = _config(
        benchmark,
        architectures=("setup", "interrupted", "uncertain"),
        run_id="status-run",
    )

    def execute(architecture, runtime_input, execution_config, dependencies):
        status = {
            "setup": CapturedExecutionStatus.SETUP_FAILURE,
            "interrupted": CapturedExecutionStatus.INTERRUPTED,
            "uncertain": CapturedExecutionStatus.UNCERTAIN,
        }[architecture]
        outcome = (
            ExecutionOutcome.UNCERTAIN
            if architecture == "uncertain"
            else ExecutionOutcome.INTERRUPTED
        )
        return AdapterExecution(
            status=status,
            observations=ExecutionObservations(
                architecture_id=architecture,
                execution_reference=f"{architecture}:uncertain-source",
                execution_outcome=outcome,
            ),
        )

    runner = ReproducibleEvaluationRunner(
        benchmark,
        config,
        _adapters(config, execute),
        EvaluationJournal(tmp_path / "j.jsonl"),
    )
    runner.run(max_new_captures=1)
    assert runner.aggregate().not_executed_slots == len(benchmark.cases) * 3 - 1
    runner.run()
    statuses = {row.slot.architecture_id: row.status for row in runner.captures()}
    assert statuses == {
        "setup": CapturedExecutionStatus.SETUP_FAILURE,
        "interrupted": CapturedExecutionStatus.INTERRUPTED,
        "uncertain": CapturedExecutionStatus.UNCERTAIN,
    }
    uncertain = next(
        row
        for row in runner.captures()
        if row.status == CapturedExecutionStatus.UNCERTAIN
    )
    assert uncertain.observations.execution_outcome == ExecutionOutcome.UNCERTAIN


def test_matched_comparison_keeps_denominators_and_incomplete_measurements_explicit(
    tmp_path,
):
    benchmark, _, _ = _cases()
    config = _config(benchmark)

    def summary(architecture):
        resource = ResourceSummary(
            source_record_type="fixture",
            source_record_id=f"{architecture}:resource",
            metrics=(
                ResourceMetric(
                    name="tokens",
                    unit="tokens",
                    known_subtotal=200 if architecture == "direct" else 150,
                    completeness="incomplete",
                    basis="measured",
                    source="scripted fixture",
                ),
                ResourceMetric(
                    name="provider_requests",
                    unit="count",
                    known_subtotal=2,
                    complete_total=2,
                    completeness="complete",
                    basis="measured",
                    source="scripted fixture",
                ),
            ),
        )
        latency = LatencySummary(
            source_record_type="fixture",
            source_record_id=f"{architecture}:latency",
            metrics=(
                LatencyMetric(
                    name="elapsed",
                    scope="end_to_end_elapsed"
                    if architecture == "direct"
                    else "caller_wait",
                    known_subtotal=1.0,
                    complete_total=1.0,
                    completeness="complete",
                    basis="measured",
                    source="fixture",
                ),
                LatencyMetric(
                    name="same_scope_elapsed",
                    scope="end_to_end_elapsed",
                    known_subtotal=1.5,
                    complete_total=1.5,
                    completeness="complete",
                    basis="measured",
                    source="fixture",
                ),
            ),
        )
        return resource, latency

    def execute(architecture, runtime_input, execution_config, dependencies):
        resource, latency = summary(architecture)
        observation = _e04_observations(
            architecture,
            f"{architecture}:{runtime_input.question}",
            with_tools=architecture == "tools",
        ).model_copy(update={"resource_summary": resource, "latency_summary": latency})
        return AdapterExecution(
            status=CapturedExecutionStatus.COMPLETED, observations=observation
        )

    runner = ReproducibleEvaluationRunner(
        benchmark,
        config,
        _adapters(config, execute),
        EvaluationJournal(tmp_path / "comparison.jsonl"),
        semantic_evaluator=FixedSemantic(),
    )
    runner.run()
    comparison = matched_comparison(
        runner.captures(), runner.evaluations(), "direct", "tools"
    )
    assert comparison["matched_case_count"] == len(benchmark.cases)
    assert comparison["unmatched_a"] == comparison["unmatched_b"] == []
    e04_comparison = next(
        row for row in comparison["matched"] if row["case_id"] == "demo-procedure-01"
    )
    assert e04_comparison["criterion_outcomes"]["addition-executed"] == {
        "a": "fail",
        "b": "pass",
    }
    for row in comparison["matched"]:
        assert (
            next(
                metric
                for metric in row["comparable_resources"]
                if metric["metric"] == "tokens"
            )["compatible"]
            is False
        )
        assert (
            next(
                metric
                for metric in row["comparable_latency"]
                if metric["metric"] == "elapsed"
            )["compatible"]
            is False
        )
        assert (
            next(
                metric
                for metric in row["comparable_resources"]
                if metric["metric"] == "provider_requests"
            )["compatible"]
            is True
        )
        assert (
            next(
                metric
                for metric in row["comparable_latency"]
                if metric["metric"] == "same_scope_elapsed"
            )["compatible"]
            is True
        )


def test_evaluation_configuration_rejects_credential_fields():
    benchmark, _, _ = _cases()
    data = _config(benchmark).model_dump(mode="python")
    data["execution_configurations"]["direct"]["api_key"] = "not-a-real-secret"
    with pytest.raises(ValueError, match="credentials"):
        EvaluationRunConfig.model_validate(data)


def test_paired_verification_reuses_execution_and_resource_identity(tmp_path):
    benchmark, _, _ = _cases()
    config = _config(benchmark, architectures=("research",))
    resource = ResourceSummary(
        source_record_type="fixture", source_record_id="research:resources", metrics=()
    )
    incremental_resource = ResourceSummary(
        source_record_type="fixture",
        source_record_id="verification:incremental-resources",
        metrics=(),
    )
    latency = LatencySummary(
        source_record_type="fixture", source_record_id="research:latency", metrics=()
    )
    incremental_latency = LatencySummary(
        source_record_type="fixture",
        source_record_id="verification:incremental-latency",
        metrics=(),
    )

    def execute(architecture, runtime_input, execution_config, dependencies):
        observation = _e04_observations(architecture, "research-execution")
        observation = observation.model_copy(
            update={"resource_summary": resource, "latency_summary": latency}
        )
        return AdapterExecution(
            status=CapturedExecutionStatus.COMPLETED, observations=observation
        )

    runner = ReproducibleEvaluationRunner(
        benchmark,
        config,
        _adapters(config, execute),
        EvaluationJournal(tmp_path / "pair.jsonl"),
    )
    runner.run(max_new_captures=1)
    original = runner.captures()[0]
    paired_observations = original.observations.model_copy(
        update={
            "architecture_id": "paired:deterministic-verifier",
            "execution_reference": "paired-verification-record",
            "paired_from_execution_reference": original.execution_reference,
            "resource_summary": incremental_resource,
            "latency_summary": incremental_latency,
        }
    )
    paired = runner.record_paired_verification(
        original.capture_id, "deterministic-verifier", paired_observations
    )
    assert paired.source_capture_id == original.capture_id
    assert paired.paired_from_execution_reference == original.execution_reference
    assert paired.research_resource_summary == resource
    assert paired.research_latency_summary == latency
    assert paired.incremental_verification_resource_summary == incremental_resource
    assert paired.observations.resource_summary == resource
    assert paired.observations.latency_summary == latency
    assert paired.incremental_verification_latency_summary == incremental_latency
    comparison = matched_comparison(
        runner.captures(),
        runner.evaluations(),
        "research",
        "paired:deterministic-verifier",
    )
    assert comparison["matched_case_count"] == 0


def test_journal_reuses_uncertain_capture_without_automatic_retry(tmp_path):
    benchmark, _, _ = _cases()
    config = _config(benchmark, architectures=("remote-adapter",)).model_copy(
        update={"selected_case_ids": (benchmark.cases[0].case_id,)}
    )
    calls = []

    def execute(architecture, runtime_input, execution_config, dependencies):
        calls.append(1)
        return AdapterExecution(
            status=CapturedExecutionStatus.UNCERTAIN,
            observations=ExecutionObservations(
                architecture_id=architecture,
                execution_reference="provider-timeout-uncertain",
                execution_outcome=ExecutionOutcome.UNCERTAIN,
            ),
        )

    journal = EvaluationJournal(tmp_path / "uncertain.jsonl")
    first = ReproducibleEvaluationRunner(
        benchmark, config, _adapters(config, execute), journal
    )
    first.run(max_new_captures=1)
    restored = ReproducibleEvaluationRunner(
        benchmark, config, _adapters(config, execute), journal
    )
    restored.run()
    assert len(calls) == 1
    assert restored.captures()[0].status == CapturedExecutionStatus.UNCERTAIN


def test_shared_budget_stops_runner_and_leaves_remaining_slots_unexecuted(tmp_path):
    from aion.evaluation.budget import SharedExperimentBudget

    benchmark, _, _ = _cases()
    config = _config(benchmark, architectures=("direct", "tools"))
    budget = SharedExperimentBudget(
        max_model_attempts=1,
        max_provider_request_attempts=4,
        max_elapsed_seconds=10,
    )
    calls = []

    def execute(architecture, runtime_input, execution_config, dependencies):
        calls.append(architecture)
        budget.invoke_model(lambda: "scripted result")
        return AdapterExecution(
            status=CapturedExecutionStatus.COMPLETED,
            observations=_e04_observations(architecture, f"{architecture}-run"),
        )

    runner = ReproducibleEvaluationRunner(
        benchmark,
        config,
        _adapters(config, execute),
        EvaluationJournal(tmp_path / "budget.jsonl"),
        experiment_budget=budget,
    )
    runner.run()
    assert len(calls) == 1
    assert len(runner.captures()) == 1
    assert runner.aggregate().architectures[0].scheduled == 2
    assert runner.aggregate().architectures[0].captured == 1
