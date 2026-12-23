import pytest

from aion.comparative_benchmark import ModelFacingInput
from aion.comparative_harness import (
    CapturedEvidence,
    ExecutionRecord,
    ExecutionStatus,
    FixedRetrievalAdapter,
)
from aion.evaluation.evaluators import ExecutionOutcome, OperationStatus
from aion.evaluation.production_adapters import (
    ProductionHarnessAdapter,
    observations_from_legacy_record,
)
from aion.evaluation.runner import CapturedExecutionStatus
from aion.observability.metrics import ResourceMetric
from aion.plan_executor import PlanExecutionResult


def _record():
    return ExecutionRecord(
        run_id="run-1",
        record_id="record-1",
        case_id="Q07",
        architecture_id="C",
        benchmark_digest="fixture",
        configuration_digest="fixture-v1",
        status=ExecutionStatus.COMPLETED,
        question="fixture question",
        response="mean 80; change 15%",
        execution_records=[
            {
                "operation": "calculate_mean",
                "arguments": {"values": [70, 80, 90]},
                "result": 80,
                "logical_operation_id": "mean",
                "physical_attempt_id": "attempt-1",
                "status": "completed",
            },
            {
                "operation": "calculate_percentage_change",
                "arguments": {"old_value": 80, "new_value": 92},
                "result": 15,
                "logical_operation_id": "change",
                "physical_attempt_id": "attempt-2",
                "dependency_record_ids": ["mean"],
                "status": "completed",
            },
        ],
        evidence=[
            CapturedEvidence.from_text("evidence-1", "synthetic", source_id="source-1")
        ],
        resources={"input_tokens": None, "usage_complete": False},
        elapsed_seconds=0.25,
        synthetic=True,
    )


def test_legacy_projection_preserves_actual_operation_and_attempt_ids():
    observation, trace, _, _ = observations_from_legacy_record(_record())

    assert observation.execution_reference == "run-1"
    assert observation.execution_outcome.value == "succeeded"
    assert [row.status for row in observation.operation_observations] == [
        OperationStatus.COMPLETED,
        OperationStatus.COMPLETED,
    ]
    assert observation.operation_observations[1].dependency_record_ids == (
        observation.operation_observations[0].operation_id,
    )
    assert observation.operation_observations[0].physical_attempt_id == "attempt-1"
    assert len({event.event_id for event in trace.events}) == len(trace.events)


def test_legacy_projection_keeps_missing_usage_unknown():
    observation, _, resource, latency = observations_from_legacy_record(_record())

    token_metric = next(row for row in resource.metrics if row.name == "input_tokens")
    assert token_metric.known_subtotal is None
    assert token_metric.complete_total is None
    assert token_metric.completeness == "unavailable"
    assert (
        next(
            row for row in latency.metrics if row.name == "architecture_elapsed"
        ).known_subtotal
        == 0.25
    )
    assert observation.authoritative_record_ids == ("record-1",)


def test_legacy_projection_captures_bounded_recorded_evidence_only():
    record = _record().model_copy(
        update={
            "evidence": [
                CapturedEvidence.from_text(
                    "evidence-with-passage",
                    "x" * 1500,
                    source_id="source-recorded",
                    url="https://fixture.invalid/source",
                    title="Synthetic source",
                    locator="section 2",
                    supplied_to_model=True,
                ),
                CapturedEvidence.from_text(
                    "evidence-without-passage", "", source_id="source-incomplete"
                ),
            ]
        }
    )
    observation, _, _, _ = observations_from_legacy_record(record)
    assert len(observation.evidence_passages or ()) == 1
    passage = observation.evidence_passages[0]
    assert passage.evidence_id == "evidence-with-passage"
    assert passage.source_id == "source-recorded"
    assert passage.source_reference == "https://fixture.invalid/source"
    assert passage.source_title == "Synthetic source"
    assert passage.locator == "section 2"
    assert passage.presented_to_model is True
    assert len(passage.text) == 1200
    assert passage.truncated_in_capture is True


def test_projection_does_not_mutate_authoritative_legacy_record():
    record = _record()
    before = record.model_dump(mode="json")

    observations_from_legacy_record(record)

    assert record.model_dump(mode="json") == before


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (ExecutionStatus.SCHEDULED, ExecutionOutcome.UNKNOWN),
        (ExecutionStatus.STARTED, ExecutionOutcome.UNKNOWN),
        (ExecutionStatus.COMPLETED, ExecutionOutcome.SUCCEEDED),
        (ExecutionStatus.SETUP_FAILURE, ExecutionOutcome.FAILED),
        (ExecutionStatus.MODEL_FAILURE, ExecutionOutcome.FAILED),
        (ExecutionStatus.PROVIDER_FAILURE, ExecutionOutcome.FAILED),
        (ExecutionStatus.CAPTURE_FAILURE, ExecutionOutcome.FAILED),
        (ExecutionStatus.SERIALIZATION_FAILURE, ExecutionOutcome.FAILED),
        (ExecutionStatus.UNAVAILABLE, ExecutionOutcome.UNKNOWN),
        (ExecutionStatus.INTERRUPTED, ExecutionOutcome.INTERRUPTED),
        (ExecutionStatus.NOT_EXECUTED, ExecutionOutcome.UNKNOWN),
    ],
)
def test_every_harness_execution_status_has_explicit_outcome_mapping(status, expected):
    record = _record().model_copy(update={"status": status})
    observation, _, _, _ = observations_from_legacy_record(record)
    assert observation.execution_outcome == expected


def test_setup_failure_is_preserved_by_production_adapter():
    record = _minimal_record("Q05", "question").model_copy(
        update={"status": ExecutionStatus.SETUP_FAILURE}
    )
    adapter = ProductionHarnessAdapter(
        "B", lambda *_: record, {"Q05": "numerical"}, {"Q05": "question"}
    )
    result = adapter.execute(
        type(
            "RuntimeInput",
            (),
            {
                "question": "question",
                "source_references": (),
                "retrieval_applicable": False,
            },
        )(),
        None,
        None,
    )
    assert result.status == CapturedExecutionStatus.SETUP_FAILURE
    assert result.diagnostic_code == ExecutionStatus.SETUP_FAILURE.value


def _planned_fixture_with_usage(
    stage_inputs, stage_outputs, synthesis_inputs, synthesis_outputs
):
    from types import SimpleNamespace

    from aion.plan_executor import PlanExecutionBudget, PlanExecutionResources

    execution = PlanExecutionResult(
        run_id="public-run",
        plan_id="public-plan",
        status="completed",
        step_results=(),
        dispatch_order=(),
        budget=PlanExecutionBudget(),
        resources=PlanExecutionResources(
            handler_dispatches=0,
            completed_actions=0,
            failed_actions=0,
            model_invocations=0,
            tool_requests=0,
            http_requests=0,
            input_tokens=None,
            output_tokens=None,
            action_elapsed_ms=0,
        ),
    )

    class CopyableFixture(SimpleNamespace):
        def model_copy(self, *, update):
            return type(self)(**(vars(self) | update))

    result = CopyableFixture(
        run_id="public-run",
        status="executed",
        direct_answer=None,
        execution=SimpleNamespace(execution=execution),
        compilation=None,
        stage_invocations={
            "classification": 1,
            "high_level_planning": 1,
            "compilation": 1,
            "direct_answer": 0,
        },
        stage_input_tokens=stage_inputs,
        stage_output_tokens=stage_outputs,
        end_to_end_elapsed_ms=1.0,
        evidence_ledger=SimpleNamespace(evidence=()),
    )
    synthesis = CopyableFixture(
        actual_model_invocations=1,
        response=None,
        input_tokens=synthesis_inputs,
        output_tokens=synthesis_outputs,
        total_tokens=(synthesis_inputs + synthesis_outputs)
        if synthesis_inputs is not None and synthesis_outputs is not None
        else None,
        elapsed_ms=1.0,
    )
    return result, synthesis


def test_planned_resource_projection_aggregates_stage_and_synthesis_tokens_once():
    from aion.evaluation.production_adapters import observations_from_plan_result

    result, synthesis = _planned_fixture_with_usage(
        {"classification": 100, "high_level_planning": 200, "compilation": 611},
        {"classification": 50, "high_level_planning": 500, "compilation": 1615},
        330,
        744,
    )
    _, _, summary, _ = observations_from_plan_result(result, synthesis=synthesis)
    metric = {item.name: item for item in summary.metrics}
    assert metric["input_tokens"].known_subtotal == 1241
    assert metric["output_tokens"].known_subtotal == 2909
    assert metric["total_tokens"].known_subtotal == 4150
    assert metric["total_tokens"].completeness == "complete"
    assert metric["plan_action_input_tokens"].completeness == "not_applicable"
    assert metric["plan_action_total_tokens"].completeness == "not_applicable"
    assert metric["planning_stage_total_tokens"].known_subtotal == 3076
    assert metric["synthesis_total_tokens"].known_subtotal == 1074


def test_planned_resource_projection_keeps_incomplete_unknown_and_zero_distinct():
    from aion.evaluation.production_adapters import observations_from_plan_result

    result, synthesis = _planned_fixture_with_usage(
        {"classification": 10, "high_level_planning": None, "compilation": 0},
        {"classification": 5, "high_level_planning": None, "compilation": 0},
        7,
        3,
    )
    _, _, summary, _ = observations_from_plan_result(result, synthesis=synthesis)
    metrics = {item.name: item for item in summary.metrics}
    assert metrics["input_tokens"].known_subtotal == 17
    assert metrics["input_tokens"].completeness == "incomplete"
    assert metrics["planning_stage_input_tokens"].known_subtotal == 10
    assert metrics["planning_stage_input_tokens"].completeness == "incomplete"

    result, synthesis = _planned_fixture_with_usage(
        {"classification": None, "high_level_planning": None, "compilation": None},
        {"classification": None, "high_level_planning": None, "compilation": None},
        None,
        None,
    )
    _, _, summary, _ = observations_from_plan_result(result, synthesis=synthesis)
    metrics = {item.name: item for item in summary.metrics}
    assert metrics["input_tokens"].known_subtotal is None
    assert metrics["input_tokens"].completeness == "unavailable"

    result, synthesis = _planned_fixture_with_usage(
        {"classification": 0, "high_level_planning": 0, "compilation": 0},
        {"classification": 0, "high_level_planning": 0, "compilation": 0},
        0,
        0,
    )
    _, _, summary, _ = observations_from_plan_result(result, synthesis=synthesis)
    metrics = {item.name: item for item in summary.metrics}
    assert metrics["total_tokens"].known_subtotal == 0
    assert metrics["total_tokens"].completeness == "complete"


@pytest.mark.parametrize(
    ("components", "expected_value", "expected_completeness"),
    [
        ((("complete", 7), ("not_applicable", None)), 7, "complete"),
        ((("complete", 7), ("incomplete", 3)), 10, "incomplete"),
        ((("complete", 7), ("unavailable", None)), 7, "incomplete"),
        ((("unavailable", None), ("unavailable", None)), None, "unavailable"),
        ((("not_applicable", None), ("not_applicable", None)), None, "not_applicable"),
        ((("complete", 0), ("not_applicable", None)), 0, "complete"),
    ],
)
def test_token_aggregate_helper_preserves_component_completeness(
    components, expected_value, expected_completeness
):
    from aion.evaluation.production_adapters import _aggregate_token_metric

    metrics = tuple(
        ResourceMetric(
            name=f"component-{index}",
            unit="tokens",
            known_subtotal=value,
            complete_total=value if status == "complete" else None,
            completeness=status,
            basis="measured" if value is not None else "unknown",
            source="fixture",
        )
        for index, (status, value) in enumerate(components)
    )
    aggregate = _aggregate_token_metric("total_tokens", metrics)
    assert aggregate.known_subtotal == expected_value
    assert aggregate.completeness == expected_completeness


def _minimal_record(case_id, question, architecture="B"):
    return ExecutionRecord(
        run_id=f"run-{case_id}",
        record_id=f"record-{case_id}",
        case_id=case_id,
        architecture_id=architecture,
        benchmark_digest="fixture",
        configuration_digest="fixture-v1",
        status=ExecutionStatus.COMPLETED,
        question=question,
        response="fixture answer",
        elapsed_seconds=0.01,
    )


def test_category_routed_adapter_maps_questions_and_preserves_fixed_policy():
    calls = []
    questions = {"Q05": "numeric question", "Q10": "evidence question"}
    categories = {
        "Q05": "single_numerical_operations",
        "Q10": "evidence_backed_research",
    }

    def execute(case_id, source_input, category):
        calls.append((case_id, source_input.question, category))
        return _minimal_record(case_id, source_input.question)

    adapter = ProductionHarnessAdapter(
        "B", execute, categories, questions, require_case_category=True
    )
    for question in questions.values():
        adapter.execute(
            type(
                "RuntimeInput",
                (),
                {
                    "question": question,
                    "source_references": (),
                    "retrieval_applicable": False,
                },
            )(),
            None,
            None,
        )
    assert calls == [
        ("Q05", "numeric question", "single_numerical_operations"),
        ("Q10", "evidence question", "evidence_backed_research"),
    ]


def test_category_routed_adapter_rejects_duplicate_question_identity():
    with pytest.raises(ValueError, match="unique question text"):
        ProductionHarnessAdapter(
            "B",
            lambda *_: _minimal_record("Q05", "same question"),
            {"Q05": "numeric", "Q06": "evidence"},
            {"Q05": "same question", "Q06": "same question"},
            require_case_category=True,
        )


def test_fixed_adapter_uses_category_for_no_retrieval_vs_evidence_retrieval():
    class Model:
        def invoke(self, _prompt):
            return type("Response", (), {"content": "answer"})()

    retrieval_calls = []

    def retrieve(_model_input, policy):
        retrieval_calls.append(policy["category"])
        return {"evidence": []}

    adapter = FixedRetrievalAdapter(Model(), retrieve, synthetic=True)
    numeric = adapter.execute(
        "Q05",
        ModelFacingInput(question="numeric question", retrieval_applicable=False),
        category="single_numerical_operations",
    )
    evidence = adapter.execute(
        "Q10",
        ModelFacingInput(question="evidence question", retrieval_applicable=True),
        category="evidence_backed_research",
    )
    assert numeric.status == ExecutionStatus.COMPLETED
    assert evidence.status == ExecutionStatus.COMPLETED
    assert retrieval_calls == ["evidence_backed_research"]


def test_category_routed_adapter_rejects_inverse_or_missing_mapping_before_dispatch():
    calls = []

    def execute(*args):
        calls.append(args)
        raise AssertionError("must not dispatch")

    categories = {"Q10": "evidence_backed_research"}
    try:
        ProductionHarnessAdapter(
            "B",
            execute,
            categories,
            {"evidence question": "Q10"},
            require_case_category=True,
        )
    except ValueError as exc:
        assert "matching case categories and questions" in str(exc)
    else:
        raise AssertionError("inverse lookup must be rejected")

    adapter = ProductionHarnessAdapter(
        "B",
        execute,
        categories,
        {"Q10": "evidence question"},
        require_case_category=True,
    )
    try:
        adapter.execute(
            type(
                "RuntimeInput",
                (),
                {
                    "question": "unconfigured question",
                    "source_references": (),
                    "retrieval_applicable": False,
                },
            )(),
            None,
            None,
        )
    except ValueError as exc:
        assert "no configured case/category" in str(exc)
    else:
        raise AssertionError("unknown question must be rejected")
    assert calls == []


def test_direct_answer_adapter_does_not_require_category_routing():
    calls = []

    def execute(case_id, source_input, category):
        calls.append((case_id, source_input.question, category))
        return _minimal_record(case_id, source_input.question, architecture="A")

    adapter = ProductionHarnessAdapter("A", execute, {})
    adapter.execute(
        type(
            "RuntimeInput",
            (),
            {
                "question": "ordinary direct question",
                "source_references": (),
                "retrieval_applicable": False,
            },
        )(),
        None,
        None,
    )
    assert calls == [("", "ordinary direct question", None)]
