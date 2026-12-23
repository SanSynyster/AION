"""Public benchmark fixture exercises runtime/evaluator separation."""

from pathlib import Path

from aion.evaluation import (
    AnswerNumericalObservation,
    BenchmarkDefinition,
    DeterministicEvaluator,
    ExecutionObservations,
    OperationObservation,
    OperationStatus,
)

ROOT = Path(__file__).resolve().parents[1]


def test_public_synthetic_benchmark_keeps_runtime_input_separate_and_assesses():
    fixture_text = (ROOT / "tests/fixtures/public-evaluation-v1.json").read_text()
    benchmark = BenchmarkDefinition.model_validate_json(fixture_text)
    case = benchmark.cases[1]
    assert set(case.runtime_input.model_dump()) == {
        "question",
        "instructions",
        "permitted_context",
        "source_references",
        "retrieval_applicable",
    }
    result = DeterministicEvaluator().evaluate(
        case,
        ExecutionObservations(
            architecture_id="public-demo",
            execution_reference="demo-execution-1",
            answer="5",
            answer_values=(AnswerNumericalObservation(expectation_index=0, value=5),),
            operation_observations=(
                OperationObservation(
                    operation_id="op-1",
                    operation="calculator.add",
                    operation_kind="numerical",
                    status=OperationStatus.COMPLETED,
                    arguments={"left": 2, "right": 3},
                    result=5,
                ),
            ),
            operation_history_complete=True,
        ),
    )
    assert {item.outcome.value for item in result.assessments} == {"pass"}
