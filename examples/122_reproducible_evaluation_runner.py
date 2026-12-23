"""Run the original synthetic public fixture through the local runner."""

from pathlib import Path
from tempfile import TemporaryDirectory

from aion.evaluation import (
    AdapterExecution,
    AnswerNumericalObservation,
    BenchmarkDefinition,
    CallableArchitectureAdapter,
    CapturedExecutionStatus,
    EvaluationJournal,
    EvaluationRunConfig,
    ExecutionObservations,
    OperationObservation,
    OperationStatus,
    ReproducibleEvaluationRunner,
    benchmark_content_fingerprint,
)

ROOT = Path(__file__).resolve().parents[1]
benchmark = BenchmarkDefinition.model_validate_json(
    (ROOT / "tests/fixtures/public-evaluation-v1.json").read_text()
)


def execute(runtime_input, _configuration, _dependencies):
    numeric = runtime_input.question.startswith("Add 2 and 3")
    observations = ExecutionObservations(
        architecture_id="public-scripted",
        execution_reference=f"public:{'addition' if numeric else 'concept'}",
        answer="5"
        if numeric
        else "A reproducible demonstration records its inputs, steps and outputs.",
        answer_values=(AnswerNumericalObservation(expectation_index=0, value=5),)
        if numeric
        else None,
        operation_observations=(
            OperationObservation(
                operation_id="calculator-add-1",
                operation="calculator.add",
                operation_kind="numerical",
                status=OperationStatus.COMPLETED,
                arguments={"left": 2, "right": 3},
                result=5,
                physically_dispatched=True,
            ),
        )
        if numeric
        else (),
        operation_history_complete=True,
    )
    return AdapterExecution(
        status=CapturedExecutionStatus.COMPLETED, observations=observations
    )


config = EvaluationRunConfig(
    run_id="aion-public-demo-run",
    benchmark_id=benchmark.benchmark_id,
    benchmark_content_version=benchmark.content_version,
    benchmark_fingerprint=benchmark_content_fingerprint(benchmark),
    selected_case_ids=tuple(case.case_id for case in benchmark.cases),
    architecture_ids=("public-scripted",),
    execution_configuration_ids={"public-scripted": "fixture-v1"},
    execution_configurations={"public-scripted": {"fixture": True}},
    deterministic_fixture=True,
    configuration_provenance=("public synthetic demonstration",),
    relevant_model_provider_ids={"public-scripted": "no-model-fixture"},
)
adapter = CallableArchitectureAdapter("public-scripted", "fixture-v1", execute)
with TemporaryDirectory(prefix="aion-public-evaluation-") as temporary:
    runner = ReproducibleEvaluationRunner(
        benchmark,
        config,
        {"public-scripted": adapter},
        EvaluationJournal(Path(temporary) / "evaluation.jsonl"),
    )
    runner.run()
    print(f"{benchmark.benchmark_id} v{benchmark.content_version}")
    print(
        "scheduled/captured/evaluated",
        len(runner.captures()),
        len(runner.captures()),
        len(runner.evaluations()),
    )
    for evaluation in runner.evaluations():
        print(evaluation.slot_id, evaluation.evaluator_status.value)
