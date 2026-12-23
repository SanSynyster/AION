"""Explore structured application-state serialization with SQLite checkpoints."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
from datetime import UTC, datetime, timedelta, timezone
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, TypedDict
from uuid import UUID

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import ValidationError

from aion.comparative_benchmark import ResourceMeasurements
from aion.comparative_harness import CapturedEvidence, ExecutionRecord, ExecutionStatus
from aion.context import build_inference_context
from aion.evidence import EvidenceRecord, PassageReference, content_sha256
from aion.research_plans import StepExecutionResult, StepResourceMeasurements
from aion.retrieval.documents import SourceReference
from aion.schemas import QuestionAnalysis, ResearchPlan, ResearchStep

EXAMPLES_DIR = str(Path(__file__).resolve().parent)
if EXAMPLES_DIR not in sys.path:
    sys.path.insert(0, EXAMPLES_DIR)
from structured_state_fixtures import (
    EducationalResearchRecord,
    make_educational_record,
    reconstruct_envelope,
)

RESULT_PREFIX = "AION79D_RESULT="
TIMEOUT_SECONDS = 30
THREAD_ID = "serialization-research-001"


class PrimitiveStatus(StrEnum):
    REVIEWED = "reviewed"


class SerializationState(TypedDict, total=False):
    primitive_values: dict[str, Any]
    educational_native: EducationalResearchRecord
    question_analysis: QuestionAnalysis
    research_plan: ResearchPlan
    source_reference: SourceReference
    evidence_record: EvidenceRecord
    execution_record: ExecutionRecord
    resource_measurements: ResourceMeasurements
    pending_step: StepExecutionResult
    messages: Annotated[list[AnyMessage], add_messages]
    educational_envelope: dict[str, Any]
    research_plan_envelope: dict[str, Any]
    runtime_output: dict[str, Any]


class HistoryState(TypedDict):
    educational_record: EducationalResearchRecord


class DeterministicRuntimeDependency:
    """Tiny reconstructed dependency, used only through a graph-node closure."""

    def __init__(self, process_id: int):
        self.process_id = process_id

    def summarize(self, label: str) -> dict[str, Any]:
        return {"summary": f"processed:{label}", "created_in_pid": self.process_id}


def make_research_plan() -> ResearchPlan:
    return ResearchPlan(
        objective="Compare process discovery and conformance checking.",
        research_questions=["What does each method do?"],
        steps=[
            ResearchStep(
                action="retrieve",
                description="Retrieve synthetic process-mining evidence.",
                expected_output="Two educational evidence statements.",
            ),
            ResearchStep(
                action="verify",
                description="Check evidence coverage.",
                expected_output="Coverage remains pending until verified.",
            ),
        ],
        evidence_requirements=["Preserve source identity and provenance."],
        limitations=["Synthetic fixture only."],
    )


def make_source_reference() -> SourceReference:
    return SourceReference(
        provider="openalex",
        provider_source_id="W-EDUCATIONAL-001",
        title="Synthetic process discovery fixture",
        canonical_url="https://example.invalid/source-001",
        doi=None,
        publication_year=2024,
        authors=("A. Example", "B. Fixture"),
        peer_review_status="unknown",
    )


def make_evidence_record() -> EvidenceRecord:
    text = "Synthetic passage with explicit provenance."
    digest = content_sha256(text)
    return EvidenceRecord(
        evidence_id="evidence-001",
        passage=PassageReference(
            source_id="openalex:W-EDUCATIONAL-001",
            section_id="abstract-001",
            section_type="abstract",
            content_version_id=f"section-sha256:{digest}",
            content_version_kind="section_content_sha256",
            source_location_url="https://example.invalid/source-001",
            start_offset=0,
            end_offset=len(text),
            section_sha256=digest,
            passage_sha256=digest,
        ),
        text=text,
        acquisition_method="manual_import",
        registered_at=datetime(2025, 1, 2, tzinfo=UTC),
        tool_call_id=None,
        presented_to_model=False,
        limitations=("Synthetic fixture, not retrieved evidence.",),
    )


def make_execution_record(evidence: CapturedEvidence) -> ExecutionRecord:
    return ExecutionRecord(
        run_id="run-educational-001",
        record_id="execution-001",
        case_id="case-001",
        architecture_id="fixture-graph",
        benchmark_digest="benchmark-fixture-digest",
        configuration_digest="configuration-fixture-digest",
        status=ExecutionStatus.NOT_EXECUTED,
        question="How do the methods differ?",
        response=None,
        evidence=[evidence],
        resources={"model_calls": None, "total_tokens": None, "outcome": "unknown"},
        synthetic=True,
    )


def make_messages() -> list[AnyMessage]:
    call_id = "tool-call-001"
    request = AIMessage(
        content="Synthetic tool request.",
        id="assistant-tool-request-001",
        tool_calls=[
            {
                "name": "fixture_lookup",
                "args": {"topic": "process mining", "limit": 2},
                "id": call_id,
                "type": "tool_call",
            }
        ],
        response_metadata={
            "model_name": "fixture-model",
            "finish_reason": "tool_calls",
        },
        usage_metadata={"input_tokens": 7, "output_tokens": 3, "total_tokens": 10},
        additional_kwargs={"reasoning_content": "synthetic reasoning placeholder"},
    )
    return [
        SystemMessage("Use only the scripted fixture.", id="system-001"),
        HumanMessage("Compare the methods.", id="human-001"),
        request,
        ToolMessage(
            "Fixture result.",
            id="tool-message-001",
            name="fixture_lookup",
            tool_call_id=call_id,
            status="success",
        ),
        AIMessage("This is a deterministic fixture answer.", id="assistant-final-001"),
    ]


def make_primitives() -> dict[str, Any]:
    return {
        "string": "fixture",
        "integer": 17,
        "float": 0.625,
        "boolean": True,
        "none": None,
        "list": ["alpha", 2, None],
        "nested_dictionary": {"outer": {"inner": [1, 2]}},
        "tuple": ("left", "right"),
        "datetime": datetime(2025, 2, 3, 4, 5, tzinfo=timezone(timedelta(hours=-5))),
        "uuid": UUID("12345678-1234-5678-1234-567812345678"),
        "enum": PrimitiveStatus.REVIEWED,
    }


def make_contracts() -> dict[str, Any]:
    educational = make_educational_record()
    plan = make_research_plan()
    captured = CapturedEvidence.from_text(
        "captured-evidence-001",
        "Synthetic harness evidence.",
        source_id="openalex:W-EDUCATIONAL-001",
        title="Synthetic process discovery fixture",
        supplied_to_model=False,
    )
    envelope = {
        "schema_version": 1,
        "record_type": "educational_research_record",
        "payload": educational.model_dump(mode="json"),
    }
    plan_envelope = {
        "schema_version": 1,
        "record_type": "aion_research_plan",
        "payload": plan.model_dump(mode="json"),
    }
    analysis = QuestionAnalysis(
        topic="process mining",
        intent="comparison",
        complexity="medium",
        requires_external_evidence=True,
        rationale="The question requests a supported comparison.",
    )
    return {
        "educational": educational,
        "plan": plan,
        "source": make_source_reference(),
        "evidence": make_evidence_record(),
        "captured": captured,
        "execution": make_execution_record(captured),
        "resources": ResourceMeasurements(
            actual_model_calls=1,
            input_tokens=None,
            output_tokens=None,
            total_tokens=None,
            usage_complete=False,
            elapsed_seconds=None,
        ),
        "pending_step": StepExecutionResult(
            step_id="step-verify-001",
            action="search_scholarly_literature",
            status="pending",
            resources=StepResourceMeasurements(
                model_invocations=None,
                tool_requests=None,
                http_requests=None,
                input_tokens=None,
                output_tokens=None,
                elapsed_ms=None,
            ),
            limitations=("Not executed in serialization experiment.",),
        ),
        "analysis": analysis,
        "messages": make_messages(),
        "envelope": envelope,
        "plan_envelope": plan_envelope,
    }


def build_graph(
    saver: Any, runtime: DeterministicRuntimeDependency, counter: dict[str, int]
):
    def persist_fixture(state: SerializationState) -> dict[str, Any]:
        counter["calls"] += 1
        return {"runtime_output": runtime.summarize("educational-record")}

    builder = StateGraph(SerializationState)
    builder.add_node("persist_fixture", persist_fixture)
    builder.add_edge(START, "persist_fixture")
    builder.add_edge("persist_fixture", END)
    return builder.compile(checkpointer=saver)


def describe_value(value: Any, expected: Any) -> dict[str, Any]:
    return {
        "original_type": f"{type(expected).__module__}.{type(expected).__qualname__}",
        "restored_type": f"{type(value).__module__}.{type(value).__qualname__}",
        "type_equal": type(value) is type(expected),
        "value_equal": value == expected,
    }


def envelope_controls(envelope: dict[str, Any]) -> dict[str, Any]:
    valid = reconstruct_envelope(envelope)
    invalid = {**envelope, "payload": dict(envelope["payload"])}
    invalid["payload"].pop("title", None)
    try:
        reconstruct_envelope(invalid)
    except ValidationError as exc:
        invalid_result = {"rejected": True, "error_type": type(exc).__name__}
    else:
        invalid_result = {"rejected": False}
    unsupported = {**envelope, "schema_version": 99}
    try:
        reconstruct_envelope(unsupported)
    except ValueError as exc:
        version_result = {"rejected": True, "message": str(exc)}
    else:
        version_result = {"rejected": False}
    return {
        "valid_model": valid,
        "invalid_payload": invalid_result,
        "unknown_version": version_result,
        "none_preserved": valid.optional_note is None,
    }


def worker_a(database: str) -> dict[str, Any]:
    logging.basicConfig(level=logging.WARNING)
    pid = os.getpid()
    runtime = DeterministicRuntimeDependency(pid)
    counter = {"calls": 0}
    fixtures = make_contracts()
    graph_config = {"configurable": {"thread_id": THREAD_ID}}
    record_config = {"configurable": {"thread_id": "serialization-history-001"}}
    with SqliteSaver.from_conn_string(database) as saver:
        graph = build_graph(saver, runtime, counter)
        result = graph.invoke(
            {
                "primitive_values": make_primitives(),
                "educational_native": fixtures["educational"],
                "question_analysis": fixtures["analysis"],
                "research_plan": fixtures["plan"],
                "source_reference": fixtures["source"],
                "evidence_record": fixtures["evidence"],
                "execution_record": fixtures["execution"],
                "resource_measurements": fixtures["resources"],
                "pending_step": fixtures["pending_step"],
                "messages": fixtures["messages"],
                "educational_envelope": fixtures["envelope"],
                "research_plan_envelope": fixtures["plan_envelope"],
            },
            graph_config,
        )
        latest = graph.get_state(graph_config)
        history_graph = build_graph(saver, runtime, counter)
        history_graph.invoke(
            {"educational_native": fixtures["educational"]}, record_config
        )
        history_before = history_graph.get_state(record_config)
        revised = make_educational_record("Revised educational fixture")
        history_graph.update_state(record_config, {"educational_native": revised})
        history_after = history_graph.get_state(record_config)
        historical = next(
            snapshot
            for snapshot in history_graph.get_state_history(record_config)
            if getattr(snapshot.values.get("educational_native"), "title", None)
            == "Process discovery fixture"
        )
        history_snapshot = history_graph.get_state(historical.config)
        return {
            "role": "A",
            "pid": pid,
            "python_version": sys.version.split()[0],
            "returncode": 0,
            "state": result,
            "latest_checkpoint_id": latest.config["configurable"]["checkpoint_id"],
            "original_types": {
                key: f"{type(value).__module__}.{type(value).__qualname__}"
                for key, value in fixtures.items()
                if key not in {"envelope", "plan_envelope"}
            },
            "history": {
                "before_id": history_before.config["configurable"]["checkpoint_id"],
                "latest_id": history_after.config["configurable"]["checkpoint_id"],
                "old_values": history_snapshot.values,
                "latest_values": history_after.values,
            },
            "node_calls": counter["calls"],
            "runtime_dependency_in_state": "runtime_dependency" in result,
            "runtime_output": result["runtime_output"],
        }


def worker_b(database: str) -> dict[str, Any]:
    logging.basicConfig(level=logging.WARNING)
    pid = os.getpid()
    runtime = DeterministicRuntimeDependency(pid)
    counter = {"calls": 0}
    config = {"configurable": {"thread_id": THREAD_ID}}
    history_config = {"configurable": {"thread_id": "serialization-history-001"}}
    expected = make_contracts()
    expected_primitives = make_primitives()
    with SqliteSaver.from_conn_string(database) as saver:
        graph = build_graph(saver, runtime, counter)
        restored = graph.get_state(config)
        values = restored.values
        history_state = graph.get_state(history_config)
        hist_snapshots = list(graph.get_state_history(history_config))
        original_history = next(
            snapshot
            for snapshot in hist_snapshots
            if getattr(snapshot.values.get("educational_native"), "title", None)
            == "Process discovery fixture"
        )
        history_old = graph.get_state(original_history.config)
        history_latest_id = history_state.config["configurable"]["checkpoint_id"]
        history_after_inspection = graph.get_state(history_config)
        message_values = values["messages"]
        explicit_edu = reconstruct_envelope(values["educational_envelope"])
        explicit_plan = ResearchPlan.model_validate(
            values["research_plan_envelope"]["payload"]
        )
        tool_call = message_values[2].tool_calls[0]
        inference_context = build_inference_context(message_values)
        education_native = values["educational_native"]
        report = {
            "role": "B",
            "pid": pid,
            "python_version": sys.version.split()[0],
            "returncode": 0,
            "checkpoint_id": restored.config["configurable"]["checkpoint_id"],
            "node_calls": counter["calls"],
            "primitive_comparisons": {
                key: describe_value(value, expected_primitives[key])
                for key, value in values["primitive_values"].items()
            },
            "native_models": {
                "educational": describe_value(
                    education_native, expected["educational"]
                ),
                "owner_type": type(education_native.owner).__name__,
                "nested_evidence_types": [
                    type(item).__name__ for item in education_native.evidence
                ],
                "model_dump_matches": education_native.model_dump(mode="json")
                == expected["educational"].model_dump(mode="json"),
                "optional_none": education_native.optional_note is None,
                "research_plan": describe_value(
                    values["research_plan"], expected["plan"]
                ),
                "source_reference": describe_value(
                    values["source_reference"], expected["source"]
                ),
                "evidence_record": describe_value(
                    values["evidence_record"], expected["evidence"]
                ),
                "evidence_identity": values["evidence_record"].evidence_id,
                "evidence_verify_text": values["evidence_record"].verify_text(),
                "execution_record": describe_value(
                    values["execution_record"], expected["execution"]
                ),
                "execution_status": values["execution_record"].status.value,
                "resource_unknowns": {
                    "model_calls": values["resource_measurements"].actual_model_calls,
                    "total_tokens": values["resource_measurements"].total_tokens,
                    "usage_complete": values["resource_measurements"].usage_complete,
                },
                "pending_step_status": values["pending_step"].status,
                "pending_step_resource_unknown": values["pending_step"].resources.get(
                    "model_invocations"
                )
                if isinstance(values["pending_step"].resources, dict)
                else values["pending_step"].resources.model_invocations,
                "question_analysis_type": type(values["question_analysis"]).__name__,
            },
            "messages": {
                "count": len(message_values),
                "types": [type(message).__name__ for message in message_values],
                "ids": [message.id for message in message_values],
                "contents": [message.content for message in message_values],
                "tool_call_id": tool_call["id"],
                "tool_args": tool_call["args"],
                "tool_message_association": message_values[3].tool_call_id,
                "response_metadata": message_values[2].response_metadata,
                "usage_metadata": message_values[2].usage_metadata,
                "additional_kwargs": message_values[2].additional_kwargs,
                "inference_context_ids": [message.id for message in inference_context],
                "tool_history_valid": message_values[3].tool_call_id == tool_call["id"],
            },
            "explicit_reconstruction": {
                "educational_type": type(explicit_edu).__name__,
                "educational_equal": explicit_edu == expected["educational"],
                "plan_type": type(explicit_plan).__name__,
                "plan_equal": explicit_plan == expected["plan"],
                "controls": envelope_controls(values["educational_envelope"])
                | {"valid_model": None},
                "none_preserved": explicit_edu.optional_note is None,
            },
            "history": {
                "old_checkpoint_id": history_old.config["configurable"][
                    "checkpoint_id"
                ],
                "old_title": history_old.values["educational_native"].title,
                "old_record_id": history_old.values["educational_native"].record_id,
                "latest_title": history_state.values["educational_native"].title,
                "latest_id": history_latest_id,
                "id_unchanged_after_inspection": history_after_inspection.config[
                    "configurable"
                ]["checkpoint_id"]
                == history_latest_id,
                "snapshots_before": len(hist_snapshots),
                "snapshots_after": len(list(graph.get_state_history(history_config))),
                "latest_state_unchanged": history_after_inspection.values
                == history_state.values,
            },
            "runtime": {
                "persisted_output": values["runtime_output"],
                "new_dependency_pid": runtime.process_id,
                "dependency_is_in_state": "runtime_dependency" in values,
                "dependency_reconstructed_in_new_process": runtime.process_id == pid,
                "persisted_output_from_prior_process": values["runtime_output"][
                    "created_in_pid"
                ]
                != pid,
            },
        }
        report["explicit_reconstruction"]["valid_model"] = type(explicit_edu).__name__
        report["explicit_reconstruction"]["controls"]["valid_model"] = {
            "record_id": explicit_edu.record_id,
            "equal": explicit_edu == expected["educational"],
        }
    return report


def run_worker(role: str, database: str) -> tuple[dict[str, Any], str]:
    completed = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            role,
            "--database",
            database,
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SECONDS,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Process {role} exited {completed.returncode}.\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    lines = [
        line for line in completed.stdout.splitlines() if line.startswith(RESULT_PREFIX)
    ]
    if len(lines) != 1:
        raise RuntimeError(
            f"Process {role} emitted {len(lines)} JSON result lines.\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    try:
        payload = json.loads(lines[0][len(RESULT_PREFIX) :])
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Malformed worker {role} JSON: {exc}") from exc
    return payload, completed.stderr


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    print("=== Installed serializer ===")
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    with (
        tempfile.TemporaryDirectory(prefix="aion-serde-_") as serde_directory,
        SqliteSaver.from_conn_string(
            str(Path(serde_directory) / "probe.sqlite")
        ) as probe,
    ):
        print(f"Default saver serializer: {type(probe.serde).__name__}")
    print(
        f"JsonPlusSerializer signature: {__import__('inspect').signature(JsonPlusSerializer)}"
    )
    print("pickle_fallback default: False; no pickle fallback enabled")
    print(
        "LANGGRAPH_STRICT_MSGPACK:", os.environ.get("LANGGRAPH_STRICT_MSGPACK", "unset")
    )
    with tempfile.TemporaryDirectory(prefix="aion-79d-") as directory:
        database = str(Path(directory) / "structured.sqlite")
        process_a, stderr_a = run_worker("A", database)
        process_b, stderr_b = run_worker("B", database)
        print(
            f"Process A PID={process_a['pid']} exit={process_a['returncode']} "
            f"node_calls={process_a['node_calls']} checkpoint="
            f"{process_a['latest_checkpoint_id']}"
        )
        if stderr_a.strip():
            print("Process A serializer stderr:", stderr_a.strip())
        print(
            f"Process B PID={process_b['pid']} exit={process_b['returncode']} "
            f"restored_checkpoint={process_b['checkpoint_id']} "
            f"node_calls={process_b['node_calls']}"
        )
        if stderr_b.strip():
            print("Process B serializer warnings/diagnostics:", stderr_b.strip())
        print(f"Restored native model summary: {process_b['native_models']!r}")
        print(
            f"Primitive type/value comparisons: {process_b['primitive_comparisons']!r}"
        )
        print(f"Message summary: {process_b['messages']!r}")
        print(f"Explicit reconstruction: {process_b['explicit_reconstruction']!r}")
        print(f"Historical state: {process_b['history']!r}")
        print(f"Runtime boundary: {process_b['runtime']!r}")
        print(
            "Checkpoint identity preserved across processes: "
            f"{process_a['latest_checkpoint_id'] == process_b['checkpoint_id']}"
        )
    print(f"Temporary directory removed: {not Path(directory).exists()}")


def worker_main(arguments: list[str]) -> None:
    role = arguments[arguments.index("--worker") + 1]
    database = arguments[arguments.index("--database") + 1]
    result = worker_a(database) if role == "A" else worker_b(database)
    print(RESULT_PREFIX + json.dumps(result, default=str, sort_keys=True))


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker_main(sys.argv)
    else:
        main()
