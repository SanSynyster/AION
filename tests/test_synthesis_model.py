import importlib.util
import json
import time
from pathlib import Path

import httpx
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from aion.evaluation.budget import BudgetAttemptJournal, SharedExperimentBudget
from aion.synthesis import (
    ModelFinding,
    ResearchResponseContent,
    ResponseFinding,
    SynthesisProposal,
    build_synthesis_context,
    render_markdown,
    synthesize,
    validate_response,
)

_SPEC = importlib.util.spec_from_file_location(
    "s64model", Path(__file__).parents[1] / "examples/64_synthesis_foundations.py"
)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
fixture = _MODULE.fixture


class ScriptedModel:
    model = "scripted"

    def __init__(self, output):
        self.output = output
        self.calls = 0

    def with_structured_output(self, schema, **kwargs):
        def invoke(_):
            self.calls += 1
            if isinstance(self.output, BaseException):
                raise self.output
            if callable(self.output):
                return self.output()
            return self.output

        return RunnableLambda(invoke)


def structured(proposal, usage=True):
    usage_metadata = (
        {"input_tokens": 9, "output_tokens": 4, "total_tokens": 13} if usage else None
    )
    return {
        "parsed": proposal.model_dump(),
        "parsing_error": None,
        "raw": AIMessage(content="", usage_metadata=usage_metadata),
    }


def test_success_structured_synthesis_citations_and_serialization():
    state = fixture(
        "x",
        (
            ("a", "Synthetic evidence states X.", None),
            ("b", "Synthetic evidence states Y.", None),
        ),
    )
    proposal = SynthesisProposal(
        findings=(
            ModelFinding(text="X.", kind="evidence", evidence_aliases=("E1",)),
            ModelFinding(text="Y.", kind="evidence", evidence_aliases=("E2",)),
            ModelFinding(
                text="Both are reported.",
                kind="evidence",
                evidence_aliases=("E1", "E2"),
            ),
        )
    )
    model = ScriptedModel(structured(proposal))
    ctx, result = synthesize(state, model)
    assert result.status == "success" and result.actual_model_invocations == 1
    assert [x.number for x in result.response.citations] == [1, 2]
    assert "Both are reported.[1][2]" in render_markdown(result.response)
    assert result.response.serialise()
    assert model.calls == 1 and ctx.estimated_tokens > 0


def test_cited_interpretation_is_grounded_and_renders_citation():
    state = fixture(
        "interpretation",
        (("a", "Synthetic evidence describes a related outcome.", None),),
    )
    proposal = SynthesisProposal(
        interpretations=(
            ModelFinding(
                text="This may indicate a relationship, but the passage does not establish causation.",
                kind="interpretation",
                evidence_aliases=("E1",),
            ),
        )
    )
    _, result = synthesize(state, ScriptedModel(structured(proposal)))
    assert result.status == "success"
    assert "causation.[1]" in render_markdown(result.response)


def test_unknown_alias_missing_citation_and_unknown_objective_rejected():
    state = fixture("x", (("a", "Synthetic evidence.", None),))
    for proposal in (
        SynthesisProposal(
            findings=(
                ModelFinding(text="x", kind="evidence", evidence_aliases=("E99",)),
            )
        ),
        SynthesisProposal(findings=(ModelFinding(text="x", kind="evidence"),)),
        SynthesisProposal(
            findings=(
                ModelFinding(
                    text="x", kind="interpretation", objective_ids=("invented",)
                ),
            )
        ),
        SynthesisProposal(
            interpretations=(
                ModelFinding(
                    text="x", kind="interpretation", evidence_aliases=("E99",)
                ),
            )
        ),
    ):
        _, result = synthesize(state, ScriptedModel(structured(proposal)))
        assert result.status == "grounding_failure" and result.response is None


def test_synthesis_schema_cannot_claim_independent_verification():
    try:
        ModelFinding.model_validate(
            {
                "text": "An allegedly verified claim.",
                "kind": "evidence",
                "evidence_aliases": ["E1"],
                "independently_verified": True,
            }
        )
    except ValidationError:
        pass
    else:
        raise AssertionError("model-authored verification status was accepted")


def test_reported_document_version_propagates_from_acquisition_location():
    state = fixture(
        "document-version",
        (("pdf-page-1", "Synthetic PDF page text.", 1),),
    )
    evidence = state["evidence_ledger"]["evidence"][0]
    source_url = evidence["passage"]["source_location_url"]
    state["source_workspace"]["sources"][0]["locations"] = [
        {
            "url": source_url,
            "version": "submitted_manuscript",
            "access": "accessible_when_checked",
        }
    ]
    context = build_synthesis_context(state)
    passage = context.passages[0]
    assert passage.acquisition_url == source_url
    assert passage.document_version == "submitted_manuscript"
    assert passage.content_version_kind == "section_content_sha256"
    response = validate_response(
        context,
        ResearchResponseContent(
            findings=(
                ResponseFinding(
                    text="Page-level finding.",
                    kind="evidence",
                    evidence_aliases=("E1",),
                ),
            )
        ),
        state,
    )
    assert response.citations[0].document_version == "submitted_manuscript"


def test_omitted_reference_and_completed_numerical_reference_validation():
    state = fixture(
        "x",
        (("a", "Synthetic evidence A.", None), ("b", "Synthetic evidence B.", None)),
    )
    context = build_synthesis_context(
        state,
        limits=__import__(
            "aion.synthesis", fromlist=["SynthesisLimits"]
        ).SynthesisLimits(max_passages=1),
    )
    invalid = ResearchResponseContent(
        findings=(
            __import__("aion.synthesis", fromlist=["ResponseFinding"]).ResponseFinding(
                text="x", kind="evidence", evidence_aliases=("E2",)
            ),
        )
    )
    try:
        validate_response(context, invalid, state)
    except ValueError:
        pass
    else:
        raise AssertionError("omitted alias accepted")

    state = fixture("n", ())
    state["execution_outcomes"] = [
        {
            "action": "calculate_mean",
            "status": "completed",
            "output": {"output_type": "numerical_result", "value": 4.0},
        }
    ]
    numeric = SynthesisProposal(
        findings=(
            ModelFinding(
                text="Mean is 4.", kind="numerical", numerical_result_ids=("N1",)
            ),
        )
    )
    _, result = synthesize(state, ScriptedModel(structured(numeric)))
    assert result.status == "success"
    unknown = SynthesisProposal(
        findings=(
            ModelFinding(
                text="Mean is 4.", kind="numerical", numerical_result_ids=("N2",)
            ),
        )
    )
    _, result = synthesize(state, ScriptedModel(structured(unknown)))
    assert result.status == "grounding_failure"


def test_no_evidence_metadata_only_and_unusable_bounded_context_skip_model():
    state = fixture("none", ())
    model = ScriptedModel(None)
    _, result = synthesize(state, model)
    assert result.status == "deterministic_no_evidence" and model.calls == 0
    state = fixture("metadata", ())
    state["source_workspace"]["sources"] = [
        {"source_id": "synthetic:metadata", "title": "Title only"}
    ]
    _, result = synthesize(state, model)
    assert result.status == "deterministic_no_evidence" and model.calls == 0
    state = fixture("omitted", (("a", "Registered text.", None),))
    from aion.synthesis import SynthesisLimits

    _, result = synthesize(state, model, limits=SynthesisLimits(max_passages=0))
    assert result.status == "deterministic_no_usable_context" and model.calls == 0


def test_progressive_initial_execution_numbers_reach_synthesis_context():
    state = fixture("initial-numeric", ())
    state["initial_execution"] = {
        "numerical_results": [
            {
                "result_id": "N1",
                "operation": "calculate_mean",
                "inputs": {"values": [2, 4]},
                "value": 3.0,
                "dependency_result_ids": (),
                "units": None,
                "status": "completed",
            },
            {
                "result_id": "N2",
                "operation": "calculate_percentage_change",
                "inputs": {"old_value": 3.0, "new_value": 4.0},
                "value": 33.333,
                "dependency_result_ids": ("N1",),
                "units": None,
                "status": "completed",
            },
        ]
    }
    context = build_synthesis_context(state)
    assert context.numerical_results[1]["dependency_result_ids"] in (("N1",), ["N1"])


def test_assessment_rejection_partial_limitations_remain_application_owned():
    state = fixture(
        "partial",
        (("a", "Synthetic partial finding.", None),),
        assessment=("invalid", "Assessment rejected."),
    )
    state["assessment_history"] = []
    state["trajectory"] = [
        {"stage": "assessment", "status": "invalid", "detail": "rejected"}
    ]
    state["limitations"].append(
        "Unsupported meta-analysis objective remains unresolved."
    )
    proposal = SynthesisProposal(
        findings=(
            ModelFinding(
                text="Supported partial result.",
                kind="evidence",
                evidence_aliases=("E1",),
            ),
        )
    )
    _, result = synthesize(state, ScriptedModel(structured(proposal)))
    assert result.status == "success"
    markdown = render_markdown(result.response)
    assert "Assessment rejected" in markdown
    assert "Unsupported meta-analysis" in markdown


def test_invalid_assessment_history_is_not_reported_as_valid():
    state = fixture(
        "assessment-status",
        (("a", "Synthetic passage supports a bounded finding.", None),),
    )
    state["assessment_history"] = [
        {"status": "invalid", "error_type": "AssessmentValidationError"}
    ]
    proposal = SynthesisProposal(
        findings=(
            ModelFinding(
                text="A bounded finding.", kind="evidence", evidence_aliases=("E1",)
            ),
        )
    )
    context, result = synthesize(state, ScriptedModel(structured(proposal)))
    assert result.status == "success"
    assert context.assessment_status == "invalid"
    assert result.response.investigation_outcome["assessment_status"] == "invalid"
    assert any("assessment status: invalid" in x for x in result.response.limitations)


def test_invalid_structured_output_and_unknown_usage_are_explicit():
    state = fixture("x", (("a", "Synthetic text.", None),))
    _, failed = synthesize(
        state,
        ScriptedModel(
            {
                "parsed": None,
                "parsing_error": ValueError(),
                "raw": AIMessage(content=""),
            }
        ),
    )
    assert (
        failed.status == "structured_output_failure"
        and failed.actual_model_invocations == 1
    )
    proposal = SynthesisProposal(
        findings=(
            ModelFinding(text="Supported.", kind="evidence", evidence_aliases=("E1",)),
        )
    )
    _, result = synthesize(state, ScriptedModel(structured(proposal, usage=False)))
    assert (
        result.status == "success"
        and result.input_tokens is None
        and result.total_tokens is None
    )


def test_timeout_and_transport_failures_do_not_retry_or_discard_evidence():
    state = fixture("x", (("a", "Synthetic retained evidence.", None),))

    def slow():
        time.sleep(0.08)
        return structured(SynthesisProposal())

    model = ScriptedModel(slow)
    ctx, result = synthesize(state, model, timeout_seconds=0.01)
    assert (
        result.status == "timeout"
        and result.caller_wait_timed_out
        and not result.server_cancellation_confirmed
    )
    assert len(ctx.passages) == 1 and model.calls == 1
    _, result = synthesize(state, ScriptedModel(httpx.ConnectError("offline")))
    assert (
        result.status == "invocation_failure" and result.actual_model_invocations == 1
    )


def test_synthesis_worker_preserves_budget_execution_scope_and_isolation(tmp_path):
    path = tmp_path / "synthesis-budget.jsonl"
    budget = SharedExperimentBudget(
        max_model_attempts=4,
        max_provider_request_attempts=0,
        max_elapsed_seconds=5,
        admission_journal=BudgetAttemptJournal(path),
        run_id="synthesis-context-test",
    )
    state = fixture("context", (("a", "Synthetic evidence.", None),))
    proposal = SynthesisProposal(
        findings=(
            ModelFinding(text="Supported.", kind="evidence", evidence_aliases=("E1",)),
        )
    )

    with budget.execution_scope("slot-one"):
        _, first = synthesize(
            state, ScriptedModel(structured(proposal)), invocation_guard=budget
        )
    with budget.execution_scope("slot-two"):
        _, second = synthesize(
            state, ScriptedModel(structured(proposal)), invocation_guard=budget
        )
    _, run_level = synthesize(
        state, ScriptedModel(structured(proposal)), invocation_guard=budget
    )

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    admissions = [row for row in rows if row["event"] == "admission"]
    assert [first.status, second.status, run_level.status] == [
        "success",
        "success",
        "success",
    ]
    assert [row["execution_identity"] for row in admissions] == [
        "slot-one",
        "slot-two",
        None,
    ]


def test_synthesis_budget_timeout_is_counted_and_keeps_execution_identity(tmp_path):
    path = tmp_path / "synthesis-timeout.jsonl"
    budget = SharedExperimentBudget(
        max_model_attempts=2,
        max_provider_request_attempts=0,
        max_elapsed_seconds=2,
        max_model_caller_wait_seconds=0.01,
        admission_journal=path,
        run_id="synthesis-timeout-context-test",
    )
    state = fixture("timeout", (("a", "Synthetic evidence.", None),))

    def slow_output():
        time.sleep(0.05)
        return structured(SynthesisProposal())

    with budget.execution_scope("slot-timeout"):
        _, result = synthesize(
            state, ScriptedModel(slow_output), invocation_guard=budget
        )

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert result.status == "timeout" and result.caller_wait_timed_out
    assert budget.snapshot().model_attempts == 1
    assert [row["execution_identity"] for row in rows] == [
        "slot-timeout",
        "slot-timeout",
    ]
    assert [row["status"] for row in rows] == ["admitted", "uncertain"]
