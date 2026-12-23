import importlib.util
from pathlib import Path

import httpx
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from aion.evaluation.production_adapters import observations_from_research_result
from aion.evidence import make_evidence_record
from aion.gap_driven_research import ApplicationResearchState
from aion.iterative_investigation import IterativeInvestigationRuntime
from aion.production_research import ProductionResearchRuntime
from aion.progressive_research import ProgressiveDecision, ProgressiveResearchRuntime
from aion.research_assessment import ResearchObjective
from aion.research_run import (
    ResearchDependencies,
    ResearchRunConfig,
    _synthesis_has_uncertain_server_execution,
    run_research,
)
from aion.retrieval.documents import ContentSection, InspectedSource, SourceReference
from aion.schemas import QuestionAnalysis
from aion.synthesis import ModelFinding, SynthesisProposal, SynthesisRunResult

_SPEC = importlib.util.spec_from_file_location(
    "s64run", Path(__file__).parents[1] / "examples/64_synthesis_foundations.py"
)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
fixture = _MODULE.fixture


class Model:
    model = "scripted"

    def __init__(self, output):
        self.output = output
        self.calls = 0

    def with_structured_output(self, schema, **kwargs):
        def invoke(_):
            self.calls += 1
            if isinstance(self.output, BaseException):
                raise self.output
            return self.output

        return RunnableLambda(invoke)


def output(proposal):
    return {
        "parsed": proposal.model_dump(),
        "parsing_error": None,
        "raw": AIMessage(
            content="",
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        ),
    }


class Runtime:
    def __init__(self, state, **kwargs):
        self.state = state
        self.kwargs = kwargs
        self.closed = False
        self.production = None

    def invoke(self):
        return self.state

    def close(self):
        self.closed = True


def run(state, model, *, config=None, route="research"):
    made = []

    def factory(**kwargs):
        runtime = Runtime(state, **kwargs)
        made.append(runtime)
        return runtime

    deps = ResearchDependencies(
        model=model,
        investigation_factory=factory,
        classify_route=lambda _: route,
        model_execution_kind="simulated",
    )
    result = run_research(
        "Synthetic research question", config or ResearchRunConfig(), deps
    )
    return result, made


def test_integrated_grounded_response_serialization_resources_and_cleanup():
    state = fixture(
        "u01", (("evidence", "Synthetic evidence supports finding.", None),)
    )
    proposal = SynthesisProposal(
        findings=(
            ModelFinding(
                text="A supported synthetic finding.",
                kind="evidence",
                evidence_aliases=("E1",),
            ),
        )
    )
    model = Model(output(proposal))
    result, runtimes = run(state, model)
    assert result.final_response_type == "evidence_backed_synthesis"
    assert result.grounded_response.citations[0].number == 1
    observations, _, _, _ = observations_from_research_result(result)
    assert observations.evidence_passages
    assert (
        observations.evidence_passages[0].evidence_id
        == result.grounded_response.citations[0].evidence_id
    )
    assert (
        observations.evidence_passages[0].text == "Synthetic evidence supports finding."
    )
    assert observations.evidence_passages[0].citation_references == ("1",)
    assert (
        observations.citations[0].resolved_evidence_id
        == observations.evidence_passages[0].evidence_id
    )
    assert "[1]" in result.rendered_markdown
    assert result.serialise()
    assert model.calls == 1 and runtimes[0].closed
    assert result.resource_measurements.simulated_model_calls == 1


def test_partial_investigation_and_rejected_assessment_still_synthesise():
    state = fixture("u02", (("accuracy", "Synthetic accuracy is 0.81.", None),))
    state["unresolved_gaps"] = (
        {"objective_id": "o2", "reason": "Efficiency measurement unavailable."},
    )
    state["assessment_history"] = []
    state["trajectory"] = [
        {"stage": "assessment", "status": "invalid", "detail": "rejected"}
    ]
    proposal = SynthesisProposal(
        findings=(
            ModelFinding(
                text="Accuracy was 0.81.", kind="evidence", evidence_aliases=("E1",)
            ),
        )
    )
    result, _ = run(state, Model(output(proposal)))
    assert result.final_response_type == "partial_evidence_backed_synthesis"
    assert "assessment" in result.rendered_markdown.casefold()
    assert "Efficiency measurement unavailable" in result.rendered_markdown


def test_invalid_synthesis_falls_back_with_detailed_diagnostics_and_evidence():
    state = fixture("u05", (("evidence", "Synthetic retained passage.", None),))
    proposal = SynthesisProposal(
        findings=(
            ModelFinding(
                text="Unaccepted finding.", kind="evidence", evidence_aliases=("E99",)
            ),
        )
    )
    result, _ = run(state, Model(output(proposal)))
    assert result.final_response_type == "deterministic_evidence_report"
    assert result.grounded_response is None
    assert "Unaccepted finding" not in result.rendered_markdown
    assert "Synthetic retained passage" in result.rendered_markdown
    diagnostic = result.synthesis_outcome.diagnostic
    assert (
        diagnostic["rejected_proposal"]["findings"][0]["text"] == "Unaccepted finding."
    )
    assert diagnostic["finding_index"] == 0 and diagnostic["invalid_reference"] == "E99"


def test_numerical_results_survive_synthesis_failure_with_dependencies():
    state = fixture("numeric", ())
    state["execution_outcomes"] = [
        {
            "action": "calculate_mean",
            "status": "completed",
            "output": {"output_type": "numerical_result", "value": 10.0},
        },
        {
            "action": "calculate_percentage_change",
            "status": "completed",
            "output": {"output_type": "numerical_result", "value": 20.0},
        },
    ]
    state["action_history"] = [
        {"action": "calculate_mean", "arguments": {"values": [8.0, 10.0, 12.0]}},
        {
            "action": "calculate_percentage_change",
            "arguments": {"old_value": 10.0, "new_value": 12.0},
        },
    ]
    bad = SynthesisProposal(
        findings=(
            ModelFinding(
                text="wrong number", kind="numerical", numerical_result_ids=("N99",)
            ),
        )
    )
    result, _ = run(state, Model(output(bad)))
    assert result.final_response_type == "deterministic_evidence_report"
    assert "calculate_mean" in result.rendered_markdown
    assert "dependencies=('N1',)" in result.rendered_markdown


def test_no_evidence_skips_model_and_metadata_only_report_is_distinct():
    state = fixture("none", ())
    model = Model(None)
    result, _ = run(state, model)
    assert result.final_response_type == "no_evidence_limitation_report"
    assert model.calls == 0
    state["source_workspace"]["sources"] = [
        {
            "source_id": "s",
            "title": "Synthetic title",
            "content_availability": "metadata_only",
        }
    ]
    result, _ = run(state, model)
    assert "Source metadata only" in result.rendered_markdown
    assert model.calls == 0


def test_explicit_evidence_requirement_overrides_direct_route():
    state = fixture("route", (("e", "Synthetic source passage.", None),))
    proposal = SynthesisProposal(
        findings=(
            ModelFinding(text="Finding.", kind="evidence", evidence_aliases=("E1",)),
        )
    )
    made = []

    def factory(**kwargs):
        runtime = Runtime(state, **kwargs)
        made.append(runtime)
        return runtime

    deps = ResearchDependencies(
        model=Model(output(proposal)),
        investigation_factory=factory,
        classify_route=lambda _: "direct_conceptual",
        direct_answer=lambda *_: "unrestricted",
        model_execution_kind="simulated",
    )
    result = run_research("Read the source and explain this", ResearchRunConfig(), deps)
    assert result.response_path == "evidence_requirement_conflict"
    assert result.direct_response is None and result.grounded_response is not None
    assert any("Routing conflict" in x for x in result.limitations)


def test_synthesis_reservation_and_insufficient_remaining_budget():
    state = fixture("reserved", (("e", "Synthetic evidence.", None),))
    state["resources"] = {
        "model_invocations": 16,
        "model_call_records": [
            {
                "purpose": "followup_proposal",
                "execution": "simulated",
                "input_tokens": 1,
                "output_tokens": 1,
            }
            for _ in range(16)
        ],
    }
    proposal = SynthesisProposal(
        findings=(
            ModelFinding(text="Supported.", kind="evidence", evidence_aliases=("E1",)),
        )
    )
    config = ResearchRunConfig(model_call_budget=17, reserved_synthesis_calls=1)
    result, runtimes = run(state, Model(output(proposal)), config=config)
    assert runtimes[0].kwargs["budgets"].model_invocations == 16
    assert result.synthesis_outcome.status == "success"
    exhausted = dict(state)
    exhausted["resources"] = {
        "model_invocations": 2,
        "model_call_records": [
            {"purpose": "x", "execution": "simulated"} for _ in range(2)
        ],
    }
    result, _ = run(
        exhausted, Model(None), config=ResearchRunConfig(model_call_budget=2)
    )
    assert result.synthesis_outcome is None
    assert "budget" in result.rendered_markdown.casefold()


def test_transport_failure_preserves_records_and_direct_response_is_distinct():
    state = fixture(
        "transport", (("e", "Synthetic evidence survives transport failure.", None),)
    )
    result, _ = run(state, Model(httpx.ConnectError("offline")))
    assert result.final_response_type == "deterministic_evidence_report"
    assert "Synthetic evidence survives" in result.rendered_markdown
    deps = ResearchDependencies(
        model=Model(None),
        investigation_factory=lambda **_: None,
        classify_route=lambda _: "direct_conceptual",
        direct_answer=lambda *_: "Conceptual only.",
        model_execution_kind="simulated",
    )
    direct = run_research("What is a synthetic concept?", ResearchRunConfig(), deps)
    assert direct.final_response_type == "direct_conceptual_response"
    assert "Direct conceptual response" in direct.rendered_markdown


def test_shared_deadline_skips_synthesis_and_returns_limited_report():
    state = fixture("deadline", (("e", "Synthetic evidence.", None),))
    model = Model(output(SynthesisProposal()))
    config = ResearchRunConfig(overall_timeout_seconds=0.000001)
    result, _ = run(state, model, config=config)
    assert result.synthesis_outcome is None and model.calls == 0
    assert "deadline" in result.rendered_markdown.casefold()


def test_rendering_failure_uses_deterministic_fallback(monkeypatch):
    import aion.research_run as workflow

    state = fixture(
        "render", (("e", "Synthetic passage retained after render failure.", None),)
    )
    proposal = SynthesisProposal(
        findings=(
            ModelFinding(text="Finding.", kind="evidence", evidence_aliases=("E1",)),
        )
    )
    monkeypatch.setattr(
        workflow,
        "render_markdown",
        lambda _: (_ for _ in ()).throw(RuntimeError("renderer unavailable")),
    )
    result, _ = run(state, Model(output(proposal)))
    assert result.grounded_response is None
    assert result.final_response_type == "deterministic_evidence_report"
    assert result.failure_diagnostics["rendering"]["error_type"] == "RuntimeError"
    assert "Synthetic passage retained" in result.rendered_markdown


def test_run_isolation_does_not_reuse_prior_evidence_or_response():
    first = fixture("one", (("e", "First isolated fixture passage.", None),))
    second = fixture("two", ())
    proposal = SynthesisProposal(
        findings=(
            ModelFinding(text="First only.", kind="evidence", evidence_aliases=("E1",)),
        )
    )
    a, _ = run(first, Model(output(proposal)))
    model_b = Model(None)
    b, _ = run(second, model_b)
    assert a.run_id != b.run_id
    assert "First isolated fixture passage" not in b.rendered_markdown
    assert model_b.calls == 0


def test_context_integrity_failure_withholds_passage_and_returns_explicit_report():
    state = fixture("corrupt", (("e", "Synthetic passage.", None),))
    state["evidence_ledger"]["evidence"][0]["text"] = "tampered passage"
    result, _ = run(state, Model(None))
    assert result.synthesis_outcome is None
    assert result.evidence_report.evidence_status == "integrity_failure"
    assert not result.evidence_report.passages
    assert "integrity checks" in result.rendered_markdown


def test_uncertain_assessment_execution_skips_synthesis_and_preserves_state():
    state = fixture(
        "uncertain",
        (("e", "Preserved passage after uncertain model execution.", None),),
    )
    state.setdefault("resources", {})["model_call_records"] = [
        {
            "purpose": "research_assessment",
            "status": "caller_wait_timeout",
            "deadline_outcome": "timeout",
            "server_execution_status": "unknown",
            "input_tokens": None,
            "output_tokens": None,
        }
    ]
    state["resources"]["model_invocations"] = 1
    state["execution_outcomes"] = [
        {
            "action": "calculate_mean",
            "status": "completed",
            "output": {"output_type": "numerical_result", "value": 80.0},
        }
    ]
    state.setdefault("initial_execution", {})["numerical_results"] = [
        {
            "result_id": "N-actual",
            "operation": "calculate_mean",
            "inputs": {"values": [70, 80, 90]},
            "value": 80.0,
            "status": "completed",
        }
    ]
    model = Model(output(SynthesisProposal()))
    result, _ = run(state, model)
    assert model.calls == 0
    assert result.synthesis_outcome.status == "skipped_uncertain_upstream_invocation"
    assert result.synthesis_outcome.actual_model_invocations == 0
    assert result.synthesis_outcome.input_tokens is None
    assert result.resource_measurements.model_call_attempts == 1
    assert result.investigation_outcome["evidence_ledger"]["evidence"]
    assert result.evidence_report.numerical_results[0]["value"] == 80.0
    assert "not attempted" in result.rendered_markdown
    assert "No cancellation is inferred" in " ".join(result.limitations)


def test_completed_investigation_timeout_configuration_still_synthesizes():
    state = fixture("ordinary-timeout-config", (("e", "Passage.", None),))
    state.setdefault("resources", {})["model_call_records"] = [
        {
            "purpose": "research_assessment",
            "status": "completed",
            "deadline_seconds": 180,
            "deadline_outcome": "completed",
            "server_execution_status": "not_reported",
        }
    ]
    proposal = SynthesisProposal(
        findings=(
            ModelFinding(text="A finding.", kind="evidence", evidence_aliases=("E1",)),
        )
    )
    model = Model(output(proposal))
    result, _ = run(state, model)
    assert model.calls == 1
    assert result.synthesis_outcome.status == "success"
    assert "Semantic evidence support was not assessed" in result.rendered_markdown


def test_explicit_transport_timeout_blocks_inference_without_cancellation_claim():
    state = fixture("transport-timeout", (("e", "Retained passage.", None),))
    state.setdefault("resources", {})["model_call_records"] = [
        {
            "purpose": "research_assessment",
            "status": "transport_failure",
            "error_type": "ReadTimeout",
            "server_cancellation_confirmed": False,
        }
    ]
    model = Model(output(SynthesisProposal()))
    result, _ = run(state, model)
    assert model.calls == 0
    assert result.synthesis_outcome.status == "skipped_uncertain_upstream_invocation"
    assert "no cancellation is inferred" in result.rendered_markdown.casefold()


def test_downstream_synthesis_timeout_contract_is_structured():
    timed_out = SynthesisRunResult(
        status="timeout",
        error_type="TimeoutError",
        actual_model_invocations=1,
        elapsed_ms=180_000,
        structured_output_status="failed",
        structural_validation_status="not_attempted",
        caller_wait_timed_out=True,
    )
    assert _synthesis_has_uncertain_server_execution(timed_out)
    transport_timeout = timed_out.model_copy(
        update={
            "status": "invocation_failure",
            "caller_wait_timed_out": False,
            "error_type": "ReadTimeout",
            "server_cancellation_confirmed": False,
        }
    )
    assert _synthesis_has_uncertain_server_execution(transport_timeout)
    ordinary_error = transport_timeout.model_copy(
        update={"error_type": "HTTPStatusError"}
    )
    assert not _synthesis_has_uncertain_server_execution(ordinary_error)


def test_direct_generation_attempt_is_accounted_with_unknown_usage():
    state = fixture("direct-accounting", ())
    dependencies = ResearchDependencies(
        model=Model(output(SynthesisProposal(findings=()))),
        investigation_factory=lambda **_: Runtime(state),
        classify_route=lambda _: "direct_conceptual",
        direct_answer=lambda *_: "A direct answer with unavailable usage metadata.",
        model_execution_kind="actual",
    )
    result = run_research(
        "Explain a concept.",
        ResearchRunConfig(verification_mode="none", response_path="direct_conceptual"),
        dependencies,
    )

    assert result.direct_invocation_outcome["attempts"] == 1
    assert result.resource_measurements.model_call_attempts == 1
    assert result.resource_measurements.actual_model_calls == 1
    assert result.resource_measurements.simulated_model_calls == 0
    assert result.resource_measurements.input_tokens is None
    assert result.resource_measurements.output_tokens is None
    assert result.resource_measurements.total_tokens is None


def test_rejected_finding_context_is_presented_without_overstating_checks(monkeypatch):
    import aion.research_run as workflow
    from aion.verification import DeterministicVerificationRunResult

    state = fixture("rejected-finding-context", (("e", "Passage.", None),))
    proposal = SynthesisProposal(
        findings=(
            ModelFinding(
                text="A candidate assertion.", kind="evidence", evidence_aliases=("E1",)
            ),
        )
    )

    def reject_context(response, _investigation, *, run_id, **_kwargs):
        return DeterministicVerificationRunResult(
            run_id=run_id,
            candidate_response=response,
            findings=(),
            contexts=(),
            status="context_failure",
            diagnostics=({"reason": "synthetic bound rejection"},),
            total_elapsed_ms=0,
        )

    monkeypatch.setattr(workflow, "verify_response_deterministically", reject_context)
    result, _ = run(state, Model(output(proposal)))
    assert (
        "deterministic finding checks were unavailable"
        in result.rendered_markdown.casefold()
    )
    assert "Semantic evidence support was not assessed" in result.rendered_markdown
    assert "A candidate assertion." in result.rendered_markdown


def test_completed_deterministic_checks_are_labeled_narrowly(monkeypatch):
    import aion.research_run as workflow
    from aion.verification import (
        CandidateFinding,
        DeterministicCheck,
        DeterministicVerificationRunResult,
    )

    state = fixture("narrow-check", (("e", "Passage.", None),))
    proposal = SynthesisProposal(
        findings=(
            ModelFinding(
                text="A candidate assertion.", kind="evidence", evidence_aliases=("E1",)
            ),
        )
    )

    def completed_check(response, _investigation, *, run_id, **_kwargs):
        finding = CandidateFinding(
            finding_id="finding-1",
            finding_alias="F1",
            order=0,
            original_text=response.content.findings[0].text,
            original_kind="evidence",
            evidence_aliases=("E1",),
        )
        check = DeterministicCheck(
            finding_id=finding.finding_id,
            dimension="structural_reference_validity",
            status="supported",
            justification="The registered reference resolves structurally.",
        )
        return DeterministicVerificationRunResult(
            run_id=run_id,
            candidate_response=response,
            findings=(finding,),
            contexts=(),
            deterministic_checks=(check,),
            status="success",
            total_elapsed_ms=0,
        )

    monkeypatch.setattr(workflow, "verify_response_deterministically", completed_check)
    result, _ = run(state, Model(output(proposal)))
    assert "SEMANTICALLY UNASSESSED" in result.rendered_markdown
    assert (
        "Deterministic structural_reference_validity: **supported**"
        in result.rendered_markdown
    )
    assert (
        "do not establish support for the complete finding" in result.rendered_markdown
    )
    assert result.grounded_response.content.findings[0].text == "A candidate assertion."


def test_numerical_only_candidate_marks_finding_verification_inapplicable():
    state = fixture("numeric-no-finding", ())
    state.setdefault("initial_execution", {})["numerical_results"] = [
        {
            "result_id": "N1",
            "operation": "calculate_mean",
            "inputs": {"values": [1, 2, 3]},
            "value": 2,
            "status": "completed",
        }
    ]
    result, _ = run(state, Model(output(SynthesisProposal())))
    assert result.grounded_response is not None
    assert (
        "No accepted candidate research finding was available"
        in result.rendered_markdown
    )
    assert "Semantic evidence support was not assessed" in result.rendered_markdown


def test_real_assessment_read_timeout_preserves_state_and_skips_synthesis():
    question = "Investigate a synthetic result and retain its evidence."
    objective = ResearchObjective(
        objective_id="timeout-objective",
        description="Preserve acquired evidence and numerical results.",
        requested_dimensions=("result",),
        provenance="explicit_user",
    )
    model = Model(output(SynthesisProposal(findings=())))
    productions = []

    def factory(**kwargs):
        production = ProductionResearchRuntime(run_id=kwargs["run_id"])
        productions.append(production)
        source = SourceReference(
            provider="synthetic",
            provider_source_id="timeout-source",
            title="Synthetic source",
            canonical_url="https://example.invalid/source",
        )
        section = ContentSection(
            section_id="results",
            section_type="article_section",
            heading="Results",
            text="Synthetic fixture result is 91 percent.",
        )
        inspected = InspectedSource(
            source=source,
            retrieval_method="provider_inspection",
            content_availability="partial_document_content",
            document_content_complete=False,
            sections=(section,),
        )

        def initial():
            key = production.workspace.seed(source, "synthetic provenance")
            entry = production.workspace.resolve(key)
            entry.inspected = inspected
            production.ledger.register_evidence(
                make_evidence_record(inspected, section, 0, len(section.text)),
                source=inspected,
                section=section,
            )
            return {
                "status": "completed",
                "resources": {},
                "numerical_results": [
                    {
                        "result_id": "N1",
                        "operation": "calculate_mean",
                        "inputs": {"values": [80, 90]},
                        "value": 85,
                        "status": "completed",
                    }
                ],
            }

        def assess(*_):
            raise httpx.ReadTimeout("synthetic read timeout")

        return IterativeInvestigationRuntime(
            run_id=kwargs["run_id"],
            question=question,
            objectives=(objective,),
            production=production,
            initial_executor=initial,
            observe=lambda *_: ApplicationResearchState(
                research_question=question, objectives=(objective,)
            ),
            assess=assess,
            model=kwargs["model"],
            budgets=kwargs["budgets"],
            model_execution_kind=kwargs["model_execution_kind"],
        )

    result = run_research(
        question,
        ResearchRunConfig(verification_mode="deterministic"),
        ResearchDependencies(
            model=model,
            investigation_factory=factory,
            model_execution_kind="actual",
        ),
    )
    assert result.synthesis_outcome.status == "skipped_uncertain_upstream_invocation"
    assert result.synthesis_outcome.actual_model_invocations == 0
    assert model.calls == 0
    assert "Synthetic fixture result is 91 percent." in result.rendered_markdown
    assert "N1: calculate_mean" in result.rendered_markdown
    assert result.resource_measurements.model_call_attempts == 1
    assert result.resource_measurements.input_tokens is None
    assert result.resource_measurements.output_tokens is None
    assert (
        result.investigation_outcome["resources"]["model_call_records"][-1][
            "error_type"
        ]
        == "ReadTimeout"
    )
    productions[0].close()


def test_claim_generation_read_timeout_blocks_assessment_and_synthesis_end_to_end():
    question = "Generate structured claims from the available evidence."
    objective = ResearchObjective(
        objective_id="claim-timeout-objective",
        description="Generate evidence-grounded claims.",
        requested_dimensions=("claim generation",),
        provenance="explicit_user",
    )

    class ClaimTimeoutModel(Model):
        def __init__(self):
            super().__init__(httpx.ReadTimeout("synthetic claim generation timeout"))

    model = ClaimTimeoutModel()
    productions = []
    assessment_calls = []
    decisions = iter(
        (
            ProgressiveDecision(action="select_source", alias="S1"),
            ProgressiveDecision(action="select_section", alias="P1"),
            ProgressiveDecision(
                action="generate_structured_claims", evidence_aliases=["E1"]
            ),
        )
    )

    def factory(**kwargs):
        source = SourceReference(
            provider="openalex",
            provider_source_id="W900",
            title="Synthetic claim source",
            canonical_url="https://example.invalid/claim-source",
        )
        section = ContentSection(
            section_id="results",
            section_type="article_section",
            heading="Results",
            text="A synthetic result is 91 percent.",
        )

        class Inspector:
            provider = "openalex"

            def inspect(self, selected_source):
                return InspectedSource(
                    source=selected_source,
                    retrieval_method="provider_inspection",
                    content_availability="partial_document_content",
                    document_content_complete=False,
                    sections=(section,),
                )

        production = ProductionResearchRuntime(
            run_id=kwargs["run_id"],
            claim_model=model,
            openalex_inspector=Inspector(),
        )
        productions.append(production)
        production.workspace.seed(source, "synthetic fixture")

        progressive = ProgressiveResearchRuntime(
            run_id=kwargs["run_id"],
            model=model,
            model_execution_kind="simulated",
            production_runtime=production,
            classification_chain=RunnableLambda(
                lambda _: {
                    "parsed": QuestionAnalysis(
                        topic="synthetic research",
                        intent="investigation",
                        complexity="high",
                        requires_external_evidence=True,
                        rationale="Scripted offline test classification.",
                    )
                }
            ),
            decision_chain=RunnableLambda(lambda _: {"parsed": next(decisions)}),
            direct_chain=RunnableLambda(lambda _: "unused direct response"),
        )

        def unexpected_assessment(*_):
            assessment_calls.append(True)
            raise RuntimeError("assessment call observed in regression")

        return IterativeInvestigationRuntime.from_progressive_runtime(
            progressive=progressive,
            question=question,
            run_id=kwargs["run_id"],
            production=production,
            objectives=(objective,),
            model=model,
            model_execution_kind="simulated",
            production_execution_kind="simulated",
            budgets=kwargs["budgets"],
            observe=lambda _initial, _production, _actions: ApplicationResearchState(
                research_question=question, objectives=(objective,)
            ),
            assess=unexpected_assessment,
        )

    result = run_research(
        question,
        ResearchRunConfig(verification_mode="hybrid", decomposition_enabled=True),
        ResearchDependencies(
            model=model,
            investigation_factory=factory,
            model_execution_kind="simulated",
        ),
    )

    investigation = result.investigation_outcome
    production_records = [
        row
        for row in investigation["resources"]["model_call_records"]
        if row.get("purpose") == "claim_generation"
    ]
    assert len(production_records) == 1, result.serialise()
    assert assessment_calls == []
    assert production_records[0]["status"] == "transport_timeout"
    assert production_records[0]["error_type"] == "ReadTimeout"
    assert production_records[0]["server_execution_status"] == "unknown"
    assert production_records[0]["input_tokens"] is None
    assert model.calls == 1
    assert result.synthesis_outcome.status == "skipped_uncertain_upstream_invocation"
    assert result.synthesis_outcome.actual_model_invocations == 0
    assert result.semantic_finding_verification is None
    assert "A synthetic result is 91 percent." in result.rendered_markdown
    assert "uncertain" in result.rendered_markdown.casefold()
    assert result.resource_measurements.input_tokens is None
    assert result.resource_measurements.output_tokens is None
    assert result.resource_measurements.model_calls_by_stage["claim_generation"] == 1
    assert result.resource_measurements.model_calls_by_stage["research_assessment"] == 0
    assert result.resource_measurements.model_calls_by_stage["synthesis"] == 0
    assert (
        result.resource_measurements.model_calls_by_stage["semantic_verification"] == 0
    )
    assert result.resource_measurements.model_calls_by_stage["claim_decomposition"] == 0
    assert investigation["evidence_ledger"]["evidence"]
    assert any(
        row.get("purpose") == "classification"
        for row in investigation["resources"]["model_call_records"]
    )
    assert result.resource_measurements.model_call_attempts == 5
    assert {
        row.get("purpose") for row in investigation["resources"]["model_call_records"]
    } >= {"classification", "initial_action_selection", "claim_generation"}
    productions[0].close()
