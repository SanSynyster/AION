import importlib.util
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from aion.synthesis import (
    ResearchResponseContent,
    ResponseFinding,
    SynthesisLimits,
    build_synthesis_context,
    validate_response,
)
from aion.verification import (
    ClaimDecompositionProposal,
    DecompositionAssertionProposal,
    VerificationContextError,
    VerificationDependencies,
    VerificationLimits,
    VerificationRunResult,
    build_verification_contexts,
    decompose_response,
)

_SPEC = importlib.util.spec_from_file_location(
    "s64fixture", Path(__file__).parents[1] / "examples/64_synthesis_foundations.py"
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
            return self.output

        return RunnableLambda(invoke)


def make_response(text, *, kind="evidence", evidence=True, objectives=True):
    state = fixture(
        "verify",
        (
            (
                "results",
                "System A achieved 84% accuracy under synthetic conditions.",
                None,
            ),
        ),
    )
    state["original_question"] = "What did the synthetic report find?"
    state["objectives"] = [{"objective_id": "o1", "description": "result"}]
    context = build_synthesis_context(state)
    finding = ResponseFinding(
        text=text,
        kind=kind,
        evidence_aliases=("E1",) if evidence else (),
        objective_ids=("o1",) if objectives else (),
    )
    response = validate_response(
        context, ResearchResponseContent(findings=(finding,)), state
    )
    return state, context, response


def structured(assertions):
    proposal = ClaimDecompositionProposal(assertions=tuple(assertions))
    return {
        "parsed": proposal.model_dump(),
        "parsing_error": None,
        "raw": AIMessage(
            content="",
            usage_metadata={"input_tokens": 7, "output_tokens": 3, "total_tokens": 10},
        ),
    }


def row(
    text,
    kinds=("source_factual",),
    qualification=(),
    target="source_evidence",
    alias="F1",
):
    return DecompositionAssertionProposal(
        parent_finding_alias=alias,
        text=text,
        assertion_kinds=kinds,
        scope_qualifications=qualification,
        attribution_target=target,
    )


def test_compound_decomposition_preserves_candidate_and_unassessed_targets():
    text = "System A achieved 84% accuracy compared with 78% for System B."
    state, context, response = make_response(text)
    model = ScriptedModel(
        structured(
            [
                row("System A achieved 84% accuracy", ("numerical", "source_factual")),
                row("78% for System B", ("numerical", "source_factual")),
                row(
                    "System A achieved 84% accuracy compared with 78% for System B",
                    ("comparative", "numerical"),
                ),
            ]
        )
    )
    result = decompose_response(
        response,
        state,
        VerificationDependencies(decomposition_model=model),
        run_id="test",
        synthesis_context=context,
    )
    assert result.status == "success"
    assert [x.text for x in result.assertions][1] == "78% for System B"
    assert all(
        x.evidence_ids == tuple(response.evidence_aliases.values())
        for x in result.assertions
    )
    assert {o.status for o in result.outcomes} == {"unassessed"}
    assert result.candidate_response == response
    assert result.verification_performed is False
    assert (
        VerificationRunResult.model_validate_json(result.serialise()).run_id
        == result.run_id
    )


def test_numerical_sign_is_preserved_without_correction():
    state, context, response = make_response("The change was −7.0%.")
    model = ScriptedModel(structured([row("−7.0%", ("numerical",))]))
    result = decompose_response(
        response,
        state,
        VerificationDependencies(decomposition_model=model),
        run_id="sign",
        synthesis_context=context,
    )
    assert result.assertions[0].text == "−7.0%"
    assert "−70.0%" not in result.assertions[0].text


def test_generalisation_and_causal_predictive_assertions_are_not_filtered():
    text = "This proves MAS are generally superior. The response caused safer choices and predicts future risk-taking."
    state, context, response = make_response(text, kind="interpretation")
    parts = [
        row("This proves MAS are generally superior", ("generalisation",)),
        row("The response caused safer choices", ("causal", "interpretation")),
        row("predicts future risk-taking", ("predictive", "interpretation")),
    ]
    result = decompose_response(
        response,
        state,
        VerificationDependencies(decomposition_model=ScriptedModel(structured(parts))),
        run_id="claims",
        synthesis_context=context,
    )
    assert [x.text for x in result.assertions] == [x.text for x in parts]


def test_application_facts_and_assessment_rejection_are_application_owned():
    state, _context, response = make_response("The assessment was rejected.")
    state["assessment_history"] = [{"status": "invalid"}]
    _candidates, contexts = build_verification_contexts(response, state, run_id="app")
    assert any(
        x.fact_type == "assessment_status" and "invalid" in x.text
        for x in contexts[0].application_facts
    )


def test_context_exposes_full_ledger_and_marks_truncated_synthesis_excerpt():
    state, _context, response = make_response("System A achieved 84% accuracy.")
    tiny = build_synthesis_context(
        state,
        limits=SynthesisLimits(max_passage_characters=10),
    )
    _, contexts = build_verification_contexts(
        response,
        state,
        run_id="full",
        synthesis_context=tiny,
        limits=VerificationLimits(max_context_characters=3600),
    )
    passage = contexts[0].passages[0]
    assert passage.text.startswith("System A achieved 84% accuracy")
    assert passage.synthesis_context_status == "included_truncated"
    assert passage.synthesis_excerpt != passage.text
    assert passage.document_version is None


def test_unknown_parent_or_rewritten_assertion_is_rejected_and_original_preserved():
    state, context, response = make_response("A report states 84%.")
    proposal = structured([row("A report states 84%.", alias="F9")])
    result = decompose_response(
        response,
        state,
        VerificationDependencies(decomposition_model=ScriptedModel(proposal)),
        run_id="bad",
        synthesis_context=context,
    )
    assert result.status == "validation_failure"
    assert result.candidate_response == response
    assert result.diagnostics[0]["parent_finding_alias"] == "F9"
    assert result.proposals


def test_bad_candidate_reference_rejected_before_model_call():
    state, _context, response = make_response("A report states 84%.")
    bad = response.model_copy(
        update={
            "content": response.content.model_copy(
                update={
                    "findings": (
                        response.content.findings[0].model_copy(
                            update={"evidence_aliases": ("E9",)}
                        ),
                    )
                }
            )
        }
    )
    model = ScriptedModel(structured([row("A report states 84%.")]))
    result = decompose_response(
        bad, state, VerificationDependencies(decomposition_model=model), run_id="ref"
    )
    assert result.status == "context_failure"
    assert model.calls == 0


def test_transport_failure_preserves_candidate_and_unknown_usage():
    state, context, response = make_response("A report states 84%.")
    model = ScriptedModel(ConnectionError("synthetic transport failure"))
    result = decompose_response(
        response,
        state,
        VerificationDependencies(decomposition_model=model, execution_kind="actual"),
        run_id="transport",
        synthesis_context=context,
    )
    assert result.status == "invocation_failure"
    assert result.candidate_response == response
    assert result.invocations[0].input_tokens is None
    assert result.total_input_tokens is None


def test_document_version_and_page_provenance_reach_verification_context():
    state = fixture(
        "document",
        (("page-7", "Synthetic PDF page passage.", 7),),
    )
    state["original_question"] = "What does the supplied PDF page report?"
    state["source_workspace"]["sources"][0]["locations"] = [
        {
            "url": "https://example.invalid/0",
            "version": "submitted manuscript v3",
        }
    ]
    synthesis = build_synthesis_context(state)
    response = validate_response(
        synthesis,
        ResearchResponseContent(
            findings=(
                ResponseFinding(
                    text="Synthetic PDF page passage.",
                    kind="evidence",
                    evidence_aliases=("E1",),
                ),
            )
        ),
        state,
    )
    _findings, contexts = build_verification_contexts(
        response, state, run_id="document", synthesis_context=synthesis
    )
    passage = contexts[0].passages[0]
    assert passage.document_version == "submitted manuscript v3"
    assert passage.page_number == 7
    assert passage.acquisition_url == "https://example.invalid/0"
    assert passage.evidence_id == response.evidence_aliases["E1"]


def test_unknown_objective_reference_is_rejected():
    state, _context, response = make_response("A report states 84%.")
    invalid = response.model_copy(
        update={
            "content": response.content.model_copy(
                update={
                    "findings": (
                        response.content.findings[0].model_copy(
                            update={"objective_ids": ("objective:invented",)}
                        ),
                    )
                }
            )
        }
    )
    with pytest.raises(VerificationContextError, match="unknown objectives"):
        build_verification_contexts(invalid, state, run_id="objective")


def test_invalid_structured_output_and_timeout_preserve_original_response():
    state, context, response = make_response("A report states 84%.")
    invalid_model = ScriptedModel(
        {"parsed": None, "parsing_error": ValueError("synthetic parse failure")}
    )
    parsed = decompose_response(
        response,
        state,
        VerificationDependencies(decomposition_model=invalid_model),
        run_id="parse",
        synthesis_context=context,
    )
    assert parsed.status == "parse_failure"
    assert parsed.candidate_response == response

    class SlowModel(ScriptedModel):
        def with_structured_output(self, schema, **kwargs):
            import time

            def invoke(_):
                time.sleep(0.1)
                return structured([row("A report states 84%.")])

            return RunnableLambda(invoke)

    timed = decompose_response(
        response,
        state,
        VerificationDependencies(decomposition_model=SlowModel(None)),
        run_id="timeout",
        synthesis_context=context,
        timeout_seconds=0.01,
    )
    assert timed.status == "timeout"
    assert timed.invocations[0].caller_wait_timed_out
    assert not timed.invocations[0].server_cancellation_confirmed
    assert timed.candidate_response == response


def test_metadata_only_context_does_not_create_verification_passage():
    state, _context, response = make_response("A report states 84%.")
    state["evidence_ledger"]["evidence"] = []
    with pytest.raises(
        VerificationContextError, match="evidence unavailable in the ledger"
    ):
        build_verification_contexts(response, state, run_id="metadata")
