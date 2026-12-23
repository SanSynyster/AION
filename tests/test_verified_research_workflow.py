import importlib.util
from pathlib import Path

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from aion.research_run import ResearchDependencies, ResearchRunConfig, run_research
from aion.synthesis import ModelFinding, SynthesisProposal
from aion.verification import ModelVerificationFinding, ModelVerificationProposal

_SPEC = importlib.util.spec_from_file_location(
    "s64fixture", Path(__file__).parents[1] / "examples/64_synthesis_foundations.py"
)
_FIXTURE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_FIXTURE)


class ScriptedModel:
    model = "scripted-integration"

    def __init__(self, outputs):
        self.outputs = outputs
        self.calls = 0

    def with_structured_output(self, schema, **kwargs):
        def invoke(_):
            value = self.outputs[self.calls]
            self.calls += 1
            if isinstance(value, BaseException):
                raise value
            return value

        return RunnableLambda(invoke)


class Runtime:
    def __init__(self, state, **kwargs):
        self.state = state
        self.kwargs = kwargs

    def invoke(self):
        return self.state

    def close(self):
        return None


def _run(
    *,
    mode="deterministic",
    semantic=None,
    assessment=None,
    findings=1,
    config_updates=None,
):
    question = "Synthetic question for integration"
    state = _FIXTURE.fixture(
        "verified-run",
        tuple(
            (f"section-{i}", f"Synthetic source fact {i}.", None)
            for i in range(findings)
        ),
    )
    state["original_question"] = question
    model_findings = tuple(
        ModelFinding(
            text=f"Synthetic finding {i}.", kind="evidence", evidence_aliases=(f"E{i}",)
        )
        for i in range(1, findings + 1)
    )
    synthesis = SynthesisProposal(findings=model_findings)
    outputs = [
        {
            "parsed": synthesis.model_dump(),
            "parsing_error": None,
            "raw": AIMessage(
                content="",
                usage_metadata={
                    "input_tokens": 12,
                    "output_tokens": 4,
                    "total_tokens": 16,
                },
            ),
        }
    ]
    if semantic is not None:
        outputs.append(
            {
                "parsed": semantic.model_dump(),
                "parsing_error": None,
                "raw": AIMessage(
                    content="",
                    usage_metadata={
                        "input_tokens": 8,
                        "output_tokens": 3,
                        "total_tokens": 11,
                    },
                ),
            }
        )
    model = ScriptedModel(outputs)

    def factory(**kwargs):
        return Runtime(state, **kwargs)

    config = ResearchRunConfig(
        verification_mode=mode,
        run_id="verified-test-run",
        **(config_updates or {}),
    )
    result = run_research(
        question,
        config,
        ResearchDependencies(
            model=model,
            investigation_factory=factory,
            model_execution_kind="simulated",
        ),
    )
    return result, model


def test_default_deterministic_mode_preserves_candidate_without_verifier_call():
    result, model = _run()
    assert result.verification_mode == "deterministic"
    assert result.grounded_response.content.findings[0].text == "Synthetic finding 1."
    assert result.deterministic_finding_verification.status == "success"
    assert result.semantic_finding_verification is None
    assert model.calls == 1
    assert "SEMANTICALLY UNASSESSED" in result.rendered_markdown
    assert result.serialise()


def test_hybrid_mode_keeps_model_judgement_separate_and_accounts_call():
    proposal = ModelVerificationProposal(
        findings=(
            ModelVerificationFinding(
                target_alias="F1",
                dimension="semantic_support",
                status="supported",
                evidence_aliases=("E1",),
                candidate_excerpt="Synthetic finding 1.",
                evidence_excerpt="Synthetic source fact 0.",
                justification="Scripted fixture supports the candidate wording.",
            ),
        )
    )
    result, model = _run(mode="hybrid", semantic=proposal)
    assert result.semantic_finding_verification.outcomes[0].status == "supported"
    assert result.semantic_finding_verification.outcomes[0].method == "model_assisted"
    assert result.resource_measurements.verification_model_calls == 1
    assert result.resource_measurements.model_call_attempts == 2
    assert "not independent scientific verification" in result.rendered_markdown
    assert model.calls == 2


def test_hybrid_model_call_budget_skips_findings_stably():
    result, model = _run(
        mode="hybrid",
        semantic=ModelVerificationProposal(
            findings=(
                ModelVerificationFinding(
                    target_alias="F1",
                    dimension="semantic_support",
                    status="supported",
                    evidence_aliases=("E1",),
                    candidate_excerpt="Synthetic finding 1.",
                    justification="Fixture judgment.",
                ),
            )
        ),
        findings=2,
        config_updates={
            "model_call_budget": 2,
            "reserved_synthesis_calls": 1,
            "reserved_verification_calls": 1,
            "verification_model_call_budget": 1,
            "max_findings_for_model_verification": 2,
        },
    )
    assert result.resource_measurements.model_call_attempts <= 2
    assert sum(row["selected"] for row in result.verification_selection) <= 1
    assert model.calls <= 2


def test_none_mode_keeps_previous_workflow_and_does_not_verify():
    result, model = _run(mode="none")
    assert result.procedural_verification is None
    assert result.deterministic_finding_verification is None
    assert result.semantic_finding_verification is None
    assert model.calls == 1
    assert "Verification mode: **none**" not in result.rendered_markdown


def test_procedural_check_survives_synthesis_fallback_and_original_candidate_is_unchanged():
    result, _ = _run()
    original = result.grounded_response.content.findings[0].text
    assert original == "Synthetic finding 1."
    assert (
        result.deterministic_finding_verification.candidate_response.content.findings[
            0
        ].text
        == original
    )
    assert result.procedural_verification.scientific_validity == "not_assessed"
