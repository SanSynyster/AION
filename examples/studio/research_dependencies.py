"""Explicit deterministic dependencies for local Studio demonstrations only."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

from aion.research_run import ResearchDependencies
from aion.synthesis import ModelFinding, SynthesisProposal

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples"))
fixture = importlib.import_module("100_persistent_research_graph")


class _DemoSynthesisModel:
    """Return labelled fixture proposals; never invokes a hosted model."""

    def with_structured_output(self, _schema, **_kwargs):
        from langchain_core.messages import AIMessage
        from langchain_core.runnables import RunnableLambda

        def respond(messages):
            text = str(messages).casefold()
            if "synthetic fixture" in text or "fixture paper" in text:
                proposal = SynthesisProposal(
                    findings=(
                        ModelFinding(
                            text="The synthetic fixture reports a comparison of two configured conditions.",
                            kind="evidence",
                            evidence_aliases=("E1",),
                        ),
                    )
                )
            else:
                proposal = SynthesisProposal(
                    findings=(
                        ModelFinding(
                            text="The mean is 80%, and the relative improvement to 92% is 15%.",
                            kind="numerical",
                            numerical_result_ids=("mean", "percentage_change"),
                        ),
                    )
                )
            return {
                "parsed": proposal,
                "raw": AIMessage(
                    content="",
                    usage_metadata={
                        "input_tokens": 20,
                        "output_tokens": 8,
                        "total_tokens": 28,
                    },
                ),
            }

        return RunnableLambda(respond)


def build_demo_dependencies() -> ResearchDependencies:
    """Build explicit fixture dependencies around existing AION runtimes."""
    numerical = fixture.make_dependencies("numerical")
    continuation = importlib.import_module(
        "101_resumable_research_investigation"
    ).make_dependencies()
    intervention = importlib.import_module(
        "102_human_in_the_loop_research"
    ).accuracy_dependencies()
    model = _DemoSynthesisModel()

    def for_evidence(question: str) -> bool:
        text = question.casefold()
        return "fixture paper" in text or "synthetic source" in text

    def investigation_factory(**kwargs):
        question = kwargs["question"]
        if "classifier that made 80 correct predictions" in question.casefold():
            selected = intervention
        elif for_evidence(question):
            selected = continuation
        else:
            selected = numerical
        return selected.investigation_factory(**kwargs)

    return ResearchDependencies(
        model=model,
        investigation_factory=investigation_factory,
        classify_route=lambda question: (
            "direct_conceptual" if "overfitting" in question.casefold() else "research"
        ),
        direct_answer=lambda _question, _model: (
            "Overfitting occurs when a model fits training examples too closely and generalises poorly."
        ),
        model_execution_kind="simulated",
        synthesis_execution_kind="simulated",
        verification_execution_kind="simulated",
    )
