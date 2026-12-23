import pytest

from aion.planning import is_evidence_routing_consistent
from aion.schemas import QuestionAnalysis, ResearchPlan, ResearchStep


def make_analysis(requires_evidence):
    return QuestionAnalysis(
        topic="research topic",
        intent="investigation",
        complexity="medium",
        requires_external_evidence=requires_evidence,
        rationale="A short reason.",
    )


def make_plan(retrieval):
    actions = ["retrieve", "analyse"] if retrieval else ["analyse"]
    return ResearchPlan(
        objective="Investigate the topic.",
        research_questions=["What is known?"],
        steps=[
            ResearchStep(
                action=action,
                description=f"Complete {action}.",
                expected_output=f"Output from {action}.",
            )
            for action in actions
        ],
        evidence_requirements=[],
        limitations=[],
    )


@pytest.mark.parametrize(
    ("requires_evidence", "retrieval", "expected"),
    [
        (True, True, True),
        (True, False, False),
        (False, True, True),
        (False, False, True),
    ],
)
def test_evidence_routing_consistency(requires_evidence, retrieval, expected):
    assert (
        is_evidence_routing_consistent(
            make_analysis(requires_evidence), make_plan(retrieval)
        )
        is expected
    )
