import json

import pytest
from pydantic import ValidationError

from aion.schemas import QuestionAnalysis, ResearchPlan, ResearchStep


def analysis_data(**updates):
    data = {
        "topic": "retrieval augmented generation",
        "intent": "explanation",
        "complexity": "medium",
        "requires_external_evidence": False,
        "rationale": "This asks for a conceptual explanation.",
    }
    data.update(updates)
    return data


def step_data(action="retrieve", **updates):
    data = {
        "action": action,
        "description": "Find relevant studies.",
        "expected_output": "A set of relevant sources.",
    }
    data.update(updates)
    return data


def plan_data(**updates):
    data = {
        "objective": "Compare the available evidence.",
        "research_questions": ["What does the evidence show?"],
        "steps": [step_data()],
        "evidence_requirements": ["Peer-reviewed studies"],
        "limitations": ["Small evidence base"],
    }
    data.update(updates)
    return data


@pytest.mark.parametrize(
    ("intent", "complexity"),
    [
        ("explanation", "low"),
        ("comparison", "medium"),
        ("investigation", "high"),
        ("calculation", "low"),
    ],
)
def test_question_analysis_accepts_valid_categories(intent, complexity):
    result = QuestionAnalysis.model_validate(
        analysis_data(intent=intent, complexity=complexity)
    )

    assert result.intent == intent
    assert result.complexity == complexity


@pytest.mark.parametrize(
    "updates",
    [
        {"intent": "prediction"},
        {"complexity": "extreme"},
    ],
)
def test_question_analysis_rejects_invalid_categories(updates):
    with pytest.raises(ValidationError):
        QuestionAnalysis.model_validate(analysis_data(**updates))


@pytest.mark.parametrize(
    "field",
    ["topic", "intent", "complexity", "requires_external_evidence", "rationale"],
)
def test_question_analysis_rejects_missing_required_fields(field):
    data = analysis_data()
    del data[field]

    with pytest.raises(ValidationError):
        QuestionAnalysis.model_validate(data)


def test_question_analysis_forbids_extra_fields():
    with pytest.raises(ValidationError):
        QuestionAnalysis.model_validate(analysis_data(unexpected="value"))


def test_research_plan_accepts_valid_nested_steps():
    plan = ResearchPlan.model_validate(
        plan_data(steps=[step_data("retrieve"), step_data("synthesise")])
    )

    assert [step.action for step in plan.steps] == ["retrieve", "synthesise"]


def test_research_step_rejects_invalid_action():
    with pytest.raises(ValidationError):
        ResearchStep.model_validate(step_data("browse_web"))


@pytest.mark.parametrize("field", ["action", "description", "expected_output"])
def test_research_step_rejects_missing_required_fields(field):
    data = step_data()
    del data[field]

    with pytest.raises(ValidationError):
        ResearchStep.model_validate(data)


@pytest.mark.parametrize(
    "field",
    [
        "objective",
        "research_questions",
        "steps",
        "evidence_requirements",
        "limitations",
    ],
)
def test_research_plan_rejects_missing_required_fields(field):
    data = plan_data()
    del data[field]

    with pytest.raises(ValidationError):
        ResearchPlan.model_validate(data)


@pytest.mark.parametrize(
    ("field", "value"),
    [("research_questions", []), ("steps", [])],
)
def test_research_plan_rejects_empty_required_lists(field, value):
    with pytest.raises(ValidationError):
        ResearchPlan.model_validate(plan_data(**{field: value}))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("research_questions", [f"Question {i}" for i in range(5)]),
        ("steps", [step_data() for _ in range(6)]),
    ],
)
def test_research_plan_enforces_maximum_list_counts(field, value):
    with pytest.raises(ValidationError):
        ResearchPlan.model_validate(plan_data(**{field: value}))


def test_research_plan_reports_nested_step_validation_failure():
    with pytest.raises(ValidationError, match="action"):
        ResearchPlan.model_validate(plan_data(steps=[step_data("unknown")]))


def test_research_plan_forbids_extra_fields_on_nested_steps():
    with pytest.raises(ValidationError, match="unexpected"):
        ResearchPlan.model_validate(plan_data(steps=[step_data(unexpected="value")]))


def test_question_analysis_json_round_trip():
    original = QuestionAnalysis.model_validate(analysis_data())

    decoded = QuestionAnalysis.model_validate_json(original.model_dump_json())

    assert decoded == original
    assert json.loads(original.model_dump_json())["topic"] == original.topic


def test_research_plan_json_round_trip():
    original = ResearchPlan.model_validate(plan_data())

    decoded = ResearchPlan.model_validate_json(original.model_dump_json())

    assert decoded == original
    assert decoded.steps[0].action == "retrieve"
