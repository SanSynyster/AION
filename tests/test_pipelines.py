from unittest.mock import Mock

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.utils.pydantic import is_basemodel_subclass

from aion.classification import (
    BASELINE_POLICY,
    EVIDENCE_POLICY,
    create_classification_chain,
)
from aion.planning import PLANNING_POLICY, create_planning_chain
from aion.schemas import QuestionAnalysis, ResearchPlan


def make_analysis(**updates):
    data = {
        "topic": "agent performance",
        "intent": "comparison",
        "complexity": "high",
        "requires_external_evidence": True,
        "rationale": "Measured performance requires evidence.",
    }
    data.update(updates)
    return QuestionAnalysis.model_validate(data)


def make_plan():
    return ResearchPlan.model_validate(
        {
            "objective": "Compare research accuracy.",
            "research_questions": ["How accurate are the approaches?"],
            "steps": [
                {
                    "action": "retrieve",
                    "description": "Find comparative studies.",
                    "expected_output": "Relevant studies.",
                },
                {
                    "action": "analyse",
                    "description": "Compare reported metrics.",
                    "expected_output": "A comparison of metrics.",
                },
            ],
            "evidence_requirements": ["Comparative studies"],
            "limitations": ["Study methods may differ"],
        }
    )


def structured_model_double(parsed_result, error=None):
    captured = {}

    def make_structured_output(schema, *, method, include_raw):
        captured["schema"] = schema
        captured["method"] = method
        captured["include_raw"] = include_raw

        def respond(prompt_value):
            captured["prompt"] = prompt_value
            return {
                "raw": AIMessage(content='{"ok": true}'),
                "parsed": parsed_result,
                "parsing_error": error,
            }

        return RunnableLambda(respond)

    model = Mock(spec=BaseChatModel)
    model.with_structured_output.side_effect = make_structured_output
    return model, captured


@pytest.mark.parametrize("policy", [BASELINE_POLICY, EVIDENCE_POLICY])
def test_classification_chain_builds_prompt_and_configures_output(policy):
    expected = make_analysis()
    model, captured = structured_model_double(expected)

    chain = create_classification_chain(model, policy=policy)
    result = chain.invoke({"question": "Compare measured accuracy."})

    assert result["parsed"] == expected
    assert captured["schema"] is QuestionAnalysis
    assert captured["method"] == "json_schema"
    assert captured["include_raw"] is True
    assert is_basemodel_subclass(captured["schema"])
    messages = captured["prompt"].to_messages()
    assert messages[0].content == policy
    assert messages[1].content == "Compare measured accuracy."


def test_classification_chain_defaults_to_explicit_evidence_policy():
    model, captured = structured_model_double(make_analysis())

    create_classification_chain(model).invoke({"question": "Question?"})

    assert captured["prompt"].to_messages()[0].content == EVIDENCE_POLICY


def test_classification_chain_returns_parse_failure_result():
    error = ValueError("invalid structured response")
    model, _ = structured_model_double(None, error=error)

    result = create_classification_chain(model).invoke({"question": "Question?"})

    assert result["parsed"] is None
    assert result["parsing_error"] is error
    assert isinstance(result["raw"], AIMessage)


def test_planning_chain_substitutes_inputs_and_returns_nested_plan():
    expected = make_plan()
    model, captured = structured_model_double(expected)
    question = "Compare the empirical performance of these systems."
    analysis_json = make_analysis().model_dump_json()

    result = create_planning_chain(model).invoke(
        {"question": question, "analysis": analysis_json}
    )

    assert result["parsed"] == expected
    assert captured["schema"] is ResearchPlan
    assert captured["method"] == "json_schema"
    assert captured["include_raw"] is True
    messages = captured["prompt"].to_messages()
    assert messages[0].content == PLANNING_POLICY
    assert question in messages[1].content
    assert analysis_json in messages[1].content
    assert result["parsed"].steps[0].action == "retrieve"


def test_planning_chain_returns_parse_failure_result():
    error = ValueError("invalid plan")
    model, _ = structured_model_double(None, error=error)

    result = create_planning_chain(model).invoke(
        {"question": "Question?", "analysis": "{}"}
    )

    assert result["parsed"] is None
    assert result["parsing_error"] is error
    assert isinstance(result["raw"], AIMessage)
