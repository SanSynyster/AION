from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from aion.schemas import QuestionAnalysis, ResearchPlan

PLANNING_POLICY = """
You are a research planning specialist.

Create an investigation plan for the user's question.

Do not answer the research question.
Do not claim that research has already been performed.
Do not invent evidence, results, sources or citations.

Use the supplied question analysis as context.

Requirements:
- Define a precise research objective.
- Identify up to four focused research questions.
- Produce no more than five ordered, actionable steps.
- Include evidence retrieval when external evidence is required.
- Specify what each step should produce.
- Identify relevant evidence requirements and limitations.
- Keep all fields concise.

Use only the permitted action categories.
"""


def create_planning_chain(
    model: BaseChatModel,
) -> Runnable[dict[str, Any], dict[str, Any]]:
    """Construct a structured research-planning pipeline."""

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", PLANNING_POLICY),
            (
                "human",
                "Research question:\n{question}\n\nQuestion analysis:\n{analysis}",
            ),
        ]
    )

    structured_model = model.with_structured_output(
        ResearchPlan,
        method="json_schema",
        include_raw=True,
    )

    return prompt | structured_model


def is_evidence_routing_consistent(
    analysis: QuestionAnalysis,
    plan: ResearchPlan,
) -> bool:
    """Check that a plan retrieves evidence when the analysis requires it."""

    has_retrieval = any(step.action == "retrieve" for step in plan.steps)
    return not analysis.requires_external_evidence or has_retrieval
