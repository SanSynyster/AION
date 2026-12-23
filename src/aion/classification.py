from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from aion.schemas import QuestionAnalysis

BASELINE_POLICY = (
    "You are a research question analyst. "
    "Classify the question without answering it. "
    "Keep the rationale to one sentence."
)


EVIDENCE_POLICY = """
You are a research question analyst.

Classify the question without answering it.

Identify the actual subject matter as the topic,
not the category of the question.

Intent definitions:
- explanation: explain a concept or established principle.
- comparison: compare two or more entities or approaches.
- investigation: investigate an empirical claim or discover facts.
- calculation: perform a mathematical calculation.

Evidence requirements:
- Set requires_external_evidence to true for empirical claims,
  current information, benchmark results, scientific findings,
  and comparisons involving measured performance.
- Set it to false for basic calculations, established definitions,
  and purely conceptual explanations or comparisons.
- When uncertain whether empirical evidence is necessary,
  prefer true.

The rationale must briefly justify the evidence requirement.

Keep the rationale to one sentence.
"""


def create_classification_chain(
    model: BaseChatModel,
    policy: str = EVIDENCE_POLICY,
) -> Runnable[dict[str, Any], dict[str, Any]]:
    """Construct a structured question-classification pipeline."""

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", policy),
            ("human", "{question}"),
        ]
    )

    structured_model = model.with_structured_output(
        QuestionAnalysis,
        method="json_schema",
        include_raw=True,
    )

    return prompt | structured_model
