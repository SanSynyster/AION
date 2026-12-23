from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class QuestionAnalysis(BaseModel):
    """Structured analysis of a research question."""

    model_config = ConfigDict(extra="forbid")

    topic: str = Field(
        min_length=1,
        description="The primary subject matter of the question.",
    )

    intent: Literal[
        "explanation",
        "comparison",
        "investigation",
        "calculation",
    ] = Field(
        description="The primary research intent.",
    )

    complexity: Literal[
        "low",
        "medium",
        "high",
    ] = Field(
        description="Estimated complexity of the question.",
    )

    requires_external_evidence: bool = Field(
        description=("Whether a reliable answer requires external evidence."),
    )

    rationale: str = Field(
        min_length=1,
        description="A brief justification in one sentence.",
    )


class ResearchStep(BaseModel):
    """An individual task within a research plan."""

    model_config = ConfigDict(extra="forbid")

    action: Literal[
        "retrieve",
        "analyse",
        "calculate",
        "verify",
        "synthesise",
    ] = Field(description="The type of research activity.")

    description: str = Field(
        min_length=1,
        description="A specific and actionable research task.",
    )

    expected_output: str = Field(
        min_length=1,
        description="The expected result of completing this task.",
    )


class ResearchPlan(BaseModel):
    """A structured investigation plan."""

    model_config = ConfigDict(extra="forbid")

    objective: str = Field(
        min_length=1,
        description="The primary research objective.",
    )

    research_questions: list[str] = Field(
        min_length=1,
        max_length=4,
        description="Specific questions the investigation must answer.",
    )

    steps: list[ResearchStep] = Field(
        min_length=1,
        max_length=5,
        description="Ordered investigation tasks.",
    )

    evidence_requirements: list[str] = Field(
        max_length=4,
        description="Evidence necessary for reliable conclusions.",
    )

    limitations: list[str] = Field(
        max_length=3,
        description="Potential limitations of the investigation.",
    )
