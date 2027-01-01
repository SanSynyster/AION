from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class ModelConfig(BaseModel):
    """Configuration for an AION chat model."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    provider: Literal["ollama"] = "ollama"
    model_name: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1)
    ] = Field(
        default="qwen3:4b",
    )
    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
    )
    num_ctx: int | None = Field(default=None, ge=512, le=131072)
    seed: int | None = Field(default=None, ge=0)
    top_k: int | None = Field(default=None, ge=1)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    repeat_penalty: float | None = Field(default=None, gt=0.0, le=2.0)
    # This milestone deliberately supports only True, False, and None.
    reasoning: bool | None = Field(
        default=True,
        description="Reasoning supports only True, False, or None at this milestone.",
    )
    base_url: str = "http://localhost:11434"
