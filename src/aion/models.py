from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama

from aion.config import ModelConfig


def create_chat_model(config: ModelConfig) -> BaseChatModel:
    """Create a chat model from validated configuration."""

    if config.provider == "ollama":
        return ChatOllama(
            model=config.model_name,
            temperature=config.temperature,
            num_ctx=config.num_ctx,
            seed=config.seed,
            top_k=config.top_k,
            top_p=config.top_p,
            repeat_penalty=config.repeat_penalty,
            reasoning=config.reasoning,
            base_url=config.base_url,
        )

    raise ValueError(f"Unsupported provider: {config.provider}")
