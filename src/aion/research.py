"""Reusable research helpers built on LangChain chat models."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage


def ask_research_question(model: BaseChatModel, question: str) -> str:
    """Ask a research question using an injected model."""

    messages = [
        SystemMessage(content="You are a precise AI research assistant."),
        HumanMessage(content=question),
    ]
    response = model.invoke(messages)
    return response.text
