from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama

from aion.config import ModelConfig
from aion.models import create_chat_model


def test_factory_returns_chat_model():
    model = create_chat_model(ModelConfig())

    assert isinstance(model, BaseChatModel)
    assert isinstance(model, ChatOllama)


def test_factory_applies_configuration():
    config = ModelConfig(
        model_name="mistral:latest",
        temperature=0.3,
        reasoning=None,
    )

    model = create_chat_model(config)

    assert model.model == "mistral:latest"
    assert model.temperature == 0.3
    assert model.reasoning is None
    assert model.base_url == config.base_url


def test_factory_propagates_default_reasoning_configuration():
    model = create_chat_model(ModelConfig())

    assert model.reasoning is True


def test_factory_propagates_custom_base_url():
    config = ModelConfig(base_url="http://localhost:11435")

    model = create_chat_model(config)

    assert model.base_url == config.base_url
