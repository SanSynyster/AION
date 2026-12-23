import pytest
from pydantic import ValidationError

from aion.config import ModelConfig


def test_default_configuration():
    config = ModelConfig()

    assert config.provider == "ollama"
    assert config.model_name == "qwen3:4b"
    assert config.temperature == 0.0
    assert config.reasoning is True


@pytest.mark.parametrize("temperature", [-0.1, 2.1])
def test_invalid_temperature(temperature):
    with pytest.raises(ValidationError):
        ModelConfig(temperature=temperature)


def test_unsupported_provider():
    with pytest.raises(ValidationError):
        ModelConfig(provider="unknown")


def test_unknown_configuration_field():
    with pytest.raises(ValidationError):
        ModelConfig(unknown_field=True)


@pytest.mark.parametrize("model_name", ["", " ", "   "])
def test_model_name_rejects_empty_or_whitespace(model_name):
    with pytest.raises(ValidationError):
        ModelConfig(model_name=model_name)


def test_model_name_strips_surrounding_whitespace():
    assert ModelConfig(model_name="  qwen3:4b  ").model_name == "qwen3:4b"


def test_configuration_is_immutable():
    config = ModelConfig()

    with pytest.raises(ValidationError):
        config.temperature = 0.5
