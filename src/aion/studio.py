"""Graph entry points for the optional LangGraph Studio interface."""

from __future__ import annotations

import importlib
import os

from aion.config import ModelConfig
from aion.graph_agent import (
    AgentQuestionInput,
    build_agent_graph,
    initialize_agent_question,
)
from aion.graphs import build_cyclic_graph
from aion.models import create_chat_model
from aion.research_session_graph import build_persistent_research_graph
from aion.sessions import StudioResearchInput
from aion.tools import calculate_accuracy, calculate_mean, calculate_percentage_change

cyclic_graph = build_cyclic_graph()

# Constructing the client and graph is local; inference starts only when invoked.
_model = create_chat_model(ModelConfig())
autonomous_agent = build_agent_graph(
    _model,
    [calculate_mean, calculate_percentage_change, calculate_accuracy],
    input_schema=AgentQuestionInput,
    input_initializer=initialize_agent_question,
)


def persistent_research():
    """Load the production research graph with explicitly configured dependencies.

    The development server owns checkpoint lifecycle. This graph is therefore
    compiled without a nested saver; local Python users can still use the
    standalone session manager and its separate SQLite stores.
    """
    mode = os.environ.get("AION_STUDIO_MODE")
    target = os.environ.get("AION_STUDIO_DEPENDENCIES")
    if mode not in {"demo", "production"}:
        raise RuntimeError(
            "Set AION_STUDIO_MODE=demo or production before loading persistent_research."
        )
    if not target or ":" not in target:
        raise RuntimeError(
            "Set AION_STUDIO_DEPENDENCIES=module:function to a ResearchDependencies factory."
        )
    module_name, function_name = target.split(":", 1)
    factory = getattr(importlib.import_module(module_name), function_name, None)
    if not callable(factory):
        raise TypeError(
            f"Configured Studio dependency factory is not callable: {target}"
        )
    dependencies = factory()
    return build_persistent_research_graph(
        dependencies,
        checkpointer=False,
        input_schema=StudioResearchInput,
    )
