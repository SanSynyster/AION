from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage


def build_inference_context(
    messages: Sequence[BaseMessage],
    *,
    include_reasoning_history: bool = True,
) -> list[BaseMessage]:
    """Construct model input without modifying the execution history."""

    if include_reasoning_history:
        return list(messages)

    context: list[BaseMessage] = []

    for message in messages:
        if isinstance(message, AIMessage):
            additional_kwargs = dict(message.additional_kwargs)

            additional_kwargs.pop("reasoning_content", None)

            context.append(
                message.model_copy(
                    update={
                        "additional_kwargs": additional_kwargs,
                    }
                )
            )
        else:
            context.append(message)

    return context
