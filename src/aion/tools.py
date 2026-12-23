import math
from decimal import Decimal

from langchain_core.tools import tool


class ToolDomainError(ValueError):
    """An expected invalid mathematical input for an AION tool."""


def _finite_value(value: float, argument_name: str) -> float:
    try:
        finite = math.isfinite(value)
    except TypeError as error:
        raise ToolDomainError(f"{argument_name} must be a finite number.") from error

    if not finite:
        raise ToolDomainError(f"{argument_name} must be a finite number.")
    return value


@tool
def calculate_percentage_change(
    old_value: float,
    new_value: float,
) -> float:
    """Calculate percentage change with the signed original as denominator; negative baselines can yield counterintuitive signs."""

    old_value = _finite_value(old_value, "old_value")
    new_value = _finite_value(new_value, "new_value")

    if old_value == 0:
        raise ToolDomainError("The original value must not be zero.")

    difference = new_value - old_value
    if math.isfinite(difference):
        result = (difference / old_value) * 100
    else:
        result = ((new_value / old_value) - 1) * 100
    if not math.isfinite(result):
        raise ToolDomainError("The percentage change result is not finite.")
    return result


@tool
def calculate_mean(values: list[float]) -> float:
    """Calculate the arithmetic mean of a non-empty list of numbers."""

    if not values:
        raise ToolDomainError("At least one value is required.")

    finite_values = [
        _finite_value(value, f"values[{index}]") for index, value in enumerate(values)
    ]

    try:
        result = math.fsum(finite_values) / len(finite_values)
    except OverflowError:
        scale = max(abs(value) for value in finite_values)
        if scale == 0:
            return 0.0

        try:
            scaled_mean = math.fsum(value / scale for value in finite_values) / len(
                finite_values
            )
            result = scaled_mean * scale
        except OverflowError as error:
            raise ToolDomainError("The mean result is not finite.") from error

    if not math.isfinite(result):
        raise ToolDomainError("The mean result is not finite.")
    return result


@tool
def calculate_accuracy(
    correct_predictions: int,
    total_predictions: int,
) -> float:
    """Calculate classification accuracy as a percentage."""

    if total_predictions <= 0:
        raise ToolDomainError("Total predictions must be positive.")

    if not 0 <= correct_predictions <= total_predictions:
        raise ToolDomainError(
            "Correct predictions must be between zero and total predictions."
        )

    result = float(
        Decimal(correct_predictions) * Decimal(100) / Decimal(total_predictions)
    )
    if not math.isfinite(result):
        raise ToolDomainError("The accuracy result is not finite.")
    return result
