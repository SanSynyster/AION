import math
import sys

import pytest
from pydantic import ValidationError

from aion.tools import (
    ToolDomainError,
    calculate_accuracy,
    calculate_mean,
    calculate_percentage_change,
)


def invoke(tool, arguments):
    return tool.invoke(arguments)


@pytest.mark.parametrize(
    ("tool", "arguments", "expected"),
    [
        (
            calculate_percentage_change,
            {"old_value": 240, "new_value": 300},
            25.0,
        ),
        (
            calculate_percentage_change,
            {"old_value": 80, "new_value": 60},
            -25.0,
        ),
        (calculate_percentage_change, {"old_value": -10, "new_value": -15}, 50.0),
        (calculate_mean, {"values": [12, 18, 24, 30]}, 21.0),
        (calculate_mean, {"values": [-2, -4]}, -3.0),
        (
            calculate_accuracy,
            {"correct_predictions": 85, "total_predictions": 100},
            85.0,
        ),
    ],
)
def test_valid_numerical_calculations(tool, arguments, expected):
    assert invoke(tool, arguments) == expected


def test_percentage_change_rejects_zero_original_value():
    with pytest.raises(ToolDomainError, match="must not be zero"):
        calculate_percentage_change.invoke({"old_value": 0, "new_value": 50})


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_percentage_change_rejects_non_finite_inputs(value):
    for field in ("old_value", "new_value"):
        arguments = {"old_value": 10.0, "new_value": 20.0}
        arguments[field] = value
        with pytest.raises(ToolDomainError, match="finite"):
            calculate_percentage_change.invoke(arguments)


def test_percentage_change_rejects_non_finite_computed_result():
    with pytest.raises(ToolDomainError, match="result is not finite"):
        calculate_percentage_change.invoke({"old_value": 1e-308, "new_value": 1e308})


def test_percentage_change_handles_finite_extreme_difference():
    maximum = sys.float_info.max

    assert (
        calculate_percentage_change.invoke(
            {"old_value": -maximum, "new_value": maximum}
        )
        == -200.0
    )


def test_percentage_change_rejects_non_numeric_argument():
    with pytest.raises(ValidationError):
        calculate_percentage_change.invoke({"old_value": "many", "new_value": 20})


def test_mean_rejects_empty_input():
    with pytest.raises(ToolDomainError, match="At least one value"):
        calculate_mean.invoke({"values": []})


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_mean_rejects_non_finite_values(value):
    with pytest.raises(ToolDomainError, match="finite"):
        calculate_mean.invoke({"values": [1.0, value]})


def test_mean_rejects_non_numeric_value():
    with pytest.raises(ValidationError):
        calculate_mean.invoke({"values": [1, "not a number"]})


@pytest.mark.parametrize(
    "values",
    [
        [1e6, -999999.9, 0.2],
        [0.1, 0.2, 0.3],
        [-10.5, 2.25, 6.75],
    ],
)
def test_mean_matches_fsum_when_sum_is_representable(values):
    assert calculate_mean.invoke({"values": values}) == math.fsum(values) / len(values)


def test_mean_handles_extreme_finite_inputs_without_overflow():
    values = [sys.float_info.max] * 3
    with pytest.raises(OverflowError):
        math.fsum(values)

    assert calculate_mean.invoke({"values": values}) == sys.float_info.max


def test_mean_uses_accurate_sum_for_cancellation_sensitive_values():
    values = [1e6, -999999.9, 0.2]

    assert calculate_mean.invoke({"values": values}) == math.fsum(values) / len(values)


@pytest.mark.parametrize(
    "arguments",
    [
        {"correct_predictions": 5, "total_predictions": 0},
        {"correct_predictions": 5, "total_predictions": -1},
        {"correct_predictions": -1, "total_predictions": 5},
        {"correct_predictions": 6, "total_predictions": 5},
    ],
)
def test_accuracy_rejects_invalid_counts(arguments):
    with pytest.raises(ToolDomainError):
        calculate_accuracy.invoke(arguments)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_accuracy_rejects_non_finite_arguments(value):
    with pytest.raises(ValidationError):
        calculate_accuracy.invoke(
            {"correct_predictions": value, "total_predictions": 10}
        )


def test_accuracy_rejects_non_numeric_count():
    with pytest.raises(ValidationError):
        calculate_accuracy.invoke(
            {"correct_predictions": "many", "total_predictions": 10}
        )


def test_accuracy_supports_very_large_valid_integer_counts():
    count = 10**400

    assert (
        calculate_accuracy.invoke(
            {"correct_predictions": count, "total_predictions": count}
        )
        == 100.0
    )
