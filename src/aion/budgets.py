"""Shared validation for bounded agent execution budgets."""


def validate_positive_integer(name: str, value: object) -> int:
    """Return a positive integer budget or raise without coercing the value."""
    if type(value) is not int:
        raise TypeError(f"{name} must be a positive integer.")
    if value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value
