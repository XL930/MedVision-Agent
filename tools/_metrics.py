"""Shared input validation and ratio results for confusion-count metrics."""

import argparse
import json
from numbers import Integral


def validate_counts(**counts: int) -> dict[str, int]:
    for name, value in counts.items():
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be an integer count")
        if value < 0:
            raise ValueError(f"{name} must be non-negative")
    return {name: int(value) for name, value in counts.items()}


def ratio(numerator: int, denominator: int) -> dict:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": numerator / denominator if denominator else None,
        "status": "ok" if denominator else "undefined",
        "reason": None if denominator else "zero_denominator",
    }


def run_metric_cli(calculate, description: str, *names: str) -> None:
    parser = argparse.ArgumentParser(description=description)
    for name in names:
        parser.add_argument(name, type=int, help=f"{name.upper()} count (non-negative)")
    try:
        result = calculate(**vars(parser.parse_args()))
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))
