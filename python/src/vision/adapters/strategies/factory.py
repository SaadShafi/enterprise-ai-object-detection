"""Chooses the model strategy served by /v1/predict."""

from vision.adapters.strategies.baseline import BaselineStrategy
from vision.domain.ports import ModelStrategy


def build_strategy() -> ModelStrategy:
    return BaselineStrategy()
