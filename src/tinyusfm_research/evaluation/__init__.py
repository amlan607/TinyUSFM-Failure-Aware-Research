"""Evaluation interfaces and a generic no-gradient evaluation context."""

from .context import evaluation_context
from .interfaces import Evaluator

__all__ = ["Evaluator", "evaluation_context"]
