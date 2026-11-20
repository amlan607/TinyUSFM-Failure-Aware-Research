"""Separate contracts for failure probability and signed adaptation gain."""

from .interfaces import AdaptationGainEstimator, FailureRiskEstimator

__all__ = ["AdaptationGainEstimator", "FailureRiskEstimator"]
