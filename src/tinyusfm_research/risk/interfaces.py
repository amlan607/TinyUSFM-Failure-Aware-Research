"""Risk and gain are separate supervised research tasks, not interchangeable scores."""

from abc import ABC, abstractmethod

import torch


class FailureRiskEstimator(ABC):
    """Future image-failure probability estimator trained on legal development folds."""

    @abstractmethod
    def fit(self, features: torch.Tensor, failure_labels: torch.Tensor) -> None:
        raise NotImplementedError("Failure-risk fitting is not implemented.")

    @abstractmethod
    def predict(self, pre_annotation_features: torch.Tensor) -> torch.Tensor:
        """Return probabilities for the documented current-model failure event."""
        raise NotImplementedError("Failure-risk prediction is not implemented.")


class AdaptationGainEstimator(ABC):
    """Future state-conditioned signed-gain estimator; no proxy is substituted."""

    @abstractmethod
    def fit(self, features: torch.Tensor, signed_gains: torch.Tensor) -> None:
        raise NotImplementedError("Adaptation-gain fitting is not implemented.")

    @abstractmethod
    def predict(self, pre_annotation_features: torch.Tensor) -> torch.Tensor:
        """Predict signed gain without candidate masks or measured candidate Dice."""
        raise NotImplementedError("Adaptation-gain prediction is not implemented.")
