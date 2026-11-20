"""Explicit unimplemented research boundaries."""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping

import torch
from torch import nn


class Segmentor(nn.Module, ABC):
    """Future TinyUSFM segmentation system returning foreground logits."""

    @abstractmethod
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return binary logits [B, 1, H, W]; sigmoid belongs to inference."""
        raise NotImplementedError("Segmentation inference is not implemented.")


class SegmentationTrainer(ABC):
    """A future trainer must receive only legitimately visible training batches."""

    @abstractmethod
    def fit(self, model: Segmentor, batches: Iterable[Mapping[str, object]]) -> None:
        """Perform the locked training procedure with externally enforced label access."""
        raise NotImplementedError("Segmentation training is not implemented.")
