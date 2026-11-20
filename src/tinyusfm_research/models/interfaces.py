"""Interface for a future faithful TinyUSFM integration."""

from abc import ABC, abstractmethod
from collections.abc import Mapping

import torch
from torch import nn


class FoundationEncoder(nn.Module, ABC):
    """A verified encoder integration must expose named intermediate feature maps.

    No encoder, random substitute, automatic download, or checkpoint loader is
    supplied. The TinyUSFM topology and key coverage require a separate milestone.
    """

    @abstractmethod
    def forward(self, images: torch.Tensor) -> Mapping[str, torch.Tensor]:
        """Return features from RGB images using a documented, verified integration."""
        raise NotImplementedError("Foundation model integration is not implemented.")
