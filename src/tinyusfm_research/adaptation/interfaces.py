"""Controlled adaptation is a future protocol-dependent operation."""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping

from torch import nn


class DomainAdapter(ABC):
    """An implementation must preserve matched update and model-state provenance."""

    @abstractmethod
    def update(
        self,
        model: nn.Module,
        visible_batches: Iterable[Mapping[str, object]],
        *,
        optimizer_steps: int,
        seed: int,
    ) -> None:
        raise NotImplementedError("Domain adaptation is not implemented.")
