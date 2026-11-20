"""Prevent training-mode BatchNorm/dropout behavior during ordinary evaluation."""

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import nn


@contextmanager
def evaluation_context(model: nn.Module) -> Iterator[nn.Module]:
    """Temporarily use eval/no_grad and restore every submodule's previous mode.

    Exact mixed modes are retained, including after exceptions. This does not
    sandbox arbitrary forward methods or prohibit their explicit buffer writes;
    integrations must separately audit that parameters/buffers stay unchanged.
    """
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            yield model
    finally:
        for module, training in modes:
            module.training = training
