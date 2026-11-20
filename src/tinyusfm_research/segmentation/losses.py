"""Binary foreground soft Dice plus cross entropy from proposal Equation 3.5."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from tinyusfm_research.errors import ResearchIntegrityError


def validate_binary_targets(logits: torch.Tensor, target: torch.Tensor) -> None:
    """No one-channel softmax, interpolated class values or broadcasting is allowed."""
    if (
        not isinstance(logits, torch.Tensor)
        or not isinstance(target, torch.Tensor)
        or logits.ndim != 4
        or logits.shape[1] != 1
        or logits.shape != target.shape
        or any(size <= 0 for size in logits.shape)
        or not logits.is_floating_point()
        or not torch.isfinite(logits).all()
        or not torch.isfinite(target).all()
        or not ((target == 0) | (target == 1)).all()
    ):
        raise ResearchIntegrityError(
            "Require finite binary logits/targets with equal [B,1,H,W] shape"
        )


class BinaryDiceBCELoss(nn.Module):
    """Mean per-image soft Dice loss plus lambda times stable binary CE.

    Epsilon stabilizes the training expression; independent hard-mask metrics use
    explicit empty-mask conventions rather than interpreting this soft loss as Dice.
    """

    def __init__(self, lambda_ce: float = 1.0, epsilon: float = 1e-6) -> None:
        super().__init__()
        if type(lambda_ce) not in (int, float) or not math.isfinite(lambda_ce) or lambda_ce < 0:
            raise ResearchIntegrityError("lambda_ce must be finite and nonnegative")
        if type(epsilon) not in (int, float) or not math.isfinite(epsilon) or epsilon <= 0:
            raise ResearchIntegrityError("epsilon must be finite and positive")
        self.lambda_ce = float(lambda_ce)
        self.epsilon = float(epsilon)

    def components(self, logits: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        validate_binary_targets(logits, target)
        target = target.to(dtype=logits.dtype)
        probability = torch.sigmoid(logits)
        axes = (1, 2, 3)
        soft_dice = (2 * (probability * target).sum(axes) + self.epsilon) / (
            probability.sum(axes) + target.sum(axes) + self.epsilon
        )
        dice_loss = (1 - soft_dice).mean()
        ce_loss = F.binary_cross_entropy_with_logits(logits, target)
        return {
            "loss": dice_loss + self.lambda_ce * ce_loss,
            "dice_loss": dice_loss,
            "ce_loss": ce_loss,
        }

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.components(logits, target)["loss"]
