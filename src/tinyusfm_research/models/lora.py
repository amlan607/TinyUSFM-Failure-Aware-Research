"""Explicit low-rank additions to an existing fused QKV linear projection."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Linear):
    """Keep base parameter names compatible and initialize the added update to zero."""

    def __init__(self, base: nn.Linear, *, rank: int, scale: float):
        if type(rank) is not int or not 0 < rank < min(base.in_features, base.out_features):
            raise ValueError("LoRA rank must be a positive integer below both linear dimensions")
        if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("LoRA scale must be positive and finite")
        super().__init__(
            base.in_features,
            base.out_features,
            bias=base.bias is not None,
            device=base.weight.device,
            dtype=base.weight.dtype,
        )
        with torch.no_grad():
            self.weight.copy_(base.weight)
            if self.bias is not None:
                self.bias.copy_(base.bias)
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        self.lora_A = nn.Parameter(
            torch.empty(rank, base.in_features, device=base.weight.device, dtype=base.weight.dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, rank, device=base.weight.device, dtype=base.weight.dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.rank = rank
        self.scale = float(scale)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return F.linear(inputs, self.weight, self.bias) + (self.scale / self.rank) * F.linear(
            F.linear(inputs, self.lora_A), self.lora_B
        )
