"""Paired RGB/lesion transforms with explicit source decoding and augmentation approval."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from tinyusfm_research.errors import ResearchIntegrityError

from .preprocessing import decode_rgb_mask, resize_binary_mask, rgb_tensor


@dataclass(frozen=True)
class MaskDecoder:
    """An explicit verified source encoding; unknown values never become background."""

    encoding: Literal["rgb_palette", "binary"]
    palette: tuple[tuple[tuple[int, int, int], bool], ...] = ()
    background_value: int = 0
    foreground_value: int = 255

    def __post_init__(self) -> None:
        if self.encoding not in {"rgb_palette", "binary"}:
            raise ResearchIntegrityError("unsupported mask encoding")
        if not isinstance(self.palette, tuple):
            raise ResearchIntegrityError("mask palette must be immutable")
        if self.encoding == "rgb_palette":
            if not self.palette or len(dict(self.palette)) != len(self.palette):
                raise ResearchIntegrityError("declare a nonempty unique mask palette")
            for color, foreground in self.palette:
                if (
                    not isinstance(color, tuple)
                    or len(color) != 3
                    or any(type(value) is not int or not 0 <= value <= 255 for value in color)
                    or type(foreground) is not bool
                ):
                    raise ResearchIntegrityError("palette entries must be integer RGB and bool")
        elif (
            self.palette
            or type(self.background_value) is not int
            or type(self.foreground_value) is not int
            or self.background_value == self.foreground_value
            or not 0 <= self.background_value <= 255
            or not 0 <= self.foreground_value <= 255
        ):
            raise ResearchIntegrityError("declare two distinct uint8 binary class values")

    def __call__(self, mask: np.ndarray) -> np.ndarray:
        if self.encoding == "rgb_palette":
            return decode_rgb_mask(mask, color_to_foreground=dict(self.palette))
        if mask.ndim != 2 or mask.dtype != np.uint8:
            raise ResearchIntegrityError("binary source mask must be uint8 [H,W]")
        if not np.isin(mask, (self.background_value, self.foreground_value)).all():
            raise ResearchIntegrityError("mask contains undeclared binary class values")
        return (mask == self.foreground_value).astype(np.uint8)


BUS_UCLM_MASK_DECODER = MaskDecoder(
    "rgb_palette",
    palette=(((0, 0, 0), False), ((255, 0, 0), True), ((0, 255, 0), True)),
)


@dataclass(frozen=True)
class ResizeGeometry:
    original_size: tuple[int, int]
    resized_size: tuple[int, int]
    horizontal_flipped: bool = False


@dataclass(frozen=True)
class PairTransform:
    """Reference resize and ImageNet RGB normalization; identity augmentation by default.

    Nonzero flipping is an opt-in mechanism requiring a recorded protocol approval.
    It does not assert that flipping is clinically appropriate for any particular cohort.
    """

    size: tuple[int, int] = (224, 224)
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    horizontal_flip_probability: float = 0.0
    augmentation_approval: str | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.size, tuple)
            or len(self.size) != 2
            or any(type(value) is not int or value <= 0 for value in self.size)
        ):
            raise ResearchIntegrityError("size must be an immutable positive (height,width)")
        for name, values in (("mean", self.mean), ("std", self.std)):
            if (
                not isinstance(values, tuple)
                or len(values) != 3
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
                or (name == "std" and any(v <= 0 for v in values))
            ):
                raise ResearchIntegrityError(
                    "normalization needs finite RGB triples and positive std"
                )
        if (
            type(self.horizontal_flip_probability) not in (int, float)
            or not math.isfinite(self.horizontal_flip_probability)
            or not 0 <= self.horizontal_flip_probability <= 1
        ):
            raise ResearchIntegrityError("flip probability must be finite in [0,1]")
        if self.horizontal_flip_probability and (
            not isinstance(self.augmentation_approval, str)
            or not self.augmentation_approval.strip()
        ):
            raise ResearchIntegrityError(
                "augmentation requires an explicit protocol approval reference"
            )

    def __call__(
        self, image: Image.Image, binary_mask: np.ndarray, *, training: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, ResizeGeometry]:
        if type(training) is not bool:
            raise ResearchIntegrityError("training must be boolean")
        if self.horizontal_flip_probability and not training:
            raise ResearchIntegrityError("augmentation is prohibited outside training")
        if image.mode != "RGB":
            raise ResearchIntegrityError("source image must be RGB; grayscale is not Color Doppler")
        if binary_mask.ndim != 2 or binary_mask.shape != (image.height, image.width):
            raise ResearchIntegrityError("native image/mask spatial dimensions disagree")
        image_tensor = rgb_tensor(image, size=self.size)
        mask_tensor = resize_binary_mask(binary_mask, size=self.size)
        flipped = bool(
            self.horizontal_flip_probability
            and torch.rand(()).item() < self.horizontal_flip_probability
        )
        if flipped:
            image_tensor = image_tensor.flip(-1)
            mask_tensor = mask_tensor.flip(-1)
        mean = image_tensor.new_tensor(self.mean).view(3, 1, 1)
        std = image_tensor.new_tensor(self.std).view(3, 1, 1)
        normalized = (image_tensor - mean) / std
        geometry = ResizeGeometry((image.height, image.width), self.size, flipped)
        return normalized, mask_tensor.unsqueeze(0), geometry

    def denormalize(self, image: torch.Tensor) -> torch.Tensor:
        """Invert the declared normalization for local QC displays."""
        if image.ndim != 3 or image.shape[0] != 3:
            raise ResearchIntegrityError("display tensor must have RGB [3,H,W] shape")
        mean = image.new_tensor(self.mean).view(3, 1, 1)
        std = image.new_tensor(self.std).view(3, 1, 1)
        return image * std + mean


def restore_probability(
    probability: torch.Tensor,
    original_size: tuple[int, int],
    *,
    horizontal_flipped: bool = False,
) -> torch.Tensor:
    """Map [H,W], [C,H,W] or [B,C,H,W] probabilities to the original image grid.

    Reverse the paired flip first and bilinearly restore probabilities before a final
    threshold. This restores the grid, not information lost through downsampling.
    """
    if (
        not isinstance(original_size, tuple)
        or len(original_size) != 2
        or any(type(v) is not int or v <= 0 for v in original_size)
        or type(horizontal_flipped) is not bool
    ):
        raise ResearchIntegrityError("invalid original geometry")
    if (
        not isinstance(probability, torch.Tensor)
        or probability.ndim not in (2, 3, 4)
        or not probability.is_floating_point()
        or not torch.isfinite(probability).all()
        or not ((probability >= 0) & (probability <= 1)).all()
    ):
        raise ResearchIntegrityError("restore finite probabilities in [0,1], not logits/labels")
    ndim = probability.ndim
    values = probability
    while values.ndim < 4:
        values = values.unsqueeze(0)
    if horizontal_flipped:
        values = values.flip(-1)
    restored = F.interpolate(values, size=original_size, mode="bilinear", align_corners=False)
    while restored.ndim > ndim:
        restored = restored.squeeze(0)
    return restored
