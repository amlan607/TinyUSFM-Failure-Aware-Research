"""Small deterministic preprocessing primitives; no clinical augmentation policy."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch
from PIL import Image

from tinyusfm_research.errors import ResearchIntegrityError


def decode_rgb_mask(
    mask: np.ndarray, *, color_to_foreground: Mapping[tuple[int, int, int], bool]
) -> np.ndarray:
    """Decode an explicitly declared categorical RGB palette without grayscale conversion."""
    if mask.ndim != 3 or mask.shape[2] != 3 or mask.dtype != np.uint8:
        raise ResearchIntegrityError("categorical RGB mask must have uint8 shape [H,W,3]")
    if not color_to_foreground:
        raise ResearchIntegrityError("an explicit nonempty mask palette is required")
    for color, is_foreground in color_to_foreground.items():
        if (
            len(color) != 3
            or any(type(value) is not int or not 0 <= value <= 255 for value in color)
            or type(is_foreground) is not bool
        ):
            raise ResearchIntegrityError("palette must map integer RGB triples to booleans")
    binary = np.zeros(mask.shape[:2], dtype=np.uint8)
    known = np.zeros(mask.shape[:2], dtype=bool)
    for color, is_foreground in color_to_foreground.items():
        pixels = np.all(mask == color, axis=-1)
        known |= pixels
        binary[pixels] = int(is_foreground)
    if not known.all():
        raise ResearchIntegrityError("mask contains undeclared class colors")
    return binary


def rgb_tensor(image: Image.Image, *, size: tuple[int, int]) -> torch.Tensor:
    """Return an RGB [3,H,W] float32 tensor in [0,1], using (height,width) size.

    Normalization and augmentation remain explicit later protocol choices.
    """
    if len(size) != 2 or any(type(value) is not int or value <= 0 for value in size):
        raise ResearchIntegrityError("size must contain positive integer height and width")
    resized = image.convert("RGB").resize((size[1], size[0]), Image.Resampling.BILINEAR)
    array = np.array(resized, dtype=np.float32, copy=True) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def resize_binary_mask(mask: np.ndarray, *, size: tuple[int, int]) -> torch.Tensor:
    """Resize a previously decoded categorical mask with nearest-neighbor interpolation."""
    if mask.ndim != 2 or not np.isin(mask, (0, 1)).all():
        raise ResearchIntegrityError("decode the mask to two-dimensional 0/1 labels first")
    if len(size) != 2 or any(type(value) is not int or value <= 0 for value in size):
        raise ResearchIntegrityError("size must contain positive integer height and width")
    resized = Image.fromarray(mask.astype(np.uint8)).resize(
        (size[1], size[0]), Image.Resampling.NEAREST
    )
    return torch.from_numpy(np.array(resized, dtype=np.uint8, copy=True)).to(torch.float32)
