"""Local prediction panels with explicit initialization labels and optional authorized GT."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from tinyusfm_research.data.transforms import PairTransform
from tinyusfm_research.errors import ResearchIntegrityError

from .metrics import binary_scores


def save_prediction_panel(
    image: torch.Tensor,
    probability: torch.Tensor,
    mask: torch.Tensor,
    path: Path,
    *,
    initialization_label: str,
    transform: PairTransform = PairTransform(),
    target: torch.Tensor | None = None,
) -> None:
    """Save network-input RGB, probability, predicted mask and optional expert overlay.

    Caller owns label authorization: optional target must originate from a legitimately
    visible paired batch, never an unselected pool or unlocked assessment mask. No
    ground truth is required for inference. The panel is not a segmentation-quality
    claim, and its RGB view is resized network input rather than the native image.
    """
    if not isinstance(initialization_label, str) or not initialization_label.strip():
        raise ResearchIntegrityError("Prediction panels require an initialization/provenance label")
    if (
        not isinstance(image, torch.Tensor)
        or image.ndim != 3
        or image.shape[0] != 3
        or not torch.isfinite(image).all()
    ):
        raise ResearchIntegrityError("Prediction RGB input must be finite normalized [3,H,W]")
    shape = (1, image.shape[1], image.shape[2])
    if (
        not isinstance(probability, torch.Tensor)
        or probability.shape != shape
        or not probability.is_floating_point()
        or not torch.isfinite(probability).all()
        or not ((probability >= 0) & (probability <= 1)).all()
        or not isinstance(mask, torch.Tensor)
        or mask.shape != shape
    ):
        raise ResearchIntegrityError("Finite probability and hard mask need shape [1,H,W]")
    binary_scores(mask.unsqueeze(0), mask.unsqueeze(0))
    if target is not None:
        if not isinstance(target, torch.Tensor) or target.shape != shape:
            raise ResearchIntegrityError("Optional authorized target needs shape [1,H,W]")
        binary_scores(mask.unsqueeze(0), target.unsqueeze(0))
    rgb = transform.denormalize(image.detach()).cpu().permute(1, 2, 0).numpy()
    rgb = np.uint8(np.clip(rgb, 0, 1) * 255)
    probability_pixels = np.uint8(probability.detach().cpu().numpy()[0] * 255)
    predicted_pixels = np.uint8(mask.detach().cpu().numpy()[0]) * 255
    panels = [
        ("RGB network input", Image.fromarray(rgb)),
        ("Foreground probability", Image.fromarray(probability_pixels).convert("RGB")),
        ("Predicted binary mask", Image.fromarray(predicted_pixels).convert("RGB")),
    ]
    if target is not None:
        foreground = target.detach().cpu().numpy()[0].astype(bool)
        overlay = rgb.copy()
        overlay[foreground] = (0.6 * overlay[foreground] + 0.4 * np.array([255, 255, 0])).astype(
            np.uint8
        )
        panels.append(("Authorized GT overlay", Image.fromarray(overlay)))
    height, width = image.shape[1:]
    canvas = Image.new("RGB", (width * len(panels), height + 76), "white")
    draw = ImageDraw.Draw(canvas)
    label = initialization_label.replace("\n", " ").encode("ascii", "replace").decode()
    draw.text(
        (4, 4), "PREDICTION VISUALIZATION: quality is not established by this image", fill="black"
    )
    draw.text((4, 20), "Initialization: " + label[:130], fill="black")
    for column, (title, panel) in enumerate(panels):
        draw.text((column * width + 3, 48), title, fill="black")
        canvas.paste(panel, (column * width, 76))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        canvas.save(stream, format="PNG")
