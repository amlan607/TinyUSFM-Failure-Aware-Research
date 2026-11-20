"""Local QC panels from authorized non-test pairs; no fabricated predictions."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..errors import ResearchIntegrityError
from .labels import LabelPurpose
from .manifest import Partition
from .paired import PairedSegmentationDataset


def save_preprocessing_panel(
    dataset: PairedSegmentationDataset,
    index: int,
    path: Path,
    *,
    synthetic_only: bool,
    provenance_reference: str,
) -> None:
    """Show raw RGB, reference resize/denormalization, mask and resized overlay.

    Explicit synthetic status is required. Never draw unselected pool or held-out test
    masks, and never write a picture masquerading as a model prediction.
    """
    if type(synthetic_only) is not bool or not provenance_reference.strip():
        raise ResearchIntegrityError("QC requires explicit provenance and synthetic status")
    if dataset.purpose == LabelPurpose.EVALUATION:
        raise ResearchIntegrityError("Preprocessing QC cannot expose assessment labels")
    record = dataset._records[index]
    if record.partition in (Partition.TEST, Partition.SOURCE_EVALUATION):
        raise ResearchIntegrityError("No assessment images in preprocessing QC")
    sample = dataset[index]  # Permission, hashes and native alignment checked before pixels.
    with Image.open(record.image_path) as source:
        original = source.convert("RGB").copy()
    values = dataset.transform.denormalize(sample["image"]).detach().cpu().numpy()
    resized = Image.fromarray(np.uint8(np.clip(values.transpose(1, 2, 0), 0, 1) * 255))
    mask = sample["mask"][0].detach().cpu().numpy().astype(bool)
    mask_rgb = Image.fromarray(np.uint8(mask) * 255).convert("RGB")
    overlay = np.array(resized).copy()
    overlay[mask] = (0.55 * overlay[mask] + 0.45 * np.array([255, 255, 0])).astype(np.uint8)
    panels = [original, resized, mask_rgb, Image.fromarray(overlay)]
    width, height = dataset.transform.size[1], dataset.transform.size[0]
    canvas = Image.new("RGB", (width * 4, height + 64), "white")
    draw = ImageDraw.Draw(canvas)
    label = "SYNTHETIC SOFTWARE FIXTURE" if synthetic_only else "REAL DATA: LOCAL PREPROCESSING QC"
    draw.text((5, 3), label, fill="black")
    draw.text((5, 17), provenance_reference[:120], fill="black")
    titles = (
        "Native RGB (thumbnail)",
        "Resize + denormalize",
        "Expert/fixture mask",
        "Mask overlay; no prediction",
    )
    for position, (panel, title) in enumerate(zip(panels, titles)):
        panel.thumbnail(
            (width, height),
            Image.Resampling.NEAREST if position == 2 else Image.Resampling.BILINEAR,
        )
        x = position * width
        draw.text((x + 3, 40), title, fill="black")
        canvas.paste(panel, (x, 64))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        canvas.save(stream, format="PNG")
