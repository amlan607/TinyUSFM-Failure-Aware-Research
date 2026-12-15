"""Measured segmentation operations; dataset/provenance approval belongs to the runner."""

import math
from collections.abc import Iterable, Mapping, Sequence

import torch
from torch import nn

from tinyusfm_research.data.labels import LabelPurpose
from tinyusfm_research.errors import ResearchIntegrityError
from tinyusfm_research.evaluation.context import evaluation_context
from tinyusfm_research.evaluation.metrics import PatientMetricAccumulator

from .losses import BinaryDiceBCELoss


def _threshold(value: float) -> float:
    if type(value) not in (float, int) or not math.isfinite(value) or not 0 < value < 1:
        raise ResearchIntegrityError(
            "Probability threshold must be finite and strictly between 0 and 1"
        )
    return float(value)


def _loader_purpose(loader, *, training: bool) -> None:
    purpose = getattr(getattr(loader, "dataset", None), "purpose", None)
    if purpose is None:
        return  # Generic iterables support synthetic tests; real runners validate their manifests.
    allowed = (
        {LabelPurpose.TRAINING}
        if training
        else {LabelPurpose.DEVELOPMENT, LabelPurpose.STOPPING, LabelPurpose.EVALUATION}
    )
    if purpose not in allowed:
        raise ResearchIntegrityError("Loader label purpose is incompatible with this operation")


def _batch(batch: Mapping[str, object], device) -> tuple[torch.Tensor, torch.Tensor, Sequence[str]]:
    if not isinstance(batch, Mapping) or not {"image", "mask", "patient_id"}.issubset(batch):
        raise ResearchIntegrityError("Batches require image, mask and actual patient_id fields")
    image, mask, patients = batch["image"], batch["mask"], batch["patient_id"]
    if (
        not isinstance(image, torch.Tensor)
        or image.ndim != 4
        or image.shape[1] != 3
        or not image.is_floating_point()
        or not torch.isfinite(image).all()
        or image.shape[0] == 0
        or not isinstance(mask, torch.Tensor)
        or isinstance(patients, (str, bytes))
        or not isinstance(patients, Sequence)
        or len(patients) != image.shape[0]
        or any(not isinstance(patient, str) or not patient.strip() for patient in patients)
    ):
        raise ResearchIntegrityError(
            "Require finite RGB batches and one real group identifier per image"
        )
    return image.to(device), mask.to(device), patients


def _summarize(totals: dict[str, float], images: int, steps: int) -> dict:
    if not images:
        raise ResearchIntegrityError("Cannot report an empty epoch")
    return {
        **{key: value / images for key, value in totals.items()},
        "images": images,
        "batches": steps,
    }


def train_one_epoch(
    model: nn.Module,
    loader: Iterable,
    optimizer: torch.optim.Optimizer,
    device,
    loss_fn: BinaryDiceBCELoss,
    max_steps: int | None = None,
) -> dict:
    """Apply only real, measured updates to legitimately visible training batches."""
    if max_steps is not None and (type(max_steps) is not int or max_steps <= 0):
        raise ResearchIntegrityError("max_steps must be a positive integer or None")
    _loader_purpose(loader, training=True)
    model.to(device)
    model.train()
    totals = {"loss": 0.0, "dice_loss": 0.0, "ce_loss": 0.0}
    images = steps = 0
    for batch in loader:
        image, mask, _ = _batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        components = loss_fn.components(model(image), mask)
        components["loss"].backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            optimizer.zero_grad(set_to_none=True)
            raise ResearchIntegrityError("Nonfinite gradient: optimizer update refused")
        optimizer.step()
        count = image.shape[0]
        for key in totals:
            totals[key] += float(components[key].detach()) * count
        images += count
        steps += 1
        if max_steps is not None and steps >= max_steps:
            break
    result = _summarize(totals, images, steps)
    result["optimizer_steps"] = steps
    return result


def validate(
    model: nn.Module,
    loader: Iterable,
    device,
    loss_fn: BinaryDiceBCELoss,
    *,
    threshold: float = 0.5,
) -> dict:
    """Patient-macro validation with eval/no-grad; test access is enforced upstream."""
    threshold = _threshold(threshold)
    _loader_purpose(loader, training=False)
    model.to(device)
    totals = {"loss": 0.0, "dice_loss": 0.0, "ce_loss": 0.0}
    images = steps = 0
    metrics = PatientMetricAccumulator()
    with evaluation_context(model):
        for batch in loader:
            image, mask, patients = _batch(batch, device)
            logits = model(image)
            components = loss_fn.components(logits, mask)
            for key in totals:
                totals[key] += float(components[key]) * image.shape[0]
            # Overlap reductions intentionally use float64. Compute them on CPU:
            # MPS does not support float64 tensors, and metrics need no gradients.
            metrics.update(
                (torch.sigmoid(logits) >= threshold).detach().cpu(),
                mask.detach().cpu(),
                patients,
            )
            images += image.shape[0]
            steps += 1
    result = _summarize(totals, images, steps)
    result.update(metrics.compute())
    return result


def predict(
    model: nn.Module,
    images: torch.Tensor,
    device,
    *,
    threshold: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return detached CPU probability maps and binary masks, never an accuracy claim."""
    threshold = _threshold(threshold)
    if (
        not isinstance(images, torch.Tensor)
        or images.ndim != 4
        or images.shape[1] != 3
        or images.shape[0] == 0
        or not images.is_floating_point()
        or not torch.isfinite(images).all()
    ):
        raise ResearchIntegrityError("Inference requires finite RGB [B,3,H,W] input")
    model.to(device)
    with evaluation_context(model):
        logits = model(images.to(device))
        if (
            logits.shape != (images.shape[0], 1, *images.shape[-2:])
            or not torch.isfinite(logits).all()
        ):
            raise ResearchIntegrityError(
                "Segmentor must return finite single-channel full-grid logits"
            )
        probabilities = torch.sigmoid(logits).detach().cpu()
    return probabilities, probabilities >= threshold
