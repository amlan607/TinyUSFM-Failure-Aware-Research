"""Hard binary overlap and patient-macro aggregation without frame pseudoreplication."""

from collections.abc import Sequence

import torch

from tinyusfm_research.errors import ResearchIntegrityError


def _binary_tensor(value: torch.Tensor, name: str) -> None:
    if (
        not isinstance(value, torch.Tensor)
        or value.ndim != 4
        or value.shape[1] != 1
        or any(size == 0 for size in value.shape)
        or not torch.isfinite(value).all()
        or not ((value == 0) | (value == 1)).all()
    ):
        raise ResearchIntegrityError(f"{name} must be finite hard binary [B,1,H,W]")


def binary_scores(predicted_mask: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
    """Return per-image hard Dice and IoU, with both-empty=1 and one-empty=0.

    The caller must apply its protocol-fixed threshold first; probabilities or logits
    are rejected rather than silently interpreted as labels. Reductions use float64.
    These metrics do not establish clinical acceptability or model provenance.
    """
    _binary_tensor(predicted_mask, "prediction")
    _binary_tensor(target, "target")
    if predicted_mask.shape != target.shape or predicted_mask.device != target.device:
        raise ResearchIntegrityError("Prediction and target must have identical shape and device")
    predicted = predicted_mask.detach().to(torch.float64).flatten(1)
    truth = target.detach().to(torch.float64).flatten(1)
    intersection = (predicted * truth).sum(1)
    total = predicted.sum(1) + truth.sum(1)
    union = total - intersection
    dice = torch.where(total == 0, torch.ones_like(total), 2 * intersection / total.clamp_min(1))
    iou = torch.where(union == 0, torch.ones_like(union), intersection / union.clamp_min(1))
    return {"dice": dice, "iou": iou}


class PatientMetricAccumulator:
    """Mean images within each supplied patient, then mean independent patients.

    IDs must be globally reconciled before calling. This cannot infer missing patient
    identity from image order, filenames or pixel content.
    """

    def __init__(self) -> None:
        self._patients: dict[str, list[float | int]] = {}

    def update(
        self, predicted_mask: torch.Tensor, target: torch.Tensor, patient_ids: Sequence[str]
    ) -> None:
        scores = binary_scores(predicted_mask, target)
        if (
            not isinstance(patient_ids, Sequence)
            or isinstance(patient_ids, (str, bytes))
            or len(patient_ids) != predicted_mask.shape[0]
            or any(
                not isinstance(patient, str) or not patient.strip() or patient != patient.strip()
                for patient in patient_ids
            )
        ):
            raise ResearchIntegrityError("One explicit nonempty patient ID is required per image")
        dice = scores["dice"].cpu().tolist()
        iou = scores["iou"].cpu().tolist()
        for patient, image_dice, image_iou in zip(patient_ids, dice, iou):
            values = self._patients.setdefault(patient, [0.0, 0.0, 0])
            values[0] += image_dice
            values[1] += image_iou
            values[2] += 1

    def per_patient(self) -> dict[str, dict[str, float | int]]:
        return {
            patient: {"dice": dice_sum / count, "iou": iou_sum / count, "images": count}
            for patient, (dice_sum, iou_sum, count) in sorted(self._patients.items())
        }

    def compute(self) -> dict[str, float | int]:
        if not self._patients:
            raise ResearchIntegrityError("No images/patients have been evaluated")
        patients = self.per_patient()
        return {
            "dice": sum(row["dice"] for row in patients.values()) / len(patients),
            "iou": sum(row["iou"] for row in patients.values()) / len(patients),
            "patients": len(patients),
            "images": sum(row["images"] for row in patients.values()),
        }
