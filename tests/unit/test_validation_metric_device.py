"""Validation keeps float64 overlap reductions on CPU, including on MPS runs."""

import pytest
import torch
from torch import nn

from tinyusfm_research.segmentation import engine
from tinyusfm_research.segmentation.losses import BinaryDiceBCELoss


class FixedSyntheticLogits(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("values", torch.full((3, 1, 2, 2), 20.0))
        self.values[1].fill_(-20)

    def forward(self, images):
        return self.values[: images.shape[0]]


def _batch():
    mask = torch.ones((3, 1, 2, 2))
    mask[2].zero_()
    mask[2, 0, 0, 0] = 1
    return {
        "image": torch.zeros((3, 3, 2, 2)),
        "mask": mask,
        "patient_id": ["synthetic-group-a", "synthetic-group-a", "synthetic-group-b"],
    }


def test_validation_cpu_transfers_before_float64_metrics_and_preserves_macro_scores(monkeypatch):
    # Observe explicit transfers even on the available CPU host. This verifies the
    # device-independent contract; it does not pretend to execute an MPS kernel.
    transfers = []
    original_cpu = torch.Tensor.cpu
    original_accumulator = engine.PatientMetricAccumulator

    def observed_cpu(tensor, *args, **kwargs):
        result = original_cpu(tensor, *args, **kwargs)
        transfers.append(result)
        return result

    class ObservedAccumulator(original_accumulator):
        def update(self, predicted, target, patient_ids):
            assert len(transfers) == 2
            assert transfers[0] is predicted and transfers[1] is target
            assert predicted.device.type == target.device.type == "cpu"
            assert predicted.dtype == torch.bool
            assert not predicted.requires_grad and not target.requires_grad
            super().update(predicted, target, patient_ids)

    monkeypatch.setattr(torch.Tensor, "cpu", observed_cpu)
    monkeypatch.setattr(engine, "PatientMetricAccumulator", ObservedAccumulator)
    result = engine.validate(FixedSyntheticLogits(), [_batch()], "cpu", BinaryDiceBCELoss())
    assert result["dice"] == pytest.approx(0.45)
    assert result["iou"] == pytest.approx(0.375)
    assert result["patients"] == 2 and result["images"] == 3


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Actual MPS hardware unavailable")
def test_actual_mps_validation_never_creates_float64_mps_metrics():
    result = engine.validate(FixedSyntheticLogits(), [_batch()], "mps", BinaryDiceBCELoss())
    assert result["dice"] == pytest.approx(0.45)
    assert result["iou"] == pytest.approx(0.375)
