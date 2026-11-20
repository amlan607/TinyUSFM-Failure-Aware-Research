"""Synthetic masks and pixels only: expected values are software assertions, not findings."""

import pytest
import torch
from PIL import Image

from tinyusfm_research.data.transforms import PairTransform
from tinyusfm_research.errors import ResearchIntegrityError
from tinyusfm_research.evaluation.metrics import PatientMetricAccumulator, binary_scores
from tinyusfm_research.evaluation.predictions import save_prediction_panel


def test_exact_binary_overlap_and_empty_conventions():
    prediction = torch.tensor([[[[1, 1], [0, 0]]], [[[0, 0], [0, 0]]], [[[1, 0], [0, 0]]]])
    target = torch.tensor([[[[1, 0], [1, 0]]], [[[0, 0], [0, 0]]], [[[0, 0], [0, 0]]]])
    scores = binary_scores(prediction, target)
    torch.testing.assert_close(scores["dice"], torch.tensor([0.5, 1, 0], dtype=torch.float64))
    torch.testing.assert_close(scores["iou"], torch.tensor([1 / 3, 1, 0], dtype=torch.float64))


@pytest.mark.parametrize(
    "prediction,target",
    [
        (torch.zeros(1, 2, 3), torch.zeros(1, 2, 3)),
        (torch.zeros(1, 2, 3, 3), torch.zeros(1, 2, 3, 3)),
        (torch.zeros(0, 1, 3, 3), torch.zeros(0, 1, 3, 3)),
        (torch.full((1, 1, 2, 2), 0.8), torch.zeros(1, 1, 2, 2)),
        (torch.full((1, 1, 2, 2), float("nan")), torch.zeros(1, 1, 2, 2)),
        (torch.zeros(1, 1, 2, 2), torch.ones(1, 1, 3, 3)),
        (torch.zeros(1, 1, 2, 2), torch.full((1, 1, 2, 2), 2)),
    ],
)
def test_invalid_masks_fail_without_implicit_thresholding(prediction, target):
    with pytest.raises(ResearchIntegrityError):
        binary_scores(prediction, target)


def test_patient_macro_prevents_frame_count_dominance_and_is_batch_invariant():
    prediction = torch.ones(4, 1, 2, 2)
    target = torch.tensor([1, 1, 1, 0]).view(4, 1, 1, 1).expand(4, 1, 2, 2)
    groups = ["patient-a", "patient-a", "patient-a", "patient-b"]
    all_at_once = PatientMetricAccumulator()
    all_at_once.update(prediction, target, groups)
    split = PatientMetricAccumulator()
    split.update(prediction[:2], target[:2], groups[:2])
    split.update(prediction[2:], target[2:], groups[2:])
    assert (
        all_at_once.compute()
        == split.compute()
        == {
            "dice": 0.5,
            "iou": 0.5,
            "patients": 2,
            "images": 4,
        }
    )
    assert all_at_once.per_patient()["patient-a"]["images"] == 3
    assert all_at_once.compute()["dice"] != 0.75  # Image mean would be falsely weighted.


@pytest.mark.parametrize("ids", [[], [""], [" patient"], "patient", [1]])
def test_missing_or_ambiguous_patient_ids_never_create_groups(ids):
    accumulator = PatientMetricAccumulator()
    with pytest.raises(ResearchIntegrityError):
        accumulator.update(torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 2, 2), ids)
    with pytest.raises(ResearchIntegrityError):
        accumulator.compute()


def _image_and_predictions():
    image = torch.zeros(3, 8, 8)
    transform = PairTransform(size=(8, 8))
    mean = torch.tensor(transform.mean).view(3, 1, 1)
    std = torch.tensor(transform.std).view(3, 1, 1)
    normalized = (image - mean) / std
    probability = torch.linspace(0, 1, 64).view(1, 8, 8)
    return normalized, probability, probability >= 0.5, transform


def test_prediction_visualization_needs_no_ground_truth_and_never_overwrites(tmp_path):
    image, probability, mask, transform = _image_and_predictions()
    path = tmp_path / "synthetic_prediction.png"
    save_prediction_panel(
        image,
        probability,
        mask,
        path,
        transform=transform,
        initialization_label="untrained synthetic software fixture",
    )
    with Image.open(path) as result:
        assert result.size == (24, 84)
    with pytest.raises(FileExistsError):
        save_prediction_panel(
            image,
            probability,
            mask,
            path,
            transform=transform,
            initialization_label="untrained synthetic software fixture",
        )


def test_authorized_optional_target_adds_separate_panel(tmp_path):
    image, probability, mask, transform = _image_and_predictions()
    path = tmp_path / "synthetic_with_gt.png"
    save_prediction_panel(
        image,
        probability,
        mask,
        path,
        transform=transform,
        target=mask,
        initialization_label="untrained synthetic software fixture",
    )
    with Image.open(path) as result:
        assert result.size == (32, 84)


def test_prediction_panel_requires_provenance_and_valid_probability(tmp_path):
    image, probability, mask, transform = _image_and_predictions()
    path = tmp_path / "not_written.png"
    with pytest.raises(ResearchIntegrityError):
        save_prediction_panel(image, probability, mask, path, initialization_label="")
    with pytest.raises(ResearchIntegrityError):
        save_prediction_panel(
            image,
            probability + 1,
            mask,
            path,
            transform=transform,
            initialization_label="untrained synthetic fixture",
        )
    assert not path.exists()
