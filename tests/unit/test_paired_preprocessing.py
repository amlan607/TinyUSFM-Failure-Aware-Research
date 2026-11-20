"""Synthetic paired-data checks only; no clinical data, model or research results."""

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from tinyusfm_research.data.labels import LabelPurpose, RestrictedLabelStore
from tinyusfm_research.data.manifest import ImageRecord, Manifest, Partition
from tinyusfm_research.data.paired import PairedSegmentationDataset, build_paired_dataloader
from tinyusfm_research.data.transforms import (
    BUS_UCLM_MASK_DECODER,
    MaskDecoder,
    PairTransform,
    restore_probability,
)
from tinyusfm_research.data.visualization import save_preprocessing_panel
from tinyusfm_research.errors import ResearchIntegrityError


def _pair(tmp_path, role=Partition.TARGET_SEED, *, locked=False):
    image = np.zeros((3, 6, 3), dtype=np.uint8)
    image[:, :2, 0] = 255
    image[:, 4:, 1] = 255
    mask = image.copy()
    image_path, mask_path = tmp_path / "synthetic-image.png", tmp_path / "synthetic-mask.png"
    Image.fromarray(image).save(image_path)
    Image.fromarray(mask).save(mask_path)
    record = ImageRecord(
        "software-fixture",
        "synthetic-patient",
        role,
        image_path,
        hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "synthetic",
        "fixture-v1",
        "synthetic-rgb",
        6,
        3,
    )
    manifest = Manifest((record,))
    store = RestrictedLabelStore(
        manifest, {record.image_id: mask_path}, method_id="synthetic-only", assessment_locked=locked
    )
    hashes = {record.image_id: hashlib.sha256(mask_path.read_bytes()).hexdigest()}
    purpose = {
        Partition.TARGET_SEED: LabelPurpose.TRAINING,
        Partition.POOL: LabelPurpose.TRAINING,
        Partition.DEVELOPMENT: LabelPurpose.DEVELOPMENT,
        Partition.TEST: LabelPurpose.EVALUATION,
        Partition.CALIBRATION: LabelPurpose.CALIBRATION,
    }[role]
    return manifest, store, hashes, purpose, image_path, mask_path


def _dataset(tmp_path, role=Partition.TARGET_SEED, *, locked=False, transform=PairTransform()):
    manifest, store, hashes, purpose, _, _ = _pair(tmp_path, role, locked=locked)
    data = PairedSegmentationDataset(
        manifest,
        store,
        partitions=(role,),
        purpose=purpose,
        mask_decoder=BUS_UCLM_MASK_DECODER,
        mask_sha256=hashes,
        transform=transform,
        assessment_locked=locked,
    )
    return data, store


def test_both_lesion_colors_survive_and_batch_shapes_are_model_ready(tmp_path):
    dataset, store = _dataset(tmp_path)
    batch = next(iter(build_paired_dataloader(dataset, batch_size=1, seed=42)))
    assert batch["image"].shape == (1, 3, 224, 224)
    assert batch["mask"].shape == (1, 1, 224, 224)
    assert batch["image"].dtype == torch.float32
    assert set(batch["mask"].unique().tolist()) == {0.0, 1.0}
    assert batch["mask"][0, 0, 100, 10] == 1  # Red malignant class retained.
    assert batch["mask"][0, 0, 100, 210] == 1  # Green benign class retained.
    assert batch["original_size"].tolist() == [[3, 6]]
    assert len(store.accesses) == 1


def test_reference_rgb_normalization_has_known_values_and_inverse():
    source = Image.new("RGB", (2, 2), (255, 0, 0))
    transform = PairTransform(size=(2, 2))
    actual, mask, geometry = transform(source, np.zeros((2, 2), dtype=np.uint8))
    expected = torch.tensor([(1 - 0.485) / 0.229, -0.456 / 0.224, -0.406 / 0.225])
    torch.testing.assert_close(actual[:, 0, 0], expected)
    torch.testing.assert_close(
        transform.denormalize(actual)[:, 0, 0], torch.tensor([1.0, 0.0, 0.0])
    )
    assert not mask.any()
    assert geometry.original_size == (2, 2)
    assert geometry.horizontal_flipped is False


@pytest.mark.parametrize(
    "changes",
    [
        {"patient_id": "different-patient"},
        {"partition": Partition.POOL},
        {"image_sha256": "f" * 64},
    ],
)
def test_label_store_cannot_be_bound_to_a_different_manifest(tmp_path, changes):
    manifest, store, hashes, purpose, _, _ = _pair(tmp_path)
    changed = replace(manifest.records[0], **changes)
    with pytest.raises(ResearchIntegrityError, match="manifest binding"):
        PairedSegmentationDataset(
            Manifest((changed,)),
            store,
            partitions=(changed.partition,),
            purpose=purpose,
            mask_decoder=BUS_UCLM_MASK_DECODER,
            mask_sha256=hashes,
        )


def test_visualization_cannot_expose_locked_test_labels(tmp_path):
    data, store = _dataset(tmp_path, Partition.TEST, locked=True)
    path = tmp_path / "must_not_exist.png"
    with pytest.raises(ResearchIntegrityError, match="assessment"):
        save_preprocessing_panel(data, 0, path, synthetic_only=True, provenance_reference="fixture")
    assert not path.exists()
    assert not store.accesses


def test_visualization_cannot_expose_unselected_pool_labels(tmp_path):
    data, store = _dataset(tmp_path, Partition.POOL)
    path = tmp_path / "must_not_exist.png"
    with pytest.raises(ResearchIntegrityError, match="denied"):
        save_preprocessing_panel(data, 0, path, synthetic_only=True, provenance_reference="fixture")
    assert not path.exists()
    assert not store.accesses


def test_mask_resize_never_creates_intermediate_classes():
    source = Image.new("RGB", (3, 2), (40, 0, 60))
    _, mask, _ = PairTransform(size=(17, 29))(
        source, np.array([[0, 1, 0], [1, 0, 1]], dtype=np.uint8)
    )
    assert set(mask.unique().tolist()) == {0.0, 1.0}


def test_native_shape_mismatch_fails_before_resizing(tmp_path):
    manifest, store, _, purpose, _, mask_path = _pair(tmp_path)
    Image.new("RGB", (5, 3)).save(mask_path)
    hashes = {"software-fixture": hashlib.sha256(mask_path.read_bytes()).hexdigest()}
    dataset = PairedSegmentationDataset(
        manifest,
        store,
        partitions=(Partition.TARGET_SEED,),
        purpose=purpose,
        mask_decoder=BUS_UCLM_MASK_DECODER,
        mask_sha256=hashes,
    )
    with pytest.raises(ResearchIntegrityError, match="spatial dimensions"):
        dataset[0]


def test_unrevealed_pool_denied_before_mask_bytes_are_read(tmp_path, monkeypatch):
    dataset, store = _dataset(tmp_path, Partition.POOL)
    reads = []
    original = Path.read_bytes

    def spy(path):
        reads.append(path)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", spy)
    with pytest.raises(ResearchIntegrityError, match="denied"):
        dataset[0]
    assert reads == []
    assert store.accesses == ()
    store.reveal(("synthetic-patient",), round_index=0, patient_budget=1)
    assert dataset[0]["mask"].any()


def test_test_images_and_masks_require_both_assessment_locks(tmp_path):
    with pytest.raises(ResearchIntegrityError, match="locked assessment"):
        _dataset(tmp_path, Partition.TEST)
    dataset, _ = _dataset(tmp_path, Partition.TEST, locked=True)
    assert dataset[0]["image"].shape == (3, 224, 224)


def test_test_partition_cannot_be_requested_for_training(tmp_path):
    manifest, store, hashes, _, _, _ = _pair(tmp_path, Partition.TEST, locked=True)
    with pytest.raises(ResearchIntegrityError, match="incompatible"):
        PairedSegmentationDataset(
            manifest,
            store,
            partitions=(Partition.TEST,),
            purpose=LabelPurpose.TRAINING,
            mask_decoder=BUS_UCLM_MASK_DECODER,
            mask_sha256=hashes,
            assessment_locked=True,
        )


def test_mask_changes_cannot_silently_enter_preprocessing(tmp_path):
    dataset, _ = _dataset(tmp_path)
    Image.new("RGB", (6, 3), (255, 0, 0)).save(tmp_path / "synthetic-mask.png")
    with pytest.raises(ResearchIntegrityError, match="mask checksum"):
        dataset[0]


def test_no_automatic_color_or_spatial_augmentation_is_enabled():
    assert PairTransform().horizontal_flip_probability == 0
    assert PairTransform().augmentation_approval is None
    with pytest.raises(ResearchIntegrityError, match="approval"):
        PairTransform(horizontal_flip_probability=0.5)


def test_explicit_training_flip_is_paired(tmp_path):
    transform = PairTransform(
        size=(3, 6),
        horizontal_flip_probability=1.0,
        augmentation_approval="synthetic-test-approval-only",
    )
    dataset, _ = _dataset(tmp_path, transform=transform)
    result = dataset[0]
    displayed = transform.denormalize(result["image"])
    assert displayed[1, 0, 0] == 1  # Right green region moved to left.
    assert result["mask"][0, 0, 0] == 1
    assert result["mask"][0, 0, 2] == 0
    assert result["horizontal_flipped"] is True


@pytest.mark.parametrize("role", [Partition.DEVELOPMENT, Partition.CALIBRATION, Partition.TEST])
def test_augmentation_rejected_outside_supervised_training(tmp_path, role):
    transform = PairTransform(
        horizontal_flip_probability=0.5, augmentation_approval="synthetic-only-approval"
    )
    with pytest.raises(ResearchIntegrityError, match="outside training"):
        _dataset(tmp_path, role, locked=True, transform=transform)


def test_binary_decoding_requires_explicit_values():
    source = np.array([[0, 255], [255, 0]], dtype=np.uint8)
    np.testing.assert_array_equal(MaskDecoder("binary")(source), [[0, 1], [1, 0]])
    with pytest.raises(ResearchIntegrityError, match="undeclared"):
        MaskDecoder("binary")(np.array([[0, 1]], dtype=np.uint8))
    np.testing.assert_array_equal(
        MaskDecoder("binary", foreground_value=1)(np.array([[0, 1]], dtype=np.uint8)), [[0, 1]]
    )


def test_unknown_rgb_palette_color_is_not_treated_as_background():
    with pytest.raises(ResearchIntegrityError, match="undeclared"):
        BUS_UCLM_MASK_DECODER(np.array([[[0, 0, 255]]], dtype=np.uint8))


def test_grayscale_input_is_not_silently_promoted_to_doppler():
    with pytest.raises(ResearchIntegrityError, match="RGB"):
        PairTransform()(Image.new("L", (2, 2)), np.zeros((2, 2), dtype=np.uint8))


def test_probability_restore_reverses_flip_on_native_grid():
    original = torch.tensor([[0.0, 0.25, 0.5, 1.0]])
    actual = restore_probability(original.flip(-1), (1, 4), horizontal_flipped=True)
    torch.testing.assert_close(actual, original)
    assert restore_probability(original.unsqueeze(0), (3, 6)).shape == (1, 3, 6)


@pytest.mark.parametrize("value", [float("nan"), -0.5, 1.5])
def test_probability_restore_rejects_nonprobabilities(value):
    with pytest.raises(ResearchIntegrityError, match="finite probabilities"):
        restore_probability(torch.tensor([[value]]), (1, 1))


def test_paired_workers_rejected_to_preserve_main_process_access_ledger(tmp_path):
    dataset, _ = _dataset(tmp_path)
    with pytest.raises(ResearchIntegrityError, match="ledger"):
        build_paired_dataloader(dataset, batch_size=1, seed=42, num_workers=1)


def test_direct_worker_access_cannot_bypass_ledger_restriction(tmp_path, monkeypatch):
    dataset, _ = _dataset(tmp_path)
    monkeypatch.setattr("tinyusfm_research.data.paired.get_worker_info", lambda: object())
    with pytest.raises(ResearchIntegrityError, match="ledger"):
        dataset[0]


def test_loader_replays_approved_augmentation_with_same_seed(tmp_path):
    transform = PairTransform(
        horizontal_flip_probability=0.5, augmentation_approval="synthetic-test-only"
    )
    dataset, _ = _dataset(tmp_path, transform=transform)

    def collect():
        return next(iter(build_paired_dataloader(dataset, batch_size=1, seed=17)))

    first, second = collect(), collect()
    assert torch.equal(first["image"], second["image"])
    assert torch.equal(first["mask"], second["mask"])


def test_unverified_mask_hash_is_rejected(tmp_path):
    manifest, store, _, purpose, _, _ = _pair(tmp_path)
    with pytest.raises(ResearchIntegrityError, match="verified SHA"):
        PairedSegmentationDataset(
            manifest,
            store,
            partitions=(Partition.TARGET_SEED,),
            purpose=purpose,
            mask_decoder=BUS_UCLM_MASK_DECODER,
            mask_sha256={},
        )


def test_transform_settings_are_immutable():
    transform = PairTransform()
    with pytest.raises(ResearchIntegrityError):
        replace(transform, std=(0.0, 0.1, 0.2))
    with pytest.raises(ResearchIntegrityError):
        replace(transform, mean=[0.0, 0.1, 0.2])
