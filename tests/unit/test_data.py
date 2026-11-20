"""Synthetic fixtures only: these assertions are software checks, not research results."""

import hashlib
import json
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from tinyusfm_research.data import (
    CandidateImage,
    ImageRecord,
    LabelPurpose,
    Manifest,
    Partition,
    RestrictedLabelStore,
)
from tinyusfm_research.data.dataset import ImageOnlyDataset
from tinyusfm_research.data.preprocessing import (
    decode_rgb_mask,
    resize_binary_mask,
    rgb_tensor,
)
from tinyusfm_research.errors import ResearchIntegrityError


def record(tmp_path, image_id="pool-a", patient_id="patient-a", role=Partition.POOL):
    image_path = tmp_path / f"{image_id}.png"
    # Each synthetic image is byte-distinct, without encoding a real diagnosis.
    color = tuple(hashlib.sha256(image_id.encode()).digest()[:3])
    Image.new("RGB", (4, 3), color).save(image_path)
    return ImageRecord(
        image_id=image_id,
        patient_id=patient_id,
        partition=role,
        image_path=image_path,
        image_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
        source="synthetic-test-fixture",
        source_version="test-only-v1",
        modality="synthetic-rgb",
        width=4,
        height=3,
    )


def labels(tmp_path, records):
    result = {}
    for item in records:
        path = tmp_path / f"{item.image_id}-mask.png"
        Image.new("L", (4, 3), 0).save(path)
        result[item.image_id] = path
    return result


def test_patient_cannot_span_source_and_target_test(tmp_path):
    first = record(tmp_path, role=Partition.SOURCE_TRAIN)
    second = record(tmp_path, image_id="test-a", role=Partition.TEST)
    with pytest.raises(ResearchIntegrityError, match="patient spans partitions"):
        Manifest((first, second))


def test_duplicate_bytes_cannot_be_assigned_to_different_patients(tmp_path):
    first = record(tmp_path)
    second = replace(first, image_id="other", patient_id="other", image_path=tmp_path / "other.png")
    with pytest.raises(ResearchIntegrityError, match="identical image checksum"):
        Manifest((first, second))


def test_duplicate_ids_and_paths_fail(tmp_path):
    first = record(tmp_path)
    with pytest.raises(ResearchIntegrityError, match="duplicate image ID"):
        Manifest((first, first))
    with pytest.raises(ResearchIntegrityError, match="one image path"):
        Manifest((first, replace(first, image_id="alias")))


@pytest.mark.parametrize(
    "changes",
    [
        {"patient_id": ""},
        {"patient_id": "patient-a "},
        {"partition": "U0"},
        {"image_sha256": "unknown"},
        {"width": True},
        {"height": 0},
        {"image_path": "image.png"},
        {"image_path": Path("image.png")},
    ],
)
def test_manifest_records_reject_incomplete_or_untyped_metadata(tmp_path, changes):
    with pytest.raises(ResearchIntegrityError):
        replace(record(tmp_path), **changes)


def test_selector_view_is_allowlisted_and_excludes_test(tmp_path):
    pool = record(tmp_path)
    test = record(tmp_path, "test", "test-patient", Partition.TEST)
    manifest = Manifest((pool, test))
    view = manifest.selection_view()
    assert [entry.image_id for entry in view] == [pool.image_id]
    assert {field.name for field in fields(CandidateImage)} == {
        "image_id",
        "patient_id",
        "image_path",
    }
    assert not any("mask" in field.name or "dice" in field.name for field in fields(view[0]))


def manifest_row(item):
    row = asdict(item)
    row["image_path"] = item.image_path.name
    row["partition"] = item.partition.value
    return row


def test_jsonl_roundtrip_and_checksum_verification(tmp_path):
    image = record(tmp_path)
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(json.dumps(manifest_row(image)) + "\n", encoding="utf-8")
    loaded = Manifest.load_jsonl(manifest_path, image_root=tmp_path)
    assert loaded.records == (image,)
    loaded.verify_image_files()
    image.image_path.write_bytes(b"modified test fixture")
    with pytest.raises(ResearchIntegrityError, match="checksum mismatch"):
        loaded.verify_image_files()


@pytest.mark.parametrize("bad_field", ["mask_path", "diagnosis", "true_dice"])
def test_jsonl_rejects_annotations_in_selector_manifest(tmp_path, bad_field):
    row = manifest_row(record(tmp_path))
    row[bad_field] = "hidden"
    path = tmp_path / "manifest.jsonl"
    path.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ResearchIntegrityError, match="line 1"):
        Manifest.load_jsonl(path, image_root=tmp_path)


def test_jsonl_rejects_path_escape(tmp_path):
    row = manifest_row(record(tmp_path))
    row["image_path"] = "../outside.png"
    path = tmp_path / "manifest.jsonl"
    path.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ResearchIntegrityError, match="escapes"):
        Manifest.load_jsonl(path, image_root=tmp_path)


def test_jsonl_rejects_duplicate_fields_before_role_shadowing(tmp_path):
    row = json.dumps(manifest_row(record(tmp_path)))
    path = tmp_path / "manifest.jsonl"
    path.write_text(row[:-1] + ', "partition": "T"}', encoding="utf-8")
    with pytest.raises(ResearchIntegrityError, match="duplicate manifest key"):
        Manifest.load_jsonl(path, image_root=tmp_path)


def test_whole_patient_reveal_counts_masks_and_is_method_local(tmp_path):
    records = (record(tmp_path), record(tmp_path, "pool-b"))
    manifest = Manifest(records)
    paths = labels(tmp_path, records)
    first = RestrictedLabelStore(manifest, paths, method_id="method-a/seed-0")
    second = RestrictedLabelStore(manifest, paths, method_id="method-b/seed-0")
    with pytest.raises(ResearchIntegrityError, match="denied"):
        first.access_path("pool-a", purpose=LabelPurpose.TRAINING)
    event = first.reveal(("patient-a",), round_index=0, patient_budget=1)
    assert event.image_ids == ("pool-a", "pool-b")
    assert first.revealed_patient_count == 1
    assert first.revealed_mask_count == 2
    assert not first.selection_view()
    assert len(second.selection_view()) == 2
    assert first.access_path("pool-b", purpose=LabelPurpose.TRAINING) == paths["pool-b"]
    assert first.accesses[0].patient_id == "patient-a"
    with pytest.raises(ResearchIntegrityError, match="denied"):
        second.access_path("pool-b", purpose=LabelPurpose.TRAINING)


def test_missing_label_aborts_entire_patient_batch(tmp_path):
    records = (record(tmp_path), record(tmp_path, "pool-b", "patient-b"))
    paths = labels(tmp_path, records)
    paths["pool-b"].unlink()
    store = RestrictedLabelStore(Manifest(records), paths, method_id="synthetic")
    with pytest.raises(ResearchIntegrityError, match="unavailable"):
        store.reveal(("patient-a", "patient-b"), round_index=0, patient_budget=2)
    assert store.reveals == ()
    assert store.revealed_patient_count == 0
    with pytest.raises(ResearchIntegrityError, match="denied"):
        store.access_path("pool-a", purpose=LabelPurpose.TRAINING)


@pytest.mark.parametrize(
    "selected,budget,match",
    [
        (("missing",), 1, "unknown"),
        (("test-patient",), 1, "only pool"),
        (("patient-a", "patient-a"), 2, "twice"),
        (("patient-a",), 0, "budget exceeded"),
        (("patient-a",), True, "integer"),
        ((), 1, "nonempty"),
    ],
)
def test_reveal_rejects_invalid_queries(tmp_path, selected, budget, match):
    records = (record(tmp_path), record(tmp_path, "test", "test-patient", Partition.TEST))
    store = RestrictedLabelStore(Manifest(records), labels(tmp_path, records), method_id="test")
    with pytest.raises(ResearchIntegrityError, match=match):
        store.reveal(selected, round_index=0, patient_budget=budget)
    assert not store.reveals


def test_cumulative_budget_and_round_order_are_enforced(tmp_path):
    records = (record(tmp_path), record(tmp_path, "pool-b", "patient-b"))
    store = RestrictedLabelStore(Manifest(records), labels(tmp_path, records), method_id="test")
    store.reveal(("patient-a",), round_index=0, patient_budget=1)
    with pytest.raises(ResearchIntegrityError, match="budget exceeded"):
        store.reveal(("patient-b",), round_index=1, patient_budget=1)
    with pytest.raises(ResearchIntegrityError, match="round must increase"):
        store.reveal(("patient-b",), round_index=0, patient_budget=2)
    with pytest.raises(ResearchIntegrityError, match="already been revealed"):
        store.reveal(("patient-a",), round_index=1, patient_budget=2)
    store.reveal(("patient-b",), round_index=1, patient_budget=2)
    assert store.revealed_patient_count == 2


@pytest.mark.parametrize(
    "role,allowed_purpose",
    [
        (Partition.SOURCE_TRAIN, LabelPurpose.TRAINING),
        (Partition.TARGET_SEED, LabelPurpose.TRAINING),
        (Partition.DEVELOPMENT, LabelPurpose.DEVELOPMENT),
        (Partition.STOPPING, LabelPurpose.STOPPING),
        (Partition.CALIBRATION, LabelPurpose.CALIBRATION),
        (Partition.SOURCE_EVALUATION, LabelPurpose.EVALUATION),
        (Partition.TEST, LabelPurpose.EVALUATION),
    ],
)
def test_label_roles_are_not_interchangeable(tmp_path, role, allowed_purpose):
    item = record(tmp_path, role=role)
    store = RestrictedLabelStore(
        Manifest((item,)), labels(tmp_path, (item,)), method_id="test", assessment_locked=True
    )
    assert store.access_path(item.image_id, purpose=allowed_purpose).is_file()
    for other_purpose in LabelPurpose:
        if other_purpose != allowed_purpose:
            with pytest.raises(ResearchIntegrityError, match="denied"):
                store.access_path(item.image_id, purpose=other_purpose)


def test_test_labels_require_locked_evaluation_even_when_they_exist(tmp_path):
    item = record(tmp_path, role=Partition.TEST)
    store = RestrictedLabelStore(Manifest((item,)), labels(tmp_path, (item,)), method_id="test")
    with pytest.raises(ResearchIntegrityError, match="denied"):
        store.access_path(item.image_id, purpose=LabelPurpose.EVALUATION)
    with pytest.raises(ResearchIntegrityError, match="unknown image"):
        store.access_path("unknown", purpose=LabelPurpose.EVALUATION)
    assert store.accesses == ()


def test_label_store_rejects_cwd_dependent_relative_paths(tmp_path):
    item = record(tmp_path)
    with pytest.raises(ResearchIntegrityError, match="absolute Path"):
        RestrictedLabelStore(
            Manifest((item,)), {item.image_id: Path("relative-mask.png")}, method_id="test"
        )


def test_rgb_mask_decoding_keeps_both_red_and_green_lesions():
    mask = np.array([[(255, 0, 0), (0, 255, 0), (0, 0, 0)]], dtype=np.uint8)
    decoded = decode_rgb_mask(
        mask, color_to_foreground={(255, 0, 0): True, (0, 255, 0): True, (0, 0, 0): False}
    )
    np.testing.assert_array_equal(decoded, [[1, 1, 0]])
    resized = resize_binary_mask(decoded, size=(2, 6))
    torch.testing.assert_close(resized, torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0]] * 2))


def test_unknown_mask_colors_are_not_silently_background():
    mask = np.array([[(7, 8, 9)]], dtype=np.uint8)
    with pytest.raises(ResearchIntegrityError, match="undeclared"):
        decode_rgb_mask(mask, color_to_foreground={(0, 0, 0): False})
    with pytest.raises(ResearchIntegrityError, match="decode the mask"):
        resize_binary_mask(np.array([[0, 255]]), size=(2, 2))


def test_rgb_tensor_preserves_color_and_height_width_convention():
    tensor = rgb_tensor(Image.new("RGB", (2, 1), (255, 0, 0)), size=(3, 5))
    assert tensor.shape == (3, 3, 5)
    assert tensor.dtype == torch.float32
    assert tensor[0].eq(1).all()
    assert tensor[1:].eq(0).all()


def test_image_only_pytorch_dataset_batches_without_loading_masks(tmp_path):
    records = (record(tmp_path), record(tmp_path, "pool-b", "patient-b"))
    manifest = Manifest(records)
    dataset = ImageOnlyDataset(manifest, size=(6, 8))
    batch = next(iter(DataLoader(dataset, batch_size=2, num_workers=0)))
    assert set(batch) == {"image", "image_id", "patient_id"}
    assert batch["image"].shape == (2, 3, 6, 8)
    assert batch["image_id"] == ["pool-a", "pool-b"]


def test_test_images_and_changed_input_files_fail_closed(tmp_path):
    test = record(tmp_path, role=Partition.TEST)
    manifest = Manifest((test,))
    with pytest.raises(ResearchIntegrityError, match="locked assessment"):
        ImageOnlyDataset(manifest, partitions=(Partition.TEST,))
    dataset = ImageOnlyDataset(manifest, partitions=(Partition.TEST,), assessment_locked=True)
    test.image_path.write_bytes(b"changed synthetic image")
    with pytest.raises(ResearchIntegrityError, match="checksum mismatch"):
        dataset[0]
