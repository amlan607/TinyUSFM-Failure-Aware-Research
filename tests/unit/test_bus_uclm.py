"""Synthetic release-schema fixtures only; no clinical dataset counts or labels."""

import csv
import json
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from tinyusfm_research.data.bus_uclm import (
    MetadataColumns,
    audit_bus_uclm,
    manifest_from_audit,
    write_audit,
)
from tinyusfm_research.data.manifest import Partition
from tinyusfm_research.errors import ResearchIntegrityError


@pytest.fixture
def bus_fixture(tmp_path):
    images, masks = tmp_path / "images", tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    names = ("ABCD_001.png", "EFGH_001.png")
    for index, name in enumerate(names):
        Image.new("RGB", (6, 4), (100 + index, 10, 40)).save(images / name)
        labels = np.zeros((4, 6, 3), dtype=np.uint8)
        labels[1:3, 2:4] = (255, 0, 0) if index == 0 else (0, 255, 0)
        Image.fromarray(labels).save(masks / name)
    metadata, reviews = tmp_path / "publisher.csv", tmp_path / "review.csv"
    with metadata.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["fixture_filename", "fixture_doppler", "fixture_marks", "fixture_combined"]
        )
        writer.writerows((name, "yes", "no", "no") for name in names)
    with reviews.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "image_name",
                "color_doppler_confirmed",
                "pair_alignment_confirmed",
                "review_reference",
            ]
        )
        writer.writerows((name, "true", "true", "synthetic-software-fixture") for name in names)
    return dict(
        image_dir=images,
        mask_dir=masks,
        metadata_csv=metadata,
        columns=MetadataColumns(
            "fixture_filename", "fixture_doppler", "fixture_marks", "fixture_combined"
        ),
        true_value="yes",
        false_value="no",
        reviews_csv=reviews,
        synthetic_only=True,
    )


def test_audit_pairs_and_preserves_actual_prefixes_without_guessing(bus_fixture):
    audit = audit_bus_uclm(**bus_fixture)
    assert len(audit.eligible_pairs) == 2
    assert {p.patient_id for p in audit.eligible_pairs} == {"bus_uclm:ABCD", "bus_uclm:EFGH"}
    assert audit.document()["synthetic_only"] is True
    assert audit.document()["partition_status"] == "not_assigned"
    assignments = {p.patient_id: Partition.TARGET_SEED for p in audit.eligible_pairs}
    manifest, paths, hashes = manifest_from_audit(audit, assignments)
    assert len(manifest.records) == len(paths) == len(hashes) == 2
    assert {r.modality for r in manifest.records} == {"synthetic-rgb"}


def test_no_visual_review_means_candidates_not_confirmed_color_cohort(bus_fixture):
    bus_fixture["reviews_csv"] = None
    audit = audit_bus_uclm(**bus_fixture)
    assert not audit.eligible_pairs
    assert all(
        "visual_color_doppler_and_alignment_review_missing" in p.exclusion_reasons
        for p in audit.pairs
    )
    with pytest.raises(ResearchIntegrityError):
        manifest_from_audit(audit, {})


@pytest.mark.parametrize(
    "old,new,reason",
    [
        ("yes,no,no", "no,no,no", "not_doppler_metadata"),
        ("yes,no,no", "yes,yes,no", "visible_marks_require_separate_reviewed_policy"),
        ("yes,no,no", "yes,no,yes", "combined_panels_not_mapped"),
    ],
)
def test_no_silent_bmode_or_combined_panel_substitution(bus_fixture, old, new, reason):
    path = bus_fixture["metadata_csv"]
    path.write_text(path.read_text().replace(old, new), encoding="utf-8")
    audit = audit_bus_uclm(**bus_fixture)
    assert not audit.eligible_pairs
    assert all(reason in pair.exclusion_reasons for pair in audit.pairs)


def test_missing_mask_never_becomes_empty_ground_truth(bus_fixture):
    (bus_fixture["mask_dir"] / "ABCD_001.png").unlink()
    audit = audit_bus_uclm(**bus_fixture)
    assert "missing_expert_mask" in audit.pairs[0].exclusion_reasons
    assert audit.pairs[0].mask_path is None


def test_non_rgb_image_cannot_be_a_cleared_color_doppler_pair(bus_fixture):
    Image.new("L", (6, 4), 100).save(bus_fixture["image_dir"] / "ABCD_001.png")
    audit = audit_bus_uclm(**bus_fixture)
    assert not audit.pairs[0].eligible
    assert "source_image_not_rgb" in audit.pairs[0].exclusion_reasons


@pytest.mark.parametrize("mode", ["wrong_size", "unknown_color", "grayscale"])
def test_invalid_or_misaligned_masks_are_excluded(bus_fixture, mode):
    path = bus_fixture["mask_dir"] / "ABCD_001.png"
    if mode == "wrong_size":
        Image.new("RGB", (3, 4), (0, 0, 0)).save(path)
    elif mode == "grayscale":
        Image.new("L", (6, 4), 0).save(path)
    else:
        Image.new("RGB", (6, 4), (0, 0, 255)).save(path)
    audit = audit_bus_uclm(**bus_fixture)
    assert not audit.pairs[0].eligible


def test_unknown_publisher_schema_fails_instead_of_guessing(bus_fixture):
    bus_fixture["columns"] = MetadataColumns("invented", "d", "m", "c")
    with pytest.raises(ResearchIntegrityError, match="columns do not exist"):
        audit_bus_uclm(**bus_fixture)


def test_undeclared_flag_encoding_fails(bus_fixture):
    bus_fixture["true_value"] = "1"
    with pytest.raises(ResearchIntegrityError, match="Undeclared"):
        audit_bus_uclm(**bus_fixture)


def test_unknown_patient_filename_does_not_create_a_patient(bus_fixture):
    for key in ("image_dir", "mask_dir"):
        (bus_fixture[key] / "ABCD_001.png").rename(bus_fixture[key] / "unidentified.png")
    for key in ("metadata_csv", "reviews_csv"):
        path = bus_fixture[key]
        path.write_text(
            path.read_text().replace("ABCD_001.png", "unidentified.png"), encoding="utf-8"
        )
    audit = audit_bus_uclm(**bus_fixture)
    assert audit.pairs[-1].patient_id is None
    assert not audit.pairs[-1].eligible


def test_missing_assignments_rejected_and_audit_is_not_overwritten(bus_fixture, tmp_path):
    audit = audit_bus_uclm(**bus_fixture)
    with pytest.raises(ResearchIntegrityError):
        manifest_from_audit(audit, {audit.pairs[0].patient_id: Partition.TARGET_SEED})
    path = tmp_path / "audit.json"
    write_audit(audit, path)
    assert json.loads(path.read_text())["counts"]["eligible_images"] == 2
    with pytest.raises(FileExistsError):
        write_audit(audit, path)


def test_manifest_rejects_synthetic_duplicate_patients(bus_fixture):
    audit = audit_bus_uclm(**bus_fixture)
    duplicate = replace(audit.pairs[1], image_sha256=audit.pairs[0].image_sha256)
    bad = replace(audit, pairs=(audit.pairs[0], duplicate))
    with pytest.raises(ResearchIntegrityError, match="identical image checksum"):
        manifest_from_audit(bad, {p.patient_id: Partition.TARGET_SEED for p in bad.pairs})
