"""Invented files and identities exercise review gates; no clinical eligibility is proved."""

import copy
import hashlib
import json

import pytest

from tinyusfm_research.errors import ResearchIntegrityError
from tinyusfm_research.segmentation.cohort import load_reviewed_cohort
from tinyusfm_research.segmentation.config import BaselineConfig


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _fixture(tmp_path, *, mutate_manifest=None, mutate_review=None, mutate_index=None):
    images, masks = tmp_path / "images", tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    manifest_rows, reviews, index = [], [], []
    for i, partition in enumerate(("L_seed", "V_stop", "T")):
        image, mask = images / f"fixture_{i}.dat", masks / f"fixture_{i}.dat"
        # Deliberately not decodable pixels: cohort binding must not decode expert masks.
        image.write_bytes(f"synthetic image bytes {i}".encode())
        mask.write_bytes(f"synthetic expert mask bytes {i}".encode())
        image_id, patient = f"fixture-{i}", f"synthetic-group-{i}"
        manifest_rows.append(
            {
                "image_id": image_id,
                "patient_id": patient,
                "partition": partition,
                "image_path": image.name,
                "image_sha256": _sha(image),
                "source": "BUS-UCLM",  # Schema fixture only; bytes are invented above.
                "source_version": "synthetic-v1",
                "modality": "color_doppler",
                "width": 4,
                "height": 4,
            }
        )
        index.append({"image_id": image_id, "mask_path": mask.name, "sha256": _sha(mask)})
        reviews.append(
            {
                "image_id": image_id,
                "patient_id": patient,
                "image_sha256": _sha(image),
                "mask_sha256": _sha(mask),
                "color_doppler_confirmed": True,
                "alignment_reviewed": True,
                "contour_leakage_excluded": True,
            }
        )
    if mutate_manifest:
        mutate_manifest(manifest_rows)
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text("\n".join(json.dumps(row) for row in manifest_rows), encoding="utf-8")
    mask_index = {"schema_version": 1, "records": index}
    if mutate_index:
        mutate_index(mask_index)
    _json(tmp_path / "masks.json", mask_index)
    review = {
        "schema_version": 1,
        "task": "color_doppler_binary_lesion",
        "anatomy": "breast",
        "source": "BUS-UCLM",
        "approval_reference": "Synthetic software declaration, not investigator approval",
        "patient_grouping_reference": "Invented independent software fixture groups",
        "dataset_version_reference": "Synthetic-v1 is not a medical dataset release",
        "license_reference": "Generated test bytes only",
        "manifest_sha256": _sha(manifest_path),
        "mask_index_sha256": _sha(tmp_path / "masks.json"),
        "records": reviews,
    }
    if mutate_review:
        mutate_review(review)
    _json(tmp_path / "review.json", review)
    (tmp_path / "protocol.txt").write_text(
        "Synthetic software fixture protocol only", encoding="utf-8"
    )
    (tmp_path / "encoder.dat").write_bytes(b"Not a pretrained model; metadata tests never load it")

    def file(name):
        return {"path": name, "sha256": _sha(tmp_path / name)}

    config = BaselineConfig.model_validate(
        {
            "schema_version": 1,
            "stage": "tinyusfm_segmentation_baseline",
            "output_root": "runs/synthetic-test",
            "model": {"variant": "frozen", "lora_rank": 4, "lora_scale": 4.0},
            "encoder": {
                "artifact": file("encoder.dat"),
                "source_repository": "https://github.com/MacDunno/TinyUSFM",
                "source_commit": "f3096e97da3814011c5f59176b5cc19b5477ac64",
                "license_status": "verified",
                "license_reference": "Synthetic metadata declaration only",
            },
            "data": {
                "anatomy": "breast",
                "source": "BUS-UCLM",
                "manifest": file("manifest.jsonl"),
                "mask_index": file("masks.json"),
                "cohort_review": file("review.json"),
                "image_root": "images",
                "mask_root": "masks",
                "train_partitions": ["L_seed"],
                "validation_partition": "V_stop",
                "assessment_partition": "T",
                "decoder": "binary_0_1",
                "augmentation": "none",
            },
            "protocol": {
                "status": "approved",
                "document": file("protocol.txt"),
                "task": "color_doppler_binary_lesion",
                "reference_reproduction": False,
                "holdout_locked": False,
                "metric_grid": "resized_224",
            },
            "training": {
                "seed": 42,
                "deterministic": True,
                "device": "cpu",
                "cpu_threads": 1,
                "epochs": 1,
                "batch_size": 1,
                "learning_rate": 0.001,
                "weight_decay": 0.0,
                "lambda_ce": 1.0,
                "dice_epsilon": 0.000001,
                "probability_threshold": 0.5,
                "optimizer": "adamw",
                "precision": "float32",
                "sampling": "uniform_images",
                "stopping": "fixed_epochs",
            },
        }
    )
    return config, config.require_research_evidence(tmp_path)


def test_binds_exact_cohort_without_mask_pixels_or_label_reveals(tmp_path):
    config, evidence = _fixture(tmp_path)
    manifest, labels, mask_hashes, provenance = load_reviewed_cohort(config, tmp_path, evidence)
    assert len(manifest.records) == 3
    assert len(mask_hashes) == 3
    assert labels.accesses == labels.reveals == ()
    assert provenance["patients"] == 3
    assert provenance["patient_counts_by_partition"] == {"L_seed": 1, "T": 1, "V_stop": 1}
    assert provenance["declarations_are_independent_verification"] is False


@pytest.mark.parametrize(
    "change",
    [
        lambda review: review["records"][0].update(patient_id="another synthetic group"),
        lambda review: review["records"][0].update(image_sha256="a" * 64),
        lambda review: review["records"][0].update(mask_sha256="b" * 64),
        lambda review: review["records"][0].update(color_doppler_confirmed=False),
        lambda review: review["records"][0].update(alignment_reviewed=1),
        lambda review: review["records"][0].update(contour_leakage_excluded=False),
        lambda review: review.update(approval_reference=" "),
        lambda review: review.pop("approval_reference"),
        lambda review: review.pop("dataset_version_reference"),
        lambda review: review.update(anatomy="ovary"),
        lambda review: review.update(source="MMOTU-2D"),
        lambda review: review.update(manifest_sha256="a" * 64),
        lambda review: review.update(extra="unreviewed option"),
        lambda review: review["records"].append(copy.deepcopy(review["records"][0])),
        lambda review: review["records"].pop(),
    ],
)
def test_review_identity_decisions_and_source_evidence_fail_closed(tmp_path, change):
    config, evidence = _fixture(tmp_path, mutate_review=change)
    with pytest.raises(ResearchIntegrityError):
        load_reviewed_cohort(config, tmp_path, evidence)


@pytest.mark.parametrize(
    "change",
    [
        lambda rows: rows[0].update(modality="B-mode"),
        lambda rows: rows[1].update(source="MMOTU-2D"),
        lambda rows: rows[1].update(partition="D_dev"),
        lambda rows: rows[0].update(partition="T"),
        lambda rows: rows[1].update(patient_id=rows[0]["patient_id"]),
    ],
)
def test_modality_empty_roles_and_patient_overlap_are_rejected(tmp_path, change):
    config, evidence = _fixture(tmp_path, mutate_manifest=change)
    with pytest.raises(ResearchIntegrityError):
        load_reviewed_cohort(config, tmp_path, evidence)


@pytest.mark.parametrize(
    "change",
    [
        lambda index: index["records"][0].update(mask_path="../protocol.txt"),
        lambda index: index["records"][0].update(mask_path="absent.png"),
        lambda index: index["records"].append(copy.deepcopy(index["records"][0])),
        lambda index: index["records"].pop(),
    ],
)
def test_mask_index_duplicate_missing_and_unsafe_bindings_are_rejected(tmp_path, change):
    config, evidence = _fixture(tmp_path, mutate_index=change)
    with pytest.raises(ResearchIntegrityError):
        load_reviewed_cohort(config, tmp_path, evidence)


def test_manifest_and_review_file_changes_after_evidence_check_fail(tmp_path):
    config, evidence = _fixture(tmp_path)
    (tmp_path / "review.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ResearchIntegrityError):
        load_reviewed_cohort(config, tmp_path, evidence)


def test_evidence_from_different_configuration_is_rejected(tmp_path):
    config, evidence = _fixture(tmp_path)
    evidence["sha256"]["manifest"] = "0" * 64
    with pytest.raises(ResearchIntegrityError):
        load_reviewed_cohort(config, tmp_path, evidence)
