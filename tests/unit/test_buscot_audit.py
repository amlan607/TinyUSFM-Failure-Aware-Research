"""Synthetic fixtures only: these tests establish software behavior, never clinical results."""

import io
import json
import zipfile
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from tinyusfm_research.data.buscot_archive import (
    MEMBER_ROOT,
    PublicRanges,
    candidate_members,
    decode_member,
    member_info,
    safe_member,
    write_once,
)
from tinyusfm_research.data.buscot_audit import (
    apply_visual_triage,
    conditional_split,
    duplicate_audit,
    find_masks,
    inspect_image,
    inspect_mask,
    original_test_patients,
    read_json,
    run_audit,
    validate_candidate,
)


@pytest.fixture
def synthetic_release(tmp_path):
    directory = tmp_path / "data/raw/synthetic_source"
    metadata = directory / "metadata"
    metadata.mkdir(parents=True)
    expert, index = {}, {}

    def add(image_id="000001", *, patient="synthetic-person-1", different_crop=False):
        rng = np.random.default_rng(int(image_id))
        raw = rng.integers(0, 256, (24, 32, 3), dtype=np.uint8)
        cropped = raw[2:-2, 2:-2].copy() if different_crop else raw.copy()
        mask = np.zeros(cropped.shape[:2], dtype=np.uint8)
        mask[5:12, 8:16] = 1
        for suffix, pixels in (("raw", raw), ("cropped", cropped), ("0", mask)):
            name = MEMBER_ROOT + f"{image_id}/{image_id}@{suffix}.png"
            path = directory / "assets" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels).save(path)
            payload = path.read_bytes()
            index[name] = {"name": name, "size": len(payload), "crc32": zlib.crc32(payload)}
        expert[image_id] = {
            "patient_id": patient,
            "dataset": "SYNTHETIC_SOFTWARE_FIXTURE",
            "modality": "Doppler",
            "source_information": {"license": "synthetic fixture, no research data"},
            "image_file": {
                "raw_image": f"{image_id}/{image_id}@raw.png",
                "cropped_image": f"{image_id}/{image_id}@cropped.png",
            },
        }
        return expert[image_id]

    def refresh(member):
        payload = (directory / "assets" / member).read_bytes()
        index[member] = {"name": member, "size": len(payload), "crc32": zlib.crc32(payload)}

    return SimpleNamespace(
        root=tmp_path,
        directory=directory,
        metadata=metadata,
        expert=expert,
        index=index,
        add=add,
        refresh=refresh,
    )


@pytest.mark.parametrize("name", ["../mask.png", "/root/mask.png", "C:/mask.png", "x\\mask.png"])
def test_archive_paths_cannot_escape(name):
    with pytest.raises(ValueError, match="Unsafe"):
        safe_member(name)


def test_archive_crc_and_local_filename_are_verified():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("BUSCoT/example.png", b"synthetic bytes")
        info = member_info(archive.getinfo("BUSCoT/example.png"))
    block = buffer.getvalue()
    assert decode_member(block, info) == b"synthetic bytes"
    changed = bytearray(block)
    changed[30 + len(info["name"])] ^= 1
    with pytest.raises(ValueError, match="CRC"):
        decode_member(bytes(changed), info)
    with pytest.raises(ValueError, match="filenames differ"):
        decode_member(block, {**info, "name": "BUSCoT/different.png"})
    with pytest.raises(ValueError, match="header"):
        decode_member(block[:12], info)


def test_range_reader_refuses_bulk_response_and_wrong_content_range(monkeypatch):
    class Response(io.BytesIO):
        status = 200
        headers = {"Content-Range": "bytes 0-3/8"}

    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: Response(b"abcd"))
    with pytest.raises(ValueError, match="bulk fallback refused"):
        PublicRanges("https://example.org/synthetic.zip", 8).fetch(0, 4)
    Response.status = 206
    Response.headers = {"Content-Range": "bytes 1-4/8"}
    with pytest.raises(ValueError, match="exact HTTP range"):
        PublicRanges("https://example.org/synthetic.zip", 8).fetch(0, 4)
    Response.headers = {"Content-Range": "bytes 0-3/8"}
    assert PublicRanges("https://example.org/synthetic.zip", 8).fetch(0, 4) == b"abcd"
    with pytest.raises(ValueError, match="budget"):
        PublicRanges("https://example.org/synthetic.zip", 8, max_bytes=3).fetch(0, 4)


def test_existing_artifacts_and_duplicate_json_keys_fail_closed(tmp_path):
    path = tmp_path / "record.json"
    write_once(path, b'{"a":1}')
    write_once(path, b'{"a":1}')
    with pytest.raises(ValueError, match="overwrite refused"):
        write_once(path, b'{"a":2}')
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"patient_id":"one","patient_id":"two"}')
    with pytest.raises(ValueError, match="Duplicate"):
        read_json(duplicate)


def test_pair_mapping_does_not_confuse_lesion_images_or_visualizations_with_masks(
    synthetic_release,
):
    release = synthetic_release
    release.add()
    prefix = MEMBER_ROOT + "000001/000001@"
    release.index[prefix + "0_VISBOXMASK.png"] = {}
    release.index["BUSCoT/BUS-Lesion/trainval/000001@0.png"] = {}
    masks = find_masks("000001", release.index)
    assert masks == [prefix + "0.png"]
    selected, counts = candidate_members(release.expert, release.index)
    assert prefix + "0.png" in selected and prefix + "0_VISBOXMASK.png" not in selected
    assert counts == {"Doppler": 1}
    del release.index[prefix + "0.png"]
    row = validate_candidate(
        "000001", release.expert["000001"], release.directory, release.index, set()
    )
    assert not row["structural_valid"]
    assert "no_released_instance_mask_files" in row["structural_errors"]


def test_rgb_and_native_mask_are_preserved_without_automatic_eligibility(synthetic_release):
    r = synthetic_release
    source = r.add()
    row = validate_candidate("000001", source, r.directory, r.index, set())
    assert row["structural_valid"] and row["raw_native_grid_compatible"]
    assert row["masks"][0]["stored_classes"] == [0, 1]
    assert row["union_foreground_pixels"] == 56
    assert row["examination_id"] is None
    assert row["verified_modality"] is None and not row["research_eligible"]
    assert row["eligibility_status"] == "needs_review"
    _, original = inspect_image(Path(row["raw_image_path"]))
    _, paired = inspect_image(Path(row["image_path"]))
    assert np.array_equal(original, paired) and original.shape[-1] == 3


@pytest.mark.parametrize(
    "kind", ["dimensions", "classes", "local_tamper", "wrong_reference", "patient"]
)
def test_invalid_pairs_and_identity_are_rejected_without_repairs(synthetic_release, kind):
    r = synthetic_release
    source = r.add()
    member = MEMBER_ROOT + "000001/000001@0.png"
    path = r.directory / "assets" / member
    if kind in {"dimensions", "classes"}:
        pixels = np.ones((8, 8) if kind == "dimensions" else (24, 32), dtype=np.uint8)
        if kind == "classes":
            pixels *= 255
        Image.fromarray(pixels).save(path)
        r.refresh(member)
    elif kind == "local_tamper":
        path.write_bytes(path.read_bytes() + b"unexpected bytes")
    elif kind == "wrong_reference":
        source["image_file"]["cropped_image"] = "000002/000002@cropped.png"
    else:
        source["patient_id"] = None
    row = validate_candidate("000001", source, r.directory, r.index, set())
    assert not row["structural_valid"] and not row["research_eligible"]
    assert row["eligibility_status"] == "excluded_structural"
    assert row["structural_errors"]


def test_crop_alignment_is_not_reconstructed_or_assumed(synthetic_release):
    r = synthetic_release
    source = r.add(different_crop=True)
    row = validate_candidate("000001", source, r.directory, r.index, set())
    assert row["structural_valid"]
    assert not row["raw_native_grid_compatible"] and not row["anatomical_alignment_verified"]
    assert conditional_split([row])["potential_images"] == 0
    assert any("crop_differs" in flag for flag in row["review_flags"])


def test_mask_parser_rejects_empty_dimension_and_undeclared_palette(tmp_path):
    path = tmp_path / "mask.png"
    Image.fromarray(np.zeros((9, 7), dtype=np.uint8)).save(path)
    info, mask = inspect_mask(path, (9, 7))
    assert info["foreground_pixels"] == 0 and not mask.any()
    with pytest.raises(ValueError, match="dimensions"):
        inspect_mask(path, (7, 9))
    Image.new("RGB", (7, 9)).save(path)
    with pytest.raises(ValueError, match="encoding"):
        inspect_mask(path, (9, 7))


def planning_row(patient, image, *, test=False, n_masks=1):
    return {
        "patient_id": patient,
        "image_id": image,
        "structural_valid": True,
        "raw_native_grid_compatible": True,
        "union_foreground_pixels": 5,
        "original_test_patient_reserved": test,
        "mask_paths": ["synthetic"] * n_masks,
        "review_flags": [],
        "structural_errors": [],
    }


def test_exact_duplicates_with_cross_patient_or_label_conflicts_are_quarantined():
    rows = [planning_row("p1", "i1"), planning_row("p2", "i2")]
    for i, row in enumerate(rows):
        row["image_inspection"] = {"pixel_sha256": "same pixels", "dhash_256": "0"}
        row["union_pixel_sha256"] = str(i)
    report = duplicate_audit(rows)
    assert report["exact_pixel_groups"][0]["cross_patient"]
    assert report["exact_pixel_groups"][0]["conflicting_union_annotations"]
    assert conditional_split(rows)["potential_patient_id_values"] == 0
    assert [r["patient_id"] for r in rows] == ["p1", "p2"]
    another_view = planning_row("p1", "different frame")
    rows.append(another_view)
    duplicate_audit(rows)
    assert another_view["patient_linkage_quarantined"]
    assert conditional_split(rows)["potential_images"] == 0


def test_perceptual_similarity_requires_review_without_inventing_linkage():
    rows = [planning_row("p1", "i1"), planning_row("p2", "i2")]
    for i, row in enumerate(rows):
        row["image_inspection"] = {"pixel_sha256": str(i), "dhash_256": str(i)}
    report = duplicate_audit(rows)
    assert report["near_cross_id_candidates"][0]["patient_linkage_established"] is False
    assert conditional_split(rows)["potential_images"] == 0


def test_identical_raw_figures_quarantine_all_patient_views_even_when_crops_differ():
    rows = [planning_row("p1", "i1"), planning_row("p2", "i2"), planning_row("p1", "i3")]
    rows[0]["raw_inspection"] = {"pixel_sha256": "identical original figure"}
    rows[1]["raw_inspection"] = {"pixel_sha256": "identical original figure"}
    rows[0]["image_inspection"] = {"pixel_sha256": "different crop 1", "dhash_256": "0"}
    rows[1]["image_inspection"] = {"pixel_sha256": "different crop 2", "dhash_256": "f" * 64}
    report = duplicate_audit(rows)
    assert not report["exact_pixel_groups"]
    assert report["exact_raw_pixel_groups"][0]["cross_patient"]
    assert all(row["patient_linkage_quarantined"] for row in rows)
    assert conditional_split(rows)["potential_images"] == 0


def test_empty_released_mask_is_not_inferred_to_be_a_normal_training_example(synthetic_release):
    r = synthetic_release
    source = r.add()
    member = MEMBER_ROOT + "000001/000001@0.png"
    Image.fromarray(np.zeros((24, 32), dtype=np.uint8)).save(r.directory / "assets" / member)
    r.refresh(member)
    row = validate_candidate("000001", source, r.directory, r.index, set())
    assert row["structural_valid"] and row["union_foreground_pixels"] == 0
    assert conditional_split([row])["potential_images"] == 0
    assert "empty_mask_semantics_unresolved_not_missing_mask_inferred_normal" in row["review_flags"]


def test_visual_review_is_hash_bound_cannot_approve_or_inspect_reserved_test(synthetic_release):
    r = synthetic_release
    source = r.add()
    row = validate_candidate("000001", source, r.directory, r.index, set())
    review = r.metadata / "visual.json"
    observation = {
        "image_id": "000001",
        "image_sha256": row["image_sha256"],
        "exclusion_reasons": ["visible_target_arrow"],
    }
    review.write_text(
        json.dumps(
            {
                "reviewer_type": "AI_assisted_visual_triage_not_clinical_adjudication",
                "cases": [observation],
            }
        )
    )
    apply_visual_triage([row], review)
    assert not row["research_eligible"] and conditional_split([row])["potential_images"] == 0
    row["original_test_patient_reserved"] = True
    with pytest.raises(ValueError, match="Held-out"):
        apply_visual_triage([row], review)
    row["original_test_patient_reserved"] = False
    row["image_sha256"] = "different artifact"
    with pytest.raises(ValueError, match="checksum"):
        apply_visual_triage([row], review)


def test_original_test_identity_is_reserved_across_all_modalities():
    expert = {
        "000001": {"patient_id": "released-patient"},
        "000002": {"patient_id": "released-patient"},
    }
    lesions = {"other-mode-lesion": {"split": "test", "image_path": "test/000001@0.png"}}
    assert original_test_patients(expert, lesions) == {"released-patient"}
    with pytest.raises(ValueError, match="cannot be bound"):
        original_test_patients({}, lesions)


def test_patient_plan_is_order_invariant_keeps_reserved_test_and_counts_patient_cost():
    rows = [planning_row(f"p{i}", f"i{i}", test=i >= 20) for i in range(23)]
    rows.append(planning_row("p20", "extra-test-view"))
    plan = conditional_split(rows)
    assert plan == conditional_split(list(reversed(rows)))
    assert plan["assignments"]["p20"] == "T"
    assert plan["role_image_counts"]["T"] == 4
    assert plan["role_patient_counts"] == {
        "D_dev": 4,
        "V_stop": 2,
        "V_cal": 2,
        "L_seed": 2,
        "U0": 10,
        "T": 3,
    }
    assert [b["queried_patients"] for b in plan["budgets"]] == [1, 1, 2]
    # Add another unique patient, then all costs of that patient's repeated frames.
    rows.append(planning_row("new-patient", "new-image"))
    expanded = conditional_split(rows)
    assert expanded["pool_denominator"] == 11
    assert [b["queried_patients"] for b in expanded["budgets"]] == [1, 2, 3]
    pool_patient = next(p for p, role in expanded["assignments"].items() if role == "U0")
    rows.extend(
        [planning_row(pool_patient, "extra1"), planning_row(pool_patient, "extra2", n_masks=3)]
    )
    costs = conditional_split(rows)["budgets"][0]
    assert costs["binary_image_annotation_units_min_max"] == [1, 3]
    assert costs["released_instance_masks_min_max"] == [1, 5]


@pytest.mark.integration
def test_offline_audit_writes_separate_manifests_without_research_approval(synthetic_release):
    r = synthetic_release
    r.add()
    r.add("000002", patient="synthetic-person-2", different_crop=True)
    for name, value in (
        ("BUS-Expert_dataset.json", r.expert),
        ("lesion_dataset.json", {}),
        ("archive_index.json", r.index),
    ):
        (r.metadata / name).write_text(json.dumps(value), encoding="utf-8")
    output = Path("reports/synthetic-audit")
    report = run_audit(r.root, r.directory, output)
    assert report["candidate_images"] == 2 and report["clinical_research_eligible_images"] == 0
    manifests = [
        json.loads(line)
        for line in (r.root / output / "image_manifest.jsonl").read_text().splitlines()
    ]
    assert len(manifests) == 2 and all(row["audit_only"] for row in manifests)
    assert all(not row["research_eligible"] for row in manifests)
    assert (r.root / output / "representative_01.png").exists()
    assert (r.root / output / "patient_manifest.jsonl").exists()
    with pytest.raises(FileExistsError):
        run_audit(r.root, r.directory, output)
