"""Offline BUS-CoT source-pair QC and conditional patient planning, never training.

The audit manifest contains annotation information and is NOT a selector manifest.
Automatic file/shape/color checks never certify anatomy, acquisition mode or licensing.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .buscot_archive import DOI, MEMBER_ROOT, json_once, safe_member, sha256


def read_json(path: Path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate source JSON key")
            result[key] = value
        return result

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def original_test_patients(expert: dict, lesion_metadata: dict) -> set[str]:
    """Reserve every view of a patient linked to any original test lesion."""
    reserved = set()
    for record in lesion_metadata.values():
        if record.get("split") != "test":
            continue
        image_id = Path(record["image_path"]).name.split("@")[0]
        if image_id not in expert or not expert[image_id].get("patient_id"):
            raise ValueError("Original test record cannot be bound to a released patient ID")
        reserved.add(expert[image_id]["patient_id"])
    return reserved


def pixel_identity(array: np.ndarray) -> str:
    description = json.dumps(
        {"shape": list(array.shape), "dtype": str(array.dtype)}, sort_keys=True
    )
    return hashlib.sha256(description.encode() + b"\0" + array.tobytes()).hexdigest()


def inspect_image(path: Path) -> tuple[dict, np.ndarray]:
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        image.load()
        if image.mode != "RGB":
            raise ValueError(f"Source image mode {image.mode} is not RGB")
        array = np.array(image, copy=True)
    rgb = array.astype(np.int16)
    red = (rgb[..., 0] - rgb[..., 1] > 40) & (rgb[..., 0] - rgb[..., 2] > 30)
    blue = (rgb[..., 2] - rgb[..., 1] > 30) & (rgb[..., 2] - rgb[..., 0] > 30)
    gray = Image.fromarray(array).convert("L").resize((17, 16), Image.Resampling.BILINEAR)
    bits = np.array(gray)[:, 1:] > np.array(gray)[:, :-1]
    info = {
        "path": str(path),
        "sha256": sha256(path),
        "pixel_sha256": pixel_identity(array),
        "width": array.shape[1],
        "height": array.shape[0],
        "mode": "RGB",
        "red_chroma_pixels_whole_image": int(red.sum()),
        "blue_chroma_pixels_whole_image": int(blue.sum()),
        "color_screen_is_modality_confirmation": False,
        "dhash_256": np.packbits(bits).tobytes().hex(),
    }
    return info, array


def verify_source_member(path: Path, member: str, index: dict) -> None:
    """Recheck local bytes against the official central directory, even after acquisition."""
    expected = index[member]
    payload = path.read_bytes()
    if len(payload) != expected["size"] or zlib.crc32(payload) != expected["crc32"]:
        raise ValueError("Local bytes fail official ZIP member size/CRC verification")


def inspect_mask(path: Path, expected_hw: tuple[int, int]) -> tuple[dict, np.ndarray]:
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        image.load()
        if image.mode not in {"L", "1"}:
            raise ValueError("Mask encoding is not declared source 0/1 grayscale")
        mask = np.array(image, copy=True)
    values = np.unique(mask)
    if mask.ndim != 2 or tuple(mask.shape) != tuple(expected_hw):
        raise ValueError("Mask/cropped-image native dimensions differ")
    if not np.isin(values, (0, 1)).all():
        raise ValueError("Mask contains undeclared classes; do not silently rescale labels")
    ys, xs = np.where(mask != 0)
    record = {
        "path": str(path),
        "sha256": sha256(path),
        "stored_classes": values.astype(int).tolist(),
        "shape_hw": list(mask.shape),
        "foreground_pixels": len(xs),
        "bbox_xyxy_exclusive": None
        if not len(xs)
        else [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)],
    }
    return record, mask.astype(bool)


def find_masks(image_id: str, index: dict) -> list[str]:
    prefix = MEMBER_ROOT + image_id + "/" + image_id + "@"
    matches = [
        name
        for name in index
        if name.startswith(prefix) and re.fullmatch(r"\d+\.png", name[len(prefix) :])
    ]
    return sorted(matches, key=lambda name: int(name[len(prefix) : -4]))


def validate_candidate(image_id, source, directory: Path, index: dict, reserved: set) -> dict:
    """Read actual pairs without assuming that dimensions prove anatomical alignment."""
    patient = source.get("patient_id")
    record = {
        "schema_version": 1,
        "audit_only": True,
        "research_eligible": False,
        "patient_id": patient,
        "examination_id": None,
        "split_group_id": patient,
        "grouping_provenance": "author-released patient_id; clinical linkage not independently authenticated",
        "image_id": image_id,
        "source_modality": source.get("modality"),
        "verified_modality": None,
        "segmentation_target": "binary_lesion_not_blood_flow",
        "anatomy_verified": False,
        "anatomical_alignment_verified": False,
        "marks_policy_passed": False,
        "dataset_source": "BUS-CoT",
        "source_doi": DOI,
        "source_dataset": source.get("dataset"),
        "device_type": source.get("device_type") or None,
        "source_information": source.get("source_information"),
        "declared_release_license": "CC-BY-4.0",
        "source_specific_permission_verified": False,
        "annotation_provenance": "author states MedSAM2-generated, radiologist-reviewed/adjusted masks",
        "original_test_patient_reserved": patient in reserved,
        "eligibility_status": "needs_review",
        "exclusion_reasons": [],
        "structural_errors": [],
        "review_flags": [
            "mode_anatomy_alignment_and_marks_review_required",
            "source_terms_and_group_linkage_review_required",
        ],
        "image_path": None,
        "raw_image_path": None,
        "mask_paths": [],
        "image_sha256": None,
        "raw_image_sha256": None,
        "mask_sha256": [],
        "raw_equals_cropped_pixels": False,
        "raw_native_grid_compatible": False,
        "masks": [],
        "structural_valid": False,
    }
    if (
        not isinstance(patient, str)
        or not patient.strip()
        or patient.strip().lower() in {"unknown", "none", "n/a", "nan", "-1"}
    ):
        record["structural_errors"].append("missing_or_placeholder_patient_id")
    arrays = {}
    for key, label in (("raw_image", "raw"), ("cropped_image", "image")):
        try:
            relative = source.get("image_file", {}).get(key)
            if not isinstance(relative, str) or not relative:
                raise ValueError("Missing source image reference")
            relative_path = safe_member(relative)
            if relative_path.parts[0] != image_id or not relative_path.name.startswith(
                image_id + "@"
            ):
                raise ValueError("Source reference points to a different image identifier")
            member = MEMBER_ROOT + relative_path.as_posix()
            if member not in index:
                raise ValueError("Referenced source image absent from archive index")
            path = directory / "assets" / safe_member(member)
            verify_source_member(path, member, index)
            info, array = inspect_image(path)
            record["raw_image_path" if label == "raw" else "image_path"] = str(path)
            record["raw_image_sha256" if label == "raw" else "image_sha256"] = info["sha256"]
            record[label + "_inspection"] = info
            arrays[label] = array
        except (ValueError, OSError) as exc:
            record["structural_errors"].append(f"{label}: {exc}")
    masks = find_masks(image_id, index)
    if not masks:
        record["structural_errors"].append("no_released_instance_mask_files")
    union = None
    if "image" in arrays:
        union = np.zeros(arrays["image"].shape[:2], dtype=bool)
        for member in masks:
            try:
                path = directory / "assets" / safe_member(member)
                verify_source_member(path, member, index)
                info, mask = inspect_mask(path, union.shape)
                record["mask_paths"].append(str(path))
                record["mask_sha256"].append(info["sha256"])
                record["masks"].append(info)
                union |= mask
            except (ValueError, OSError) as exc:
                record["structural_errors"].append(f"mask {safe_member(member).name}: {exc}")
        record["union_foreground_pixels"] = int(union.sum())
        record["union_foreground_fraction"] = float(union.mean())
        record["union_pixel_sha256"] = pixel_identity(union)
        record["number_of_released_instance_masks"] = len(masks)
        if not union.any():
            record["review_flags"].append(
                "empty_mask_semantics_unresolved_not_missing_mask_inferred_normal"
            )
        if union.all():
            record["review_flags"].append("entire_image_foreground_requires_review")
    if {"raw", "image"}.issubset(arrays):
        equal = np.array_equal(arrays["raw"], arrays["image"])
        record["raw_equals_cropped_pixels"] = bool(equal)
        record["raw_native_grid_compatible"] = bool(equal)
        if not equal:
            record["review_flags"].append(
                "provided_crop_differs_from_raw_target_guidance_or_transform_unresolved"
            )
        if not (
            record["image_inspection"]["red_chroma_pixels_whole_image"]
            or record["image_inspection"]["blue_chroma_pixels_whole_image"]
        ):
            record["review_flags"].append("no_red_blue_chroma_evidence_requires_mode_review")
    record["structural_valid"] = not record["structural_errors"]
    if record["structural_errors"]:
        record["eligibility_status"] = "excluded_structural"
    record["exclusion_reasons"] = record["structural_errors"] + record["review_flags"]
    return record


def duplicate_audit(records: list[dict]) -> dict:
    """Exact pixel identity is evidence; perceptual closeness is only a review candidate."""
    by_pixels = defaultdict(list)
    for record in records:
        if record.get("image_inspection"):
            by_pixels[record["image_inspection"]["pixel_sha256"]].append(record)
    groups = []
    for digest, group in by_pixels.items():
        if len(group) < 2:
            continue
        cross_patient = len({r["patient_id"] for r in group}) > 1
        conflicting_masks = len({r.get("union_pixel_sha256") for r in group}) > 1
        groups.append(
            {
                "pixel_sha256": digest,
                "image_ids": sorted(r["image_id"] for r in group),
                "patient_ids": sorted({r["patient_id"] for r in group}, key=str),
                "cross_patient": cross_patient,
                "conflicting_union_annotations": conflicting_masks,
            }
        )
        for record in group:
            record["exact_duplicate_image_ids"] = sorted(
                r["image_id"] for r in group if r is not record
            )
            record["duplicate_group_canonical_image"] = min(r["image_id"] for r in group)
            record["duplicate_patient_conflict"] = cross_patient
            record["duplicate_annotation_conflict"] = conflicting_masks
            record["review_flags"].append(
                "exact_duplicate_patient_or_annotation_conflict"
                if cross_patient or conflicting_masks
                else "repeated_same_patient_frame"
            )
    by_raw = defaultdict(list)
    for record in records:
        if record.get("raw_inspection"):
            by_raw[record["raw_inspection"]["pixel_sha256"]].append(record)
    raw_groups = []
    for digest, group in by_raw.items():
        if len(group) < 2:
            continue
        cross_patient = len({r["patient_id"] for r in group}) > 1
        raw_groups.append(
            {
                "pixel_sha256": digest,
                "image_ids": sorted(r["image_id"] for r in group),
                "patient_ids": sorted({r["patient_id"] for r in group}, key=str),
                "cross_patient": cross_patient,
            }
        )
        if cross_patient:
            for record in group:
                record["raw_duplicate_patient_conflict"] = True
                record["review_flags"].append("exact_raw_frame_shared_across_patient_ids")
    near = []
    usable = [r for r in records if "image_inspection" in r]
    for i, left in enumerate(usable):
        for right in usable[i + 1 :]:
            if (
                left["patient_id"] == right["patient_id"]
                or left["image_inspection"]["pixel_sha256"]
                == right["image_inspection"]["pixel_sha256"]
            ):
                continue
            distance = (
                int(left["image_inspection"]["dhash_256"], 16)
                ^ int(right["image_inspection"]["dhash_256"], 16)
            ).bit_count()
            if distance <= 4:
                near.append(
                    {
                        "image_ids": [left["image_id"], right["image_id"]],
                        "dhash_hamming_distance": distance,
                        "patient_linkage_established": False,
                    }
                )
                for record in (left, right):
                    record["near_duplicate_linkage_review_required"] = True
                    if (
                        "perceptual_similarity_requires_linkage_review"
                        not in record["review_flags"]
                    ):
                        record["review_flags"].append(
                            "perceptual_similarity_requires_linkage_review"
                        )
    quarantined_patients = {
        record["patient_id"]
        for record in records
        if record.get("duplicate_patient_conflict")
        or record.get("raw_duplicate_patient_conflict")
        or record.get("duplicate_annotation_conflict")
        or record.get("near_duplicate_linkage_review_required")
    }
    for record in records:
        record["patient_linkage_quarantined"] = record["patient_id"] in quarantined_patients
        if record["patient_linkage_quarantined"]:
            record["review_flags"].append(
                "all_views_of_flagged_patient_quarantined_pending_linkage"
            )
        record["exclusion_reasons"] = sorted(
            set(record["structural_errors"] + record["review_flags"])
        )
    return {
        "exact_pixel_groups": groups,
        "exact_raw_pixel_groups": raw_groups,
        "near_cross_id_candidates": near,
        "near_threshold": 4,
        "quarantined_patient_id_values": sorted(quarantined_patients, key=str),
        "patient_ids_merged_or_invented": False,
    }


def conditional_split(records: list[dict], *, seed: int = 42) -> dict:
    """Proposed ID allocation only, independently of pathology, mask area or model output."""
    valid = [
        r
        for r in records
        if r["structural_valid"]
        and r["raw_native_grid_compatible"]
        and r.get("union_foreground_pixels", 0) > 0
        and not r.get("duplicate_patient_conflict")
        and not r.get("duplicate_annotation_conflict")
        and not r.get("near_duplicate_linkage_review_required")
        and not r.get("patient_linkage_quarantined")
        and not r.get("visual_exclusion_reasons")
        and "no_red_blue_chroma_evidence_requires_mode_review" not in r.get("review_flags", [])
        and r.get("duplicate_group_canonical_image", r["image_id"]) == r["image_id"]
    ]
    by_patient = defaultdict(list)
    for record in valid:
        by_patient[record["patient_id"]].append(record)
    reserved = {r["patient_id"] for r in records if r["original_test_patient_reserved"]}
    test = sorted(set(by_patient) & reserved)
    available = sorted(
        set(by_patient) - reserved,
        key=lambda p: hashlib.sha256(f"{seed}\0{p}".encode()).hexdigest(),
    )
    n = len(available)
    counts = {
        "D_dev": n * 20 // 100,
        "V_stop": n * 10 // 100,
        "V_cal": n * 10 // 100,
        "L_seed": n * 10 // 100,
    }
    counts["U0"] = n - sum(counts.values())
    counts["T"] = len(test)
    assignments = {patient: "T" for patient in test}
    offset = 0
    for role in ("D_dev", "V_stop", "V_cal", "L_seed", "U0"):
        for patient in available[offset : offset + counts[role]]:
            assignments[patient] = role
        offset += counts[role]
    assert offset == n and not any(assignments[p] != "T" for p in set(assignments) & reserved)
    pool = [p for p, role in assignments.items() if role == "U0"]
    budgets = []
    for percentage in (5, 10, 20):
        count = (percentage * len(pool) + 99) // 100
        image_costs = sorted(len(by_patient[p]) for p in pool)
        instance_costs = sorted(sum(len(r["mask_paths"]) for r in by_patient[p]) for p in pool)
        budgets.append(
            {
                "percentage": percentage,
                "queried_patients": count,
                "binary_image_annotation_units_min_max": [
                    sum(image_costs[:count]),
                    sum(image_costs[-count:]) if count else 0,
                ],
                "released_instance_masks_min_max": [
                    sum(instance_costs[:count]),
                    sum(instance_costs[-count:]) if count else 0,
                ],
            }
        )
    return {
        "status": "PROPOSED_CONDITIONAL_NOT_RESEARCH_APPROVAL",
        "seed": seed,
        "denominator": "number of distinct patient_id values in the proposed initial U0 pool",
        "rounding_rule": "ceil(percent * |U0| / 100); cumulative new patients, all retained images per queried patient",
        "input_population": "structurally valid, raw-identical paired images with chroma evidence, no recorded visual exclusions and no views of linkage-quarantined patients; mode/anatomy/marks/permissions still unverified",
        "potential_images": len(valid),
        "potential_patient_id_values": len(by_patient),
        "role_patient_counts": counts,
        "role_image_counts": dict(Counter(assignments[r["patient_id"]] for r in valid)),
        "assignments": assignments,
        "pool_denominator": len(pool),
        "budgets": budgets,
        "nonempty_roles": all(counts[role] > 0 for role in counts),
        "budget_levels_distinct": len({b["queried_patients"] for b in budgets}) == 3,
        "all_other_views_follow_patient_assignment": True,
        "extra_development_and_calibration_labels_are_not_free": True,
        "clinical_patient_independence_authenticated": False,
    }


def make_panels(records: list[dict], output: Path, *, per_source=5) -> list[str]:
    selected = []
    sources = sorted({r["source_dataset"] for r in records})
    for source in sources:
        eligible = [
            r
            for r in records
            if r["source_dataset"] == source
            and r["structural_valid"]
            and not r["original_test_patient_reserved"]
        ]
        seen = set()
        for record in sorted(eligible, key=lambda r: r["image_id"]):
            if record["patient_id"] not in seen:
                selected.append(record)
                seen.add(record["patient_id"])
                if len(seen) == per_source:
                    break
    for start in range(0, len(selected), 4):
        canvas = Image.new("RGB", (1280, 1820), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (5, 4),
            "COHORT QC ONLY / LEFT ORIGINAL RGB / RIGHT MASK EDGE ON RELEASED CROPPED GRID / NO PREDICTION",
            fill="black",
        )
        for j, record in enumerate(selected[start : start + 4]):
            y = 30 + j * 445
            draw.text(
                (4, y),
                f"{record['image_id']} {record['source_dataset']} source-mode=Doppler / raw==cropped {record['raw_equals_cropped_pixels']} / NEEDS REVIEW",
                fill="black",
            )
            with (
                Image.open(record["raw_image_path"]) as raw,
                Image.open(record["image_path"]) as pair,
            ):
                union = np.zeros((pair.height, pair.width), bool)
                for path in record["mask_paths"]:
                    union |= np.array(Image.open(path)) != 0
                binary = Image.fromarray(np.uint8(union) * 255)
                edge = np.array(binary) != np.array(binary.filter(ImageFilter.MinFilter(3)))
                overlay = np.array(pair)
                overlay[edge] = (255, 255, 0)
                for x, image in ((0, raw.copy()), (640, Image.fromarray(overlay))):
                    image.thumbnail((635, 410))
                    canvas.paste(image, (x, y + 24))
        canvas.save(output / f"representative_{start // 4 + 1:02d}.png")
    return [record["image_id"] for record in selected]


def apply_visual_triage(records: list[dict], review_path: Path) -> None:
    """Attach hash-bound observations; this interface cannot confer research approval."""
    observations = read_json(review_path)
    if observations.get("reviewer_type") != "AI_assisted_visual_triage_not_clinical_adjudication":
        raise ValueError("Visual triage is not clinical approval")
    by_id = {r["image_id"]: r for r in records}
    seen = set()
    for observation in observations["cases"]:
        image_id = observation["image_id"]
        if image_id in seen or image_id not in by_id:
            raise ValueError("Duplicate or unknown visual-review image ID")
        seen.add(image_id)
        record = by_id[image_id]
        if record["original_test_patient_reserved"]:
            raise ValueError("Held-out test patients cannot enter development visual review")
        if observation["image_sha256"] != record["image_sha256"]:
            raise ValueError("Visual-review source image checksum differs")
        reasons = observation["exclusion_reasons"]
        if not isinstance(reasons, list) or any(not isinstance(s, str) for s in reasons):
            raise ValueError("Visual exclusion reasons must be a list of strings")
        record["visual_triage"] = observation
        record["visual_exclusion_reasons"] = reasons
        if reasons:
            record["eligibility_status"] = "excluded_visual_triage_pending_expert_confirmation"
        record["exclusion_reasons"] = sorted(set(record["exclusion_reasons"] + reasons))


def run_audit(
    root: Path, directory: Path, output: Path, *, visual_review: Path | None = None
) -> dict:
    root = root.resolve(strict=True)
    directory, output = (root / directory).resolve(strict=True), (root / output).resolve()
    if not output.is_relative_to(root / "reports"):
        raise ValueError("Label-bearing audit outputs must stay under project reports/")
    output.mkdir(parents=True, exist_ok=False)
    expert = read_json(directory / "metadata/BUS-Expert_dataset.json")
    lesions = read_json(directory / "metadata/lesion_dataset.json")
    index = read_json(directory / "metadata/archive_index.json")
    reserved = original_test_patients(expert, lesions)
    candidates = {
        key: record for key, record in expert.items() if record.get("modality") == "Doppler"
    }
    records = []
    for key, source in sorted(candidates.items()):
        records.append(validate_candidate(key, source, directory, index, reserved))
        if len(records) % 100 == 0:
            print(json.dumps({"pairs_validated": len(records), "of": len(candidates)}), flush=True)
    for record in records:
        for field in ("image_path", "raw_image_path"):
            record["project_relative_" + field] = (
                Path(record[field]).relative_to(root).as_posix() if record[field] else None
            )
        record["project_relative_mask_paths"] = [
            Path(path).relative_to(root).as_posix() for path in record["mask_paths"]
        ]
    duplicates = duplicate_audit(records)
    if visual_review is not None:
        visual_review = (root / visual_review).resolve(strict=True)
        apply_visual_triage(records, visual_review)
    plan = conditional_split(records)
    sample = make_panels(records, output)
    with (output / "image_manifest.jsonl").open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, allow_nan=False, sort_keys=True) + "\n")
    patients = []
    for patient in sorted({r["patient_id"] for r in records}, key=str):
        group = [r for r in records if r["patient_id"] == patient]
        patients.append(
            {
                "patient_id": patient,
                "examination_id": None,
                "image_ids": [r["image_id"] for r in group],
                "image_count": len(group),
                "structurally_valid_images": sum(r["structural_valid"] for r in group),
                "original_test_patient_reserved": any(
                    r["original_test_patient_reserved"] for r in group
                ),
                "clinical_independence_verified": False,
                "research_eligible": False,
                "eligibility_status": "needs_review_not_approved_for_research",
                "exclusion_reasons": sorted(
                    {reason for r in group for reason in r["exclusion_reasons"]}
                ),
                "patient_linkage_quarantined": any(r["patient_linkage_quarantined"] for r in group),
                "dataset_source": "BUS-CoT",
                "source_doi": DOI,
                "source_dataset_values": sorted({r["source_dataset"] for r in group}),
                "declared_release_license": "CC-BY-4.0",
                "source_specific_permission_verified": False,
                "proposed_role_if_review_passes": plan["assignments"].get(patient),
            }
        )
    with (output / "patient_manifest.jsonl").open("x", encoding="utf-8") as stream:
        for record in patients:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    with (output / "expert_review_template.csv").open("x", encoding="utf-8", newline="") as stream:
        fields = [
            "image_id",
            "image_sha256",
            "anatomy",
            "actual_mode",
            "overlay_type",
            "alignment",
            "exclusion_reason",
            "reviewer_reference",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {"image_id": r["image_id"], "image_sha256": r["image_sha256"]} for r in records
        )
    summary = {
        "decision": "NEEDS REVIEW",
        "source_doi": DOI,
        "source_metadata_sha256": sha256(directory / "metadata/BUS-Expert_dataset.json"),
        "candidate_images": len(records),
        "candidate_patient_id_values": len(patients),
        "structurally_valid_images": sum(r["structural_valid"] for r in records),
        "structurally_valid_patient_id_values": len(
            {r["patient_id"] for r in records if r["structural_valid"]}
        ),
        "mask_instance_files_validated": sum(len(r["masks"]) for r in records),
        "raw_equals_cropped_images": sum(r["raw_equals_cropped_pixels"] for r in records),
        "original_test_patient_values_in_candidates": sum(
            r["original_test_patient_reserved"] for r in patients
        ),
        "clinical_research_eligible_images": 0,
        "clinical_research_eligible_patients": 0,
        "source_dataset_counts": dict(Counter(r["source_dataset"] for r in records)),
        "device_type_counts": dict(Counter(r["device_type"] or "unreported" for r in records)),
        "structural_error_counts": dict(
            Counter(reason for r in records for reason in r["structural_errors"])
        ),
        "review_flag_counts": dict(
            Counter(reason for r in records for reason in r["review_flags"])
        ),
        "visual_triage_file_sha256": sha256(visual_review) if visual_review else None,
        "visual_triage_images": sum("visual_triage" in r for r in records),
        "visual_exclusion_reason_counts": dict(
            Counter(reason for r in records for reason in r.get("visual_exclusion_reasons", []))
        ),
        "unreviewed_anatomy_mode_and_mask_accuracy_not_certified": True,
        "representative_sample_image_ids": sample,
        "model_run_or_training_performed": False,
        "manifest_sha256": sha256(output / "image_manifest.jsonl"),
    }
    json_once(output / "duplicate_audit.json", duplicates)
    json_once(output / "proposed_patient_splits_and_budgets.json", plan)
    json_once(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--visual-review", type=Path)
    args = parser.parse_args()
    run_audit(args.project_root, args.directory, args.output, visual_review=args.visual_review)


if __name__ == "__main__":
    main()
