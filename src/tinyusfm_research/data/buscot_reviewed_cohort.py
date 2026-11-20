"""Rebuild an exploratory cohort from individual AI observations under ROI policy v2.

This is curator preparation only. User permission attestation is recorded separately
from independently verified external licenses; no clinical approval or training.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from tinyusfm_research.errors import ResearchIntegrityError

from .buscot_archive import json_once, sha256
from .buscot_audit import original_test_patients, read_json
from .exploratory_buscot import ROLES, jsonl, quarantined_groups, split_groups

FIELDS = (
    "image_id",
    "image_sha256",
    "mode",
    "mode_evidence",
    "marks",
    "alignment",
    "completeness",
    "anatomy",
    "observation",
    "sheet",
)
ENUMS = {
    "mode": {
        "color_doppler",
        "b_mode",
        "power_or_uncertain",
        "elastography",
        "composite",
        "uncertain",
    },
    "marks": {"none", "acquisition_roi_only", "target_marks", "uncertain"},
    "alignment": {"plausible", "uncertain", "implausible"},
    "completeness": {"plausible", "uncertain"},
    "anatomy": {"breast_compatible", "explicit_other", "uncertain"},
}


def bind_reviews(audit: list[dict], reviews: list[dict]) -> dict[str, dict]:
    expected = {r["image_id"]: r for r in audit}
    if len(expected) != len(audit):
        raise ResearchIntegrityError("Duplicate source audit ID")
    output = {}
    for review in reviews:
        if set(review) != set(FIELDS) or any(
            not isinstance(v, str) or not v.strip() for v in review.values()
        ):
            raise ResearchIntegrityError("Individual review fields are incomplete or undeclared")
        image_id = review["image_id"]
        if image_id in output or image_id not in expected:
            raise ResearchIntegrityError("Unknown or duplicate individual review ID")
        if review["image_sha256"] != expected[image_id]["image_sha256"]:
            raise ResearchIntegrityError("Individual review is not bound to audited image bytes")
        for field, values in ENUMS.items():
            if review[field] not in values:
                raise ResearchIntegrityError(f"Undeclared review category: {field}")
        output[image_id] = review
    if set(output) != set(expected):
        raise ResearchIntegrityError("Every candidate must have an individual visual observation")
    return output


def eligibility(row: dict, review: dict, quarantine: set[str]) -> list[str]:
    reasons = []
    for field, accepted, reason in (
        ("mode", {"color_doppler"}, "mode_not_convincing_directional_Color_Doppler"),
        ("marks", {"none", "acquisition_roi_only"}, "target_marks_or_uncertain_annotations"),
        ("alignment", {"plausible"}, "visual_alignment_not_plausible"),
        ("completeness", {"plausible"}, "visual_target_completeness_uncertain"),
        ("anatomy", {"breast_compatible"}, "anatomy_other_or_uncertain"),
    ):
        if review[field] not in accepted:
            reasons.append(reason)
    if not row["structural_valid"]:
        reasons.append("structural_pair_invalid")
    if row.get("union_foreground_pixels", 0) <= 0:
        reasons.append("empty_or_undocumented_lesion_foreground")
    if not row["raw_equals_cropped_pixels"] or not row["raw_native_grid_compatible"]:
        reasons.append("unresolved_original_cropped_mapping")
    if row["patient_id"] in quarantine:
        reasons.append("whole_group_linkage_quarantine")
    reasons.extend("prior_exclusion:" + v for v in row.get("visual_exclusion_reasons", []))
    if row["image_id"] == "002175":
        reasons.append("prior_unresolved_target_completeness_hold")
    if row.get("duplicate_group_canonical_image", row["image_id"]) != row["image_id"]:
        reasons.append("redundant_same_group_exact_frame")
    if row["segmentation_target"] != "binary_lesion_not_blood_flow":
        reasons.append("target_not_lesion")
    return sorted(set(reasons))


def require_attestation(path: Path) -> dict:
    value = read_json(path)
    if (
        not isinstance(value.get("user_statement"), str)
        or not value["user_statement"].strip()
        or value.get("ordinary_acquisition_ROI_allowed") is not True
        or value.get("clinical_validation") != "pending"
        or value.get("external_license_scope_independently_verified") is not False
    ):
        raise ResearchIntegrityError(
            "Explicit ROI/user-attestation evidence with clinical-pending status is required"
        )
    return value


def budget_report(pool: list[dict]) -> dict:
    groups = sorted({r["patient_id"] for r in pool})
    n = len(groups)
    images = sorted(sum(r["patient_id"] == g for r in pool) for g in groups)
    masks = sorted(sum(len(r["mask_paths"]) for r in pool if r["patient_id"] == g) for g in groups)
    result = []
    for percent in (5, 10, 20):
        k = (percent * n + 99) // 100 if n else None
        result.append(
            {
                "percent": percent,
                "new_query_groups": k,
                "image_cost_bounds": [sum(images[:k]), sum(images[-k:])] if k else None,
                "instance_mask_cost_bounds": [sum(masks[:k]), sum(masks[-k:])] if k else None,
            }
        )
    return {
        "pool_groups": n,
        "denominator": "eligible initial U0 released groups",
        "rounding": "ceil(percent * |U0| / 100), cumulative newly queried groups",
        "levels": result,
        "source_development_seed_calibration_supervision_counted_separately": True,
    }


def rebuild(root: Path, review_root: Path, output: Path) -> dict:
    root = root.resolve(strict=True)
    review_root = (root / review_root).resolve(strict=True)
    output = (root / output).resolve()
    if not review_root.is_relative_to(root / "reports") or not output.is_relative_to(review_root):
        raise ResearchIntegrityError(
            "Curatorial review and cohort files must stay in the private report subtree"
        )
    attestation_path = review_root / "user_attestation.json"
    require_attestation(attestation_path)
    audit_path = root / "reports/buscot_eligibility_20261119/validation_v2/image_manifest.jsonl"
    rows = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    reviews, evidence = (
        [],
        {"source_audit": sha256(audit_path), "user_attestation": sha256(attestation_path)},
    )
    for batch in ("review_a", "review_b", "review_c", "reserved_test"):
        path = review_root / batch / "individual_review.csv"
        assigned = read_json(review_root / batch / "assigned_records.json")
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != list(FIELDS):
                raise ResearchIntegrityError("Unexpected review CSV schema or column order")
            batch_rows = list(reader)
        bound = bind_reviews(
            [r for r in rows if r["image_id"] in {a["image_id"] for a in assigned}], batch_rows
        )
        assignments = {a["image_id"]: a for a in assigned}
        for image_id, record in bound.items():
            if (
                record["sheet"] != assignments[image_id]["sheet"]
                or not (root / record["sheet"]).is_file()
            ):
                raise ResearchIntegrityError(
                    "Review sheet reference does not match the assigned image"
                )
        reviews.extend(batch_rows)
        evidence[batch] = sha256(path)
    by_id = bind_reviews(rows, reviews)
    if len(rows) != 528:
        raise ResearchIntegrityError("This version must account for all 528 candidates")
    duplicates_path = audit_path.parent / "duplicate_audit.json"
    quarantine = quarantined_groups(rows, read_json(duplicates_path))
    evidence["duplicates"] = sha256(duplicates_path)
    metadata = root / "data/raw/buscot_official_v1_doppler_audit_20261119/metadata"
    reserved = original_test_patients(
        read_json(metadata / "BUS-Expert_dataset.json"), read_json(metadata / "lesion_dataset.json")
    )
    decisions = []
    for i, row in enumerate(rows, 1):
        # These are isolated curator integrity reads, not access by an experiment.
        paths = [
            (row["project_relative_raw_image_path"], row["raw_image_sha256"]),
            (row["project_relative_image_path"], row["image_sha256"]),
            *zip(row["project_relative_mask_paths"], row["mask_sha256"], strict=True),
        ]
        for relative, digest in paths:
            path = (root / relative).resolve(strict=True)
            if not path.is_relative_to(root / "data/raw") or sha256(path) != digest:
                raise ResearchIntegrityError("Source image/mask hash mismatch")
        reasons = eligibility(row, by_id[row["image_id"]], quarantine)
        decisions.append(
            {
                **by_id[row["image_id"]],
                "group_id": row["patient_id"],
                "provisional_eligible": not reasons,
                "exclusion_reasons": reasons,
                "clinical_approval": False,
                "reviewer_type": "AI_assisted_individual_visual_screening",
                "original_test_reserved": row["patient_id"] in reserved,
            }
        )
        if i % 100 == 0:
            print(json.dumps({"source_pairs_verified": i, "of": len(rows)}), flush=True)
    eligible_ids = {r["image_id"] for r in decisions if r["provisional_eligible"]}
    chosen = [r for r in rows if r["image_id"] in eligible_ids]
    partitions = split_groups(chosen, reserved, seed=42)
    output.mkdir(parents=True, exist_ok=False)
    jsonl(output / "individual_review_decisions.jsonl", decisions)
    with (output / "BUSCOT_INDIVIDUAL_AI_VISUAL_REVIEW.csv").open(
        "x", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(FIELDS))
        writer.writeheader()
        writer.writerows(sorted(reviews, key=lambda r: r["image_id"]))
    manifest = []
    for row in chosen:
        role = partitions["group_roles"][row["patient_id"]]
        manifest.append(
            {
                "image_id": row["image_id"],
                "patient_id": row["patient_id"],
                "partition": role,
                "image_path": row["project_relative_raw_image_path"],
                "image_sha256": row["raw_image_sha256"],
                "source": "BUS-CoT",
                "source_version": "1",
                "modality": "color_doppler_provisional",
                "width": row["raw_inspection"]["width"],
                "height": row["raw_inspection"]["height"],
            }
        )
    jsonl(output / "provisional_cohort.jsonl", manifest)
    for role in ROLES:
        selected = [r for r in manifest if r["partition"] == role]
        jsonl(output / f"images_{role}.jsonl", selected)
        # Separate curator inventories; do not pass T/U0 indexes to a trainer/selector.
        labels = [
            {
                "image_id": r["image_id"],
                "original_instance_masks": [
                    {"path": p, "sha256": digest}
                    for p, digest in zip(
                        r["project_relative_mask_paths"], r["mask_sha256"], strict=True
                    )
                ],
            }
            for r in chosen
            if partitions["group_roles"][r["patient_id"]] == role
        ]
        json_once(
            output / f"curator_labels_{role}.json",
            {"curator_only": True, "role": role, "records": labels},
        )
    jsonl(
        output / "selector_manifest.jsonl",
        [
            {"image_id": r["image_id"], "group_id": r["patient_id"], "image_path": r["image_path"]}
            for r in manifest
            if r["partition"] == "U0"
        ],
    )
    json_once(output / "partitions.json", partitions)
    json_once(
        output / "locked_test_group_reservations.json",
        {
            "group_ids": sorted(reserved),
            "all_modalities_groups": len(reserved),
            "assessment_locked": True,
        },
    )
    budget = budget_report(
        [r for r in chosen if partitions["group_roles"][r["patient_id"]] == "U0"]
    )
    json_once(output / "annotation_budgets.json", budget)
    summary = {
        "status": "PROVISIONAL_COHORT_PREPARED",
        "candidate_images": len(rows),
        "individual_visual_reviews": len(reviews),
        "review_sheets": len({r["sheet"] for r in reviews}),
        "provisional_images": len(chosen),
        "provisional_groups": len(partitions["group_roles"]),
        "role_group_counts": partitions["role_group_counts"],
        "role_image_counts": dict(Counter(r["partition"] for r in manifest)),
        "role_instance_mask_counts": {
            role: sum(
                len(r["mask_paths"])
                for r in chosen
                if partitions["group_roles"][r["patient_id"]] == role
            )
            for role in ROLES
        },
        "mode_counts_all_candidates": dict(Counter(r["mode"] for r in reviews)),
        "exclusion_reason_counts": dict(
            Counter(s for r in decisions for s in r["exclusion_reasons"])
        ),
        "clinical_validation": "pending",
        "authenticated_patient_independence": False,
        "permission_status": "user_attested",
        "external_license_scope_independently_verified": False,
        "ROI_only_allowed_by_explicit_user_rule": True,
        "pool_denominator": budget["pool_groups"],
        "data_integrity_files_verified": sum(2 + len(r["mask_paths"]) for r in rows),
        "evidence_sha256": evidence,
        "training_executed": False,
        "model_quality_measured": False,
    }
    json_once(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--review-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rebuild(args.project_root, args.review_root, args.output)


if __name__ == "__main__":
    main()
