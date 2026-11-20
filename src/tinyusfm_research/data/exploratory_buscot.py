"""Conservative provisional BUS-CoT preparation; no model construction or training.

CSV pixel screens never establish modality. An investigator's accountable screening
observation is distinct from clinical approval. Existing marks/mapping holds persist.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from tinyusfm_research.errors import ResearchIntegrityError

from .buscot_archive import json_once, sha256
from .buscot_audit import original_test_patients, read_json

ROLES = ("D_dev", "L_seed", "U0", "V_stop", "V_cal", "T")
FLOW_NARRATIVES = frozenset(
    {
        "Flow overlay visible but perceptual cross-ID duplicate flag",
        "Flow overlay visible; ROI and boundary confirmation needed",
        "Flow overlay visible; anatomy/mask needs expert check",
        "Doppler overlay visible; lesion mask may label only inferior component",
    }
)


def read_screening(path: Path, audit: list[dict]) -> dict[str, dict]:
    """Bind all screening records to audited IDs/hashes/groups, never a loose row join."""
    by_id = {row["image_id"]: row for row in audit}
    if len(by_id) != len(audit):
        raise ResearchIntegrityError("Duplicate image ID in source audit")
    output = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ResearchIntegrityError("Duplicate screening CSV column")
        required = {
            "image_id",
            "image_sha256",
            "patient_id",
            "source",
            "visual_observation",
            "expert_approved",
            "provisional_recommendation",
            "visible_mask_problem",
        }
        if not required.issubset(fields):
            raise ResearchIntegrityError("Screening CSV lacks required evidence fields")
        for record in reader:
            image_id = record["image_id"]
            if image_id not in by_id or image_id in output or None in record:
                raise ResearchIntegrityError("Unknown/duplicate/ragged screening record")
            expected = by_id[image_id]
            if (record["image_sha256"], record["patient_id"], record["source"]) != (
                expected["image_sha256"],
                expected["patient_id"],
                expected["source_dataset"],
            ):
                raise ResearchIntegrityError("Screening image/hash/group/source differs from audit")
            if record["expert_approved"] != "No":
                raise ResearchIntegrityError(
                    "This AI-only preparation cannot certify clinical approval"
                )
            output[image_id] = record
    if set(output) != set(by_id):
        raise ResearchIntegrityError("Screening must cover the exact audited candidate set")
    return output


def quarantined_groups(audit: list[dict], duplicates: dict) -> set[str]:
    groups = set(duplicates.get("quarantined_patient_id_values", []))
    for field in ("exact_pixel_groups", "exact_raw_pixel_groups"):
        for entry in duplicates.get(field, []):
            if entry["cross_patient"] or entry.get("conflicting_union_annotations"):
                groups.update(entry["patient_ids"])
    by_id = {row["image_id"]: row for row in audit}
    for entry in duplicates.get("near_cross_id_candidates", []):
        for image_id in entry["image_ids"]:
            if image_id not in by_id:
                raise ResearchIntegrityError("Duplicate evidence contains unknown image ID")
            groups.add(by_id[image_id]["patient_id"])
    groups.update(row["patient_id"] for row in audit if row.get("patient_linkage_quarantined"))
    return groups


def decision(row: dict, screening: dict, quarantine: set[str]) -> dict:
    positive = screening["visual_observation"] in FLOW_NARRATIVES
    reasons = []
    if not positive:
        reasons.append("individual_positive_Color_Doppler_visual_evidence_missing")
    if not row["structural_valid"]:
        reasons.append("structural_pair_invalid")
    if not row["raw_equals_cropped_pixels"] or not row["raw_native_grid_compatible"]:
        reasons.append("unresolved_original_cropped_mapping")
    if row["patient_id"] in quarantine:
        reasons.append("whole_group_duplicate_linkage_quarantine")
    reasons.extend("prior_exclusion:" + s for s in row.get("visual_exclusion_reasons", []))
    if screening["provisional_recommendation"].startswith("Exclude"):
        reasons.append("preliminary_screening_explicit_exclusion")
    if "may label only inferior component" in screening["visible_mask_problem"]:
        reasons.append("lesion_target_completeness_unresolved")
    if row.get("marks_policy_passed") is not True:
        reasons.append("original_marks_ROI_policy_hold_not_resolved")
    if row.get("duplicate_group_canonical_image", row["image_id"]) != row["image_id"]:
        reasons.append("same_group_redundant_exact_frame")
    if row.get("segmentation_target") != "binary_lesion_not_blood_flow":
        reasons.append("segmentation_target_not_documented_as_lesion")
    return {
        "image_id": row["image_id"],
        "group_id": row["patient_id"],
        "individual_positive_flow_narrative": positive,
        "provisional_eligible": not reasons,
        "clinical_approval": False,
        "permission_verified": False,
        "status": "provisional_screening_only" if not reasons else "pending_or_excluded",
        "reasons": sorted(set(reasons)),
    }


def split_groups(rows: list[dict], reserved: set[str], *, seed: int = 42) -> dict:
    """Allocate groups only after screening; never move reserved groups into development."""
    groups = {row["patient_id"] for row in rows}
    test = sorted(groups & reserved)
    available = sorted(
        groups - reserved, key=lambda value: hashlib.sha256(f"{seed}\0{value}".encode()).hexdigest()
    )
    counts = {
        "D_dev": len(available) * 20 // 100,
        "V_stop": len(available) * 10 // 100,
        "V_cal": len(available) * 10 // 100,
        "L_seed": len(available) * 10 // 100,
    }
    counts["U0"] = len(available) - sum(counts.values())
    assignments = {group: "T" for group in test}
    offset = 0
    for role in ("D_dev", "V_stop", "V_cal", "L_seed", "U0"):
        assignments.update((group, role) for group in available[offset : offset + counts[role]])
        offset += counts[role]
    counts["T"] = len(test)
    return {
        "seed": seed,
        "group_roles": assignments,
        "role_group_counts": counts,
        "usable_nonempty_roles": all(counts[role] > 0 for role in ROLES),
        "clinical_patient_independence_authenticated": False,
    }


def budgets(pool_rows: list[dict]) -> dict:
    by_group = Counter(row["patient_id"] for row in pool_rows)
    n = len(by_group)
    return {
        "denominator": n,
        "denominator_definition": "distinct provisionally eligible U0 group IDs",
        "status": "DEFINED" if n else "UNDEFINED_NO_ELIGIBLE_POOL",
        "rounding": "ceil(percent * |U0| / 100), cumulative newly queried groups",
        "levels": [
            {"percent": percent, "new_query_groups": (percent * n + 99) // 100 if n else None}
            for percent in (5, 10, 20)
        ],
        "seed_development_stopping_calibration_supervision_is_additional": True,
    }


def jsonl(path: Path, records: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, allow_nan=False, sort_keys=True) + "\n")


def prepare(root: Path, screening_path: Path, output: Path) -> dict:
    root = root.resolve(strict=True)
    audit_root = root / "reports/buscot_eligibility_20261119/validation_v2"
    screening_path = (root / screening_path).resolve(strict=True)
    output = (root / output).resolve()
    if not output.is_relative_to(root / "reports"):
        raise ResearchIntegrityError("Private screening and partition outputs belong under reports")
    source_paths = {
        "audit": audit_root / "image_manifest.jsonl",
        "duplicates": audit_root / "duplicate_audit.json",
        "expert_template": audit_root / "expert_review_template.csv",
        "screening": screening_path,
    }
    before = {name: sha256(path) for name, path in source_paths.items()}
    rows = [json.loads(s) for s in source_paths["audit"].read_text(encoding="utf-8").splitlines()]
    if len(rows) != 528:
        raise ResearchIntegrityError("Expected all 528 audited Doppler-labelled candidate records")
    screenings = read_screening(screening_path, rows)
    quarantine = quarantined_groups(rows, read_json(source_paths["duplicates"]))
    source_meta = root / "data/raw/buscot_official_v1_doppler_audit_20261119/metadata"
    reserved = original_test_patients(
        read_json(source_meta / "BUS-Expert_dataset.json"),
        read_json(source_meta / "lesion_dataset.json"),
    )
    decisions = [decision(row, screenings[row["image_id"]], quarantine) for row in rows]
    allowed = {r["image_id"] for r in decisions if r["provisional_eligible"]}
    selected = [row for row in rows if row["image_id"] in allowed]
    # Curatorial byte-integrity checks only: do not decode any mask or fit on label content.
    checked_files = 0
    for i, row in enumerate(rows, 1):
        entries = [
            (row["project_relative_raw_image_path"], row["raw_image_sha256"]),
            (row["project_relative_image_path"], row["image_sha256"]),
            *zip(row["project_relative_mask_paths"], row["mask_sha256"], strict=True),
        ]
        for relative, expected in entries:
            path = (root / relative).resolve(strict=True)
            if not path.is_relative_to(root / "data/raw") or sha256(path) != expected:
                raise ResearchIntegrityError("Candidate bytes differ from audited originals")
            checked_files += 1
        if i % 100 == 0:
            print(json.dumps({"candidate_integrity_verified": i, "of": len(rows)}), flush=True)
    partitions = split_groups(selected, reserved)
    role_images = {role: [] for role in ROLES}
    for row in selected:
        role = partitions["group_roles"][row["patient_id"]]
        # Exact existing ImageRecord shape, with truthful provisional modality naming.
        role_images[role].append(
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
    output.mkdir(parents=True, exist_ok=False)
    jsonl(output / "screening_decisions.jsonl", decisions)
    jsonl(
        output / "provisional_cohort.jsonl",
        [record for role in ROLES for record in role_images[role]],
    )
    jsonl(
        output / "selector_manifest.jsonl",
        [
            {"image_id": r["image_id"], "group_id": r["patient_id"], "image_path": r["image_path"]}
            for r in role_images["U0"]
        ],
    )
    for role in ROLES:
        jsonl(output / f"images_{role}.jsonl", role_images[role])
    json_once(output / "partitions.json", partitions)
    json_once(
        output / "locked_test_group_reservations.json",
        {
            "group_ids": sorted(reserved),
            "count_all_modalities": len(reserved),
            "candidate_group_count": len(reserved & {r["patient_id"] for r in rows}),
            "candidate_image_count": sum(r["patient_id"] in reserved for r in rows),
            "status": "reservation_only_not_eligible_test_cohort",
            "label_access": "denied_during_training_tuning_selection",
        },
    )
    budget = budgets([r for r in selected if partitions["group_roles"][r["patient_id"]] == "U0"])
    json_once(output / "annotation_budgets.json", budget)
    summary = {
        "decision": "NEEDS DATA REVISION"
        if not partitions["usable_nonempty_roles"]
        else "NEEDS PERMISSION",
        "candidate_images": len(rows),
        "screening_rows": len(screenings),
        "candidate_groups": len({r["patient_id"] for r in rows}),
        "individual_positive_flow_narratives": sum(
            r["individual_positive_flow_narrative"] for r in decisions
        ),
        "automated_only_screening_rows": sum(
            "automated pixel/color/mask screening only" in r["visual_observation"]
            for r in screenings.values()
        ),
        "provisional_images": len(selected),
        "provisional_groups": len(partitions["group_roles"]),
        "role_group_counts": partitions["role_group_counts"],
        "candidate_file_hashes_verified": checked_files,
        "clinical_validation": "pending",
        "clinical_approved_images": 0,
        "permission_status": "unverified",
        "training_executed": False,
        "quarantined_groups": len(quarantine),
        "quarantined_candidate_images": sum(r["patient_id"] in quarantine for r in rows),
        "reason_counts": dict(Counter(reason for r in decisions for reason in r["reasons"])),
        "input_sha256": before,
        "pool_denominator": budget["denominator"],
        "partitions_are_nonempty_study_design": partitions["usable_nonempty_roles"],
        "app_guards_are_not_filesystem_security": True,
    }
    if before != {name: sha256(path) for name, path in source_paths.items()}:
        raise ResearchIntegrityError("Source evidence changed during preparation")
    json_once(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--screening", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.project_root, args.screening, args.output)


if __name__ == "__main__":
    main()
