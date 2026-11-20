"""Synthetic evidence fixtures only; no clinical-accuracy claims or real label access."""

import csv
import json
from copy import deepcopy

import pytest

from tinyusfm_research.data.exploratory_buscot import (
    FLOW_NARRATIVES,
    ROLES,
    budgets,
    decision,
    quarantined_groups,
    read_screening,
    split_groups,
)
from tinyusfm_research.errors import ResearchIntegrityError


def fixture_row(image="000001", group="synthetic-group"):
    return {
        "image_id": image,
        "patient_id": group,
        "image_sha256": "1" * 64,
        "source_dataset": "synthetic",
        "structural_valid": True,
        "raw_equals_cropped_pixels": True,
        "raw_native_grid_compatible": True,
        "marks_policy_passed": True,
        "segmentation_target": "binary_lesion_not_blood_flow",
    }


def fixture_screen(row):
    return {
        "image_id": row["image_id"],
        "patient_id": row["patient_id"],
        "image_sha256": row["image_sha256"],
        "source": row["source_dataset"],
        "expert_approved": "No",
        "visual_observation": sorted(FLOW_NARRATIVES)[-1],
        "provisional_recommendation": "Needs Expert Review",
        "visible_mask_problem": "",
    }


def test_positive_screening_is_not_clinical_or_permission_approval():
    row = fixture_row()
    screen = fixture_screen(row)
    screen["visual_observation"] = "Flow overlay visible; anatomy/mask needs expert check"
    result = decision(row, screen, set())
    assert result["provisional_eligible"]
    assert result["clinical_approval"] is False and result["permission_verified"] is False


def test_pixel_color_and_metadata_never_replace_individual_visual_evidence():
    row = fixture_row()
    screen = fixture_screen(row)
    screen.update(
        {
            "modality_evidence": "red_and_blue_pixel_evidence",
            "red_evidence_pixels_scaled": "99999",
            "visual_observation": "Not individually clinically adjudicated; automated pixel/color/mask screening only",
        }
    )
    result = decision(row, screen, set())
    assert not result["provisional_eligible"] and not result["individual_positive_flow_narrative"]


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"marks_policy_passed": False}, "original_marks_ROI_policy_hold_not_resolved"),
        ({"raw_equals_cropped_pixels": False}, "unresolved_original_cropped_mapping"),
        ({"structural_valid": False}, "structural_pair_invalid"),
        (
            {"visual_exclusion_reasons": ["combined_panels_require_original_annotation_mapping"]},
            "prior_exclusion:combined_panels_require_original_annotation_mapping",
        ),
        ({"segmentation_target": "blood_flow"}, "segmentation_target_not_documented_as_lesion"),
    ],
)
def test_prior_holds_cannot_be_rehabilitated_by_new_pending_csv(change, reason):
    row = fixture_row()
    row.update(change)
    result = decision(row, fixture_screen(row), set())
    assert not result["provisional_eligible"] and reason in result["reasons"]


def test_duplicate_conflicts_quarantine_every_view_of_each_affected_group():
    rows = [fixture_row("000001", "g1"), fixture_row("000002", "g2"), fixture_row("000003", "g1")]
    duplicates = {"exact_pixel_groups": [{"cross_patient": True, "patient_ids": ["g1", "g2"]}]}
    quarantine = quarantined_groups(rows, duplicates)
    assert quarantine == {"g1", "g2"}
    assert all(
        not decision(row, fixture_screen(row), quarantine)["provisional_eligible"] for row in rows
    )


@pytest.mark.parametrize("corruption", ["hash", "missing", "duplicate", "clinical"])
def test_screening_identity_coverage_and_unearned_clinical_flags_fail_closed(tmp_path, corruption):
    row = fixture_row()
    screen = fixture_screen(row)
    if corruption == "hash":
        screen["image_sha256"] = "2" * 64
    if corruption == "clinical":
        screen["expert_approved"] = "Yes"
    records = [] if corruption == "missing" else [screen]
    if corruption == "duplicate":
        records.append(deepcopy(screen))
    path = tmp_path / "synthetic.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(screen))
        writer.writeheader()
        writer.writerows(records)
    with pytest.raises(ResearchIntegrityError):
        read_screening(path, [row])


def test_split_is_group_disjoint_order_independent_and_preserves_global_test_reservation():
    rows = [fixture_row(f"{i:06}", f"g{i}") for i in range(31)]
    rows.append(fixture_row("999999", "g30"))
    reserved = {"g30", "another-modality-reserved-group"}
    plan = split_groups(rows, reserved)
    assert plan == split_groups(list(reversed(rows)), reserved)
    assert plan["group_roles"]["g30"] == "T" and plan["role_group_counts"]["T"] == 1
    assert len(plan["group_roles"]) == 31 and plan["usable_nonempty_roles"]
    assert plan["clinical_patient_independence_authenticated"] is False


def test_no_eligible_data_produces_empty_roles_and_undefined_budgets_not_fabricated_groups():
    plan = split_groups([], {"reserved-g1"})
    assert not plan["group_roles"] and not plan["usable_nonempty_roles"]
    assert plan["role_group_counts"] == {r: 0 for r in ROLES}
    report = budgets([])
    assert report["denominator"] == 0 and report["status"] == "UNDEFINED_NO_ELIGIBLE_POOL"
    assert all(level["new_query_groups"] is None for level in report["levels"])


def test_budgets_use_unique_pool_groups_and_ceiling_not_frame_counts():
    rows = [fixture_row(f"{i:06}", f"g{i}") for i in range(11)]
    rows.append(fixture_row("999999", "g0"))
    report = budgets(rows)
    assert report["denominator"] == 11
    assert [level["new_query_groups"] for level in report["levels"]] == [1, 2, 3]


@pytest.mark.integration
def test_separate_role_access_guards_keep_test_and_pool_labels_inaccessible(tmp_path):
    from tinyusfm_research.data.labels import LabelPurpose, RestrictedLabelStore
    from tinyusfm_research.data.manifest import ImageRecord, Manifest, Partition

    records = tuple(
        ImageRecord(
            f"synthetic-{i}",
            f"group-{i}",
            role,
            (tmp_path / f"image-{i}.png").resolve(),
            "0" * 63 + str(i),
            "synthetic",
            "1",
            "color_doppler_provisional",
            16,
            16,
        )
        for i, role in enumerate([Partition.TEST, Partition.POOL])
    )
    store = RestrictedLabelStore(
        Manifest(records), {}, method_id="synthetic-exploratory", assessment_locked=True
    )
    for record in records:
        with pytest.raises(ResearchIntegrityError):
            store.access_path(record.image_id, purpose=LabelPurpose.TRAINING)
    with pytest.raises(ResearchIntegrityError):
        store.access_path(records[0].image_id, purpose=LabelPurpose.EVALUATION)
    candidates = store.selection_view()
    assert [c.image_id for c in candidates] == [records[1].image_id]
    assert "mask_path" not in json.dumps([c.__dict__ for c in candidates], default=str)
    assert not store.accesses
