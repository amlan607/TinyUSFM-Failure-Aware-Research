"""Synthetic fixtures for individual-review binding and the explicit ROI-only policy."""

import json
from copy import deepcopy

import pytest

from tinyusfm_research.data.buscot_reviewed_cohort import (
    FIELDS,
    bind_reviews,
    budget_report,
    eligibility,
    require_attestation,
)
from tinyusfm_research.data.exploratory_buscot import split_groups
from tinyusfm_research.errors import ResearchIntegrityError


def example(image_id="synthetic-1", group="synthetic-group"):
    row = {
        "image_id": image_id,
        "patient_id": group,
        "image_sha256": "a" * 64,
        "structural_valid": True,
        "union_foreground_pixels": 5,
        "raw_equals_cropped_pixels": True,
        "raw_native_grid_compatible": True,
        "marks_policy_passed": False,
        "segmentation_target": "binary_lesion_not_blood_flow",
        "mask_paths": ["synthetic-mask"],
    }
    review = {
        "image_id": image_id,
        "image_sha256": row["image_sha256"],
        "mode": "color_doppler",
        "mode_evidence": "Synthetic red/blue vessel evidence",
        "marks": "acquisition_roi_only",
        "alignment": "plausible",
        "completeness": "plausible",
        "anatomy": "breast_compatible",
        "observation": "Synthetic mass with a separate acquisition rectangle",
        "sheet": "reports/synthetic-review.png",
    }
    assert set(review) == set(FIELDS)
    return row, review


def test_new_rule_resolves_only_ordinary_roi_hold_without_claiming_clinical_approval():
    row, review = example()
    assert row["marks_policy_passed"] is False
    assert not eligibility(row, review, set())
    review["marks"] = "target_marks"
    assert "target_marks_or_uncertain_annotations" in eligibility(row, review, set())


@pytest.mark.parametrize(
    "field,value",
    [
        ("mode", "power_or_uncertain"),
        ("mode", "b_mode"),
        ("mode", "composite"),
        ("alignment", "uncertain"),
        ("alignment", "implausible"),
        ("completeness", "uncertain"),
        ("anatomy", "explicit_other"),
        ("marks", "uncertain"),
    ],
)
def test_roi_acceptance_never_overrides_other_individual_visual_holds(field, value):
    row, review = example()
    review[field] = value
    assert eligibility(row, review, set())


@pytest.mark.parametrize(
    "change",
    [
        {"raw_equals_cropped_pixels": False},
        {"raw_native_grid_compatible": False},
        {"structural_valid": False},
        {"segmentation_target": "blood_flow"},
        {"visual_exclusion_reasons": ["combined_panels_require_original_annotation_mapping"]},
        {"duplicate_group_canonical_image": "another-frame"},
    ],
)
def test_existing_structural_target_mapping_and_exclusion_rules_are_preserved(change):
    row, review = example()
    row.update(change)
    assert eligibility(row, review, set())


def test_conflicting_group_exclusion_includes_another_individually_clean_view():
    row, review = example(group="unresolved-linked-group")
    assert "whole_group_linkage_quarantine" in eligibility(row, review, {row["patient_id"]})


def test_prior_specific_target_hold_is_not_silently_rehabilitated():
    row, review = example(image_id="002175")
    assert "prior_unresolved_target_completeness_hold" in eligibility(row, review, set())


@pytest.mark.parametrize("problem", ["missing", "duplicate", "hash", "category", "blank"])
def test_unseen_unbound_or_ambiguous_review_rows_fail_closed(problem):
    row, review = example()
    reviews = [review]
    if problem == "missing":
        reviews = []
    if problem == "duplicate":
        reviews.append(deepcopy(review))
    if problem == "hash":
        review["image_sha256"] = "b" * 64
    if problem == "category":
        review["mode"] = "automated_color_pixel_threshold"
    if problem == "blank":
        review["mode_evidence"] = ""
    with pytest.raises(ResearchIntegrityError):
        bind_reviews([row], reviews)


def test_group_split_retains_original_test_identity_and_budget_counts_all_pool_frames():
    rows = [example(str(i), f"group-{i}")[0] for i in range(31)]
    rows.append(example("extra-test-frame", "group-30")[0])
    plan = split_groups(rows, {"group-30"})
    assert plan["group_roles"]["group-30"] == "T"
    assert plan == split_groups(list(reversed(rows)), {"group-30"})
    pool = [r for r in rows if plan["group_roles"][r["patient_id"]] == "U0"]
    n = len({r["patient_id"] for r in pool})
    report = budget_report(pool)
    assert report["pool_groups"] == n
    assert [b["new_query_groups"] for b in report["levels"]] == [
        (p * n + 99) // 100 for p in (5, 10, 20)
    ]
    assert all(b["image_cost_bounds"] == [b["new_query_groups"]] * 2 for b in report["levels"])


def test_empty_pool_keeps_budgets_undefined():
    report = budget_report([])
    assert report["pool_groups"] == 0
    assert all(
        r["new_query_groups"] is None and r["image_cost_bounds"] is None for r in report["levels"]
    )


def test_structurally_readable_empty_mask_still_fails_lesion_foreground_rule():
    row, review = example()
    row["union_foreground_pixels"] = 0
    assert "empty_or_undocumented_lesion_foreground" in eligibility(row, review, set())


def test_user_attestation_cannot_be_inferred_or_used_as_clinical_approval(tmp_path):
    path = tmp_path / "attestation.json"
    record = {
        "user_statement": "synthetic user attestation",
        "ordinary_acquisition_ROI_allowed": True,
        "clinical_validation": "pending",
        "external_license_scope_independently_verified": False,
    }
    path.write_text(json.dumps(record))
    assert require_attestation(path) == record
    record["external_license_scope_independently_verified"] = True
    path.write_text(json.dumps(record))
    with pytest.raises(ResearchIntegrityError):
        require_attestation(path)
