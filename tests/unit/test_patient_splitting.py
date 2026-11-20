"""Synthetic patient groups only; no allocation here is a scientific cohort decision."""

import hashlib
import json
import random
from collections import Counter
from dataclasses import replace

import pytest

from tinyusfm_research.data.manifest import ImageRecord, Partition
from tinyusfm_research.data.splitting import (
    apply_patient_assignments,
    assign_patient_groups,
    write_split_plan,
)
from tinyusfm_research.errors import ResearchIntegrityError


def image_record(tmp_path, image_id, patient_id, partition=Partition.DEVELOPMENT):
    return ImageRecord(
        image_id=image_id,
        patient_id=patient_id,
        partition=partition,
        image_path=tmp_path / f"{image_id}.png",
        image_sha256=hashlib.sha256(image_id.encode()).hexdigest(),
        source="synthetic-test-only",
        source_version="fixture-v1",
        modality="synthetic-rgb",
        width=8,
        height=8,
    )


def test_exact_patient_counts_replay_without_order_or_global_rng_dependence():
    patients = [f"synthetic-{index}" for index in range(12)]
    counts = {Partition.TARGET_SEED: 2, Partition.POOL: 7, Partition.TEST: 3}
    first = assign_patient_groups(patients, counts, seed=19)
    random.seed(999)
    random.random()
    second = assign_patient_groups(
        reversed(patients), dict(reversed(list(counts.items()))), seed=19
    )
    assert first == second
    assert Counter(first.values()) == counts
    assert set(first) == set(patients)
    assert assign_patient_groups(patients, counts, seed=20) != first


def test_existing_release_test_and_other_fixed_roles_are_preserved():
    assignments = assign_patient_groups(
        ("original-test", "source", "pool-a", "pool-b"),
        {Partition.TEST: 1, Partition.SOURCE_TRAIN: 1, Partition.POOL: 2},
        seed=7,
        fixed_assignments={"original-test": Partition.TEST, "source": Partition.SOURCE_TRAIN},
    )
    assert assignments["original-test"] is Partition.TEST
    assert assignments["source"] is Partition.SOURCE_TRAIN
    assert assignments["pool-a"] is assignments["pool-b"] is Partition.POOL


@pytest.mark.parametrize("patients", [[], ["same", "same"], [""], [" patient"], "patient", [None]])
def test_missing_ambiguous_or_duplicate_patient_ids_fail(patients):
    with pytest.raises(ResearchIntegrityError):
        assign_patient_groups(patients, {Partition.POOL: 1}, seed=1)


@pytest.mark.parametrize(
    "counts",
    [
        {},
        {"U0": 2},
        {Partition.POOL: True},
        {Partition.POOL: 2.0},
        {Partition.POOL: -1},
        {Partition.POOL: 1},
        {Partition.POOL: 3},
    ],
)
def test_counts_must_be_exact_explicit_nonnegative_integers(counts):
    with pytest.raises(ResearchIntegrityError):
        assign_patient_groups(("a", "b"), counts, seed=1)


@pytest.mark.parametrize("seed", [-1, 2**32, True, "42"])
def test_invalid_seed_rejected(seed):
    with pytest.raises(ResearchIntegrityError):
        assign_patient_groups(("a",), {Partition.POOL: 1}, seed=seed)


@pytest.mark.parametrize(
    "fixed",
    [
        {"unknown": Partition.TEST},
        {"a": Partition.TEST, "b": Partition.TEST},
        {"a": "T"},
    ],
)
def test_invalid_fixed_assignments_fail(fixed):
    with pytest.raises(ResearchIntegrityError):
        assign_patient_groups(
            ("a", "b"), {Partition.TEST: 1, Partition.POOL: 1}, seed=1, fixed_assignments=fixed
        )


def test_explicit_zero_role_count_is_permitted():
    plan = assign_patient_groups(("a", "b"), {Partition.TEST: 0, Partition.POOL: 2}, seed=3)
    assert set(plan.values()) == {Partition.POOL}


def test_explicit_empty_fixed_map_does_not_require_any_holdout():
    plan = assign_patient_groups(("a", "b"), {Partition.POOL: 2}, seed=3, fixed_assignments={})
    assert set(plan.values()) == {Partition.POOL}


def test_all_images_and_modalities_stay_with_their_patient(tmp_path):
    records = (
        image_record(tmp_path, "a-doppler", "a"),
        image_record(tmp_path, "a-bmode", "a"),
        image_record(tmp_path, "b-doppler", "b"),
    )
    manifest = apply_patient_assignments(records, {"a": Partition.TEST, "b": Partition.POOL})
    assert [record.partition for record in manifest.records] == [
        Partition.TEST,
        Partition.TEST,
        Partition.POOL,
    ]
    assert records[0].partition is Partition.DEVELOPMENT  # Input records are immutable.


@pytest.mark.parametrize("role", [Partition.TEST, Partition.SOURCE_EVALUATION])
def test_cannot_reassign_existing_assessment_patients(tmp_path, role):
    record = image_record(tmp_path, "original-assessment", "a", role)
    with pytest.raises(ResearchIntegrityError, match="assessment"):
        apply_patient_assignments((record,), {"a": Partition.SOURCE_TRAIN})
    retained = apply_patient_assignments((record,), {"a": role})
    assert retained.records == (record,)


@pytest.mark.parametrize("plan", [{}, {"unknown": Partition.POOL}, {"a": "U0"}])
def test_application_requires_exact_typed_patient_coverage(tmp_path, plan):
    record = image_record(tmp_path, "image", "a")
    with pytest.raises(ResearchIntegrityError):
        apply_patient_assignments((record,), plan)


def test_conflicting_original_groups_cannot_be_hidden_by_reassignment(tmp_path):
    first = image_record(tmp_path, "a-first", "a")
    second = replace(image_record(tmp_path, "a-second", "a"), partition=Partition.TEST)
    with pytest.raises(ResearchIntegrityError, match="patient spans partitions"):
        apply_patient_assignments((first, second), {"a": Partition.TEST})


def test_duplicate_images_across_patients_are_rejected_before_splitting(tmp_path):
    first = image_record(tmp_path, "first", "a")
    second = replace(image_record(tmp_path, "second", "b"), image_sha256=first.image_sha256)
    with pytest.raises(ResearchIntegrityError, match="identical image checksum"):
        apply_patient_assignments((first, second), {"a": Partition.TEST, "b": Partition.POOL})


def test_split_artifact_is_canonical_hashable_and_never_overwritten(tmp_path):
    plan = {"b": Partition.POOL, "a": Partition.TEST}
    path = tmp_path / "private" / "split.json"
    digest = write_split_plan(
        path, plan, seed=19, provenance_reference="synthetic-fixture-only", synthetic_only=True
    )
    original = path.read_bytes()
    assert digest == hashlib.sha256(original).hexdigest()
    document = json.loads(original)
    assert document["synthetic_only"] is True
    assert document["contains_labels"] is False
    assert document["patient_counts"] == {"T": 1, "U0": 1}
    second = tmp_path / "other.json"
    assert (
        write_split_plan(
            second,
            dict(reversed(list(plan.items()))),
            seed=19,
            provenance_reference="synthetic-fixture-only",
            synthetic_only=True,
        )
        == digest
    )
    with pytest.raises(FileExistsError):
        write_split_plan(
            path, plan, seed=20, provenance_reference="other-plan", synthetic_only=True
        )
    assert path.read_bytes() == original
