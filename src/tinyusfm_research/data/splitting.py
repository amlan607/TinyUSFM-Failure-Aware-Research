"""Explicit-count, patient-level partition planning without labels or invented identities.

The caller must supply globally reconciled patient IDs and the approved integer allocation.
These helpers do not infer patient identity, approve cohort eligibility, choose ratios, or
stratify on hidden diagnoses/masks. Preserve release holdouts using ``fixed_assignments``.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from tinyusfm_research.errors import ResearchIntegrityError

from .manifest import ImageRecord, Manifest, Partition


def _validate_seed(seed: int) -> None:
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ResearchIntegrityError("seed must be an integer in [0, 2**32)")


def _patient_ids(patient_ids: Iterable[str]) -> tuple[str, ...]:
    if isinstance(patient_ids, (str, bytes)):
        raise ResearchIntegrityError("supply patient IDs as a collection, not one string")
    ids = tuple(patient_ids)
    if not ids or any(
        not isinstance(item, str) or not item.strip() or item != item.strip() for item in ids
    ):
        raise ResearchIntegrityError("patient IDs must be nonempty trimmed strings")
    if len(set(ids)) != len(ids):
        raise ResearchIntegrityError("patient IDs must be unique; pass one entry per patient")
    return tuple(sorted(ids))


def _assignments(
    assignments: Mapping[str, Partition], *, allow_empty: bool = False
) -> dict[str, Partition]:
    if not isinstance(assignments, Mapping):
        raise ResearchIntegrityError("patient assignments must be an explicit mapping")
    if not assignments and allow_empty:
        return {}
    ids = _patient_ids(assignments)
    if any(not isinstance(assignments[patient], Partition) for patient in ids):
        raise ResearchIntegrityError("assignment roles must be explicit Partition values")
    return {patient: assignments[patient] for patient in ids}


def assign_patient_groups(
    patient_ids: Iterable[str],
    counts: Mapping[Partition, int],
    *,
    seed: int,
    fixed_assignments: Mapping[str, Partition] | None = None,
) -> dict[str, Partition]:
    """Plan group assignments using exact approved counts, including fixed holdouts.

    ``counts`` are total patient counts, not numbers to add after fixed assignments.
    For a release with an existing test cohort, pass its patient IDs with role TEST
    in ``fixed_assignments``. Other source/development/test roles can also be fixed.
    Input order and global RNG state do not affect the assignment. No mask is read.
    """
    _validate_seed(seed)
    ids = _patient_ids(patient_ids)
    if not isinstance(counts, Mapping) or not counts:
        raise ResearchIntegrityError("explicit partition counts are required")
    if any(not isinstance(role, Partition) for role in counts):
        raise ResearchIntegrityError("count keys must be explicit Partition values")
    if any(type(count) is not int or count < 0 for count in counts.values()):
        raise ResearchIntegrityError("partition counts must be nonnegative integers")
    if sum(counts.values()) != len(ids):
        raise ResearchIntegrityError("partition counts must sum to the available patient count")

    fixed = {} if fixed_assignments is None else _assignments(fixed_assignments, allow_empty=True)
    if not set(fixed).issubset(ids):
        raise ResearchIntegrityError("fixed assignments contain unknown patients")
    fixed_counts = Counter(fixed.values())
    if any(count > counts.get(role, 0) for role, count in fixed_counts.items()):
        raise ResearchIntegrityError("fixed assignments exceed an explicitly requested count")

    remaining = [patient for patient in ids if patient not in fixed]
    random.Random(seed).shuffle(remaining)
    result = dict(fixed)
    start = 0
    for role in sorted(counts, key=lambda item: item.value):
        length = counts[role] - fixed_counts[role]
        for patient in remaining[start : start + length]:
            result[patient] = role
        start += length
    return {patient: result[patient] for patient in ids}


def apply_patient_assignments(
    records: Sequence[ImageRecord], assignments: Mapping[str, Partition]
) -> Manifest:
    """Apply complete assignments, retaining all images/modalities of each patient.

    Existing source/target assessment patients cannot change role. Original patient,
    image-ID, path and checksum independence is checked before reassignment so a bad
    manifest cannot be repaired by moving conflicting records into the same role.
    """
    original = Manifest(tuple(records))
    planned = _assignments(assignments)
    patients = {record.patient_id for record in original.records}
    if set(planned) != patients:
        raise ResearchIntegrityError("assignments must cover exactly the manifest's patients")
    protected = {Partition.TEST, Partition.SOURCE_EVALUATION}
    for record in original.records:
        if record.partition in protected and planned[record.patient_id] != record.partition:
            raise ResearchIntegrityError("existing assessment patients cannot change partition")
    return Manifest(
        tuple(replace(record, partition=planned[record.patient_id]) for record in original.records)
    )


def write_split_plan(
    path: Path,
    assignments: Mapping[str, Partition],
    *,
    seed: int,
    provenance_reference: str,
    synthetic_only: bool,
) -> str:
    """Write a canonical private split record without overwriting an existing plan.

    Returns the file's SHA-256. Keep real patient assignments in ignored private-data
    storage. ``provenance_reference`` identifies the supplied grouping/allocation
    decision; it does not claim independently verified identity or protocol approval.
    """
    _validate_seed(seed)
    planned = _assignments(assignments)
    if not isinstance(provenance_reference, str) or not provenance_reference.strip():
        raise ResearchIntegrityError("a grouping/allocation provenance reference is required")
    if type(synthetic_only) is not bool:
        raise ResearchIntegrityError("synthetic_only must be an explicit boolean")
    counts = Counter(role.value for role in planned.values())
    document = {
        "schema_version": 1,
        "artifact_type": "patient_partition_plan",
        "unit": "patient",
        "contains_labels": False,
        "synthetic_only": synthetic_only,
        "seed": seed,
        "provenance_reference": provenance_reference,
        "patient_counts": dict(sorted(counts.items())),
        "assignments": {patient: role.value for patient, role in planned.items()},
    }
    encoded = (json.dumps(document, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(encoded)
    return hashlib.sha256(encoded).hexdigest()
