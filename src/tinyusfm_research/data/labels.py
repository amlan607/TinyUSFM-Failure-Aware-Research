"""Method-local label ledger and role checks, not an operating-system security boundary.

Keep the label store out of selector objects/processes. Access to Python private state
or the raw filesystem can bypass these software checks. Persist returned events in the
experiment's structured logger; this in-memory object is not a durable audit database.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Mapping

from tinyusfm_research.errors import ResearchIntegrityError

from .manifest import CandidateImage, ImageRecord, Manifest, Partition


class LabelPurpose(str, Enum):
    TRAINING = "training"
    DEVELOPMENT = "development"
    STOPPING = "stopping"
    CALIBRATION = "calibration"
    EVALUATION = "evaluation"


@dataclass(frozen=True)
class RevealEvent:
    method_id: str
    round_index: int
    patient_ids: tuple[str, ...]
    image_ids: tuple[str, ...]


@dataclass(frozen=True)
class LabelAccess:
    method_id: str
    image_id: str
    patient_id: str
    partition: str
    purpose: str


class RestrictedLabelStore:
    """One instance per independent method/repeat; no shared reveal state."""

    def __init__(
        self,
        manifest: Manifest,
        label_paths: Mapping[str, Path],
        *,
        method_id: str,
        assessment_locked: bool = False,
    ) -> None:
        if not isinstance(method_id, str) or not method_id.strip():
            raise ResearchIntegrityError("method_id is required")
        if type(assessment_locked) is not bool:
            raise ResearchIntegrityError("assessment_locked must be boolean")
        for image_id, label_path in label_paths.items():
            manifest.by_id(image_id)
            if not isinstance(label_path, Path) or not label_path.is_absolute():
                raise ResearchIntegrityError("label paths must be absolute Path instances")
        self._manifest = manifest
        self._label_paths = dict(label_paths)
        self._method_id = method_id
        self._assessment_locked = assessment_locked
        self._revealed: set[str] = set()
        self._reveals: list[RevealEvent] = []
        self._accesses: list[LabelAccess] = []

    @property
    def reveals(self) -> tuple[RevealEvent, ...]:
        return tuple(self._reveals)

    def validate_binding(self, record: ImageRecord) -> None:
        """Reject a supervised view paired with a different patient/split/file manifest."""
        if not isinstance(record, ImageRecord) or self._manifest.by_id(record.image_id) != record:
            raise ResearchIntegrityError(
                "Image record differs from the label-store manifest binding"
            )

    @property
    def accesses(self) -> tuple[LabelAccess, ...]:
        return tuple(self._accesses)

    @property
    def revealed_patient_count(self) -> int:
        return len(self._revealed)

    @property
    def revealed_mask_count(self) -> int:
        return sum(len(event.image_ids) for event in self._reveals)

    def selection_view(self) -> tuple[CandidateImage, ...]:
        return tuple(
            record
            for record in self._manifest.selection_view()
            if record.patient_id not in self._revealed
        )

    def reveal(
        self, patient_ids: tuple[str, ...], *, round_index: int, patient_budget: int
    ) -> RevealEvent:
        """Commit a whole patient batch atomically under a cumulative query budget.

        Round numbers must increase strictly; one call commits the complete batch.
        The caller must persist selected IDs/scores before this reveal operation.
        """
        if type(round_index) is not int or round_index < 0:
            raise ResearchIntegrityError("round_index must be a nonnegative integer")
        if type(patient_budget) is not int or patient_budget < 0:
            raise ResearchIntegrityError("patient_budget must be a nonnegative integer")
        if not isinstance(patient_ids, tuple) or not patient_ids:
            raise ResearchIntegrityError("a nonempty tuple of patient IDs is required")
        if any(not isinstance(item, str) or not item for item in patient_ids):
            raise ResearchIntegrityError("patient IDs must be nonempty strings")
        if len(set(patient_ids)) != len(patient_ids):
            raise ResearchIntegrityError("a patient cannot be selected twice in a batch")
        if self._reveals and round_index <= self._reveals[-1].round_index:
            raise ResearchIntegrityError("query round must increase strictly")
        if self._revealed.intersection(patient_ids):
            raise ResearchIntegrityError("a patient has already been revealed")
        if len(self._revealed) + len(patient_ids) > patient_budget:
            raise ResearchIntegrityError("cumulative patient query budget exceeded")
        all_patients = {record.patient_id for record in self._manifest.records}
        pool_patients = {
            record.patient_id
            for record in self._manifest.records
            if record.partition == Partition.POOL
        }
        if not set(patient_ids).issubset(all_patients):
            raise ResearchIntegrityError("unknown selected patient")
        if not set(patient_ids).issubset(pool_patients):
            raise ResearchIntegrityError("only pool patients may be revealed")
        selected_records = tuple(
            record for record in self._manifest.records if record.patient_id in patient_ids
        )
        # Preflight every mask before mutating reveal state; no partial patient labels.
        for record in selected_records:
            self._existing_path(record.image_id)
        event = RevealEvent(
            self._method_id,
            round_index,
            patient_ids,
            tuple(record.image_id for record in selected_records),
        )
        self._revealed.update(patient_ids)
        self._reveals.append(event)
        return event

    def _existing_path(self, image_id: str) -> Path:
        path = self._label_paths.get(image_id)
        if path is None or not path.is_file():
            raise ResearchIntegrityError(f"verified label file unavailable: {image_id}")
        return path

    def access_path(self, image_id: str, *, purpose: LabelPurpose) -> Path:
        """Return a permitted label path and account for its successful use."""
        if not isinstance(purpose, LabelPurpose):
            raise ResearchIntegrityError("purpose must be an explicit LabelPurpose")
        record = self._manifest.by_id(image_id)
        roles = {
            LabelPurpose.TRAINING: {Partition.SOURCE_TRAIN, Partition.TARGET_SEED},
            LabelPurpose.DEVELOPMENT: {Partition.DEVELOPMENT},
            LabelPurpose.STOPPING: {Partition.STOPPING},
            LabelPurpose.CALIBRATION: {Partition.CALIBRATION},
            LabelPurpose.EVALUATION: {Partition.SOURCE_EVALUATION, Partition.TEST},
        }
        allowed = record.partition in roles[purpose]
        if purpose == LabelPurpose.TRAINING and record.partition == Partition.POOL:
            allowed = record.patient_id in self._revealed
        if purpose == LabelPurpose.EVALUATION and not self._assessment_locked:
            allowed = False
        if not allowed:
            raise ResearchIntegrityError(
                f"label access denied: {record.partition.value} for {purpose.value}"
            )
        path = self._existing_path(image_id)
        self._accesses.append(
            LabelAccess(
                self._method_id,
                image_id,
                record.patient_id,
                record.partition.value,
                purpose.value,
            )
        )
        return path
