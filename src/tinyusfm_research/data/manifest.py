"""Immutable, explicitly grouped image manifests without annotation content.

Patient IDs must be globally reconciled across sources and modalities before use.
Checksums catch exact duplicates; they do not establish patient independence.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from tinyusfm_research.errors import ResearchIntegrityError


class Partition(str, Enum):
    SOURCE_TRAIN = "S_lab"
    SOURCE_EVALUATION = "S_eval"
    DEVELOPMENT = "D_dev"
    STOPPING = "V_stop"
    CALIBRATION = "V_cal"
    TARGET_SEED = "L_seed"
    POOL = "U0"
    TEST = "T"


@dataclass(frozen=True)
class CandidateImage:
    """Allowlisted selection view: no mask path, diagnosis or true quality.

    Cohort auditing must also remove diagnosis-bearing names and contour overlays;
    this schema cannot infer whether an image or filename reveals a hidden label.
    """

    image_id: str
    patient_id: str
    image_path: Path


@dataclass(frozen=True)
class ImageRecord:
    image_id: str
    patient_id: str
    partition: Partition
    image_path: Path
    image_sha256: str
    source: str
    source_version: str
    modality: str
    width: int
    height: int

    def __post_init__(self) -> None:
        for name in ("image_id", "patient_id", "source", "source_version", "modality"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip() or value != value.strip():
                raise ResearchIntegrityError(f"{name} must be a nonempty trimmed string")
        if not isinstance(self.partition, Partition):
            raise ResearchIntegrityError("partition must be an explicit Partition")
        if not isinstance(self.image_path, Path) or not self.image_path.is_absolute():
            raise ResearchIntegrityError("image_path must be an absolute Path")
        if not isinstance(self.image_sha256, str) or not re.fullmatch(
            r"[0-9a-f]{64}", self.image_sha256
        ):
            raise ResearchIntegrityError("image_sha256 must be a lowercase SHA-256")
        for value in (self.width, self.height):
            if type(value) is not int or value <= 0:
                raise ResearchIntegrityError("image dimensions must be positive integers")


@dataclass(frozen=True)
class Manifest:
    records: tuple[ImageRecord, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.records, tuple) or not self.records:
            raise ResearchIntegrityError("manifest requires a nonempty tuple of image records")
        seen_ids: set[str] = set()
        patient_roles: dict[str, Partition] = {}
        hash_owners: dict[str, str] = {}
        path_owners: dict[Path, str] = {}
        for record in self.records:
            if not isinstance(record, ImageRecord):
                raise ResearchIntegrityError("manifest entries must be ImageRecord instances")
            if record.image_id in seen_ids:
                raise ResearchIntegrityError(f"duplicate image ID: {record.image_id}")
            seen_ids.add(record.image_id)
            prior_role = patient_roles.setdefault(record.patient_id, record.partition)
            if prior_role != record.partition:
                raise ResearchIntegrityError(f"patient spans partitions: {record.patient_id}")
            owner = hash_owners.setdefault(record.image_sha256, record.patient_id)
            if owner != record.patient_id:
                raise ResearchIntegrityError(
                    "identical image checksum assigned to different patients"
                )
            path = record.image_path.resolve()
            path_owner = path_owners.setdefault(path, record.image_id)
            if path_owner != record.image_id:
                raise ResearchIntegrityError("one image path assigned multiple image IDs")

    def by_id(self, image_id: str) -> ImageRecord:
        for record in self.records:
            if record.image_id == image_id:
                return record
        raise ResearchIntegrityError(f"unknown image ID: {image_id}")

    def selection_view(self) -> tuple[CandidateImage, ...]:
        """Expose the initial pool only; caller must remove already revealed patients."""
        return tuple(
            CandidateImage(record.image_id, record.patient_id, record.image_path)
            for record in self.records
            if record.partition == Partition.POOL
        )

    @classmethod
    def load_jsonl(cls, path: Path, *, image_root: Path) -> Manifest:
        """Read an exact-schema JSONL manifest; image paths must stay under image_root."""

        def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
            result: dict[str, object] = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"duplicate manifest key: {key}")
                result[key] = value
            return result

        fields = set(ImageRecord.__dataclass_fields__)
        records = []
        base = image_root.resolve()
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line, object_pairs_hook=unique_object)
                    if not isinstance(row, dict) or set(row) != fields:
                        raise ValueError("manifest fields do not match the exact image schema")
                    if not isinstance(row["image_path"], str):
                        raise ValueError("image_path must be a string")
                    resolved = (base / row["image_path"]).resolve()
                    if not resolved.is_relative_to(base):
                        raise ValueError("image path escapes image_root")
                    row["image_path"] = resolved
                    row["partition"] = Partition(row["partition"])
                    records.append(ImageRecord(**row))
                except (TypeError, ValueError) as exc:
                    raise ResearchIntegrityError(
                        f"invalid manifest line {line_number}: {exc}"
                    ) from exc
        return cls(tuple(records))

    def verify_image_files(self) -> None:
        """Verify byte identity before a run; no images are decoded or masks accessed."""
        for record in self.records:
            digest = hashlib.sha256(record.image_path.read_bytes()).hexdigest()
            if digest != record.image_sha256:
                raise ResearchIntegrityError(f"image checksum mismatch: {record.image_id}")
