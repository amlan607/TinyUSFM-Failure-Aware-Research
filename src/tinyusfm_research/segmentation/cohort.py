"""Bind an explicitly reviewed Color Doppler cohort without opening any expert mask.

``color_doppler`` is the canonical manifest modality. Review records are accountable
investigator declarations, not automated proof of clinical eligibility, licensing,
patient identity, source release or expert image-mask registration.
"""

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator

from tinyusfm_research.config import StrictConfig
from tinyusfm_research.data.labels import RestrictedLabelStore
from tinyusfm_research.data.manifest import Manifest, Partition
from tinyusfm_research.errors import ResearchIntegrityError

from .config import BaselineConfig, Digest

Trimmed = Annotated[str, Field(min_length=1)]
Version = Annotated[int, Field(ge=1, le=1)]


class _TrimmedConfig(StrictConfig):
    @field_validator("*", mode="before")
    @classmethod
    def trimmed_strings(cls, value):
        if isinstance(value, str) and (not value.strip() or value != value.strip()):
            raise ValueError("Evidence strings must be nonempty and trimmed")
        return value


class _ReviewRecord(_TrimmedConfig):
    image_id: Trimmed
    patient_id: Trimmed
    image_sha256: Digest
    mask_sha256: Digest
    color_doppler_confirmed: Literal[True]
    alignment_reviewed: Literal[True]
    contour_leakage_excluded: Literal[True]

    @field_validator(
        "color_doppler_confirmed", "alignment_reviewed", "contour_leakage_excluded", mode="before"
    )
    @classmethod
    def actual_boolean(cls, value):
        if value is not True:
            raise ValueError("Each review decision must be the JSON boolean true")
        return value


class _Review(_TrimmedConfig):
    schema_version: Version
    task: Literal["color_doppler_binary_lesion"]
    anatomy: Literal["breast", "ovary"]
    source: Literal["BUS-UCLM", "MMOTU-2D"]
    approval_reference: Trimmed
    patient_grouping_reference: Trimmed
    dataset_version_reference: Trimmed
    license_reference: Trimmed
    manifest_sha256: Digest
    mask_index_sha256: Digest
    records: Annotated[list[_ReviewRecord], Field(min_length=1)]


class _MaskRecord(_TrimmedConfig):
    image_id: Trimmed
    mask_path: Trimmed
    sha256: Digest


class _MaskIndex(_TrimmedConfig):
    schema_version: Version
    records: Annotated[list[_MaskRecord], Field(min_length=1)]


def _unique_object(pairs):
    output = {}
    for key, value in pairs:
        if key in output:
            raise ResearchIntegrityError("Duplicate key in cohort evidence JSON")
        output[key] = value
    return output


def _pinned_json(path: Path, expected: str):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ResearchIntegrityError("Cohort evidence changed after configuration verification")
    try:
        return json.loads(payload, object_pairs_hook=_unique_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ResearchIntegrityError("Cohort evidence must be valid UTF-8 JSON") from exc


def _by_id(records, *, description: str):
    output = {}
    for record in records:
        if record.image_id in output:
            raise ResearchIntegrityError(f"Duplicate image ID in {description}")
        output[record.image_id] = record
    return output


def load_reviewed_cohort(
    config: BaselineConfig, root: Path, evidence: dict
) -> tuple[Manifest, RestrictedLabelStore, dict[str, str], dict]:
    """Preflight pinned cohort metadata before model construction or label access.

    ``evidence`` must be the result of ``config.require_research_evidence(root)``.
    Dataset-level source/version declarations must be independently reviewed, rather
    than inferred from the pre-existing BUS manifest generator's version default.
    Actual mask hashes and native registration are checked on authorized dataset reads.
    """
    if not isinstance(config, BaselineConfig):
        raise ResearchIntegrityError("Use the strict baseline configuration")
    root = root.resolve(strict=True)
    names = {"protocol", "encoder", "manifest", "mask_index", "cohort_review"}
    if (
        not isinstance(evidence, dict)
        or set(evidence) != {"files", "sha256"}
        or not isinstance(evidence["files"], dict)
        or not isinstance(evidence["sha256"], dict)
        or set(evidence["files"]) != names
        or set(evidence["sha256"]) != names
    ):
        raise ResearchIntegrityError("Complete hash-pinned research evidence is required")
    expected = {
        "protocol": config.protocol.document,
        "encoder": config.encoder.artifact,
        "manifest": config.data.manifest,
        "mask_index": config.data.mask_index,
        "cohort_review": config.data.cohort_review,
    }
    files = {}
    for name, specification in expected.items():
        supplied = evidence["files"][name]
        if (
            specification is None
            or not isinstance(supplied, str)
            or not Path(supplied).is_absolute()
            or (root / specification.path).resolve() != Path(supplied).resolve()
            or evidence["sha256"][name] != specification.sha256
        ):
            raise ResearchIntegrityError("Research evidence is not bound to this configuration")
        files[name] = Path(supplied)
    manifest_path = files["manifest"]
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != evidence["sha256"]["manifest"]:
        raise ResearchIntegrityError("Manifest changed after configuration verification")
    manifest = Manifest.load_jsonl(manifest_path, image_root=root / config.data.image_root)
    # Detect ordinary concurrent changes while the existing manifest reader runs.
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != evidence["sha256"]["manifest"]:
        raise ResearchIntegrityError("Manifest changed during loading")
    try:
        review = _Review.model_validate(
            _pinned_json(files["cohort_review"], evidence["sha256"]["cohort_review"])
        )
        index = _MaskIndex.model_validate(
            _pinned_json(files["mask_index"], evidence["sha256"]["mask_index"])
        )
    except ValueError as exc:
        raise ResearchIntegrityError("Invalid strict cohort review or mask-index schema") from exc
    if (
        review.manifest_sha256 != evidence["sha256"]["manifest"]
        or review.mask_index_sha256 != evidence["sha256"]["mask_index"]
    ):
        raise ResearchIntegrityError("Review does not identify this manifest and mask index")
    if review.anatomy != config.data.anatomy or review.source != config.data.source:
        raise ResearchIntegrityError("Review must bind the configured anatomical task and dataset")
    reviewed = _by_id(review.records, description="cohort review")
    masks = _by_id(index.records, description="mask index")
    image_ids = {record.image_id for record in manifest.records}
    if set(reviewed) != image_ids or set(masks) != image_ids:
        raise ResearchIntegrityError(
            "Manifest, review and mask index must contain exactly the same IDs"
        )
    mask_root = (root / config.data.mask_root).resolve(strict=True)
    paths, hashes = {}, {}
    for record in manifest.records:
        decision, mask = reviewed[record.image_id], masks[record.image_id]
        if record.modality != "color_doppler":
            raise ResearchIntegrityError("Only the canonical color_doppler modality is eligible")
        if record.source != config.data.source:
            raise ResearchIntegrityError(
                "Do not mix dataset sources or organs within this baseline"
            )
        if (
            decision.patient_id != record.patient_id
            or decision.image_sha256 != record.image_sha256
            or decision.mask_sha256 != mask.sha256
        ):
            raise ResearchIntegrityError(
                "Review patient/image/mask identity differs from the cohort"
            )
        relative = Path(mask.mask_path)
        resolved = (mask_root / relative).resolve()
        if (
            relative.is_absolute()
            or not resolved.is_relative_to(mask_root)
            or resolved == mask_root
            or not resolved.is_file()
        ):
            raise ResearchIntegrityError("Mask paths must identify existing files within mask_root")
        paths[record.image_id], hashes[record.image_id] = resolved, mask.sha256
    required_roles = {Partition(value) for value in config.data.train_partitions}
    required_roles.add(Partition(config.data.validation_partition))
    present_roles = {record.partition for record in manifest.records}
    if not required_roles.issubset(present_roles):
        raise ResearchIntegrityError("Every configured training role and V_stop must be nonempty")
    manifest.verify_image_files()  # Image bytes only; never opens a mask or reveals a label.
    store = RestrictedLabelStore(
        manifest,
        paths,
        method_id="tinyusfm_baseline",
        assessment_locked=config.protocol.holdout_locked,
    )
    declarations = review.model_dump(exclude={"records", "manifest_sha256", "mask_index_sha256"})
    provenance = {
        "evidence_files": {name: str(path) for name, path in files.items()},
        "evidence_sha256": dict(evidence["sha256"]),
        "cohort_declarations": declarations,
        "declarations_are_independent_verification": False,
        "canonical_modality": "color_doppler",
        "images": len(manifest.records),
        "patients": len({record.patient_id for record in manifest.records}),
        "patient_counts_by_partition": {
            role.value: len({r.patient_id for r in manifest.records if r.partition == role})
            for role in sorted(present_roles, key=lambda role: role.value)
        },
    }
    return manifest, store, hashes, provenance
