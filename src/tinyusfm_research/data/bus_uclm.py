"""Audit a user-supplied BUS-UCLM v3 release; no downloads or guessed CSV columns.

This pre-split audit reads labels for common cohort QC. Its rich output is restricted
audit metadata, never an active-learning selector input. Doppler flags alone do not
establish per-image Color Doppler or correct contour alignment.
"""

import csv
import hashlib
import json
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

from ..errors import ResearchIntegrityError
from .manifest import ImageRecord, Manifest, Partition
from .preprocessing import decode_rgb_mask

BUS_PALETTE = {(0, 0, 0): False, (255, 0, 0): True, (0, 255, 0): True}
SOURCE_URL = "https://data.mendeley.com/datasets/7fvgj4jsp7/3"


@dataclass(frozen=True)
class MetadataColumns:
    """Bindings to actual publisher CSV headers, supplied after inspecting the release."""

    image_name: str
    doppler: str
    marks: str
    combined: str

    def __post_init__(self):
        values = tuple(asdict(self).values())
        if any(not isinstance(v, str) or not v.strip() for v in values):
            raise ResearchIntegrityError("All publisher CSV column bindings must be explicit")
        if len(set(values)) != len(values):
            raise ResearchIntegrityError("Metadata column bindings must be distinct")


def _rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames
        if not headers or any(not h.strip() for h in headers) or len(set(headers)) != len(headers):
            raise ResearchIntegrityError("CSV headers must be nonempty and unique")
        rows = list(reader)
    if any(None in row or any(v is None for v in row.values()) for row in rows):
        raise ResearchIntegrityError("CSV rows must match their headers exactly")
    return headers, rows


def _flag(value: str, true_value: str, false_value: str) -> bool:
    if value == true_value:
        return True
    if value == false_value:
        return False
    raise ResearchIntegrityError(f"Undeclared metadata flag value: {value!r}")


def _reviews(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    headers, rows = _rows(path)
    expected = {
        "image_name",
        "color_doppler_confirmed",
        "pair_alignment_confirmed",
        "review_reference",
    }
    if set(headers) != expected:
        raise ResearchIntegrityError("Use the documented project visual-review CSV schema")
    result = {}
    for row in rows:
        name = row["image_name"]
        if name in result or not row["review_reference"].strip():
            raise ResearchIntegrityError("Visual reviews need unique image names and a reference")
        _flag(row["color_doppler_confirmed"], "true", "false")
        _flag(row["pair_alignment_confirmed"], "true", "false")
        result[name] = row
    return result


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class AuditedPair:
    image_id: str
    patient_id: str | None
    image_path: Path
    mask_path: Path | None
    image_sha256: str
    mask_sha256: str | None
    width: int
    height: int
    eligible: bool
    exclusion_reasons: tuple[str, ...]
    review_reference: str | None


@dataclass(frozen=True)
class BusAudit:
    pairs: tuple[AuditedPair, ...]
    metadata_sha256: str
    review_sha256: str | None
    bindings: MetadataColumns
    true_value: str
    false_value: str
    orphan_masks: tuple[str, ...]
    synthetic_only: bool

    @property
    def eligible_pairs(self) -> tuple[AuditedPair, ...]:
        return tuple(pair for pair in self.pairs if pair.eligible)

    def document(self) -> dict:
        return {
            "dataset": "BUS-UCLM",
            "version": 3,
            "source": SOURCE_URL,
            "license": "CC-BY-4.0",
            "synthetic_only": self.synthetic_only,
            "scientific_results": False,
            "partition_status": "not_assigned",
            "mask_definition": "red malignant and green benign union; black background",
            "counts": {
                "local_images": len(self.pairs),
                "eligible_images": len(self.eligible_pairs),
                "eligible_patients": len({p.patient_id for p in self.eligible_pairs}),
            },
            "metadata_sha256": self.metadata_sha256,
            "review_sha256": self.review_sha256,
            "metadata_columns": asdict(self.bindings),
            "flag_values": {"true": self.true_value, "false": self.false_value},
            "orphan_masks": list(self.orphan_masks),
            "records": [
                {
                    **asdict(pair),
                    "image_path": str(pair.image_path),
                    "mask_path": str(pair.mask_path) if pair.mask_path else None,
                }
                for pair in self.pairs
            ],
        }


def audit_bus_uclm(
    image_dir: Path,
    mask_dir: Path,
    metadata_csv: Path,
    *,
    columns: MetadataColumns,
    true_value: str,
    false_value: str,
    reviews_csv: Path | None = None,
    synthetic_only: bool = False,
) -> BusAudit:
    """Inspect native pairs and conservatively exclude B-mode, marks, mixed panels.

    Published grouping is a four-letter patient prefix. No split roles are assigned.
    A project review must confirm Color Doppler and contour alignment for eligibility.
    No masks are fabricated, including when a normal-image mask is absent.
    """
    if type(synthetic_only) is not bool or not isinstance(columns, MetadataColumns):
        raise ResearchIntegrityError("Explicit typed audit arguments are required")
    if not true_value or not false_value or true_value == false_value:
        raise ResearchIntegrityError("Distinct nonempty publisher flag encodings are required")
    for directory in (image_dir, mask_dir):
        if not directory.is_dir():
            raise ResearchIntegrityError(f"Release directory unavailable: {directory}")
    headers, rows = _rows(metadata_csv)
    if not set(asdict(columns).values()).issubset(headers):
        raise ResearchIntegrityError("Declared publisher CSV columns do not exist")
    metadata = {}
    for row in rows:
        name = row[columns.image_name]
        if name in metadata or Path(name).name != name or "\\" in name:
            raise ResearchIntegrityError("CSV filenames must be unique basenames")
        metadata[name] = row
    images = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    if not images:
        raise ResearchIntegrityError("No release PNG images found; no synthetic fallback")
    names = {p.name for p in images}
    if set(metadata) != names:
        raise ResearchIntegrityError("Image inventory and publisher metadata must match exactly")
    reviews = _reviews(reviews_csv)
    if not set(reviews).issubset(names):
        raise ResearchIntegrityError("Visual reviews reference unknown release images")
    pairs = []
    for image_path in images:
        row = metadata[image_path.name]
        reasons = []
        match = re.fullmatch(r"([A-Za-z]{4})_[0-9]+\.png", image_path.name, flags=re.IGNORECASE)
        patient = f"bus_uclm:{match[1]}" if match else None
        if patient is None:
            reasons.append("unverified_patient_filename")
        if not _flag(row[columns.doppler], true_value, false_value):
            reasons.append("not_doppler_metadata")
        if _flag(row[columns.marks], true_value, false_value):
            reasons.append("visible_marks_require_separate_reviewed_policy")
        if _flag(row[columns.combined], true_value, false_value):
            reasons.append("combined_panels_not_mapped")
        review = reviews.get(image_path.name)
        if review is None:
            reasons.append("visual_color_doppler_and_alignment_review_missing")
        else:
            if review["color_doppler_confirmed"] != "true":
                reasons.append("color_doppler_not_confirmed")
            if review["pair_alignment_confirmed"] != "true":
                reasons.append("contour_alignment_not_confirmed")
        width = height = 0
        try:
            with Image.open(image_path) as image:
                image.load()
                if image.format != "PNG":
                    raise ValueError("unexpected file format")
                width, height = image.size
                if image.mode != "RGB":
                    reasons.append("source_image_not_rgb")
        except (OSError, ValueError):
            reasons.append("unreadable_image")
        mask_path = mask_dir / image_path.name
        mask_hash = None
        if not mask_path.is_file():
            reasons.append("missing_expert_mask")
            mask_path = None
        else:
            mask_hash = sha256(mask_path)
            try:
                with Image.open(mask_path) as mask:
                    mask.load()
                    if mask.format != "PNG" or mask.mode != "RGB":
                        raise ValueError("expected declared RGB PNG class mask")
                    if mask.size != (width, height):
                        reasons.append("native_image_mask_shape_mismatch")
                    decode_rgb_mask(np.array(mask), color_to_foreground=BUS_PALETTE)
            except (OSError, ValueError):
                reasons.append("invalid_expert_mask")
        pairs.append(
            AuditedPair(
                image_path.name,
                patient,
                image_path.resolve(),
                mask_path.resolve() if mask_path else None,
                sha256(image_path),
                mask_hash,
                width,
                height,
                not reasons,
                tuple(reasons),
                review["review_reference"] if review else None,
            )
        )
    # Duplicate records cannot be used to manufacture independent patients.
    hash_owners = {}
    seen_hashes = set()
    for index, pair in enumerate(pairs):
        if pair.patient_id:
            owner = hash_owners.setdefault(pair.image_sha256, pair.patient_id)
            if owner != pair.patient_id:
                raise ResearchIntegrityError("Duplicate bytes assigned different BUS patients")
            if pair.image_sha256 in seen_hashes:
                pairs[index] = replace(
                    pair,
                    eligible=False,
                    exclusion_reasons=(
                        *pair.exclusion_reasons,
                        "duplicate_image_bytes_within_patient",
                    ),
                )
            seen_hashes.add(pair.image_sha256)
    orphans = tuple(
        sorted(
            p.name
            for p in mask_dir.iterdir()
            if p.is_file() and p.suffix.lower() == ".png" and p.name not in names
        )
    )
    return BusAudit(
        tuple(pairs),
        sha256(metadata_csv),
        sha256(reviews_csv) if reviews_csv else None,
        columns,
        true_value,
        false_value,
        orphans,
        synthetic_only,
    )


def manifest_from_audit(
    audit: BusAudit,
    assignments: dict[str, Partition],
) -> tuple[Manifest, dict[str, Path], dict[str, str]]:
    """Only explicit patient assignments turn audited eligible pairs into a split manifest."""
    patients = {p.patient_id for p in audit.eligible_pairs}
    if not patients or set(assignments) != patients:
        raise ResearchIntegrityError(
            "Assign exactly all eligible verified patients; no default splits"
        )
    records, labels, hashes = [], {}, {}
    for pair in audit.eligible_pairs:
        records.append(
            ImageRecord(
                pair.image_id,
                pair.patient_id,
                assignments[pair.patient_id],
                pair.image_path,
                pair.image_sha256,
                "BUS-UCLM" if not audit.synthetic_only else "synthetic-BUS-schema",
                "3",
                "color_doppler" if not audit.synthetic_only else "synthetic-rgb",
                pair.width,
                pair.height,
            )
        )
        labels[pair.image_id] = pair.mask_path
        hashes[pair.image_id] = pair.mask_sha256
    return Manifest(tuple(records)), labels, hashes


def write_audit(audit: BusAudit, path: Path) -> None:
    """Never overwrite an earlier audit or publish its label-bearing records to selection."""
    payload = json.dumps(audit.document(), indent=2, sort_keys=True, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
