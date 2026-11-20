"""Runnable local dataset audit and explicitly synthetic data-pipeline smoke check."""

import argparse
import csv
import json
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import yaml
from PIL import Image
from pydantic import BaseModel, ConfigDict

from ..config import _UniqueLoader
from ..errors import ResearchIntegrityError
from ..reproducibility import seed_everything
from .bus_uclm import MetadataColumns, audit_bus_uclm, manifest_from_audit, write_audit
from .labels import LabelPurpose, RestrictedLabelStore
from .manifest import Partition
from .paired import PairedSegmentationDataset, build_paired_dataloader
from .splitting import assign_patient_groups, write_split_plan
from .transforms import BUS_UCLM_MASK_DECODER, PairTransform
from .visualization import save_preprocessing_panel


class BusEngineeringConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    dataset: Literal["bus_uclm_v3"]
    image_dir: str
    mask_dir: str
    metadata_csv: str | None
    review_csv: str | None
    metadata_columns: dict[str, str | None]
    flag_true: str | None
    flag_false: str | None
    size: list[int]
    normalization: Literal["tinyusfm_imagenet"]
    augmentation: Literal["none"]

    def transform(self) -> PairTransform:
        return PairTransform(size=tuple(self.size))


def _output(root: Path, output: Path) -> Path:
    path = (root / output).resolve()
    allowed = ((root / "reports").resolve(), (root / "data/processed").resolve())
    if not path.is_relative_to(root) or not any(
        path.is_relative_to(base) and path != base for base in allowed
    ):
        raise ResearchIntegrityError(
            "Write private dataset artifacts under reports/ or data/processed/"
        )
    return path


def synthetic_smoke(output: Path, *, seed: int = 42) -> dict:
    """Four invented software fixture groups, explicitly not medical study patients."""
    seed_everything(seed)
    output.mkdir(parents=True, exist_ok=False)
    images, masks = output / "fixture_images", output / "fixture_masks"
    images.mkdir()
    masks.mkdir()
    prefixes = ("AAAA", "BBBB", "CCCC", "DDDD")
    names = [f"{prefix}_001.png" for prefix in prefixes]
    for index, name in enumerate(names):
        pixels = np.zeros((48, 64, 3), dtype=np.uint8)
        pixels[:] = (25 + 10 * index, 35, 45)
        pixels[10:35, 15:45] = (180, 15, 45 + index)
        label = np.zeros_like(pixels)
        label[14:30, 19:40] = (255, 0, 0) if index % 2 else (0, 255, 0)
        Image.fromarray(pixels).save(images / name)
        Image.fromarray(label).save(masks / name)
    csv_path, review_path = output / "fixture_metadata.csv", output / "fixture_review.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["fixture_file", "fixture_doppler", "fixture_marks", "fixture_combined"])
        writer.writerows((name, "1", "0", "0") for name in names)
    with review_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "image_name",
                "color_doppler_confirmed",
                "pair_alignment_confirmed",
                "review_reference",
            ]
        )
        writer.writerows(
            (name, "true", "true", "synthetic software fixture; no clinical review")
            for name in names
        )
    audit = audit_bus_uclm(
        images,
        masks,
        csv_path,
        columns=MetadataColumns(
            "fixture_file", "fixture_doppler", "fixture_marks", "fixture_combined"
        ),
        true_value="1",
        false_value="0",
        reviews_csv=review_path,
        synthetic_only=True,
    )
    write_audit(audit, output / "synthetic_audit.json")
    patients = sorted({p.patient_id for p in audit.eligible_pairs})
    assignments = assign_patient_groups(
        patients,
        {Partition.TARGET_SEED: 2, Partition.POOL: 1, Partition.TEST: 1},
        seed=seed,
    )
    write_split_plan(
        output / "synthetic_split.json",
        assignments,
        seed=seed,
        provenance_reference="synthetic software test allocation only",
        synthetic_only=True,
    )
    manifest, labels, hashes = manifest_from_audit(audit, assignments)
    store = RestrictedLabelStore(manifest, labels, method_id="synthetic-smoke")
    transform = PairTransform()
    dataset = PairedSegmentationDataset(
        manifest,
        store,
        partitions=(Partition.TARGET_SEED,),
        purpose=LabelPurpose.TRAINING,
        mask_decoder=BUS_UCLM_MASK_DECODER,
        mask_sha256=hashes,
        transform=transform,
    )
    batch = next(iter(build_paired_dataloader(dataset, batch_size=2, seed=seed)))
    if batch["image"].shape != (2, 3, 224, 224) or not torch.isfinite(batch["image"]).all():
        raise ResearchIntegrityError("Synthetic batch shape or normalization failed")
    if not set(batch["mask"].unique().tolist()).issubset({0.0, 1.0}):
        raise ResearchIntegrityError("Categorical interpolation failed")
    pool_record = next(r for r in manifest.records if r.partition == Partition.POOL)
    try:
        store.access_path(pool_record.image_id, purpose=LabelPurpose.TRAINING)
    except ResearchIntegrityError:
        pass
    else:
        raise ResearchIntegrityError("Unselected synthetic mask was exposed")
    store.reveal((pool_record.patient_id,), round_index=0, patient_budget=1)
    save_preprocessing_panel(
        dataset,
        0,
        output / "synthetic_preprocessing.png",
        synthetic_only=True,
        provenance_reference="Synthetic fixture, not a Color Doppler observation",
    )
    result = {
        "artifact_type": "dataset_software_smoke",
        "synthetic_only": True,
        "scientific_results": False,
        "status": "passed",
        "seed": seed,
        "batch_image_shape": list(batch["image"].shape),
        "batch_mask_shape": list(batch["mask"].shape),
        "patient_counts": {
            role.value: list(assignments.values()).count(role) for role in set(assignments.values())
        },
        "revealed_pool_patients": store.revealed_patient_count,
        "revealed_pool_masks": store.revealed_mask_count,
        "training_performed": False,
    }
    (output / "smoke.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit-bus", "synthetic-smoke"))
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/bus_uclm.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    root = args.project_root.resolve(strict=True)
    output = _output(root, args.output)
    if args.command == "synthetic-smoke":
        print(json.dumps(synthetic_smoke(output, seed=args.seed)))
        return 0
    with (root / args.config).open(encoding="utf-8") as stream:
        config = BusEngineeringConfig.model_validate(yaml.load(stream, Loader=_UniqueLoader))
    config.transform()  # Validate declared geometry; the audit never transforms raw files.
    if config.metadata_csv is None or config.flag_true is None or config.flag_false is None:
        parser.error(
            "Bind actual publisher metadata path, headers and flag values first; no schema guessing"
        )
    columns = MetadataColumns(**config.metadata_columns)
    audit = audit_bus_uclm(
        root / config.image_dir,
        root / config.mask_dir,
        root / config.metadata_csv,
        columns=columns,
        true_value=config.flag_true,
        false_value=config.flag_false,
        reviews_csv=root / config.review_csv if config.review_csv else None,
    )
    write_audit(audit, output)
    print(
        json.dumps(
            {
                "audit_written": str(output),
                "counts": audit.document()["counts"],
                "synthetic_only": False,
                "training_performed": False,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
