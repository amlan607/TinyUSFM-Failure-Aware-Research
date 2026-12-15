"""Auditable portable BUS-CoT adapter for the existing TinyUSFM/engine.

Only L_seed and V_stop files enter a staged bundle or supervised loader. No network
uploads or alternate model implementation exist in this module.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import time
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import torch
import yaml
from PIL import Image
from pydantic import Field
from torch.utils.data import DataLoader, Dataset

from tinyusfm_research.config import StrictConfig, _UniqueLoader
from tinyusfm_research.data.buscot_archive import json_once, sha256
from tinyusfm_research.data.buscot_audit import read_json
from tinyusfm_research.data.labels import LabelPurpose
from tinyusfm_research.data.transforms import MaskDecoder, PairTransform
from tinyusfm_research.errors import ResearchIntegrityError
from tinyusfm_research.models.provenance import CheckpointProvenance, verify_pretrained_artifact
from tinyusfm_research.models.tinyusfm import (
    SOURCE_COMMIT,
    SOURCE_REPOSITORY,
    TinyUSFMSegmentor,
    load_pretrained_encoder,
)
from tinyusfm_research.reproducibility import seed_everything

from .checkpoints import resume_checkpoint, save_checkpoint
from .engine import train_one_epoch, validate
from .losses import BinaryDiceBCELoss

COHORT = "reports/buscot_individual_ai_review_20261120/cohort_v2_final"
ENCODER = "checkpoints/official_tinyusfm_20261119/TinyUSFM.pth"
ENCODER_SHA = "776a50eeff402802c8cd06e00fe9de73df4161504fa733284bc240904b48252c"
MANIFEST_SHA = "bbc7c60875855a05d45844e30a215596cdc28e3528d9ccf81ef08da9ad1073d4"
AUDIT_SHA = "d522c023df8214a3b14a21da1581f1e5893be4d2e8e29e4d63ad192523034e8c"
ALLOWLIST_SHA = "ca826229766b6ab67c07ca13f27a925111f6cf4d06c4434ee14214c9b2284cb3"
Positive = Annotated[int, Field(ge=1)]
UsagePolicy = Literal["documented_permissions", "user_directed_unverified"]


class WorkflowConfig(StrictConfig):
    schema_version: Literal[1]
    stage: Literal["buscot_frozen_baseline"]
    device: Literal["cpu", "cuda", "mps"]
    resolution: Literal[128, 224]
    batch_size: Positive
    workers: Literal[0]
    precision: Literal["float32"]
    variant: Literal["frozen"]
    seed: Annotated[int, Field(ge=0, lt=2**32)]
    cpu_threads: Positive
    epochs: Positive
    patience: Annotated[int, Field(ge=0)]
    min_delta: Annotated[float, Field(ge=0, lt=1, allow_inf_nan=False)]
    learning_rate: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    weight_decay: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    lambda_ce: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    threshold: Annotated[float, Field(gt=0, lt=1)]
    deterministic: bool
    permissions: str
    train_role: Literal["L_seed"]
    validation_role: Literal["V_stop"]
    clinical_validation: Literal["pending"]
    usage_policy: UsagePolicy = "documented_permissions"


def load_config(path: Path) -> WorkflowConfig:
    with path.open(encoding="utf-8") as stream:
        return WorkflowConfig.model_validate(yaml.load(stream, Loader=_UniqueLoader))


def digest_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def permitted_identities() -> dict:
    path = Path(__file__).with_name("buscot_seed_validation.json")
    value = read_json(path)
    if digest_json(value) != ALLOWLIST_SHA:
        raise ResearchIntegrityError("Pinned seed/validation identity registry changed")
    return value


def verify_identities(rows: list[dict]):
    expected = permitted_identities()
    if len(rows) != len(expected) or {r["image_id"] for r in rows} != set(expected):
        raise ResearchIntegrityError("Bundle does not contain the exact permitted image IDs")
    for row in rows:
        observed = {
            k: row[k]
            for k in ("group_id", "partition", "source_dataset", "image_sha256", "width", "height")
        }
        observed["mask_sha256"] = [m["sha256"] for m in row["masks"]]
        if observed != expected[row["image_id"]]:
            raise ResearchIntegrityError(
                "Image/group/role/asset identity differs from pinned registry"
            )


def inside(base: Path, relative: str) -> Path:
    rel = Path(relative)
    path = (base / rel).resolve(strict=True)
    if rel.is_absolute() or ".." in rel.parts or not path.is_relative_to(base.resolve()):
        raise ResearchIntegrityError("Asset path must remain within its bundle/project")
    return path


def check_permissions(
    path: Path, rows: list[dict], *, cloud: bool, policy: UsagePolicy = "documented_permissions"
) -> dict:
    """Verify explicit scoped documentary records, not unsupported blanket attestations.

    Authenticity/interpretation of an owner's grant requires accountable independent
    review; software verifies its presence, identity, scope and pinned content only.
    """
    value = read_json(path)
    if policy == "user_directed_unverified":
        operations = {"packaging", "research_training"}
        if cloud:
            operations.add("private_cloud_processing")
        image_ids = value.get("image_ids", [])
        if (
            value.get("schema_version") != 1
            or value.get("status") != "unverified_user_directed"
            or value.get("permission_verified") is not False
            or value.get("authority") != "user_instruction_not_rights_holder_grant"
            or not isinstance(value.get("instruction"), str)
            or not value["instruction"].strip()
            or value.get("cohort_sha256") != MANIFEST_SHA
            or value.get("encoder_sha256") != ENCODER_SHA
            or len(image_ids) != len(rows)
            or set(image_ids) != {r["image_id"] for r in rows}
            or not operations.issubset(value.get("requested_operations", []))
        ):
            raise ResearchIntegrityError("User-directed execution record has invalid scope/status")
        return value
    if policy != "documented_permissions":
        raise ResearchIntegrityError("Unknown usage policy")
    if value.get("schema_version") != 1 or value.get("status") != "documented":
        raise ResearchIntegrityError(
            "Documented source-specific and checkpoint permissions required; user attestation alone is insufficient"
        )
    required = {"research_training", "cloud_staging"} if cloud else {"research_training"}
    covered = set()
    sources = {r["image_id"]: r["source_dataset"] for r in rows}
    for grant in value.get("dataset_grants", []):
        ids = set(grant["image_ids"])
        if (
            not ids
            or not ids.issubset(sources)
            or any(sources[i] != grant["source_dataset"] for i in ids)
        ):
            raise ResearchIntegrityError(
                "Dataset grant scope differs from permitted records/source"
            )
        if covered & ids:
            raise ResearchIntegrityError("Duplicate permission coverage")
        _grant(path.parent, grant, required)
        covered.update(ids)
    if covered != set(sources):
        raise ResearchIntegrityError(
            "Every staged training/validation record needs scoped permission"
        )
    checkpoint = value.get("checkpoint_grant", {})
    if checkpoint.get("artifact_sha256") != ENCODER_SHA:
        raise ResearchIntegrityError("Grant does not identify the actual encoder artifact")
    _grant(path.parent, checkpoint, required)
    return value


def _grant(base: Path, record: dict, actions: set[str]):
    if (
        not actions.issubset(record.get("allowed_actions", []))
        or not record.get("provider_url", "").startswith("https://")
        or not record.get("review_reference", "").strip()
    ):
        raise ResearchIntegrityError(
            "Permission lacks provider, independent scope review or allowed operations"
        )
    evidence = record.get("evidence", {})
    relative = Path(evidence["path"])
    if not relative.parts or relative.parts[0].casefold() in {
        "images",
        "masks",
        "tinyusfm.pth",
        "permissions.json",
        "bundle.json",
    }:
        raise ResearchIntegrityError("Permission evidence collides with a reserved bundle path")
    path = inside(base, evidence["path"])
    if sha256(path) != evidence["sha256"] or path.stat().st_size < 32:
        raise ResearchIntegrityError("Permission document missing, changed or empty")
    if b"You have all the permissions" in path.read_bytes() or path.name == "user_attestation.json":
        raise ResearchIntegrityError("Blanket user attestation is not a source/checkpoint grant")


def source_records(root: Path) -> list[dict]:
    """Read cohort/partition metadata only; never open held-out images or label indexes."""
    folder = root / COHORT
    manifest = folder / "provisional_cohort.jsonl"
    if sha256(manifest) != MANIFEST_SHA:
        raise ResearchIntegrityError("Provisional cohort manifest hash differs")
    all_rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    roles = {}
    ids = set()
    for row in all_rows:
        if (
            row["image_id"] in ids
            or roles.setdefault(row["patient_id"], row["partition"]) != row["partition"]
        ):
            raise ResearchIntegrityError("Duplicate image or group leakage in cohort")
        ids.add(row["image_id"])
    parts = read_json(folder / "partitions.json")["group_roles"]
    if parts != roles:
        raise ResearchIntegrityError("Group-role ledger differs from image manifest")
    reserved = set(read_json(folder / "locked_test_group_reservations.json")["group_ids"])
    if any((r["patient_id"] in reserved) != (r["partition"] == "T") for r in all_rows):
        raise ResearchIntegrityError("Original test reservation violated")
    audit_path = root / "reports/buscot_eligibility_20261119/validation_v2/image_manifest.jsonl"
    if sha256(audit_path) != AUDIT_SHA:
        raise ResearchIntegrityError("Original dataset audit manifest changed")
    audit = {r["image_id"]: r for r in [json.loads(s) for s in audit_path.read_text().splitlines()]}
    output = []
    for role in ("L_seed", "V_stop"):
        labels = {
            r["image_id"]: r for r in read_json(folder / f"curator_labels_{role}.json")["records"]
        }
        selected = [r for r in all_rows if r["partition"] == role]
        if len(selected) != 8 or set(labels) != {r["image_id"] for r in selected}:
            raise ResearchIntegrityError("Expected exact eight seed/eight validation identities")
        for row in selected:
            original = audit[row["image_id"]]
            if original["patient_linkage_quarantined"] or not original["raw_equals_cropped_pixels"]:
                raise ResearchIntegrityError("Mapping/duplicate quarantine violated")
            expected = list(
                zip(original["project_relative_mask_paths"], original["mask_sha256"], strict=True)
            )
            supplied = [
                (m["path"], m["sha256"]) for m in labels[row["image_id"]]["original_instance_masks"]
            ]
            if (
                supplied != expected
                or row["image_sha256"] != original["raw_image_sha256"]
                or row["patient_id"] != original["patient_id"]
            ):
                raise ResearchIntegrityError(
                    "Training/validation identity or mask hashes differ from audit"
                )
            output.append(
                {
                    **row,
                    "group_id": row["patient_id"],
                    "source_dataset": original["source_dataset"],
                    "masks": labels[row["image_id"]]["original_instance_masks"],
                }
            )
    verify_identities(output)
    return output


def stage(
    root: Path,
    permissions: Path,
    output: Path,
    *,
    cloud: bool,
    usage_policy: UsagePolicy = "documented_permissions",
) -> dict:
    rows = source_records(root)
    check_permissions(permissions, rows, cloud=cloud, policy=usage_policy)
    if output.exists():
        raise ResearchIntegrityError("Staging destination already exists; overwrite refused")
    output.mkdir(parents=True)
    entries = []
    for row in rows:
        dest = output / "images" / (row["image_id"] + ".png")
        dest.parent.mkdir(exist_ok=True)
        src = inside(root, row["image_path"])
        if sha256(src) != row["image_sha256"]:
            raise ResearchIntegrityError("Source image checksum differs")
        shutil.copyfile(src, dest)
        masks = []
        for i, mask in enumerate(row["masks"]):
            src = inside(root, mask["path"])
            if sha256(src) != mask["sha256"]:
                raise ResearchIntegrityError("Source mask checksum differs")
            dst = output / "masks" / f"{row['image_id']}_{i}.png"
            dst.parent.mkdir(exist_ok=True)
            shutil.copyfile(src, dst)
            masks.append({"path": dst.relative_to(output).as_posix(), "sha256": mask["sha256"]})
        entries.append(
            {
                k: row[k]
                for k in (
                    "image_id",
                    "group_id",
                    "partition",
                    "source_dataset",
                    "image_sha256",
                    "width",
                    "height",
                )
            }
            | {"image_path": dest.relative_to(output).as_posix(), "masks": masks}
        )
    artifact = root / ENCODER
    if sha256(artifact) != ENCODER_SHA:
        raise ResearchIntegrityError("Encoder checksum differs")
    shutil.copyfile(artifact, output / "TinyUSFM.pth")
    # Copy only the reviewed grants and pinned grant documents, never a whole clinical source directory.
    if usage_policy == "documented_permissions":
        grant_value = read_json(permissions)
        for grant in [*grant_value["dataset_grants"], grant_value["checkpoint_grant"]]:
            rel = grant["evidence"]["path"]
            src = inside(permissions.parent, rel)
            dst = output / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
    shutil.copyfile(permissions, output / "permissions.json")
    bundle = {
        "schema_version": 1,
        "cohort_sha256": MANIFEST_SHA,
        "records": entries,
        "encoder": {"path": "TinyUSFM.pth", "sha256": ENCODER_SHA},
        "permissions": {"path": "permissions.json", "sha256": sha256(permissions)},
        "cloud_staging_authorized": cloud and usage_policy == "documented_permissions",
        "cloud_processing_requested": cloud,
        "usage_policy": usage_policy,
        "clinical_validation": "pending",
    }
    json_once(output / "bundle.json", bundle)
    return {
        "staged": True,
        "images": len(entries),
        "roles": ["L_seed", "V_stop"],
        "bundle": str(output),
    }


def preflight(
    bundle: Path,
    *,
    cloud: bool,
    verify_assets: bool = True,
    usage_policy: UsagePolicy = "documented_permissions",
) -> dict:
    value = read_json(bundle / "bundle.json")
    if value.get("schema_version") != 1 or value.get("cohort_sha256") != MANIFEST_SHA:
        raise ResearchIntegrityError("Unknown or unpinned cohort bundle")
    if value.get("usage_policy", "documented_permissions") != usage_policy:
        raise ResearchIntegrityError("Bundle/config usage policies differ")
    rows = value["records"]
    verify_identities(rows)
    roles, groups, ids = {}, {}, set()
    for r in rows:
        if (
            r["partition"] not in {"L_seed", "V_stop"}
            or r["image_id"] in ids
            or groups.setdefault(r["group_id"], r["partition"]) != r["partition"]
        ):
            raise ResearchIntegrityError("Forbidden role, duplicate ID or group leakage in bundle")
        ids.add(r["image_id"])
        roles[r["partition"]] = roles.get(r["partition"], 0) + 1
    if roles != {"L_seed": 8, "V_stop": 8} or len(groups) != 16:
        raise ResearchIntegrityError(
            "Require eight distinct seed and eight distinct validation groups"
        )
    permissions = inside(bundle, value["permissions"]["path"])
    if sha256(permissions) != value["permissions"]["sha256"]:
        raise ResearchIntegrityError("Staged permissions changed")
    usage_record = check_permissions(permissions, rows, cloud=cloud, policy=usage_policy)
    cloud_key = (
        "cloud_processing_requested"
        if usage_policy == "user_directed_unverified"
        else "cloud_staging_authorized"
    )
    if cloud and value.get(cloud_key) is not True:
        raise ResearchIntegrityError("Bundle not approved for cloud staging")
    encoder = value["encoder"]
    if encoder["sha256"] != ENCODER_SHA:
        raise ResearchIntegrityError("Wrong pretrained artifact")
    if verify_assets:
        for r in rows:
            for entry in [{"path": r["image_path"], "sha256": r["image_sha256"]}, *r["masks"]]:
                if sha256(inside(bundle, entry["path"])) != entry["sha256"]:
                    raise ResearchIntegrityError("Staged image/mask checksum differs")
        if sha256(inside(bundle, encoder["path"])) != encoder["sha256"]:
            raise ResearchIntegrityError("Staged encoder checksum differs")
    return value | {"usage_status": usage_record["status"]}


class PermittedDataset(Dataset):
    def __init__(self, bundle: Path, rows: list[dict], role: str, resolution: int):
        if role not in {"L_seed", "V_stop"} or any(
            r["partition"] not in {"L_seed", "V_stop"} for r in rows
        ):
            raise ResearchIntegrityError("Only permitted seed/validation supervised views exist")
        self.rows = [r for r in rows if r["partition"] == role]
        self.bundle = bundle
        self.transform = PairTransform(size=(resolution, resolution))
        self.purpose = LabelPurpose.TRAINING if role == "L_seed" else LabelPurpose.STOPPING
        self.access_log: Path | None = None
        if not self.rows:
            raise ResearchIntegrityError("Empty permitted dataset")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if self.access_log is not None:
            with self.access_log.open("a", encoding="utf-8") as stream:
                stream.write(
                    json.dumps(
                        {
                            "image_id": row["image_id"],
                            "group_id": row["group_id"],
                            "role": row["partition"],
                            "purpose": self.purpose.value,
                        }
                    )
                    + "\n"
                )
        path = inside(self.bundle, row["image_path"])
        if sha256(path) != row["image_sha256"]:
            raise ResearchIntegrityError("Image changed")
        with Image.open(path) as source:
            if source.mode != "RGB" or source.size != (row["width"], row["height"]):
                raise ResearchIntegrityError("Require native RGB and audited geometry")
            image = source.copy()
        union = np.zeros((image.height, image.width), np.uint8)
        for item in row["masks"]:
            mask_path = inside(self.bundle, item["path"])
            if sha256(mask_path) != item["sha256"]:
                raise ResearchIntegrityError("Mask changed")
            with Image.open(mask_path) as mask:
                if mask.size != image.size:
                    raise ResearchIntegrityError("Mask grid differs")
                union |= MaskDecoder("binary", foreground_value=1)(np.array(mask, copy=True))
        x, y, _ = self.transform(image, union, training=self.purpose == LabelPurpose.TRAINING)
        return {"image": x, "mask": y, "patient_id": row["group_id"], "image_id": row["image_id"]}


def _device(cfg: WorkflowConfig):
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise ResearchIntegrityError("CUDA unavailable; no CPU fallback")
    if cfg.device == "mps" and not torch.backends.mps.is_available():
        raise ResearchIntegrityError("MPS unavailable; use an Apple Silicon PyTorch environment")
    if cfg.device == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise ResearchIntegrityError(
            "Disable implicit MPS CPU fallback for an interpretable benchmark"
        )


def _code_digest():
    root = Path(__file__).parents[1]
    return digest_json(
        {p.relative_to(root).as_posix(): sha256(p) for p in sorted(root.rglob("*.py"))}
    )


def _initialize(cfg: WorkflowConfig, bundle: Path, data: dict):
    _device(cfg)
    torch.set_num_threads(cfg.cpu_threads)
    generator = seed_everything(cfg.seed, deterministic=cfg.deterministic)
    model = TinyUSFMSegmentor("frozen", image_size=cfg.resolution)
    user_directed = cfg.usage_policy == "user_directed_unverified"
    usage_reference = "bundle usage record SHA-256: " + data["permissions"]["sha256"]
    artifact = verify_pretrained_artifact(
        CheckpointProvenance(
            artifact=inside(bundle, data["encoder"]["path"]),
            sha256=ENCODER_SHA,
            source_repository=SOURCE_REPOSITORY,
            source_commit=SOURCE_COMMIT,
            initialization="pretrained",
            license_status="unverified" if user_directed else "verified",
            license_reference=usage_reference,
        ),
        user_directed_reference=usage_reference if user_directed else None,
    )
    loaded = load_pretrained_encoder(model, artifact)
    loaded.update(
        {
            "usage_policy": cfg.usage_policy,
            "permission_verified": not user_directed,
            "usage_record_sha256": data["permissions"]["sha256"],
        }
    )
    model.to(device=cfg.device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    loaders = {
        role: DataLoader(
            PermittedDataset(bundle, data["records"], role, cfg.resolution),
            batch_size=cfg.batch_size,
            shuffle=role == "L_seed",
            num_workers=0,
            generator=generator if role == "L_seed" else torch.Generator().manual_seed(cfg.seed),
            pin_memory=False,
        )
        for role in ("L_seed", "V_stop")
    }
    return model, optimizer, loaders, loaded


def _synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()
    if device == "mps":
        torch.mps.synchronize()


def resolve_checkpoint_pointer(path: Path) -> tuple[Path, str]:
    """Resolve a saved immutable checkpoint, including a relocated Kaggle run."""
    value = read_json(path)
    recorded = Path(value["path"])
    candidates = [recorded, path.parent / "checkpoints" / recorded.name]
    for candidate in candidates:
        if candidate.is_file() and sha256(candidate) == value["sha256"]:
            return candidate.resolve(), value["sha256"]
    raise ResearchIntegrityError("Saved checkpoint missing or pointer SHA-256 differs")


def run(args, cfg: WorkflowConfig) -> dict:
    data = preflight(args.bundle, cloud=cfg.device == "cuda", usage_policy=cfg.usage_policy)
    if args.command == "preflight":
        return {
            "asset_and_partition_checks_passed": True,
            "usage_policy": cfg.usage_policy,
            "permission_status": data["usage_status"],
            "records": 16,
            "clinical_validation": "pending",
        }
    _device(cfg)
    from tinyusfm_research.experiments.hardware import hardware_report

    hardware = hardware_report()
    identity = cfg.model_dump(exclude={"epochs", "permissions"})
    provenance = {
        "bundle_sha256": sha256(args.bundle / "bundle.json"),
        "code_sha256": _code_digest(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": cfg.device,
        "usage_policy": cfg.usage_policy,
        "permission_status": data["usage_status"],
        "identity_registry_sha256": ALLOWLIST_SHA,
        "runtime": {
            k: hardware[k]
            for k in (
                "python",
                "platform",
                "machine",
                "processor",
                "cuda_build",
                "cuda_devices",
                "mps_built",
                "mps_available",
            )
        },
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torch", "numpy", "pillow", "PyYAML", "pydantic")
        },
    }
    output = args.run_dir.resolve()
    output.mkdir(parents=True, exist_ok=bool(args.resume))
    model, optimizer, loaders, loaded = _initialize(cfg, args.bundle, data)
    for loader in loaders.values():
        loader.dataset.access_log = output / "label_accesses.jsonl"
    loss = BinaryDiceBCELoss(lambda_ce=cfg.lambda_ce)
    start_epoch = step = 0
    state = {"best": -1.0, "stale": 0, "best_checkpoint": None}
    resume = args.resume if args.command == "train" else args.checkpoint
    digest = args.resume_sha256 if args.command == "train" else args.checkpoint_sha256
    if resume:
        if not digest or sha256(resume) != digest:
            raise ResearchIntegrityError("Pin the trained checkpoint SHA-256")
        payload = torch.load(resume, map_location="cpu", weights_only=True)
        if payload["provenance"].get("base") != provenance:
            raise ResearchIntegrityError("Resume/evaluation data/code/software/device differs")
        state = payload["provenance"]["training_state"]
        if (
            set(state) != {"best", "stale", "best_checkpoint"}
            or not isinstance(state["stale"], int)
            or state["stale"] < 0
            or not -1 <= state["best"] <= 1
        ):
            raise ResearchIntegrityError("Invalid early stopping state")
        restored = resume_checkpoint(
            resume,
            model,
            optimizer,
            expected_config=identity,
            expected_provenance=payload["provenance"],
            data_generator=loaders["L_seed"].generator,
            expected_sha256=digest,
        )
        start_epoch, step = restored["epoch"], restored["global_step"]
    elif args.command == "validate":
        raise ResearchIntegrityError("Validation requires a trained checkpoint")
    json_once(
        output / ("config.json" if not args.resume else f"resume_config_{start_epoch:04}.json"),
        cfg.model_dump(),
    )
    metadata = {
        "hardware": hardware,
        "encoder": loaded,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "all_parameters": sum(p.numel() for p in model.parameters()),
        "provenance": provenance,
        "synthetic_only": bool(getattr(model, "synthetic_only", False)),
        "metric_grid": f"resized_{cfg.resolution}",
        "resolution_recipe": getattr(model, "resolution_recipe", "synthetic_software_fixture"),
        "clinical_validation": "pending",
    }
    json_once(
        output / ("metadata.json" if not args.resume else f"resume_metadata_{start_epoch:04}.json"),
        metadata,
    )
    if args.command == "validate":
        result = validate(model, loaders["V_stop"], cfg.device, loss, threshold=cfg.threshold)
        json_once(output / "validation.json", result)
        return {"validation": result}
    if args.command == "benchmark":
        if cfg.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        _synchronize(cfg.device)
        started = time.perf_counter()
        training = train_one_epoch(
            model, loaders["L_seed"], optimizer, cfg.device, loss, max_steps=args.steps
        )
        _synchronize(cfg.device)
        result = {
            "training_sanity": training,
            "seconds": time.perf_counter() - started,
            "timing_scope": "Training updates only; excludes validation.",
            "validation": validate(
                model, loaders["V_stop"], cfg.device, loss, threshold=cfg.threshold
            ),
            "disposable_sanity_run": True,
        }
        from tinyusfm_research.experiments.hardware import _memory_report

        result["memory"] = _memory_report(torch.device(cfg.device))
        json_once(output / "benchmark.json", result)
        return result
    epochs = args.epochs or cfg.epochs
    if start_epoch >= epochs or (cfg.patience and state["stale"] >= cfg.patience):
        raise ResearchIntegrityError("Requested run already complete/early-stopped")
    last = None
    for epoch in range(start_epoch + 1, epochs + 1):
        _synchronize(cfg.device)
        started = time.perf_counter()
        training = train_one_epoch(model, loaders["L_seed"], optimizer, cfg.device, loss)
        step += training["optimizer_steps"]
        metrics = validate(model, loaders["V_stop"], cfg.device, loss, threshold=cfg.threshold)
        improved = metrics["dice"] > state["best"] + cfg.min_delta
        state["stale"] = 0 if improved else state["stale"] + 1
        checkpoint_path = output / "checkpoints" / f"epoch_{epoch:04d}.pt"
        if improved:
            state["best"] = metrics["dice"]
            state["best_checkpoint"] = str(checkpoint_path)
        last = save_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            epoch=epoch,
            global_step=step,
            config=identity,
            provenance={"base": provenance, "training_state": dict(state)},
            data_generator=loaders["L_seed"].generator,
        )
        # Mutable convenience pointers refer to immutable, hash-addressed epoch files.
        for name in ["last.json", "best.json"] if improved else ["last.json"]:
            temp = output / (name + ".tmp")
            temp.write_text(json.dumps(last, indent=2))
            os.replace(temp, output / name)
        _synchronize(cfg.device)
        with (output / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    {
                        "epoch": epoch,
                        "global_step": step,
                        "training": training,
                        "validation": metrics,
                        "checkpoint": last,
                        "seconds": time.perf_counter() - started,
                    }
                )
                + "\n"
            )
        print(json.dumps({"epoch": epoch, "validation": metrics, "checkpoint": last}), flush=True)
        if cfg.patience and state["stale"] >= cfg.patience:
            break
    result = {"validation": metrics, "last_checkpoint": last, "best_validation_dice": state["best"]}
    json_once(output / f"training_result_epoch_{epoch:04d}.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["stage", "preflight", "benchmark", "train", "validate"])
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--permissions", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cloud", action="store_true")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-sha256")
    parser.add_argument("--resume-pointer", type=Path)
    parser.add_argument("--checkpoint-pointer", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--steps", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        for kind in ("resume", "checkpoint"):
            pointer = getattr(args, kind + "_pointer")
            if pointer is not None:
                if getattr(args, kind) is not None or getattr(args, kind + "_sha256") is not None:
                    raise ResearchIntegrityError("Choose a pointer or explicit path/hash, not both")
                artifact, digest = resolve_checkpoint_pointer(pointer)
                setattr(args, kind, artifact)
                setattr(args, kind + "_sha256", digest)
        if args.epochs is not None and args.epochs < 1 or args.steps < 1:
            raise ResearchIntegrityError("Epoch and benchmark step counts must be positive")
        if bool(args.resume) != bool(args.resume_sha256) or bool(args.checkpoint) != bool(
            args.checkpoint_sha256
        ):
            raise ResearchIntegrityError(
                "A checkpoint path and its SHA-256 must be supplied together"
            )
        if (
            args.resume
            and args.command != "train"
            or args.checkpoint
            and args.command != "validate"
        ):
            raise ResearchIntegrityError(
                "Use --resume only for train and --checkpoint only for validate"
            )
        cfg = load_config(args.project_root / args.config)
        if args.command == "stage":
            if args.permissions is None or args.output is None:
                raise ResearchIntegrityError("stage requires --permissions and --output")
            result = stage(
                args.project_root.resolve(),
                args.permissions.resolve(),
                args.output.resolve(),
                cloud=args.cloud,
                usage_policy=cfg.usage_policy,
            )
        else:
            if args.bundle is None or (args.command != "preflight" and args.run_dir is None):
                raise ResearchIntegrityError("Require --bundle and, for execution, --run-dir")
            result = run(args, cfg)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(2, f"BUS-CoT baseline refused: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
