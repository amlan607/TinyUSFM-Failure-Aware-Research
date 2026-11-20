"""Gated TinyUSFM baseline commands, separate from synthetic infrastructure tooling."""

import argparse
import hashlib
import json
import os
import platform
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from PIL import Image

from tinyusfm_research.data.labels import LabelPurpose
from tinyusfm_research.data.manifest import Partition
from tinyusfm_research.data.paired import PairedSegmentationDataset, build_paired_dataloader
from tinyusfm_research.data.preprocessing import rgb_tensor
from tinyusfm_research.data.transforms import (
    BUS_UCLM_MASK_DECODER,
    MaskDecoder,
    PairTransform,
    restore_probability,
)
from tinyusfm_research.errors import ResearchIntegrityError
from tinyusfm_research.evaluation.predictions import save_prediction_panel
from tinyusfm_research.experiments.logging import environment_metadata
from tinyusfm_research.models.provenance import CheckpointProvenance, verify_pretrained_artifact
from tinyusfm_research.models.tinyusfm import TinyUSFMSegmentor, load_pretrained_encoder
from tinyusfm_research.reproducibility import seed_everything

from .checkpoints import resume_checkpoint, save_checkpoint
from .cohort import load_reviewed_cohort
from .config import BaselineConfig, load_baseline_config
from .engine import predict, train_one_epoch, validate
from .losses import BinaryDiceBCELoss


def _write_json(path: Path, value) -> None:
    text = json.dumps(value, sort_keys=True, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text + "\n")


class BaselineRun:
    """Fresh, append-only research run. Clinical image artifacts stay private/ignored."""

    def __init__(self, root: Path, config: BaselineConfig, *, operation: str, provenance: dict):
        directory = config.output_directory(root)
        directory.mkdir(parents=True, exist_ok=True)
        identity = datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:12]
        self.directory = directory / identity
        self.directory.mkdir(exist_ok=False)
        (self.directory / "checkpoints").mkdir()
        (self.directory / "predictions").mkdir()
        _write_json(self.directory / "config.json", config.model_dump())
        _write_json(
            self.directory / "metadata.json",
            {
                "artifact_type": "tinyusfm_segmentation_baseline",
                "operation": operation,
                "synthetic_only": False,
                "research_results": operation in {"train", "validate", "evaluate"},
                "created_at_utc": datetime.now(UTC).isoformat(),
                "config_sha256": hashlib.sha256(
                    json.dumps(config.model_dump(), sort_keys=True, allow_nan=False).encode()
                ).hexdigest(),
                "environment": environment_metadata(root),
                "cpu": platform.processor(),
                "cpu_logical_processors": os.cpu_count(),
                "torch_threads": torch.get_num_threads(),
                "cuda_devices": [
                    {
                        "name": torch.cuda.get_device_name(index),
                        "total_memory_bytes": torch.cuda.get_device_properties(index).total_memory,
                    }
                    for index in range(torch.cuda.device_count())
                ],
                "provenance": provenance,
                "metric_grid": config.protocol.metric_grid,
                "aggregation": "mean_images_within_patient_then_mean_patients",
                "empty_mask_convention": "both_empty_1_exactly_one_empty_0",
                "input": {
                    "shape": [3, 224, 224],
                    "channels": "RGB",
                    "mean": list(PairTransform().mean),
                    "std": list(PairTransform().std),
                    "image_resize": "PIL_bilinear",
                    "decoded_mask_resize": "PIL_nearest",
                },
            },
        )
        (self.directory / "events.jsonl").touch(exist_ok=False)

    def event(self, event: str, **fields):
        record = {
            "at_utc": datetime.now(UTC).isoformat(),
            "event": event,
            "synthetic_only": False,
            **fields,
        }
        line = json.dumps(record, allow_nan=False, sort_keys=True)
        with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")


def _dataset(config, manifest, store, hashes, roles, purpose):
    decoder = {
        "bus_uclm_rgb": BUS_UCLM_MASK_DECODER,
        "binary_0_1": MaskDecoder("binary", foreground_value=1),
        "binary_0_255": MaskDecoder("binary", foreground_value=255),
    }[config.data.decoder]
    return PairedSegmentationDataset(
        manifest,
        store,
        partitions=tuple(roles),
        purpose=purpose,
        mask_decoder=decoder,
        mask_sha256=hashes,
        transform=PairTransform(),
        assessment_locked=config.protocol.holdout_locked,
    )


def _loader(config, dataset):
    return build_paired_dataloader(
        dataset, batch_size=config.training.batch_size, seed=config.training.seed, num_workers=0
    )


def _initialize(config: BaselineConfig, root: Path):
    settings = config.training
    if settings.device == "cuda" and not torch.cuda.is_available():
        raise ResearchIntegrityError("Requested CUDA is unavailable; no silent CPU fallback")
    torch.set_num_threads(settings.cpu_threads)
    seed_everything(settings.seed, deterministic=settings.deterministic)
    model = TinyUSFMSegmentor(
        config.model.variant,
        lora_rank=config.model.lora_rank,
        lora_scale=config.model.lora_scale,
    )
    artifact = config.encoder.artifact
    verified = verify_pretrained_artifact(
        CheckpointProvenance(
            artifact=(root / artifact.path).resolve(),
            sha256=artifact.sha256,
            source_repository=config.encoder.source_repository,
            source_commit=config.encoder.source_commit,
            initialization="pretrained",
            license_status=config.encoder.license_status,
            license_reference=config.encoder.license_reference,
        )
    )
    encoder_report = load_pretrained_encoder(model, verified)
    model.to(settings.device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    return model, optimizer, encoder_report


def _loss(config):
    return BinaryDiceBCELoss(
        lambda_ce=config.training.lambda_ce, epsilon=config.training.dice_epsilon
    )


def run_research(args, config: BaselineConfig, root: Path) -> dict:
    """All resource/role gates precede model construction, pixel access and updates."""
    evidence = config.require_research_evidence(root)
    manifest, store, hashes, cohort_provenance = load_reviewed_cohort(config, root, evidence)
    if args.command == "evaluate" and not config.protocol.holdout_locked:
        raise ResearchIntegrityError("Held-out evaluation requires a separately locked assessment")
    if args.command != "train" and not args.checkpoint:
        raise ResearchIntegrityError("Validation/inference need a trained baseline checkpoint")
    if bool(args.checkpoint) != bool(args.checkpoint_sha256):
        raise ResearchIntegrityError("Pin both the baseline checkpoint path and its SHA-256")
    environment = environment_metadata(root)
    provenance = {
        "cohort": cohort_provenance,
        "evidence_hashes": evidence["sha256"],
        "source_sha256": environment["source_sha256"],
        "packages": environment["packages"],
        "metric_grid": config.protocol.metric_grid,
    }
    run = BaselineRun(root, config, operation=args.command, provenance=provenance)
    try:
        return _run_reviewed(args, config, root, manifest, store, hashes, provenance, run)
    except Exception as exc:
        run.event("failed", error_type=type(exc).__name__, message=str(exc))
        raise
    finally:
        _write_json(
            run.directory / "label_accesses.json", [asdict(event) for event in store.accesses]
        )


def _run_reviewed(args, config, root, manifest, store, hashes, provenance, run):
    # Data loaders never include the hidden pool in this milestone.
    train_loader = val_loader = None
    if args.command == "train":
        training = _dataset(
            config,
            manifest,
            store,
            hashes,
            [Partition(value) for value in config.data.train_partitions],
            LabelPurpose.TRAINING,
        )
        stopping = _dataset(
            config, manifest, store, hashes, [Partition.STOPPING], LabelPurpose.STOPPING
        )
        # Confirm every visible training/validation pair before the first optimizer update.
        for dataset in (training, stopping):
            for index in range(len(dataset)):
                dataset[index]
        train_loader, val_loader = _loader(config, training), _loader(config, stopping)
    elif args.command in {"validate", "evaluate"}:
        role = (
            Partition.STOPPING
            if args.command == "validate"
            else Partition(config.data.assessment_partition)
        )
        purpose = LabelPurpose.STOPPING if args.command == "validate" else LabelPurpose.EVALUATION
        val_loader = _loader(config, _dataset(config, manifest, store, hashes, [role], purpose))
    else:
        if args.image_id is None:
            raise ResearchIntegrityError("Inference requires an explicit reviewed image ID")
        record = manifest.by_id(args.image_id)
        if record.partition in {Partition.POOL, Partition.TEST, Partition.SOURCE_EVALUATION}:
            if record.partition == Partition.POOL or not config.protocol.holdout_locked:
                raise ResearchIntegrityError(
                    "Pool or unlocked held-out image cannot enter baseline inference"
                )
    model, optimizer, encoder_report = _initialize(config, root)
    provenance = {**provenance, "encoder": encoder_report}
    restored = None
    if args.checkpoint:
        restored = resume_checkpoint(
            (root / args.checkpoint).resolve(),
            model,
            optimizer,
            expected_config=config.model_dump(),
            expected_provenance=provenance,
            expected_sha256=args.checkpoint_sha256,
            # A training checkpoint always records its sampler generator. Assessment
            # restores that state into an unused generator without opening training data.
            data_generator=(torch.Generator() if train_loader is None else train_loader.generator),
        )
        if restored["global_step"] == 0:
            raise ResearchIntegrityError("Zero-update checkpoint is not a trained baseline")
    run.event(
        "model_ready",
        initialization=model.initialization,
        encoder_provenance=encoder_report,
        restored=restored,
        parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    if args.command == "train":
        result = _train(
            config, model, optimizer, train_loader, val_loader, run, provenance, restored
        )
    elif args.command in {"validate", "evaluate"}:
        result = validate(
            model,
            val_loader,
            config.training.device,
            _loss(config),
            threshold=config.training.probability_threshold,
        )
        run.event("assessment" if args.command == "evaluate" else "validation", **result)
    else:
        result = _infer(config, manifest.by_id(args.image_id), model, run)
    summary = {"directory": str(run.directory), "operation": args.command, **result}
    _write_json(run.directory / "summary.json", summary)
    return summary


def _train(config, model, optimizer, train_loader, val_loader, run, provenance, restored):
    epoch = 0 if restored is None else restored["epoch"]
    global_step = 0 if restored is None else restored["global_step"]
    if epoch >= config.training.epochs:
        raise ResearchIntegrityError("The configured fixed-epoch run is already complete")
    result = {}
    for index in range(epoch, config.training.epochs):
        if config.training.device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        training = train_one_epoch(
            model, train_loader, optimizer, config.training.device, _loss(config)
        )
        if config.training.device == "cuda":
            torch.cuda.synchronize()
        update_seconds = time.perf_counter() - started
        result = validate(
            model,
            val_loader,
            config.training.device,
            _loss(config),
            threshold=config.training.probability_threshold,
        )
        global_step += training["optimizer_steps"]
        checkpoint = save_checkpoint(
            run.directory / "checkpoints" / f"epoch_{index + 1:04d}.pt",
            model,
            optimizer,
            epoch=index + 1,
            global_step=global_step,
            config=config.model_dump(),
            provenance=provenance,
            data_generator=train_loader.generator,
        )
        run.event(
            "epoch_completed",
            epoch=index + 1,
            global_step=global_step,
            training=training,
            validation=result,
            checkpoint=checkpoint,
            update_seconds=update_seconds,
            peak_cuda_allocated_bytes=(
                torch.cuda.max_memory_allocated() if config.training.device == "cuda" else None
            ),
        )
    # Final fixed-epoch checkpoint; no test-informed best-model selection exists here.
    return {"validation": result, "checkpoint": checkpoint, "global_step": global_step}


def _infer(config, record, model, run):
    if hashlib.sha256(record.image_path.read_bytes()).hexdigest() != record.image_sha256:
        raise ResearchIntegrityError("Inference image differs from its reviewed checksum")
    transform = PairTransform()
    with Image.open(record.image_path) as image:
        if image.mode != "RGB" or image.size != (record.width, record.height):
            raise ResearchIntegrityError("Inference requires reviewed native RGB geometry")
        values = rgb_tensor(image, size=transform.size)
        normalized = (
            values - values.new_tensor(transform.mean)[:, None, None]
        ) / values.new_tensor(transform.std)[:, None, None]
        original_size = (image.height, image.width)
    probability, mask = predict(
        model,
        normalized.unsqueeze(0),
        config.training.device,
        threshold=config.training.probability_threshold,
    )
    native = restore_probability(probability[0], original_size)
    predictions = run.directory / "predictions"
    with (predictions / "probability_native.npy").open("xb") as stream:
        np.save(stream, native[0].numpy(), allow_pickle=False)
    with (predictions / "mask_native.png").open("xb") as stream:
        Image.fromarray(
            np.uint8(native[0].numpy() >= config.training.probability_threshold) * 255
        ).save(stream, format="PNG")
    save_prediction_panel(
        normalized,
        probability[0],
        mask[0],
        predictions / "prediction.png",
        initialization_label="author-linked encoder + supervised baseline checkpoint; no quality inferred",
    )
    result = {
        "probability_shape": list(probability.shape),
        "native_shape": list(native.shape),
        "mask_threshold": config.training.probability_threshold,
        "quality_measured": False,
    }
    run.event("inference_completed", **result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["validate-config", "smoke", "train", "validate", "evaluate", "infer"]
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/tinyusfm_baseline.yaml"))
    parser.add_argument(
        "--variant",
        choices=["frozen", "full", "lora"],
        default=None,
        help="Synthetic smoke only; real variant is locked in YAML",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--image-id")
    args = parser.parse_args(argv)
    root = args.project_root.resolve(strict=True)
    try:
        config = load_baseline_config(args.config, project_root=root)
        if args.variant is not None and args.command != "smoke":
            raise ResearchIntegrityError(
                "Real model variants must be set in the locked YAML recipe"
            )
        if args.command == "validate-config":
            result = {
                "configuration_valid": True,
                "protocol_status": config.protocol.status,
                "research_ready": False,
                "note": "Schema validity does not verify scientific readiness. Train validates resource/review gates.",
            }
        elif args.command == "smoke":
            from .smoke import run_synthetic_smoke

            result = run_synthetic_smoke(
                project_root=root,
                output_root=root / "runs" / "tinyusfm_software_smoke",
                variant=args.variant or config.model.variant,
                seed=config.training.seed,
            )
        else:
            result = run_research(args, config, root)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"Baseline refused: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
