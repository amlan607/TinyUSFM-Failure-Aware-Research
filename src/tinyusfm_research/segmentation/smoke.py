"""Actual-architecture synthetic software checks; never clinical baseline results."""

import json
import math
import os
import platform
import random
import time
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from tinyusfm_research.data.labels import LabelPurpose
from tinyusfm_research.data.transforms import PairTransform
from tinyusfm_research.errors import ResearchIntegrityError
from tinyusfm_research.evaluation.predictions import save_prediction_panel
from tinyusfm_research.experiments.logging import environment_metadata
from tinyusfm_research.models.tinyusfm import (
    SOURCE_COMMIT,
    SOURCE_REPOSITORY,
    TinyUSFMSegmentor,
)
from tinyusfm_research.reproducibility import seed_everything

from .checkpoints import resume_checkpoint, save_checkpoint
from .engine import predict, train_one_epoch, validate
from .losses import BinaryDiceBCELoss


@contextmanager
def _isolated_cpu_environment(seed: int):
    """Keep a smoke invocation from changing its caller's RNG/backend/thread settings."""
    before = {
        "threads": torch.get_num_threads(),
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cublas": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    try:
        torch.set_num_threads(1)
        yield seed_everything(seed, deterministic=True)
    finally:
        random.setstate(before["python"])
        np.random.set_state(before["numpy"])
        torch.set_rng_state(before["torch"])
        if before["cuda"]:
            torch.cuda.set_rng_state_all(before["cuda"])
        torch.use_deterministic_algorithms(before["deterministic"])
        torch.backends.cudnn.benchmark = before["benchmark"]
        torch.backends.cudnn.deterministic = before["cudnn_deterministic"]
        torch.set_num_threads(before["threads"])
        if before["cublas"] is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = before["cublas"]


def _json_file(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n")


def _event(path: Path, event: str, **fields) -> None:
    record = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "event": event,
        "synthetic_only": True,
        "research_results": False,
        "fields": fields,
    }
    text = json.dumps(record, sort_keys=True, allow_nan=False)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(text + "\n")


class _SyntheticPairs(Dataset):
    """Two invented RGB/mask pairs, explicitly outside any scientific cohort."""

    purpose = LabelPurpose.TRAINING

    def __init__(self, transform: PairTransform, directory: Path):
        self.samples = []
        directory.mkdir(exist_ok=False)
        y, x = np.indices((224, 224))
        for index in range(2):
            pixels = np.stack(
                (
                    (x + 23 * index) % 256,
                    (y * 2 + 31 * index) % 256,
                    ((x + y) // 2 + 67 * index) % 256,
                ),
                axis=-1,
            ).astype(np.uint8)
            pixels[30:70, 25:90] = (240, 20, 40)
            pixels[140:180, 130:190] = (25, 40, 235)
            target = (
                ((x - (85 + 35 * index)) ** 2 + (y - 110) ** 2) < (30 + 6 * index) ** 2
            ).astype(np.uint8)
            image = Image.fromarray(pixels)
            for name, source in (
                (f"synthetic_{index}_rgb.png", image),
                (f"synthetic_{index}_mask.png", Image.fromarray(target * 255)),
            ):
                with (directory / name).open("xb") as stream:
                    source.save(stream, format="PNG")
            image_tensor, mask_tensor, _ = transform(image, target, training=True)
            self.samples.append(
                {
                    "image": image_tensor,
                    "mask": mask_tensor,
                    "patient_id": f"synthetic-software-patient-{index}",
                    "image_id": f"synthetic-software-image-{index}",
                }
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def _equal_nested(left, right) -> bool:
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, dict):
        return (
            isinstance(right, dict)
            and left.keys() == right.keys()
            and all(_equal_nested(value, right[key]) for key, value in left.items())
        )
    if isinstance(left, (list, tuple)):
        return (
            type(left) is type(right)
            and len(left) == len(right)
            and all(_equal_nested(a, b) for a, b in zip(left, right))
        )
    return left == right


def run_synthetic_smoke(
    project_root: Path, output_root: Path, variant: str, seed: int = 42
) -> dict:
    """One synthetic CPU update, evaluation, prediction and exact checkpoint resume.

    The same two synthetic fixtures exercise all software paths; this is deliberately
    not a scientific training/validation partition or a measurement of medical quality.
    Every invocation creates a unique directory and never loads pretrained weights.
    """
    if variant not in {"frozen", "full", "lora"}:
        raise ResearchIntegrityError("Synthetic variant must be frozen, full or lora")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ResearchIntegrityError("Synthetic seed must be an integer in [0, 2**32)")
    project_root = Path(project_root).resolve(strict=True)
    output_root = Path(output_root)
    if not output_root.is_absolute():
        output_root = project_root / output_root
    output_root.mkdir(parents=True, exist_ok=True)
    run_id = (
        f"synthetic_tinyusfm_{variant}_"
        + datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        + "_"
        + uuid4().hex[:12]
    )
    directory = output_root / run_id
    directory.mkdir(exist_ok=False)
    events = directory / "events.jsonl"
    events.touch(exist_ok=False)
    started = time.perf_counter()
    with _isolated_cpu_environment(seed) as generator:
        transform = PairTransform()
        config = {
            "artifact_type": "synthetic_segmentation_software_smoke",
            "synthetic_only": True,
            "research_results": False,
            "seed": seed,
            "variant": variant,
            "device": "cpu",
            "torch_threads": 1,
            "batch_size": 2,
            "optimizer_steps": 1,
            "optimizer": "AdamW",
            "learning_rate": 1e-4,
            "weight_decay": 0.01,
            "lambda_ce": 1.0,
            "threshold": 0.5,
            "num_workers": 0,
            "transform": asdict(transform),
            "evaluation_role": "same synthetic fixtures for software checks only",
        }
        provenance = {
            "synthetic_only": True,
            "research_results": False,
            "real_data_used": False,
            "pretrained": False,
            "initialization": "untrained",
            "weights_source": "random initialization; no pretrained artifact loaded",
            "architecture_reference_repository": SOURCE_REPOSITORY,
            "architecture_reference_commit": SOURCE_COMMIT,
        }
        _json_file(directory / "config.json", config)
        metadata = {
            "artifact_type": config["artifact_type"],
            "synthetic_only": True,
            "research_results": False,
            "run_id": run_id,
            "initialization": "untrained",
            "pretrained": False,
            "environment": environment_metadata(project_root),
            "hardware": {
                "execution_device": "cpu",
                "cpu": platform.processor(),
                "machine": platform.machine(),
                "logical_cpu_count": os.cpu_count(),
                "torch_threads": torch.get_num_threads(),
                "gpu_used": False,
                "available_gpu_names": [
                    torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
                ],
            },
        }
        _json_file(directory / "metadata.json", metadata)
        _event(events, "started", config=config, provenance=provenance)
        dataset = _SyntheticPairs(transform, directory / "synthetic_fixtures")
        loader = DataLoader(
            dataset, batch_size=2, shuffle=False, num_workers=0, generator=generator
        )
        model = TinyUSFMSegmentor(variant=variant)
        if model.initialization != "untrained" or model.encoder_provenance is not None:
            raise ResearchIntegrityError("Synthetic smoke must start without pretrained weights")
        parameters = {
            "total": sum(p.numel() for p in model.parameters()),
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "backbone_total": sum(p.numel() for p in model.backbone.parameters()),
            "backbone_trainable": sum(
                p.numel() for p in model.backbone.parameters() if p.requires_grad
            ),
        }
        encoder_before = {key: value.clone() for key, value in model.backbone.state_dict().items()}
        decoder_before = {
            key: value.detach().clone() for key, value in model.decode_head.named_parameters()
        }
        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad), lr=1e-4
        )
        loss_fn = BinaryDiceBCELoss(lambda_ce=1.0)
        operation_started = time.perf_counter()
        training = train_one_epoch(model, loader, optimizer, "cpu", loss_fn, max_steps=1)
        timings = {"optimizer_step_seconds": time.perf_counter() - operation_started}
        if training["optimizer_steps"] != 1 or not all(
            math.isfinite(training[key]) for key in ("loss", "dice_loss", "ce_loss")
        ):
            raise ResearchIntegrityError("Synthetic one-step update did not complete finitely")
        frozen_unchanged = all(
            torch.equal(value, model.backbone.state_dict()[key])
            for key, value in encoder_before.items()
        )
        decoder_updated = any(
            not torch.equal(decoder_before[key], value.detach())
            for key, value in model.decode_head.named_parameters()
            if value.requires_grad
        )
        if (variant == "frozen" and not frozen_unchanged) or not decoder_updated:
            raise ResearchIntegrityError("Frozen encoder/update policy failed its software check")
        if not all(torch.isfinite(value).all() for value in model.state_dict().values()):
            raise ResearchIntegrityError("Nonfinite model state after synthetic optimizer step")
        batch = next(iter(loader))
        operation_started = time.perf_counter()
        # An ordinary iterable intentionally carries no scientific validation role here.
        evaluated = validate(model, [batch], "cpu", loss_fn)
        timings["evaluation_seconds"] = time.perf_counter() - operation_started
        evaluation_losses = {key: evaluated[key] for key in ("loss", "dice_loss", "ce_loss")}
        operation_started = time.perf_counter()
        probabilities, masks = predict(model, batch["image"], "cpu")
        timings["inference_seconds"] = time.perf_counter() - operation_started
        finite_input = bool(torch.isfinite(batch["image"]).all())
        finite_probability = bool(torch.isfinite(probabilities).all())
        binary_mask = masks.dtype == torch.bool and bool(((masks == 0) | (masks == 1)).all())
        if not (finite_input and finite_probability and binary_mask):
            raise ResearchIntegrityError("Synthetic image/probability/mask integrity check failed")
        _event(events, "one_step_completed", training=training, parameters=parameters)
        operation_started = time.perf_counter()
        saved = save_checkpoint(
            directory / "checkpoints" / "synthetic_one_step.pt",
            model,
            optimizer,
            epoch=1,
            global_step=1,
            config=config,
            provenance=provenance,
            data_generator=generator,
        )
        timings["checkpoint_save_seconds"] = time.perf_counter() - operation_started
        generator_after_save = generator.get_state().clone()
        operation_started = time.perf_counter()
        resumed_model = TinyUSFMSegmentor(variant=variant)
        resumed_optimizer = torch.optim.AdamW(
            (p for p in resumed_model.parameters() if p.requires_grad), lr=1e-4
        )
        resumed_generator = torch.Generator().manual_seed(seed + 1)
        resumed = resume_checkpoint(
            Path(saved["path"]),
            resumed_model,
            resumed_optimizer,
            expected_config=config,
            expected_provenance=provenance,
            data_generator=resumed_generator,
            expected_sha256=saved["sha256"],
        )
        timings["resume_seconds"] = time.perf_counter() - operation_started
        restored_state = _equal_nested(model.state_dict(), resumed_model.state_dict())
        restored_optimizer = _equal_nested(optimizer.state_dict(), resumed_optimizer.state_dict())
        restored_generator = torch.equal(generator_after_save, resumed_generator.get_state())
        resumed_probabilities, resumed_masks = predict(resumed_model, batch["image"], "cpu")
        prediction_match = torch.equal(probabilities, resumed_probabilities) and torch.equal(
            masks, resumed_masks
        )
        if not (restored_state and restored_optimizer and restored_generator and prediction_match):
            raise ResearchIntegrityError("Synthetic checkpoint resume did not restore exact state")
        panel = directory / "synthetic_prediction_untrained_origin.png"
        save_prediction_panel(
            batch["image"][0],
            probabilities[0],
            masks[0],
            panel,
            initialization_label="SYNTHETIC ONLY; random initialization; one software update; NOT PRETRAINED",
            transform=transform,
            target=batch["mask"][0],
        )
        timings["total_seconds"] = time.perf_counter() - started
        result = {
            "artifact_type": config["artifact_type"],
            "synthetic_only": True,
            "research_results": False,
            "clinical_training_performed": False,
            "pretrained": False,
            "initialization": "untrained",
            "variant": variant,
            "seed": seed,
            "device": "cpu",
            "output_directory": str(directory.resolve()),
            "synthetic_patients": 2,
            "synthetic_images": 2,
            "input_shape": list(batch["image"].shape),
            "probability_shape": list(probabilities.shape),
            "mask_shape": list(masks.shape),
            "finite_input": finite_input,
            "finite_probability": finite_probability,
            "binary_mask": binary_mask,
            "parameters": parameters,
            "synthetic_optimizer_steps": training["optimizer_steps"],
            "synthetic_training_losses": {
                key: training[key] for key in ("loss", "dice_loss", "ce_loss")
            },
            "synthetic_evaluation_losses": evaluation_losses,
            "frozen_backbone_unchanged": frozen_unchanged if variant == "frozen" else None,
            "trainable_decoder_updated": decoder_updated,
            "checkpoint": saved,
            "resume": {
                **resumed,
                "model_state_exact": restored_state,
                "optimizer_state_exact": restored_optimizer,
                "data_generator_state_exact": restored_generator,
                "evaluation_prediction_exact": prediction_match,
            },
            "prediction_panel": str(panel.resolve()),
            "timings": timings,
            "interpretation": "Software operation only; no medical segmentation quality measured.",
        }
        _json_file(directory / "summary.json", result)
        _event(events, "completed", summary=result)
        return result
