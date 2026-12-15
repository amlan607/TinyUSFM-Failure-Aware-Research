"""Hardware inventory and explicitly synthetic TinyUSFM FP32 software checks.

This module never reads cohort images, masks or pretrained checkpoints. A successful
smoke test establishes executable software only, not pretrained or clinical quality.
"""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import torch

from tinyusfm_research.errors import ResearchIntegrityError
from tinyusfm_research.models.tinyusfm import TinyUSFMSegmentor
from tinyusfm_research.reproducibility import seed_everything
from tinyusfm_research.segmentation.losses import BinaryDiceBCELoss


def hardware_report() -> dict:
    """Return actual hardware and build information without allocating a model."""
    mps = getattr(torch.backends, "mps", None)
    cuda_available = torch.cuda.is_available()
    devices = []
    if cuda_available:
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            devices.append(
                {
                    "index": index,
                    "name": properties.name,
                    "total_memory_bytes": properties.total_memory,
                    "compute_capability": [properties.major, properties.minor],
                }
            )
    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "torch": str(torch.__version__),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "cuda_build": torch.version.cuda,
        "cuda_available": cuda_available,
        "cuda_devices": devices,
        "cuda_memory_policy": "Per-device memory; multiple T4 GPUs do not pool VRAM.",
        "mps_built": bool(mps is not None and mps.is_built()),
        "mps_available": bool(mps is not None and mps.is_available()),
        "mps_cpu_fallback_environment": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0"),
        "scope": "Hardware inventory; no real data or pretrained weights accessed.",
    }


def resolve_device(name: str) -> torch.device:
    """Select one explicitly requested device, never an implicit CPU fallback."""
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise ResearchIntegrityError(
                "CUDA requested but unavailable in this PyTorch environment"
            )
        return torch.device("cuda:0")
    if name == "mps":
        backend = getattr(torch.backends, "mps", None)
        if backend is None or not backend.is_available():
            raise ResearchIntegrityError(
                "MPS requested but unavailable in this PyTorch environment"
            )
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") == "1":
            raise ResearchIntegrityError(
                "Disable PYTORCH_ENABLE_MPS_FALLBACK for an explicit MPS hardware check"
            )
        return torch.device("mps")
    raise ResearchIntegrityError("device must be cpu, cuda or mps")


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _memory_report(device: torch.device) -> dict:
    if device.type == "cuda":
        return {
            "scope": "Selected CUDA device, this process, smoke interval.",
            "current_allocated_bytes": torch.cuda.memory_allocated(device),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }
    if device.type == "mps":
        return {
            "scope": "Current MPS allocation, not peak usage; unified memory is shared.",
            "current_allocated_bytes": torch.mps.current_allocated_memory(),
            "driver_allocated_bytes": torch.mps.driver_allocated_memory(),
            "recommended_max_bytes": torch.mps.recommended_max_memory(),
        }
    return {"scope": "CPU tensor allocator peak memory is not measured by this check."}


def synthetic_smoke(
    device: str = "cpu", *, resolution: int = 128, batch_size: int = 1, seed: int = 42
) -> dict:
    """Exercise the existing frozen encoder and trainable decoder on synthetic tensors.

    FP32, one optimizer step, strict deterministic kernels and no data loader workers.
    GPU operators are checked on the requested device; unsupported kernels raise.
    The constructor is untrained and is always reported as such.
    """
    selected = resolve_device(device)
    if type(resolution) is not int or resolution not in {128, 224}:
        raise ResearchIntegrityError("resolution must be 128 or 224")
    if type(batch_size) is not int or batch_size < 1:
        raise ResearchIntegrityError("batch_size must be a positive integer")
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        generator = seed_everything(seed)
        if selected.type == "cuda":
            torch.cuda.reset_peak_memory_stats(selected)
        started = time.perf_counter()
        model = TinyUSFMSegmentor("frozen", image_size=resolution).to(
            device=selected, dtype=torch.float32
        )
        model.train()
        images = torch.rand((batch_size, 3, resolution, resolution), generator=generator).to(
            selected
        )
        targets = torch.zeros((batch_size, 1, resolution, resolution), dtype=torch.float32)
        targets[:, :, resolution // 4 : resolution // 2, resolution // 3 : 2 * resolution // 3] = 1
        targets = targets.to(selected)
        encoder_before = model.backbone.patch_embed.proj.weight.detach().clone()
        head_before = model.decode_head.conv_seg.weight.detach().clone()
        optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad], lr=1e-3
        )
        _synchronize(selected)
        logits = model(images)
        loss = BinaryDiceBCELoss()(logits, targets)
        loss.backward()
        encoder_gradients_absent = all(p.grad is None for p in model.backbone.parameters())
        head_gradients_finite = all(
            p.grad is not None and bool(torch.isfinite(p.grad).all())
            for p in model.decode_head.parameters()
        )
        optimizer.step()
        _synchronize(selected)
        checks = {
            "finite_loss": bool(torch.isfinite(loss)),
            "finite_logits": bool(torch.isfinite(logits).all()),
            "encoder_gradients_absent": encoder_gradients_absent,
            "encoder_patch_weights_unchanged": torch.equal(
                encoder_before, model.backbone.patch_embed.proj.weight
            ),
            "head_gradients_finite": head_gradients_finite,
            "head_weights_updated": not torch.equal(head_before, model.decode_head.conv_seg.weight),
        }
        if not all(checks.values()):
            raise ResearchIntegrityError(f"Synthetic TinyUSFM smoke failed: {checks}")
        return {
            "synthetic_only": True,
            "pretrained_weights_loaded": False,
            "initialization": model.initialization,
            "research_metrics_measured": False,
            "device": str(selected),
            "dtype": str(logits.dtype),
            "resolution": resolution,
            "resolution_recipe": model.resolution_recipe,
            "batch_size": batch_size,
            "seed": seed,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "optimizer_steps": 1,
            "output_shape": list(logits.shape),
            "parameters_total": sum(p.numel() for p in model.parameters()),
            "parameters_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "synthetic_software_loss": float(loss.detach().cpu()),
            "elapsed_seconds": time.perf_counter() - started,
            "memory": _memory_report(selected),
            "checks": checks,
        }
    finally:
        torch.set_num_threads(previous_threads)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--resolution", type=int, choices=(128, 224), default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--smoke", action="store_true", help="One synthetic, untrained optimizer step"
    )
    parser.add_argument("--output", type=Path, help="Create a new JSON report; never overwrite")
    args = parser.parse_args(argv)
    if args.output is not None and args.output.exists():
        parser.error("Output already exists; preserve previous verification records")
    report = hardware_report()
    report["requested_device"] = args.device
    try:
        resolve_device(args.device)
        if args.smoke:
            report["synthetic_smoke"] = synthetic_smoke(
                args.device, resolution=args.resolution, batch_size=args.batch_size, seed=args.seed
            )
        report["status"] = "software_verified" if args.smoke else "hardware_inventoried"
    except (ResearchIntegrityError, RuntimeError, ValueError) as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
    serialized = json.dumps(report, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(serialized + "\n")
    print(serialized)
    return 2 if report["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
