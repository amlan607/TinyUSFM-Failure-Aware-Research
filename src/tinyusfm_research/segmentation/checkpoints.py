"""Safe-format training checkpoints, pinned resume metadata and complete RNG state."""

import copy
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from tinyusfm_research.errors import ResearchIntegrityError


def _canonical(value: dict) -> dict:
    if not isinstance(value, dict):
        raise ResearchIntegrityError("Configuration/provenance must be a JSON dictionary")
    try:
        return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ResearchIntegrityError(
            "Configuration/provenance must contain finite JSON values"
        ) from exc


def _model_metadata(model: nn.Module) -> dict:
    return {
        "variant": getattr(model, "variant", "unspecified"),
        "initialization": getattr(model, "initialization", "untrained_or_unspecified"),
        "encoder_provenance": getattr(model, "encoder_provenance", None),
    }


def _optimizer_names(model, optimizer) -> list[list[str]]:
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    try:
        return [
            [names[id(parameter)] for parameter in group["params"]]
            for group in optimizer.param_groups
        ]
    except KeyError as exc:
        raise ResearchIntegrityError(
            "Optimizer contains parameters outside the recorded model"
        ) from exc


def _identity(value) -> str | None:
    return None if value is None else type(value).__module__ + "." + type(value).__qualname__


def _rng_state() -> dict:
    numpy = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "algorithm": numpy[0],
            "keys": numpy[1].tolist(),
            "position": numpy[2],
            "has_gauss": numpy[3],
            "cached_gaussian": float(numpy[4]),
        },
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "mps": torch.mps.get_rng_state().cpu() if _mps_available() else None,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
    }


def _mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    return backend is not None and backend.is_available()


def _numpy_state(state):
    value = state["numpy"]
    return (
        value["algorithm"],
        np.asarray(value["keys"], dtype=np.uint32),
        value["position"],
        value["has_gauss"],
        value["cached_gaussian"],
    )


def _validate_rng(state, generator_state) -> None:
    try:
        random.Random().setstate(state["python"])
        np.random.RandomState().set_state(_numpy_state(state))
        torch.Generator().set_state(state["torch"])
        if generator_state is not None:
            torch.Generator().set_state(generator_state)
        device_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if len(state["cuda"]) != device_count:
            raise ValueError(
                "CUDA RNG device count differs; exact resume needs the same environment"
            )
        mps_available = _mps_available()
        if "mps" not in state:
            if mps_available:
                raise ValueError("Legacy checkpoint lacks MPS RNG state for exact MPS resume")
        elif (state["mps"] is not None) != mps_available:
            raise ValueError("MPS availability differs; exact resume needs the same environment")
        elif mps_available:
            mps_state = state["mps"]
            if (
                not isinstance(mps_state, torch.Tensor)
                or mps_state.device.type != "cpu"
                or mps_state.dtype != torch.uint8
                or mps_state.ndim != 1
                or mps_state.numel() != torch.mps.get_rng_state().numel()
            ):
                raise ValueError("Invalid MPS random generator state")
        for key in ("deterministic", "cudnn_benchmark", "cudnn_deterministic"):
            if type(state[key]) is not bool:
                raise ValueError("Invalid backend flags")
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise ResearchIntegrityError(
            f"Invalid/incompatible checkpoint random state: {exc}"
        ) from exc


def _restore_rng(state) -> None:
    random.setstate(state["python"])
    np.random.set_state(_numpy_state(state))
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    if state.get("mps") is not None and _mps_available():
        torch.mps.set_rng_state(state["mps"])
    torch.use_deterministic_algorithms(state["deterministic"])
    torch.backends.cudnn.benchmark = state["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = state["cudnn_deterministic"]


def _cpu_state(model) -> dict:
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    epoch: int,
    global_step: int,
    config: dict,
    provenance: dict,
    scheduler=None,
    data_generator: torch.Generator | None = None,
) -> dict:
    """Atomically publish a new checkpoint; existing paths are never overwritten.

    Persist only plain structures and tensors so loading requires no arbitrary pickle
    execution. Save at epoch boundaries; an in-progress sampler iterator is not captured.
    """
    if any(type(value) is not int or value < 0 for value in (epoch, global_step)):
        raise ResearchIntegrityError("epoch/global_step must be nonnegative integers")
    config, provenance = _canonical(config), _canonical(provenance)
    payload = {
        "schema_version": 1,
        "epoch": epoch,
        "global_step": global_step,
        "config": config,
        "provenance": provenance,
        "model_metadata": _canonical(_model_metadata(model)),
        "model": _cpu_state(model),
        "optimizer": copy.deepcopy(optimizer.state_dict()),
        "optimizer_type": _identity(optimizer),
        "optimizer_parameter_names": _optimizer_names(model, optimizer),
        "scheduler_type": _identity(scheduler),
        "scheduler": None if scheduler is None else copy.deepcopy(scheduler.state_dict()),
        "rng": _rng_state(),
        "data_generator": None if data_generator is None else data_generator.get_state(),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".checkpoint_", suffix=".part", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        # Hard-link publication is atomic and raises FileExistsError rather than replacing.
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "epoch": epoch,
        "global_step": global_step,
    }


def _preflight(payload, model, optimizer, scheduler, generator, config, provenance) -> None:
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ResearchIntegrityError("Unknown training checkpoint schema")
    for key in ("epoch", "global_step"):
        if type(payload.get(key)) is not int or payload[key] < 0:
            raise ResearchIntegrityError("Invalid checkpoint progress counters")
    if payload.get("config") != _canonical(config) or payload.get("provenance") != _canonical(
        provenance
    ):
        raise ResearchIntegrityError("Resume configuration or source/data provenance differs")
    if payload.get("model_metadata") != _canonical(_model_metadata(model)):
        raise ResearchIntegrityError("Resume variant, initialization or encoder provenance differs")
    current = model.state_dict()
    saved = payload.get("model")
    if not isinstance(saved, dict) or set(saved) != set(current):
        raise ResearchIntegrityError("Checkpoint model keys differ")
    for key, tensor in saved.items():
        expected = current[key]
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.shape != expected.shape
            or tensor.dtype != expected.dtype
            or not torch.isfinite(tensor).all()
        ):
            raise ResearchIntegrityError(f"Invalid model tensor: {key}")
    if payload.get("optimizer_type") != _identity(optimizer):
        raise ResearchIntegrityError("Optimizer class differs")
    if payload.get("optimizer_parameter_names") != _optimizer_names(model, optimizer):
        raise ResearchIntegrityError("Optimizer parameter groups/order differ")
    saved_optimizer = payload.get("optimizer")
    if not isinstance(saved_optimizer, dict) or not {"param_groups", "state"}.issubset(
        saved_optimizer
    ):
        raise ResearchIntegrityError("Invalid optimizer state")
    groups = saved_optimizer["param_groups"]
    if len(groups) != len(optimizer.param_groups):
        raise ResearchIntegrityError("Optimizer group count differs")
    parameter_map = {}
    for saved_group, current_group in zip(groups, optimizer.param_groups):
        if len(saved_group["params"]) != len(current_group["params"]):
            raise ResearchIntegrityError("Optimizer group size differs")
        parameter_map.update(zip(saved_group["params"], current_group["params"]))
    if not set(saved_optimizer["state"]).issubset(parameter_map):
        raise ResearchIntegrityError("Optimizer state references unknown parameters")
    for identifier, state in saved_optimizer["state"].items():
        if not isinstance(state, dict):
            raise ResearchIntegrityError("Invalid per-parameter optimizer state")
        for field, tensor in state.items():
            if isinstance(tensor, torch.Tensor):
                if not torch.isfinite(tensor).all() or (
                    field != "step" and tensor.shape != parameter_map[identifier].shape
                ):
                    raise ResearchIntegrityError("Invalid optimizer tensor shape/value")
    if payload.get("scheduler_type") != _identity(scheduler):
        raise ResearchIntegrityError("Scheduler class differs")
    if (payload.get("data_generator") is None) != (generator is None):
        raise ResearchIntegrityError("Resume DataLoader generator contract differs")
    _validate_rng(payload["rng"], payload["data_generator"])


def resume_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    expected_config: dict,
    expected_provenance: dict,
    scheduler=None,
    data_generator: torch.Generator | None = None,
    expected_sha256: str | None = None,
) -> dict:
    """Preflight identity/shape/provenance before state mutation, then restore atomically.

    Fresh construction must declare the same verified encoder origin. Resuming trained
    decoder weights does not turn an originally random encoder into a pretrained one.
    """
    path = Path(path)
    actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected_sha256 is not None and actual_hash != expected_sha256:
        raise ResearchIntegrityError("Resume checkpoint SHA-256 differs")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    _preflight(
        payload, model, optimizer, scheduler, data_generator, expected_config, expected_provenance
    )
    before = {
        "model": _cpu_state(model),
        "optimizer": copy.deepcopy(optimizer.state_dict()),
        "scheduler": None if scheduler is None else copy.deepcopy(scheduler.state_dict()),
        "rng": _rng_state(),
        "generator": None if data_generator is None else data_generator.get_state(),
    }
    try:
        model.load_state_dict(payload["model"], strict=True)
        optimizer.load_state_dict(payload["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(payload["scheduler"])
        if data_generator is not None:
            data_generator.set_state(payload["data_generator"])
        _restore_rng(payload["rng"])
    except Exception:
        model.load_state_dict(before["model"], strict=True)
        optimizer.load_state_dict(before["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(before["scheduler"])
        if data_generator is not None:
            data_generator.set_state(before["generator"])
        _restore_rng(before["rng"])
        raise
    return {"epoch": payload["epoch"], "global_step": payload["global_step"], "sha256": actual_hash}
