"""Reproducible Python/NumPy/PyTorch RNGs and spawn-safe DataLoader worker seeding."""

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, *, deterministic: bool = True) -> torch.Generator:
    """Seed RNGs; PYTHONHASHSEED must be set by the launcher before Python starts.

    Reproducibility is conditional on identical software/hardware and supported deterministic
    operations. Unsupported deterministic kernels raise instead of silently falling back.
    """
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if type(deterministic) is not bool:
        raise ValueError("deterministic must be a boolean")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    return torch.Generator().manual_seed(seed)


def seed_worker(worker_id: int) -> None:
    """Pass as DataLoader.worker_init_fn together with a seeded torch.Generator.

    PyTorch seeds each worker; derive the other RNG streams from that worker's seed.
    This top-level callable is picklable with Windows multiprocessing spawn.
    """
    del worker_id
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)
