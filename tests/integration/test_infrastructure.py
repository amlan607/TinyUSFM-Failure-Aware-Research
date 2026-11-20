"""Synthetic end-to-end infrastructure and Windows-spawn worker replay checks."""

import json
import os
import random
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from tinyusfm_research.reproducibility import seed_everything, seed_worker

pytestmark = pytest.mark.integration


class SyntheticRandomDataset(Dataset):
    def __len__(self):
        return 8

    def __getitem__(self, index):
        return index, random.random(), float(np.random.rand()), float(torch.rand(()))


def test_spawn_workers_reproduce_order_and_rng_streams():
    def collect():
        generator = seed_everything(137)
        loader = DataLoader(
            SyntheticRandomDataset(),
            batch_size=2,
            shuffle=True,
            num_workers=2,
            generator=generator,
            worker_init_fn=seed_worker,
            multiprocessing_context="spawn",
        )
        return [[tensor.tolist() for tensor in batch] for batch in loader]

    assert collect() == collect()


def test_installed_cli_from_other_directory_records_software_only_run(configured_project, tmp_path):
    root, _ = configured_project
    working = tmp_path / "another_cwd"
    working.mkdir()
    env = {**os.environ, "PYTHONHASHSEED": "42"}
    result = subprocess.run(
        [sys.executable, "-m", "tinyusfm_research.cli", "doctor", "--project-root", str(root)],
        cwd=working,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    response = json.loads(result.stdout)
    assert response["status"] == "passed"
    assert response["synthetic_only"] is True
    from pathlib import Path

    run = Path(response["run_dir"])
    metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["environment"]["pythonhashseed_at_launch"] == "42"
    assert metadata["research_results"] is False
    assert not list((run / "checkpoints").iterdir())
    assert not (root / "data").exists()
