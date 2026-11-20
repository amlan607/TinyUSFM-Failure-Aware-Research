"""Actual RNG replay checks across Python, NumPy, torch and DataLoader generators."""

import random

import numpy as np
import pytest
import torch

from tinyusfm_research.reproducibility import seed_everything


def _draw(seed):
    generator = seed_everything(seed)
    return (
        random.random(),
        np.random.rand(4),
        torch.rand(4),
        torch.randperm(12, generator=generator),
    )


def test_same_seed_replays_all_rngs():
    first, second = _draw(17), _draw(17)
    assert first[0] == second[0]
    np.testing.assert_array_equal(first[1], second[1])
    assert torch.equal(first[2], second[2])
    assert torch.equal(first[3], second[3])
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.backends.cudnn.benchmark


def test_different_seeds_produce_different_streams():
    first, second = _draw(17), _draw(18)
    assert first[0] != second[0]
    assert not torch.equal(first[2], second[2])
    assert not torch.equal(first[3], second[3])


@pytest.mark.parametrize("seed", [True, "42", -1, 2**32])
def test_seed_rejects_ambiguous_or_invalid_inputs(seed):
    with pytest.raises(ValueError):
        seed_everything(seed)


def test_helper_does_not_pretend_to_change_launch_hash_seed(monkeypatch):
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    seed_everything(42)
    import os

    assert "PYTHONHASHSEED" not in os.environ
