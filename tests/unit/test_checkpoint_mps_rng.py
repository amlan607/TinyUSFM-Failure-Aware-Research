"""MPS RNG serialization contract tested with explicit mocked backend availability.

Mocked API checks exercise portability mechanics, not actual MPS reproducibility.
Existing engine tests separately verify real CPU checkpoint continuation.
"""

import copy

import pytest
import torch

from tinyusfm_research.errors import ResearchIntegrityError
from tinyusfm_research.segmentation import checkpoints


def _cpu_state(monkeypatch):
    monkeypatch.setattr(checkpoints, "_mps_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    return checkpoints._rng_state()


def test_cpu_checkpoint_avoids_mps_api_and_accepts_legacy_state(monkeypatch):
    def forbidden():
        raise AssertionError("MPS RNG API must not run on an unavailable backend")

    monkeypatch.setattr(torch.mps, "get_rng_state", forbidden)
    state = _cpu_state(monkeypatch)
    assert state["mps"] is None
    checkpoints._validate_rng(state, None)
    del state["mps"]
    checkpoints._validate_rng(state, None)


def test_available_mps_state_is_saved_validated_and_restored(monkeypatch):
    base = _cpu_state(monkeypatch)
    rng = torch.arange(16, dtype=torch.uint8)
    restored = []
    monkeypatch.setattr(checkpoints, "_mps_available", lambda: True)
    monkeypatch.setattr(torch.mps, "get_rng_state", lambda: rng.clone())
    monkeypatch.setattr(torch.mps, "set_rng_state", lambda state: restored.append(state.clone()))
    state = checkpoints._rng_state()
    assert torch.equal(state["mps"], rng)
    checkpoints._validate_rng(state, None)
    checkpoints._restore_rng(state)
    assert len(restored) == 1 and torch.equal(restored[0], rng)
    # Return the real CPU RNGs/flags to their prior values without an MPS API call.
    monkeypatch.setattr(checkpoints, "_mps_available", lambda: False)
    checkpoints._restore_rng(base)


@pytest.mark.parametrize("problem", ["legacy", "missing", "dtype", "shape", "size"])
def test_mps_resume_rejects_missing_or_malformed_rng_before_restoration(monkeypatch, problem):
    state = _cpu_state(monkeypatch)
    monkeypatch.setattr(checkpoints, "_mps_available", lambda: True)
    monkeypatch.setattr(torch.mps, "get_rng_state", lambda: torch.zeros(16, dtype=torch.uint8))
    if problem == "legacy":
        del state["mps"]
    elif problem == "dtype":
        state["mps"] = torch.zeros(16, dtype=torch.float32)
    elif problem == "shape":
        state["mps"] = torch.zeros((4, 4), dtype=torch.uint8)
    elif problem == "size":
        state["mps"] = torch.zeros(8, dtype=torch.uint8)
    before = torch.get_rng_state().clone()
    with pytest.raises(ResearchIntegrityError, match="MPS"):
        checkpoints._validate_rng(copy.deepcopy(state), None)
    assert torch.equal(before, torch.get_rng_state())


def test_mps_state_cannot_resume_on_cpu_only_host(monkeypatch):
    state = _cpu_state(monkeypatch)
    state["mps"] = torch.zeros(16, dtype=torch.uint8)
    with pytest.raises(ResearchIntegrityError, match="MPS availability differs"):
        checkpoints._validate_rng(state, None)
