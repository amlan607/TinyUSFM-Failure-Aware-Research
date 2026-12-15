"""Hardware inventory and synthetic smoke tests do not assert real GPU execution."""

import json

import pytest
import torch

from tinyusfm_research.errors import ResearchIntegrityError
from tinyusfm_research.experiments import hardware


def test_inventory_has_individual_devices_and_explicit_memory_policy():
    report = hardware.hardware_report()
    assert report["torch"] == str(torch.__version__)
    assert report["cuda_available"] == torch.cuda.is_available()
    assert len(report["cuda_devices"]) == (
        torch.cuda.device_count() if torch.cuda.is_available() else 0
    )
    assert "do not pool" in report["cuda_memory_policy"]
    assert report["mps_available"] == torch.backends.mps.is_available()


def test_unavailable_devices_fail_without_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    for device in ("cuda", "mps"):
        with pytest.raises(ResearchIntegrityError, match="unavailable"):
            hardware.resolve_device(device)
    assert hardware.resolve_device("cpu") == torch.device("cpu")


def test_mps_check_rejects_implicit_cpu_fallback(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    with pytest.raises(ResearchIntegrityError, match="FALLBACK"):
        hardware.resolve_device("mps")


def test_cpu_synthetic_backward_updates_head_and_never_claims_pretraining():
    report = hardware.synthetic_smoke("cpu", resolution=128, batch_size=1, seed=11)
    assert report["synthetic_only"] and not report["pretrained_weights_loaded"]
    assert not report["research_metrics_measured"]
    assert report["initialization"] == "untrained"
    assert report["dtype"] == "torch.float32"
    assert report["output_shape"] == [1, 1, 128, 128]
    assert all(report["checks"].values())
    assert report["parameters_trainable"] < report["parameters_total"]


def test_cli_preserves_previous_reports_and_records_device_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    path = tmp_path / "hardware.json"
    assert hardware.main(["--device", "cuda", "--output", str(path)]) == 2
    before = path.read_bytes()
    assert json.loads(before)["status"] == "failed"
    with pytest.raises(SystemExit) as exc:
        hardware.main(["--output", str(path)])
    assert exc.value.code == 2
    assert before == path.read_bytes()
