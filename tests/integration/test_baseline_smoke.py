"""Actual TinyUSFM architecture on synthetic fixtures; no clinical results."""

import hashlib
import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from tinyusfm_research.segmentation.smoke import run_synthetic_smoke

pytestmark = pytest.mark.integration


def test_frozen_tinyusfm_synthetic_step_checkpoint_and_prediction(tmp_path):
    root = Path(__file__).resolve().parents[2]
    threads_before = torch.get_num_threads()
    rng_before = torch.get_rng_state().clone()
    result = run_synthetic_smoke(root, tmp_path, "frozen", seed=97)
    directory = Path(result["output_directory"])
    assert directory.parent == tmp_path
    assert result["synthetic_only"] and not result["research_results"]
    assert not result["pretrained"] and result["initialization"] == "untrained"
    assert not result["clinical_training_performed"]
    assert result["synthetic_optimizer_steps"] == 1
    assert result["synthetic_patients"] == result["synthetic_images"] == 2
    assert result["input_shape"] == [2, 3, 224, 224]
    assert result["probability_shape"] == result["mask_shape"] == [2, 1, 224, 224]
    assert result["finite_input"] and result["finite_probability"] and result["binary_mask"]
    assert result["frozen_backbone_unchanged"] and result["trainable_decoder_updated"]
    assert result["parameters"]["backbone_trainable"] == 0
    assert result["parameters"]["total"] > result["parameters"]["trainable"] > 0
    assert result["resume"]["model_state_exact"]
    assert result["resume"]["optimizer_state_exact"]
    assert result["resume"]["data_generator_state_exact"]
    assert result["resume"]["evaluation_prediction_exact"]
    assert torch.get_num_threads() == threads_before
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert not {"dice", "iou"}.intersection(result)
    assert json.loads((directory / "summary.json").read_text()) == result
    metadata = json.loads((directory / "metadata.json").read_text())
    assert metadata["environment"]["deterministic_algorithms"] is True
    assert metadata["hardware"]["torch_threads"] == 1
    assert metadata["hardware"]["gpu_used"] is False
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    assert [event["event"] for event in events] == ["started", "one_step_completed", "completed"]
    assert all(event["synthetic_only"] and not event["research_results"] for event in events)
    checkpoint = Path(result["checkpoint"]["path"])
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == result["checkpoint"]["sha256"]
    payload = torch.load(checkpoint, weights_only=True)
    assert payload["provenance"]["pretrained"] is False
    assert payload["provenance"]["synthetic_only"] is True
    assert payload["model_metadata"]["encoder_provenance"] is None
    assert payload["epoch"] == payload["global_step"] == 1
    with Image.open(result["prediction_panel"]) as panel:
        assert panel.size == (896, 300)
    assert len(list((directory / "synthetic_fixtures").glob("*.png"))) == 4
