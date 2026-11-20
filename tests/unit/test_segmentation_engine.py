"""Synthetic software tests only; no pretrained or clinical performance claims."""

import copy
import math
import random
from dataclasses import dataclass

import numpy as np
import pytest
import torch
from torch import nn

from tinyusfm_research.data.labels import LabelPurpose
from tinyusfm_research.errors import ResearchIntegrityError
from tinyusfm_research.reproducibility import seed_everything
from tinyusfm_research.segmentation.checkpoints import resume_checkpoint, save_checkpoint
from tinyusfm_research.segmentation.engine import predict, train_one_epoch, validate
from tinyusfm_research.segmentation.losses import BinaryDiceBCELoss


@pytest.fixture(autouse=True)
def single_thread_toy_tests():
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(count)


class ToySegmentor(nn.Sequential):
    """An explicitly untrained software fixture; never the TinyUSFM baseline."""

    def __init__(self):
        super().__init__(
            nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4), nn.Dropout2d(0.2), nn.Conv2d(4, 1, 1)
        )
        self.variant = "synthetic-toy"
        self.initialization = "untrained"
        self.encoder_provenance = None


def batch():
    images = torch.linspace(-1, 1, 2 * 3 * 8 * 8).view(2, 3, 8, 8)
    masks = torch.zeros((2, 1, 8, 8))
    masks[0, :, 2:5, 3:7] = 1
    return {"image": images, "mask": masks, "patient_id": ["synthetic-a", "synthetic-b"]}


def test_dice_plus_binary_cross_entropy_known_value_and_gradient():
    logits = torch.zeros((1, 1, 2, 2), requires_grad=True)
    target = torch.ones_like(logits)
    loss = BinaryDiceBCELoss(lambda_ce=2)
    values = loss.components(logits, target)
    expected_dice_loss = 1 - (4 + 1e-6) / (6 + 1e-6)
    assert values["dice_loss"].item() == pytest.approx(expected_dice_loss)
    assert values["ce_loss"].item() == pytest.approx(math.log(2))
    assert values["loss"].item() == pytest.approx(expected_dice_loss + 2 * math.log(2))
    values["loss"].backward()
    assert torch.isfinite(logits.grad).all()
    assert (logits.grad < 0).all()


@pytest.mark.parametrize("bad", ["shape", "soft_mask", "nan_logits", "nan_targets"])
def test_loss_rejects_invalid_targets_and_logits(bad):
    logits = torch.zeros((1, 1, 2, 2))
    target = torch.zeros_like(logits)
    if bad == "shape":
        target = target[:, 0]
    elif bad == "soft_mask":
        target[0, 0, 0, 0] = 0.5
    elif bad == "nan_logits":
        logits[0, 0, 0, 0] = float("nan")
    else:
        target[0, 0, 0, 0] = float("nan")
    with pytest.raises(ResearchIntegrityError):
        BinaryDiceBCELoss()(logits, target)


@pytest.mark.parametrize("weight", [-1, True, float("inf"), "1"])
def test_invalid_cross_entropy_weight_rejected(weight):
    with pytest.raises(ResearchIntegrityError):
        BinaryDiceBCELoss(weight)


def test_one_step_updates_parameters_and_records_actual_loss():
    seed_everything(10)
    model = ToySegmentor()
    before = model[0].weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    report = train_one_epoch(
        model, [batch(), batch()], optimizer, "cpu", BinaryDiceBCELoss(), max_steps=1
    )
    assert report["optimizer_steps"] == 1 and report["images"] == 2
    assert report["loss"] > 0 and math.isfinite(report["loss"])
    assert not torch.equal(before, model[0].weight)


def test_validation_preserves_parameters_buffers_and_mixed_modes():
    seed_everything(11)
    model = ToySegmentor()
    model.train()
    model[2].eval()
    before = {key: value.clone() for key, value in model.state_dict().items()}
    modes = [module.training for module in model.modules()]
    result = validate(model, [batch()], "cpu", BinaryDiceBCELoss())
    assert result["patients"] == result["images"] == 2
    assert 0 <= result["dice"] <= 1 and 0 <= result["iou"] <= 1
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in before.items())
    assert modes == [module.training for module in model.modules()]


def test_predict_uses_sigmoid_and_returns_detached_cpu_maps():
    model = nn.Conv2d(3, 1, 1)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.fill_(math.log(3))
    probabilities, masks = predict(model, torch.zeros((1, 3, 8, 8)), "cpu", threshold=0.8)
    torch.testing.assert_close(probabilities, torch.full_like(probabilities, 0.75))
    assert probabilities.device.type == "cpu" and not probabilities.requires_grad
    assert masks.dtype == torch.bool and not masks.any()
    assert model.training


def test_training_denies_assessment_loader():
    @dataclass
    class DeclaredDataset:
        purpose: LabelPurpose = LabelPurpose.EVALUATION

    class Loader(list):
        dataset = DeclaredDataset()

    model = ToySegmentor()
    with pytest.raises(ResearchIntegrityError, match="purpose"):
        train_one_epoch(
            model,
            Loader([batch()]),
            torch.optim.SGD(model.parameters(), lr=0.1),
            "cpu",
            BinaryDiceBCELoss(),
        )


def _save_fixture(tmp_path):
    seed_everything(12)
    model = ToySegmentor()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    generator = torch.Generator().manual_seed(35)
    train_one_epoch(model, [batch()], optimizer, "cpu", BinaryDiceBCELoss())
    path = tmp_path / "synthetic_only.pt"
    config = {"seed": 12, "synthetic_only": True, "lambda_ce": 1.0}
    provenance = {"source": "synthetic software fixture", "pretrained": False}
    saved = save_checkpoint(
        path,
        model,
        optimizer,
        epoch=1,
        global_step=1,
        config=config,
        provenance=provenance,
        data_generator=generator,
    )
    return model, optimizer, generator, path, config, provenance, saved


def test_checkpoint_safe_load_and_exact_next_step_rng_resume(tmp_path):
    model, optimizer, generator, path, config, provenance, saved = _save_fixture(tmp_path)
    # weights_only loading must work without numpy arbitrary-pickle allowlisting.
    payload = torch.load(path, weights_only=True)
    assert payload["model_metadata"]["initialization"] == "untrained"
    expected = (
        random.random(),
        np.random.rand(),
        torch.rand(3),
        torch.rand(3, generator=generator),
    )
    train_one_epoch(model, [batch()], optimizer, "cpu", BinaryDiceBCELoss())
    expected_weights = {key: tensor.clone() for key, tensor in model.state_dict().items()}
    train_one_epoch(model, [batch()], optimizer, "cpu", BinaryDiceBCELoss())
    resumed = resume_checkpoint(
        path,
        model,
        optimizer,
        expected_config=config,
        expected_provenance=provenance,
        data_generator=generator,
        expected_sha256=saved["sha256"],
    )
    actual = (random.random(), np.random.rand(), torch.rand(3), torch.rand(3, generator=generator))
    assert resumed["epoch"] == resumed["global_step"] == 1
    assert expected[:2] == actual[:2]
    assert torch.equal(expected[2], actual[2]) and torch.equal(expected[3], actual[3])
    train_one_epoch(model, [batch()], optimizer, "cpu", BinaryDiceBCELoss())
    assert all(
        torch.equal(tensor, model.state_dict()[key]) for key, tensor in expected_weights.items()
    )
    assert model.initialization == "untrained"


@pytest.mark.parametrize(
    "problem", ["config", "provenance", "variant", "shape", "optimizer_shape", "hash"]
)
def test_resume_rejects_incompatibility_before_model_mutation(tmp_path, problem):
    model, optimizer, generator, path, config, provenance, _ = _save_fixture(tmp_path)
    expected_config, expected_provenance = copy.deepcopy(config), copy.deepcopy(provenance)
    if problem == "config":
        expected_config["seed"] = 99
    elif problem == "provenance":
        expected_provenance["pretrained"] = True
    elif problem == "variant":
        model.variant = "different"
    elif problem in ("shape", "optimizer_shape"):
        payload = torch.load(path, weights_only=True)
        if problem == "shape":
            key = next(iter(payload["model"]))
            payload["model"][key] = torch.zeros(1)
        else:
            key = next(iter(payload["optimizer"]["state"]))
            payload["optimizer"]["state"][key]["exp_avg"] = torch.zeros(1)
        torch.save(payload, path)
    before = {key: tensor.clone() for key, tensor in model.state_dict().items()}
    before_rng = torch.get_rng_state().clone()
    with pytest.raises(ResearchIntegrityError):
        resume_checkpoint(
            path,
            model,
            optimizer,
            expected_config=expected_config,
            expected_provenance=expected_provenance,
            data_generator=generator,
            expected_sha256="0" * 64 if problem == "hash" else None,
        )
    assert all(torch.equal(tensor, model.state_dict()[key]) for key, tensor in before.items())
    assert torch.equal(before_rng, torch.get_rng_state())


def test_checkpoint_never_overwrites_existing_run_artifact(tmp_path):
    model, optimizer, _, path, config, provenance, _ = _save_fixture(tmp_path)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        save_checkpoint(
            path, model, optimizer, epoch=1, global_step=1, config=config, provenance=provenance
        )
    assert path.read_bytes() == before
