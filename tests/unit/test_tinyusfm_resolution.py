"""Input-resolution compatibility checks on untrained, synthetic software fixtures."""

import pytest
import torch

from tinyusfm_research.errors import ResearchIntegrityError
from tinyusfm_research.models.tinyusfm import TinyUSFMSegmentor
from tinyusfm_research.segmentation.losses import BinaryDiceBCELoss


@pytest.fixture(autouse=True, scope="module")
def limited_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_opt_in_128_preserves_checkpoint_shapes_and_frozen_backward():
    model = TinyUSFMSegmentor("frozen", image_size=128).train()
    reference = TinyUSFMSegmentor("frozen")
    assert {k: v.shape for k, v in model.state_dict().items()} == {
        k: v.shape for k, v in reference.state_dict().items()
    }
    assert model.backbone.pos_embed.shape == (1, 197, 192)
    assert sum(p.numel() for p in model.backbone.parameters()) == 5524416
    assert model.initialization == "untrained" and model.encoder_provenance is None
    assert "bicubic" in model.resolution_recipe
    image = torch.rand((1, 3, 128, 128))
    positions_before = model.backbone.pos_embed.detach().clone()
    features = model.backbone(image)
    assert [tuple(value.shape) for value in features] == [(1, 192, 8, 8)] * 4
    assert [tuple(value.shape) for value in model.neck(features)] == [
        (1, 48, 32, 32),
        (1, 48, 16, 16),
        (1, 48, 8, 8),
        (1, 48, 4, 4),
    ]
    logits = model(image)
    assert logits.shape == (1, 1, 128, 128)
    loss = BinaryDiceBCELoss()(logits, torch.ones_like(logits))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None for p in model.backbone.parameters())
    gradient = model.decode_head.conv_seg.weight.grad
    assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert torch.equal(positions_before, model.backbone.pos_embed)


def test_explicit_224_matches_default_without_positional_interpolation():
    torch.manual_seed(1)
    default = TinyUSFMSegmentor().eval()
    torch.manual_seed(1)
    explicit = TinyUSFMSegmentor(image_size=224).eval()
    inputs = torch.rand((1, 3, 224, 224))
    with torch.no_grad():
        torch.testing.assert_close(default(inputs), explicit(inputs), rtol=0, atol=0)
    assert default.resolution_recipe == explicit.resolution_recipe == "reference_224"


def test_resolution_contract_is_explicit_and_never_silently_resizes():
    with pytest.raises(ResearchIntegrityError, match="128,128"):
        TinyUSFMSegmentor(image_size=128)(torch.zeros((1, 3, 224, 224)))
    with pytest.raises(ResearchIntegrityError, match="224,224"):
        TinyUSFMSegmentor()(torch.zeros((1, 3, 128, 128)))


@pytest.mark.parametrize("size", [True, 128.0, 160, 0, "128"])
def test_unsupported_sizes_are_not_accepted_as_reference_compatible(size):
    with pytest.raises(ResearchIntegrityError, match="image_size"):
        TinyUSFMSegmentor(image_size=size)
