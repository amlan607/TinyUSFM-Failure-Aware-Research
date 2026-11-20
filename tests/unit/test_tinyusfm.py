"""Architecture/software tests only; synthetic checkpoints are not pretrained weights."""

import hashlib
from dataclasses import replace

import pytest
import torch
from torch import nn

from tinyusfm_research.errors import ResearchIntegrityError
from tinyusfm_research.models.lora import LoRALinear
from tinyusfm_research.models.provenance import VerifiedArtifact
from tinyusfm_research.models.tinyusfm import (
    SOURCE_COMMIT,
    SOURCE_REPOSITORY,
    TinyUSFMSegmentor,
    load_pretrained_encoder,
)


@pytest.fixture(autouse=True, scope="module")
def limited_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _synthetic_artifact(tmp_path, state):
    # Trusted test-only provenance declaration exercises mechanics, not pretraining.
    path = tmp_path / "synthetic_tensor_fixture.pt"
    torch.save(state, path)
    return VerifiedArtifact(
        path, hashlib.sha256(path.read_bytes()).hexdigest(), SOURCE_REPOSITORY, SOURCE_COMMIT
    )


def _encoder_state(model):
    return {"model." + name: value.clone() for name, value in model.backbone.state_dict().items()}


def test_documented_intermediate_and_decoder_shapes():
    model = TinyUSFMSegmentor().eval()
    assert model.initialization == "untrained"
    assert model.encoder_provenance is None
    assert model.backbone.num_heads == 12
    assert model.backbone.embed_dims == 192
    assert model.backbone.out_indices == (3, 5, 7, 11)
    with torch.no_grad():
        inputs = torch.rand(1, 3, 224, 224)
        features = model.backbone(inputs)
        assert [tuple(f.shape) for f in features] == [(1, 192, 14, 14)] * 4
        pyramid = model.neck(features)
        assert [tuple(f.shape) for f in pyramid] == [
            (1, 48, 56, 56),
            (1, 48, 28, 28),
            (1, 48, 14, 14),
            (1, 48, 7, 7),
        ]
        logits = model(inputs)
        assert logits.shape == (1, 1, 224, 224)
        assert torch.isfinite(logits).all()


@pytest.mark.parametrize(
    "inputs",
    [
        torch.rand(1, 1, 224, 224),
        torch.rand(1, 3, 128, 128),
        torch.rand(3, 224, 224),
        torch.zeros(1, 3, 224, 224, dtype=torch.int64),
        torch.full((1, 3, 224, 224), float("nan")),
    ],
)
def test_invalid_inputs_fail_explicitly(inputs):
    with pytest.raises(ResearchIntegrityError):
        TinyUSFMSegmentor()(inputs)


@pytest.mark.parametrize("variant", ["frozen", "full", "lora"])
def test_variants_train_only_the_declared_parameters(variant):
    model = TinyUSFMSegmentor(variant=variant).train()
    assert all(p.requires_grad for p in model.neck.parameters())
    assert all(p.requires_grad for p in model.decode_head.parameters())
    if variant == "frozen":
        assert not model.backbone.training
        assert not any(p.requires_grad for p in model.backbone.parameters())
    elif variant == "full":
        assert model.backbone.training
        assert all(p.requires_grad for p in model.backbone.parameters())
    else:
        names = [name for name, p in model.backbone.named_parameters() if p.requires_grad]
        assert len(names) == 24
        assert all(".lora_A" in name or ".lora_B" in name for name in names)
    output = model(torch.randn(1, 3, 224, 224))
    output.square().mean().backward()
    assert model.decode_head.conv_seg.weight.grad is not None
    if variant == "frozen":
        assert model.backbone.patch_embed.proj.weight.grad is None
    if variant == "full":
        assert model.backbone.patch_embed.proj.weight.grad is not None
    if variant == "lora":
        assert model.backbone.blocks[0].attn.qkv.lora_B.grad is not None
        assert model.backbone.blocks[0].attn.qkv.weight.grad is None


def test_frozen_training_keeps_encoder_deterministic_and_decoder_stochastic():
    model = TinyUSFMSegmentor("frozen").train()
    assert not any(module.training for module in model.backbone.modules())
    assert model.decode_head.dropout.training
    inputs = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        first, second = model.backbone(inputs), model.backbone(inputs)
    assert all(torch.equal(a, b) for a, b in zip(first, second))


def test_zero_lora_update_preserves_linear_and_whole_model_outputs():
    original = nn.Linear(11, 17)
    adapted = LoRALinear(original, rank=3, scale=3)
    inputs = torch.randn(5, 11)
    torch.testing.assert_close(adapted(inputs), original(inputs), rtol=0, atol=0)
    torch.manual_seed(23)
    full = TinyUSFMSegmentor("full").eval()
    torch.manual_seed(23)
    lora = TinyUSFMSegmentor("lora").eval()
    with torch.no_grad():
        image = torch.randn(1, 3, 224, 224)
        torch.testing.assert_close(full(image), lora(image), rtol=0, atol=0)


def test_complete_synthetic_tensor_fixture_loads_and_decoder_stays_untouched(tmp_path):
    donor, recipient = TinyUSFMSegmentor(), TinyUSFMSegmentor()
    state = _encoder_state(donor)
    decoder = recipient.decode_head.conv_seg.weight.detach().clone()
    report = load_pretrained_encoder(recipient, _synthetic_artifact(tmp_path, state))
    assert report["used_encoder_key_coverage"] == 1
    assert recipient.initialization == "pretrained_encoder_random_decoder"
    assert recipient.encoder_provenance == report
    torch.testing.assert_close(donor.backbone.pos_embed, recipient.backbone.pos_embed)
    assert torch.equal(recipient.decode_head.conv_seg.weight, decoder)


@pytest.mark.parametrize("damage", ["missing", "shape", "extra", "namespace", "nan"])
def test_bad_checkpoint_cannot_partially_initialize_or_claim_pretraining(tmp_path, damage):
    model = TinyUSFMSegmentor()
    state = _encoder_state(model)
    key = "model.patch_embed.proj.weight"
    if damage == "missing":
        state.pop(key)
    elif damage == "shape":
        state[key] = torch.zeros(1)
    elif damage == "extra":
        state["model.unexpected_tensor"] = torch.ones(1)
    elif damage == "namespace":
        state["unknown.extra"] = torch.ones(1)
    else:
        state[key].fill_(float("nan"))
    before = model.backbone.pos_embed.detach().clone()
    with pytest.raises(ResearchIntegrityError):
        load_pretrained_encoder(model, _synthetic_artifact(tmp_path, state))
    assert model.initialization == "untrained"
    assert model.encoder_provenance is None
    assert torch.equal(before, model.backbone.pos_embed)


def test_artifact_hash_rechecked_at_load(tmp_path):
    model = TinyUSFMSegmentor()
    artifact = _synthetic_artifact(tmp_path, _encoder_state(model))
    artifact.path.write_bytes(b"not the verified artifact")
    with pytest.raises(ResearchIntegrityError, match="SHA-256"):
        load_pretrained_encoder(model, artifact)


def test_nonofficial_provenance_rejected(tmp_path):
    model = TinyUSFMSegmentor()
    artifact = _synthetic_artifact(tmp_path, _encoder_state(model))
    with pytest.raises(ResearchIntegrityError, match="pinned official"):
        load_pretrained_encoder(
            model, replace(artifact, source_repository="https://example.com/model")
        )


def test_lora_encoder_loading_retains_initial_zero_adaptation(tmp_path):
    donor = TinyUSFMSegmentor()
    model = TinyUSFMSegmentor("lora")
    report = load_pretrained_encoder(model, _synthetic_artifact(tmp_path, _encoder_state(donor)))
    assert report["lora_initialization"] == "zero_update"
    assert not model.backbone.blocks[0].attn.qkv.lora_B.detach().count_nonzero()


def test_unused_norm_can_be_omitted_but_is_reported(tmp_path):
    model = TinyUSFMSegmentor()
    state = {k: v for k, v in _encoder_state(model).items() if not k.startswith("model.norm.")}
    report = load_pretrained_encoder(model, _synthetic_artifact(tmp_path, state))
    assert report["optional_unused_norm_keys_missing"] == ["norm.bias", "norm.weight"]


def test_state_dictionary_shapes_and_parameter_count_are_fixed():
    model = TinyUSFMSegmentor("full")
    assert model.backbone.state_dict()["blocks.0.attn.qkv.weight"].shape == (576, 192)
    assert sum(p.numel() for p in model.backbone.parameters()) == 5524416
