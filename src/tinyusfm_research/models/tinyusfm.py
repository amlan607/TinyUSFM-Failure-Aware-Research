"""TinyUSFM-compatible native PyTorch baseline; construction is explicitly untrained.

Topology reference: MacDunno/TinyUSFM, commit
f3096e97da3814011c5f59176b5cc19b5477ac64, model/tinyusfm_seg.py, and
Ma et al., https://arxiv.org/abs/2510.19239. This is an independently expressed
implementation of the published/reference architecture, not vendored author code.
The source's final encoder norm is retained for state compatibility but is unused
in its intermediate feature path. Exact reference parity requires a separate test.
No weights, normalization, probabilities or pretraining are implied by construction.
"""

import hashlib
import io
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from tinyusfm_research.errors import ResearchIntegrityError

from .lora import LoRALinear
from .provenance import VerifiedArtifact

SOURCE_REPOSITORY = "https://github.com/MacDunno/TinyUSFM"
SOURCE_COMMIT = "f3096e97da3814011c5f59176b5cc19b5477ac64"


class _DropPath(nn.Module):
    def __init__(self, probability: float):
        super().__init__()
        self.probability = probability

    def forward(self, values):
        if not self.training or not self.probability:
            return values
        keep = 1.0 - self.probability
        mask = (
            keep
            + torch.rand(
                (values.shape[0],) + (1,) * (values.ndim - 1),
                dtype=values.dtype,
                device=values.device,
            )
        ).floor()
        return values * mask / keep


class _PatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, 192, kernel_size=16, stride=16)

    def forward(self, images):
        return self.proj(images).flatten(2).transpose(1, 2)


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_heads = 12
        self.scale = (192 // self.num_heads) ** -0.5
        self.qkv = nn.Linear(192, 576, bias=True)
        self.proj = nn.Linear(192, 192)

    def forward(self, tokens):
        batch, count, _ = tokens.shape
        q, k, v = self.qkv(tokens).reshape(batch, count, 3, 12, 16).permute(2, 0, 3, 1, 4)
        weights = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        return self.proj((weights @ v).transpose(1, 2).reshape(batch, count, 192))


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(192, 768)
        self.fc2 = nn.Linear(768, 192)

    def forward(self, tokens):
        return self.fc2(F.gelu(self.fc1(tokens)))


class _Block(nn.Module):
    def __init__(self, drop_path: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(192, eps=1e-6)
        self.attn = _Attention()
        self.drop_path = _DropPath(drop_path)
        self.norm2 = nn.LayerNorm(192, eps=1e-6)
        self.mlp = _MLP()

    def forward(self, tokens):
        tokens = tokens + self.drop_path(self.attn(self.norm1(tokens)))
        return tokens + self.drop_path(self.mlp(self.norm2(tokens)))


def _validate_images(images, image_size: int = 224):
    if (
        not isinstance(images, torch.Tensor)
        or images.ndim != 4
        or images.shape[0] < 1
        or tuple(images.shape[1:]) != (3, image_size, image_size)
        or not images.is_floating_point()
        or not torch.isfinite(images).all()
    ):
        raise ResearchIntegrityError(
            f"TinyUSFM requires finite floating RGB [B,3,{image_size},{image_size}] inputs"
        )


class TinyUSFMBackbone(nn.Module):
    """Twelve-head ViT-Tiny variant with four same-resolution intermediate outputs."""

    def __init__(self, *, image_size: int = 224):
        super().__init__()
        if type(image_size) is not int or image_size not in {128, 224}:
            raise ResearchIntegrityError("Explicit TinyUSFM image_size must be 128 or 224")
        self.image_size = image_size
        self.embed_dim = self.embed_dims = 192
        self.depth = 12
        self.num_heads = 12
        self.patch_size = 16
        self.out_indices = (3, 5, 7, 11)
        self.patch_embed = _PatchEmbed()
        self.cls_token = nn.Parameter(torch.empty(1, 1, 192))
        self.pos_embed = nn.Parameter(torch.empty(1, 197, 192))
        self.blocks = nn.ModuleList(_Block(float(p)) for p in torch.linspace(0, 0.1, 12))
        self.norm = nn.LayerNorm(192, eps=1e-6)  # Retained, unused by intermediate forward.
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, images):
        _validate_images(images, self.image_size)
        grid = self.image_size // self.patch_size
        tokens = self.patch_embed(images)
        tokens = torch.cat((self.cls_token.expand(images.shape[0], -1, -1), tokens), dim=1)
        # Keep the trained 14x14 parameter grid and checkpoint tensor shapes intact.
        # The opt-in 128px benchmark is a declared input-recipe deviation, not a
        # different encoder. The reference 224px path is exactly unchanged.
        position = self.pos_embed
        if grid != 14:
            patches = self.pos_embed[:, 1:].reshape(1, 14, 14, 192).permute(0, 3, 1, 2)
            patches = F.interpolate(patches, size=(grid, grid), mode="bicubic", align_corners=False)
            patches = patches.permute(0, 2, 3, 1).reshape(1, grid * grid, 192)
            position = torch.cat((self.pos_embed[:, :1], patches), dim=1)
        tokens = tokens + position
        features = []
        for index, block in enumerate(self.blocks):
            tokens = block(tokens)
            if index in self.out_indices:
                features.append(
                    tokens[:, 1:].transpose(1, 2).reshape(images.shape[0], 192, grid, grid)
                )
        return tuple(features)


class _FeaturePyramid(nn.Module):
    def __init__(self):
        super().__init__()
        self.projections = nn.ModuleList(nn.Conv2d(192, 48, 1) for _ in range(4))
        self.rescales = (4.0, 2.0, 1.0, 0.5)

    def forward(self, features):
        return tuple(
            F.interpolate(layer(feature), scale_factor=scale, mode="bilinear", align_corners=False)
            if scale != 1
            else layer(feature)
            for layer, feature, scale in zip(self.projections, features, self.rescales)
        )


class _FPNHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.lateral_convs = nn.ModuleList(
            nn.Sequential(nn.Conv2d(48, 128, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
            for _ in range(4)
        )
        self.fpn_convs = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True)
            )
            for _ in range(4)
        )
        self.dropout = nn.Dropout2d(0.1)
        self.conv_seg = nn.Conv2d(128, 1, 1)

    def forward(self, features):
        lateral = [layer(feature) for layer, feature in zip(self.lateral_convs, features)]
        for index in range(3, 0, -1):
            lateral[index - 1] = lateral[index - 1] + F.interpolate(
                lateral[index],
                size=lateral[index - 1].shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        maps = [layer(feature) for layer, feature in zip(self.fpn_convs, lateral)]
        fused = maps[0]
        for feature in maps[1:]:
            fused = fused + F.interpolate(
                feature, size=maps[0].shape[-2:], mode="bilinear", align_corners=False
            )
        return self.conv_seg(self.dropout(fused))


class TinyUSFMSegmentor(nn.Module):
    """Reference-compatible encoder/neck/FPN with explicit initialization and update policy."""

    def __init__(
        self,
        variant: str = "frozen",
        *,
        lora_rank: int = 4,
        lora_scale: float = 4,
        image_size: int = 224,
    ):
        super().__init__()
        if variant not in {"frozen", "full", "lora"}:
            raise ValueError("variant must be frozen, full or lora")
        self.variant = variant
        self.image_size = image_size
        self.resolution_recipe = (
            "reference_224"
            if image_size == 224
            else "128_benchmark_bicubic_patch_position_interpolation_align_corners_false"
        )
        self.initialization = "untrained"
        self.encoder_provenance = None
        self.backbone = TinyUSFMBackbone(image_size=image_size)
        self.neck = _FeaturePyramid()
        self.decode_head = _FPNHead()
        if variant != "full":
            self.backbone.requires_grad_(False)
        if variant == "lora":
            for block in self.backbone.blocks:
                block.attn.qkv = LoRALinear(block.attn.qkv, rank=lora_rank, scale=lora_scale)
        if variant == "frozen":
            self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.variant == "frozen":
            self.backbone.eval()
        return self

    def forward(self, images):
        _validate_images(images, self.image_size)
        logits = self.decode_head(self.neck(self.backbone(images)))
        return F.interpolate(
            logits, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False
        )


def load_pretrained_encoder(model: TinyUSFMSegmentor, artifact: VerifiedArtifact) -> dict:
    """Load all used encoder tensors atomically, using a hash-checked weights-only reader.

    The input artifact's provenance must already have been verified by the caller.
    This loader checks identity again and strictly rejects missing/extra/shape-incompatible
    encoder tensors. It does not independently authenticate author pretraining history.
    Decoder initialization remains random after this operation.
    """
    if not isinstance(model, TinyUSFMSegmentor) or not isinstance(artifact, VerifiedArtifact):
        raise ResearchIntegrityError("Use a TinyUSFM model and verified artifact")
    if (
        artifact.source_repository.rstrip("/") != SOURCE_REPOSITORY
        or artifact.source_commit != SOURCE_COMMIT
    ):
        raise ResearchIntegrityError("Artifact must identify the pinned official TinyUSFM source")
    if model.initialization != "untrained":
        raise ResearchIntegrityError("Load encoder weights into a fresh untrained model only")
    if model.variant == "lora" and any(
        bool(block.attn.qkv.lora_B.detach().count_nonzero()) for block in model.backbone.blocks
    ):
        raise ResearchIntegrityError("Load the encoder before training LoRA updates")
    payload = artifact.path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != artifact.sha256:
        raise ResearchIntegrityError("Checkpoint SHA-256 changed before model loading")
    try:
        raw = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ResearchIntegrityError("Checkpoint is not a safe tensor state dictionary") from exc
    if not isinstance(raw, Mapping) or not raw or any(not isinstance(k, str) for k in raw):
        raise ResearchIntegrityError("Expected a nonempty flat encoder tensor dictionary")
    expected = {k: v for k, v in model.backbone.state_dict().items() if ".lora_" not in k}
    prefixes = [
        prefix
        for prefix in ("model.", "backbone.", "")
        if all((prefix + key) in raw for key in expected if not key.startswith("norm."))
    ]
    if len(prefixes) != 1:
        raise ResearchIntegrityError("Checkpoint has missing or ambiguous encoder key coverage")
    prefix = prefixes[0]
    if prefix and any(not key.startswith(prefix) for key in raw):
        raise ResearchIntegrityError("Checkpoint contains entries outside its encoder namespace")
    mapped = {key[len(prefix) :]: value for key, value in raw.items() if key.startswith(prefix)}
    optional = {"norm.weight", "norm.bias"}
    allowed_unused = {"head.weight", "head.bias"}
    unexpected = set(mapped) - set(expected) - allowed_unused
    missing = set(expected) - set(mapped) - optional
    if missing or unexpected:
        raise ResearchIntegrityError(
            f"Encoder key mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )
    checked = {}
    for key in set(expected) & set(mapped):
        value = mapped[key]
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != expected[key].shape
            or not value.is_floating_point()
            or not torch.isfinite(value).all()
        ):
            raise ResearchIntegrityError(f"Invalid encoder tensor: {key}")
        checked[key] = value
    # Validate all keys first; no partial mutation occurs on rejection.
    state = model.backbone.state_dict()
    state.update(checked)
    model.backbone.load_state_dict(state, strict=True)
    report = {
        "artifact_sha256": artifact.sha256,
        "source_repository": SOURCE_REPOSITORY,
        "source_commit": SOURCE_COMMIT,
        "key_prefix": prefix,
        "used_encoder_key_coverage": 1.0,
        "loaded_tensor_count": len(checked),
        "optional_unused_norm_keys_missing": sorted(optional - set(checked)),
        "ignored_classifier_keys": sorted(set(mapped) & allowed_unused),
        "decoder_initialization": "random",
        "lora_initialization": "zero_update" if model.variant == "lora" else None,
    }
    model.initialization = "pretrained_encoder_random_decoder"
    model.encoder_provenance = report
    return report
