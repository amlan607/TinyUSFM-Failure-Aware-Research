"""Foundation-model contracts and artifact provenance checks; no model is bundled."""

from .interfaces import FoundationEncoder
from .provenance import CheckpointProvenance, VerifiedArtifact, verify_pretrained_artifact

__all__ = [
    "CheckpointProvenance",
    "FoundationEncoder",
    "VerifiedArtifact",
    "verify_pretrained_artifact",
]
