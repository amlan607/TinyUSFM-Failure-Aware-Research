"""Check artifact identity without deserializing or executing a model checkpoint."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from tinyusfm_research.errors import ResearchIntegrityError


@dataclass(frozen=True)
class CheckpointProvenance:
    """Explicit user-audited provenance declarations, not proof of pretraining."""

    artifact: Path
    sha256: str
    source_repository: str
    source_commit: str
    initialization: Literal["pretrained", "untrained"]
    license_status: Literal["verified", "unverified"]
    license_reference: str


@dataclass(frozen=True)
class VerifiedArtifact:
    """Hash-matched file and declared provenance; tensor compatibility is unverified."""

    path: Path
    sha256: str
    source_repository: str
    source_commit: str


def verify_pretrained_artifact(
    provenance: CheckpointProvenance, *, user_directed_reference: str | None = None
) -> VerifiedArtifact:
    """Fail closed unless a nonempty local artifact matches pinned provenance.

    This does not inspect tensors, load weights, establish their training history,
    or independently authenticate a license declaration. An explicit user-directed
    reference permits identity verification with license_status='unverified'; it
    does not turn that instruction into a rights-holder grant. A future integration must
    separately verify expected backbone keys and shapes before claiming a loaded
    pretrained model. Nothing here downloads resources or calls ``torch.load``.
    """
    if provenance.initialization != "pretrained":
        raise ResearchIntegrityError("An untrained artifact cannot be verified as pretrained.")
    user_directed = (
        provenance.license_status == "unverified"
        and isinstance(user_directed_reference, str)
        and bool(user_directed_reference.strip())
    )
    if not user_directed and (
        provenance.license_status != "verified" or not provenance.license_reference.strip()
    ):
        raise ResearchIntegrityError("Verified artifact-specific license evidence is required.")
    url = urlparse(provenance.source_repository)
    if url.scheme != "https" or not url.netloc or not url.path.strip("/"):
        raise ResearchIntegrityError("A source repository HTTPS URL is required.")
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", provenance.source_commit):
        raise ResearchIntegrityError("Pin a full source commit hash, not a mutable branch.")
    if not re.fullmatch(r"[0-9a-f]{64}", provenance.sha256):
        raise ResearchIntegrityError("A lowercase SHA-256 artifact digest is required.")
    path = Path(provenance.artifact).resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise ResearchIntegrityError("A nonempty local checkpoint artifact is required.")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    actual = digest.hexdigest()
    if actual != provenance.sha256:
        raise ResearchIntegrityError("Checkpoint SHA-256 differs from the pinned digest.")
    return VerifiedArtifact(path, actual, provenance.source_repository, provenance.source_commit)
