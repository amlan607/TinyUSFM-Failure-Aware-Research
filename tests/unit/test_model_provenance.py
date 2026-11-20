"""Synthetic artifact identity tests; these files are not pretrained weights."""

import hashlib
from dataclasses import replace

import pytest

from tinyusfm_research.errors import ResearchIntegrityError
from tinyusfm_research.models import CheckpointProvenance, verify_pretrained_artifact


@pytest.fixture
def provenance(tmp_path):
    artifact = tmp_path / "synthetic_artifact.bin"
    artifact.write_bytes(b"synthetic software fixture, not model weights")
    return CheckpointProvenance(
        artifact=artifact,
        sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
        source_repository="https://example.org/synthetic/software-fixture",
        source_commit="a" * 40,
        initialization="pretrained",
        license_status="verified",
        license_reference="synthetic test declaration only",
    )


def test_matching_file_verifies_only_artifact_identity(provenance):
    result = verify_pretrained_artifact(provenance)
    assert result.path == provenance.artifact.resolve()
    assert result.sha256 == provenance.sha256


def test_changed_artifact_is_rejected(provenance):
    provenance.artifact.write_bytes(b"modified synthetic bytes")
    with pytest.raises(ResearchIntegrityError, match="SHA-256"):
        verify_pretrained_artifact(provenance)


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"initialization": "untrained"}, "untrained"),
        ({"license_status": "unverified"}, "license"),
        ({"license_reference": ""}, "license"),
        ({"source_repository": ""}, "repository"),
        ({"source_commit": "main"}, "commit"),
        ({"sha256": "not-a-digest"}, "SHA-256"),
    ],
)
def test_incomplete_or_untrained_provenance_is_rejected(provenance, changes, match):
    with pytest.raises(ResearchIntegrityError, match=match):
        verify_pretrained_artifact(replace(provenance, **changes))


def test_missing_file_does_not_fall_back_to_random_weights(provenance, tmp_path):
    missing = replace(provenance, artifact=tmp_path / "missing.pth")
    with pytest.raises(ResearchIntegrityError, match="local checkpoint"):
        verify_pretrained_artifact(missing)


def test_empty_file_is_not_a_checkpoint(provenance):
    provenance.artifact.write_bytes(b"")
    with pytest.raises(ResearchIntegrityError, match="nonempty"):
        verify_pretrained_artifact(provenance)
