"""Download/inspect the public author-linked artifact, without loading model weights.

The metadata is acquisition evidence, not a license certificate or a performance result.
Run explicitly; this script is never invoked by training or tests.
"""

import argparse
import hashlib
import json
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import torch

from tinyusfm_research.models.tinyusfm import TinyUSFMBackbone

REPOSITORY = "https://github.com/MacDunno/TinyUSFM"
COMMIT = "f3096e97da3814011c5f59176b5cc19b5477ac64"
URL = "https://drive.google.com/uc?export=download&id=1P_wDuU-StALLJEBaymioaYu52CScW-l-"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument(
        "--existing-artifact", type=Path, help="Inspect existing bytes without download"
    )
    args = parser.parse_args()
    directory = args.output_directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    destination = directory / "TinyUSFM.pth"
    partial = directory / "TinyUSFM.pth.partial"
    digest = hashlib.sha256()
    count = 0
    headers = None
    if args.existing_artifact is not None:
        destination = args.existing_artifact.resolve(strict=True)
        count = destination.stat().st_size
        if not 0 < count <= 256 * 1024 * 1024:
            raise ValueError("Artifact must be nonempty and within the 256 MiB audit limit")
        digest.update(destination.read_bytes())
    else:
        with urllib.request.urlopen(URL, timeout=45) as response:
            content_type = response.headers.get("Content-Type", "")
            if "text/" in content_type or "html" in content_type:
                raise ValueError("Download returned a page instead of a checkpoint.")
            headers = dict(response.headers.items())
            with partial.open("xb") as stream:
                while block := response.read(1024 * 1024):
                    count += len(block)
                    if count > 256 * 1024 * 1024:
                        raise ValueError("Artifact exceeds the explicit 256 MiB audit limit.")
                    stream.write(block)
                    digest.update(block)
        if not count:
            raise ValueError("Empty artifact")
        partial.rename(destination)
    payload = torch.load(destination, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("Expected a state dictionary")
    tensors = {key: value for key, value in payload.items() if isinstance(value, torch.Tensor)}
    # Build only a random reference shape schema. No checkpoint tensor is assigned to it.
    torch.set_num_threads(1)
    expected = TinyUSFMBackbone().state_dict()
    expected_names = {"model." + key for key in expected}
    matched = [
        key
        for key, value in expected.items()
        if "model." + key in tensors
        and tensors["model." + key].shape == value.shape
        and tensors["model." + key].is_floating_point()
        and torch.isfinite(tensors["model." + key]).all()
    ]
    compatibility = {
        "expected_backbone_tensors": len(expected),
        "matching_finite_backbone_tensors": len(matched),
        "missing_keys": sorted(expected_names - set(payload)),
        "unexpected_keys": sorted(set(payload) - expected_names),
        "invalid_shape_or_values": sorted(set(expected) - set(matched)),
        "state_assigned_to_model": False,
        "numerical_upstream_parity_verified": False,
    }
    metadata = {
        "artifact_type": "public_checkpoint_acquisition_audit",
        "acquired_at_utc": datetime.now(UTC).isoformat(),
        "source_repository": REPOSITORY,
        "source_commit": COMMIT,
        "source_url": URL,
        "artifact": str(destination),
        "sha256": digest.hexdigest(),
        "bytes": count,
        "response_headers": headers,
        "top_level_keys": list(payload),
        "tensor_shapes": {key: list(value.shape) for key, value in tensors.items()},
        "tensor_elements": sum(value.numel() for value in tensors.values()),
        "compatibility": compatibility,
        "model_weights_loaded": False,
        "pretraining_history": "author-linked artifact; no independent training-history proof",
        "license_status": "unverified",
        "license_note": "Pinned README declares Apache-2.0; artifact-specific terms unresolved.",
        "upstream_published_hash": None,
    }
    (directory / "acquisition.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {key: metadata[key] for key in ("artifact", "sha256", "bytes", "tensor_elements")}
        )
    )


if __name__ == "__main__":
    main()
