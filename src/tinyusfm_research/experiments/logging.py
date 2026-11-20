"""Versioned provenance snapshots; no experiment scores are generated here."""

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import torch

from ..config import ExperimentConfig


def _json(value) -> str:
    return json.dumps(value, allow_nan=False, sort_keys=True, ensure_ascii=False)


def _git(root: Path, *args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
    except (FileNotFoundError, subprocess.SubprocessError):
        return None


def source_fingerprint(root: Path) -> str:
    """Include uncommitted source/config changes, not generated runs or private data."""
    files = [*root.glob("src/**/*.py"), *root.glob("configs/**/*.yaml")]
    files += [root / name for name in ("pyproject.toml", "uv.lock", ".python-version")]
    digest = hashlib.sha256()
    for path in sorted(p for p in files if p.is_file()):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def environment_metadata(root: Path) -> dict:
    status = _git(root, "status", "--porcelain")
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torch", "numpy", "pillow", "PyYAML", "pydantic")
        },
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda_version": torch.version.cuda,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "pythonhashseed_at_launch": os.environ.get("PYTHONHASHSEED"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "git_commit": _git(root, "rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "git_status": status,
        "source_sha256": source_fingerprint(root),
    }


class RunLogger:
    """One-process, append-only JSONL writer for synthetic infrastructure checks.

    Never reuse a run ID. Each future scientific runner will need a distinct lifecycle
    and protocol lock, rather than treating these software events as medical results.
    """

    def __init__(self, config: ExperimentConfig, *, project_root: Path, run_id: str | None = None):
        root = project_root.resolve(strict=True)
        if run_id is None:
            run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:12]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,100}", run_id):
            raise ValueError("Invalid run ID")
        config_json = _json(config.model_dump())
        metadata = {
            "artifact_type": "infrastructure_check",
            "synthetic_only": True,
            "research_results": False,
            "created_at_utc": datetime.now(UTC).isoformat(),
            "run_id": run_id,
            "config_sha256": hashlib.sha256(config_json.encode()).hexdigest(),
            "project_root": str(root),
            "resolved_paths": {
                name: str(path) for name, path in config.paths.resolve(root).items()
            },
            "environment": environment_metadata(root),
        }
        metadata_json = _json(metadata)
        runs = config.paths.resolve(root)["runs"]
        runs.mkdir(parents=True, exist_ok=True)
        self.directory = runs / run_id
        self.directory.mkdir(exist_ok=False)
        (self.directory / "config.json").write_text(config_json + "\n", encoding="utf-8")
        (self.directory / "metadata.json").write_text(metadata_json + "\n", encoding="utf-8")
        (self.directory / "events.jsonl").touch(exist_ok=False)
        (self.directory / "checkpoints").mkdir()

    def log_event(self, event: str, **fields) -> None:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", event):
            raise ValueError("Event names must be lowercase identifiers")
        record = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "event": event,
            "artifact_type": "infrastructure_check",
            "synthetic_only": True,
            "research_results": False,
            "fields": fields,
        }
        line = _json(record)  # Validate before appending: reject NaN/Inf and non-JSON values.
        with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
