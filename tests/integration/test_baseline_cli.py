"""Synthetic runner gates and durable failure accounting; no TinyUSFM quality claims.

Resource approval and cohort review are explicitly mocked in runtime tests. The actual
manifest, role-restricted label store, paired preprocessing and checkpoint reader run.
All files are temporary and every mocked run is marked as a software test.
"""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from tinyusfm_research.data.labels import RestrictedLabelStore
from tinyusfm_research.data.manifest import ImageRecord, Manifest, Partition
from tinyusfm_research.errors import ResearchIntegrityError
from tinyusfm_research.evaluation.predictions import save_prediction_panel
from tinyusfm_research.segmentation import baseline
from tinyusfm_research.segmentation.checkpoints import save_checkpoint
from tinyusfm_research.segmentation.config import BaselineConfig, load_baseline_config

pytestmark = pytest.mark.integration
PROJECT = Path(__file__).resolve().parents[2]
ENVIRONMENT = {"source_sha256": "0" * 64, "packages": {"torch": "synthetic-test-context"}}
ENCODER_REPORT = {"synthetic_only": True, "pretrained": False, "encoder": "tiny-conv-fixture"}


@pytest.fixture(autouse=True)
def isolated_torch_state():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        yield
    torch.set_num_threads(threads)


class _SyntheticRun(baseline.BaselineRun):
    """Exercise the runner lifecycle with conspicuous temporary test metadata."""

    def __init__(self, root, config, *, operation, provenance):
        self.directory = config.output_directory(root) / ("synthetic_cli_" + uuid4().hex)
        self.directory.mkdir(parents=True, exist_ok=False)
        (self.directory / "checkpoints").mkdir()
        (self.directory / "predictions").mkdir()
        metadata = {
            "artifact_type": "synthetic_cli_integration_test",
            "synthetic_only": True,
            "research_results": False,
            "pretrained": False,
            "operation": operation,
            "provenance": provenance,
        }
        (self.directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        (self.directory / "events.jsonl").touch()

    def event(self, event, **fields):
        fields.update(synthetic_only=True, research_results=False, test_context=True)
        super().event(event, **fields)


class _SyntheticSegmentor(nn.Conv2d):
    def __init__(self):
        super().__init__(3, 1, kernel_size=1)
        self.variant = "synthetic-convolution-only"
        self.initialization = "untrained_synthetic_fixture"
        self.encoder_provenance = None


def _toy_initialize(config, root):
    model = _SyntheticSegmentor()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    return model, optimizer, dict(ENCODER_REPORT)


def _context(tmp_path, monkeypatch, *, holdout_locked=False, mismatched_training_mask=False):
    document = load_baseline_config(
        Path("configs/tinyusfm_baseline.yaml"), project_root=PROJECT
    ).model_dump()
    document["output_root"] = "runs/synthetic_cli"
    document["protocol"].update(status="approved", holdout_locked=holdout_locked)
    document["data"].update(image_root="images", mask_root="masks", decoder="binary_0_255")
    document["training"].update(cpu_threads=1, batch_size=1)
    config = BaselineConfig.model_validate(document)
    image_dir, mask_dir = tmp_path / "images", tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()
    records, labels, hashes = [], {}, {}
    for index, role in enumerate(
        (Partition.TARGET_SEED, Partition.STOPPING, Partition.TEST, Partition.POOL)
    ):
        image_path, mask_path = (
            image_dir / f"fixture_{index}.png",
            mask_dir / f"fixture_{index}.png",
        )
        pixels = np.zeros((16, 24, 3), dtype=np.uint8)
        pixels[:] = (30 + index, 50, 90)
        pixels[4:10, 7:17] = (190, 20, 40 + index)
        Image.fromarray(pixels).save(image_path)
        shape = (15, 24) if mismatched_training_mask and index == 0 else (16, 24)
        mask = np.zeros(shape, dtype=np.uint8)
        mask[4:10, 7:17] = 255
        Image.fromarray(mask).save(mask_path)
        image_id = f"synthetic-image-{index}"
        records.append(
            ImageRecord(
                image_id,
                f"synthetic-group-{index}",
                role,
                image_path,
                hashlib.sha256(image_path.read_bytes()).hexdigest(),
                "synthetic CLI fixture only",
                "synthetic-v1",
                "synthetic-rgb",
                24,
                16,
            )
        )
        labels[image_id] = mask_path
        hashes[image_id] = hashlib.sha256(mask_path.read_bytes()).hexdigest()
    manifest = Manifest(tuple(records))
    store = RestrictedLabelStore(
        manifest, labels, method_id="synthetic-cli-test", assessment_locked=holdout_locked
    )
    cohort_provenance = {"synthetic_only": True, "research_results": False}
    evidence = {"files": {}, "sha256": {"synthetic_metadata_only": "1" * 64}}
    monkeypatch.setattr(BaselineConfig, "require_research_evidence", lambda self, root: evidence)
    monkeypatch.setattr(
        baseline,
        "load_reviewed_cohort",
        lambda *_: (manifest, store, hashes, cohort_provenance),
    )
    monkeypatch.setattr(baseline, "environment_metadata", lambda root: dict(ENVIRONMENT))
    monkeypatch.setattr(baseline, "BaselineRun", _SyntheticRun)

    def synthetic_panel(*args, **kwargs):
        # The real command has verified author weights. Our mocked initializer has none.
        kwargs["initialization_label"] = "UNTRAINED synthetic convolution; software test only"
        return save_prediction_panel(*args, **kwargs)

    monkeypatch.setattr(baseline, "save_prediction_panel", synthetic_panel)
    return SimpleNamespace(
        config=config,
        root=tmp_path,
        manifest=manifest,
        store=store,
        provenance={
            "cohort": cohort_provenance,
            "evidence_hashes": evidence["sha256"],
            **ENVIRONMENT,
            "metric_grid": config.protocol.metric_grid,
            "encoder": dict(ENCODER_REPORT),
        },
    )


def _args(command, *, checkpoint=None, digest=None, image_id=None):
    return SimpleNamespace(
        command=command,
        checkpoint=checkpoint,
        checkpoint_sha256=digest,
        image_id=image_id,
    )


def _run_directory(context):
    directories = list(context.config.output_directory(context.root).iterdir())
    assert len(directories) == 1
    directory = directories[0]
    metadata = json.loads((directory / "metadata.json").read_text())
    assert metadata["synthetic_only"] and not metadata["research_results"]
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    assert all(event["synthetic_only"] and not event["research_results"] for event in events)
    return directory, events


def _checkpoint(context, *, updates):
    model, optimizer, _ = _toy_initialize(context.config, context.root)
    # Honest counters: only count actual tiny software-fixture optimizer steps.
    for _ in range(updates):
        optimizer.zero_grad(set_to_none=True)
        model(torch.ones(1, 3, 4, 4)).square().mean().backward()
        optimizer.step()
    generator = torch.Generator().manual_seed(911)
    checkpoint = save_checkpoint(
        context.root / "synthetic_checkpoint.pt",
        model,
        optimizer,
        epoch=updates,
        global_step=updates,
        config=context.config.model_dump(),
        provenance=context.provenance,
        data_generator=generator,
    )
    return checkpoint, generator.get_state().clone()


def test_schema_validity_never_authorizes_cli_training(tmp_path, monkeypatch, capsys):
    initialize = Mock(
        side_effect=AssertionError("An unresolved recipe must never initialize a model")
    )
    cohort = Mock(side_effect=AssertionError("An unresolved recipe must never load a cohort"))
    monkeypatch.setattr(baseline, "_initialize", initialize)
    monkeypatch.setattr(baseline, "load_reviewed_cohort", cohort)
    arguments = [
        "--project-root",
        str(tmp_path),
        "--config",
        str(PROJECT / "configs/tinyusfm_baseline.yaml"),
    ]
    assert baseline.main(["validate-config", *arguments]) == 0
    assert json.loads(capsys.readouterr().out)["research_ready"] is False
    with pytest.raises(SystemExit) as stopped:
        baseline.main(["train", *arguments])
    assert stopped.value.code == 2
    assert "approved" in capsys.readouterr().err
    initialize.assert_not_called()
    cohort.assert_not_called()
    assert not (tmp_path / "runs").exists()


def test_failed_pair_preflight_durably_accounts_label_access_without_model(tmp_path, monkeypatch):
    context = _context(tmp_path, monkeypatch, mismatched_training_mask=True)
    initialize = Mock(
        side_effect=AssertionError("Bad native registration must precede model creation")
    )
    monkeypatch.setattr(baseline, "_initialize", initialize)
    with pytest.raises(ResearchIntegrityError, match="spatial dimensions"):
        baseline.run_research(_args("train"), context.config, context.root)
    initialize.assert_not_called()
    directory, events = _run_directory(context)
    assert [event["event"] for event in events] == ["failed"]
    accesses = json.loads((directory / "label_accesses.json").read_text())
    assert len(accesses) == 1
    assert accesses[0]["image_id"] == "synthetic-image-0"
    assert accesses[0]["purpose"] == "training"
    assert not (directory / "summary.json").exists()
    assert not list((directory / "checkpoints").iterdir())


@pytest.mark.parametrize(
    "image_id,locked",
    [("synthetic-image-3", False), ("synthetic-image-3", True), ("synthetic-image-2", False)],
)
def test_pool_and_unlocked_holdout_inference_fail_before_model_or_labels(
    tmp_path, monkeypatch, image_id, locked
):
    context = _context(tmp_path, monkeypatch, holdout_locked=locked)
    initialize = Mock(side_effect=AssertionError("Forbidden image cannot enter the model"))
    monkeypatch.setattr(baseline, "_initialize", initialize)
    with pytest.raises(ResearchIntegrityError, match="Pool or unlocked"):
        baseline.run_research(
            _args("infer", checkpoint=Path("unused.pt"), digest="0" * 64, image_id=image_id),
            context.config,
            context.root,
        )
    initialize.assert_not_called()
    assert context.store.accesses == ()
    directory, events = _run_directory(context)
    assert [event["event"] for event in events] == ["failed"]
    assert json.loads((directory / "label_accesses.json").read_text()) == []


@pytest.mark.parametrize("failure", ["wrong_hash", "zero_updates"])
def test_invalid_checkpoint_never_opens_assessment_labels(tmp_path, monkeypatch, failure):
    context = _context(tmp_path, monkeypatch, holdout_locked=True)
    checkpoint, _ = _checkpoint(context, updates=0 if failure == "zero_updates" else 1)
    monkeypatch.setattr(baseline, "_initialize", _toy_initialize)
    expected = "Zero-update" if failure == "zero_updates" else "SHA-256"
    with pytest.raises(ResearchIntegrityError, match=expected):
        baseline.run_research(
            _args(
                "evaluate",
                checkpoint=Path(checkpoint["path"]),
                digest=checkpoint["sha256"] if failure == "zero_updates" else "0" * 64,
            ),
            context.config,
            context.root,
        )
    assert context.store.accesses == ()
    directory, events = _run_directory(context)
    assert [event["event"] for event in events] == ["failed"]
    assert json.loads((directory / "label_accesses.json").read_text()) == []
    assert not (directory / "summary.json").exists()


@pytest.mark.parametrize("operation", ["validate", "infer"])
def test_software_checkpoint_restores_sampler_for_validation_and_label_free_inference(
    tmp_path, monkeypatch, operation
):
    context = _context(tmp_path, monkeypatch)
    checkpoint, expected_generator = _checkpoint(context, updates=1)
    monkeypatch.setattr(baseline, "_initialize", _toy_initialize)
    actual_resume = baseline.resume_checkpoint
    resumed_generators = []

    def resume(*args, **kwargs):
        result = actual_resume(*args, **kwargs)
        resumed_generators.append(kwargs["data_generator"].get_state().clone())
        return result

    monkeypatch.setattr(baseline, "resume_checkpoint", resume)
    result = baseline.run_research(
        _args(
            operation,
            checkpoint=Path(checkpoint["path"]),
            digest=checkpoint["sha256"],
            image_id="synthetic-image-0" if operation == "infer" else None,
        ),
        context.config,
        context.root,
    )
    assert len(resumed_generators) == 1
    assert torch.equal(resumed_generators[0], expected_generator)
    directory, events = _run_directory(context)
    assert events[0]["initialization"] == "untrained_synthetic_fixture"
    assert events[0]["encoder_provenance"]["pretrained"] is False
    if operation == "infer":
        assert context.store.accesses == ()
        assert not result["quality_measured"]
        probability = np.load(directory / "predictions/probability_native.npy", allow_pickle=False)
        assert probability.shape == (16, 24)
        assert np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all()
        with Image.open(directory / "predictions/mask_native.png") as mask:
            assert mask.size == (24, 16)
    else:
        assert len(context.store.accesses) == 1
        assert context.store.accesses[0].purpose == "stopping"
        assert result["patients"] == result["images"] == 1
    assert (directory / "summary.json").exists()
