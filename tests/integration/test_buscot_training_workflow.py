"""Synthetic-only end-to-end workflow tests. No medical assets or pretrained claims."""

import argparse
import json

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from tinyusfm_research.data.buscot_archive import sha256
from tinyusfm_research.errors import ResearchIntegrityError
from tinyusfm_research.reproducibility import seed_everything
from tinyusfm_research.segmentation import buscot_baseline as workflow

pytestmark = pytest.mark.integration


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def synthetic_bundle(tmp_path, monkeypatch):
    """Replace only artifact/identity registry and model construction in test process.

    Real preflight, permissions, dataset, engine, checkpoint and resume logic still run.
    Temporary permission evidence explicitly describes software fixtures, not a grant
    for BUS-CoT or TinyUSFM.
    """
    bundle = tmp_path / "synthetic_bundle"
    bundle.mkdir()
    artifact = bundle / "synthetic_artifact.txt"
    artifact.write_text("UNTRAINED SOFTWARE FIXTURE; not pretrained weights.")
    artifact_sha = sha256(artifact)
    monkeypatch.setattr(workflow, "ENCODER_SHA", artifact_sha)
    evidence = bundle / "synthetic_permission.txt"
    evidence.write_text("SYNTHETIC SOFTWARE TEST ONLY: no actual dataset or checkpoint grant.")
    rows = []
    for i in range(16):
        rgb = np.zeros((16, 20, 3), dtype=np.uint8)
        rgb[:, :, 0] = 30 + i * 10
        rgb[4:10, 4:10, 2] = 240
        mask = np.zeros((16, 20), dtype=np.uint8)
        mask[3:9, 4:10] = 1
        image_path, mask_path = bundle / f"rgb_{i}.png", bundle / f"mask_{i}.png"
        Image.fromarray(rgb).save(image_path)
        Image.fromarray(mask).save(mask_path)
        rows.append(
            {
                "image_id": f"synthetic-{i:02}",
                "group_id": f"synthetic-group-{i:02}",
                "partition": "L_seed" if i < 8 else "V_stop",
                "source_dataset": "synthetic",
                "image_path": image_path.name,
                "image_sha256": sha256(image_path),
                "width": 20,
                "height": 16,
                "masks": [{"path": mask_path.name, "sha256": sha256(mask_path)}],
            }
        )
    expected = {
        r["image_id"]: {
            k: r[k]
            for k in ("group_id", "partition", "source_dataset", "image_sha256", "width", "height")
        }
        | {"mask_sha256": [m["sha256"] for m in r["masks"]]}
        for r in rows
    }
    monkeypatch.setattr(workflow, "permitted_identities", lambda: expected)
    grant = {
        "provider_url": "https://example.invalid/synthetic-fixture",
        "review_reference": "test-only",
        "allowed_actions": ["research_training"],
        "evidence": {"path": evidence.name, "sha256": sha256(evidence)},
    }
    permissions = bundle / "permissions.json"
    write_json(
        permissions,
        {
            "schema_version": 1,
            "status": "documented",
            "dataset_grants": [
                {**grant, "source_dataset": "synthetic", "image_ids": [r["image_id"] for r in rows]}
            ],
            "checkpoint_grant": {**grant, "artifact_sha256": artifact_sha},
        },
    )
    write_json(
        bundle / "bundle.json",
        {
            "schema_version": 1,
            "cohort_sha256": workflow.MANIFEST_SHA,
            "records": rows,
            "encoder": {"path": artifact.name, "sha256": artifact_sha},
            "permissions": {"path": permissions.name, "sha256": sha256(permissions)},
            "cloud_staging_authorized": False,
            "clinical_validation": "pending",
        },
    )

    class SyntheticSegmentor(nn.Sequential):
        def __init__(self):
            super().__init__(nn.Conv2d(3, 2, 1), nn.Dropout2d(0.1), nn.Conv2d(2, 1, 1))
            self.synthetic_only = True
            self.variant = "synthetic-software-fixture"
            self.initialization = "untrained"
            self.encoder_provenance = None

    def initialize(cfg, directory, data):
        torch.set_num_threads(1)
        generator = seed_everything(cfg.seed, deterministic=cfg.deterministic)
        model = SyntheticSegmentor()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
        loaders = {
            role: DataLoader(
                workflow.PermittedDataset(directory, data["records"], role, cfg.resolution),
                batch_size=cfg.batch_size,
                shuffle=role == "L_seed",
                num_workers=0,
                generator=generator
                if role == "L_seed"
                else torch.Generator().manual_seed(cfg.seed),
            )
            for role in ("L_seed", "V_stop")
        }
        return model, optimizer, loaders, {"synthetic_only": True, "initialization": "untrained"}

    monkeypatch.setattr(workflow, "_initialize", initialize)
    cfg = workflow.load_config(workflow.Path("configs/m1_baseline.yaml"))
    cfg = cfg.model_copy(update={"device": "cpu", "batch_size": 2, "patience": 0, "epochs": 2})
    return bundle, cfg


def arguments(bundle, output, command="train", **updates):
    args = dict(
        command=command,
        bundle=bundle,
        run_dir=output,
        resume=None,
        resume_sha256=None,
        checkpoint=None,
        checkpoint_sha256=None,
        epochs=None,
        steps=1,
    )
    args.update(updates)
    return argparse.Namespace(**args)


def read_checkpoint(pointer):
    value = json.loads(pointer.read_text())
    assert sha256(workflow.Path(value["path"])) == value["sha256"]
    return value, torch.load(value["path"], map_location="cpu", weights_only=True)


def test_synthetic_train_resume_and_validation_are_reproducible(synthetic_bundle, tmp_path):
    bundle, cfg = synthetic_bundle
    full, first, resumed = (tmp_path / s for s in ("full", "first", "resumed"))
    workflow.run(arguments(bundle, full), cfg)
    workflow.run(arguments(bundle, first, epochs=1), cfg)
    pointer, _ = read_checkpoint(first / "last.json")
    workflow.run(
        arguments(
            bundle, resumed, resume=workflow.Path(pointer["path"]), resume_sha256=pointer["sha256"]
        ),
        cfg,
    )
    final_pointer, final = read_checkpoint(resumed / "last.json")
    _, expected = read_checkpoint(full / "last.json")
    assert final["epoch"] == expected["epoch"] == 2
    assert final["global_step"] == expected["global_step"] == 8
    for key, tensor in expected["model"].items():
        torch.testing.assert_close(final["model"][key], tensor, rtol=0, atol=0)
    assert (
        final["provenance"]["training_state"]["best"]
        == expected["provenance"]["training_state"]["best"]
    )
    assert (
        final["provenance"]["training_state"]["stale"]
        == expected["provenance"]["training_state"]["stale"]
    )
    torch.testing.assert_close(final["data_generator"], expected["data_generator"], rtol=0, atol=0)
    accesses = [json.loads(s) for s in (resumed / "label_accesses.jsonl").read_text().splitlines()]
    assert {r["role"] for r in accesses} == {"L_seed", "V_stop"}
    assert len([r for r in accesses if r["role"] == "L_seed"]) == 8
    evaluation = tmp_path / "evaluation"
    measured = workflow.run(
        arguments(
            bundle,
            evaluation,
            "validate",
            checkpoint=workflow.Path(final_pointer["path"]),
            checkpoint_sha256=final_pointer["sha256"],
        ),
        cfg,
    )
    assert measured["validation"]["images"] == measured["validation"]["patients"] == 8
    assert 0 <= measured["validation"]["dice"] <= 1
    assert 0 <= measured["validation"]["iou"] <= 1
    assert {
        json.loads(s)["role"]
        for s in (evaluation / "label_accesses.jsonl").read_text().splitlines()
    } == {"V_stop"}
    assert json.loads((evaluation / "metadata.json").read_text())["synthetic_only"] is True


def test_synthetic_benchmark_is_disposable(synthetic_bundle, tmp_path):
    bundle, cfg = synthetic_bundle
    out = tmp_path / "benchmark"
    result = workflow.run(arguments(bundle, out, "benchmark"), cfg)
    assert result["disposable_sanity_run"] is True
    assert result["training_sanity"]["optimizer_steps"] == 1
    assert not list(out.rglob("*.pt"))


def test_wrong_resume_configuration_cannot_load_labels(synthetic_bundle, tmp_path):
    bundle, cfg = synthetic_bundle
    out = tmp_path / "first"
    workflow.run(arguments(bundle, out, epochs=1), cfg)
    pointer, _ = read_checkpoint(out / "last.json")
    destination = tmp_path / "refused"
    with pytest.raises(ResearchIntegrityError, match="configuration"):
        workflow.run(
            arguments(
                bundle,
                destination,
                resume=workflow.Path(pointer["path"]),
                resume_sha256=pointer["sha256"],
            ),
            cfg.model_copy(update={"learning_rate": 0.123}),
        )
    assert not (destination / "label_accesses.jsonl").exists()


def test_categorical_masks_keep_rgb_and_union_only_original_instances(synthetic_bundle):
    bundle, cfg = synthetic_bundle
    data = workflow.preflight(bundle, cloud=False)
    dataset = workflow.PermittedDataset(bundle, data["records"], "L_seed", cfg.resolution)
    sample = dataset[0]
    assert sample["image"].shape == (3, 128, 128)
    assert not torch.equal(sample["image"][0], sample["image"][2])
    assert set(sample["mask"].unique().tolist()) == {0.0, 1.0}
    assert sample["mask"].sum() > 0
