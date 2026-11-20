"""Synthetic metadata tests: planning never authorizes real-data research execution."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from tinyusfm_research.errors import ResearchIntegrityError
from tinyusfm_research.segmentation.exploratory_config import (
    ROLES,
    load_exploratory_config,
    main,
    preflight,
)

RECIPE = Path(__file__).resolve().parents[2] / "configs/exploratory_buscot.yaml"


def synthetic_summary(*, counts=None):
    counts = {role: 0 for role in ROLES} if counts is None else counts
    return {
        "decision": "NEEDS DATA REVISION",
        "provisional_images": sum(counts.values()),
        "provisional_groups": sum(counts.values()),
        "role_group_counts": counts,
        "permission_status": "unverified",
        "clinical_validation": "pending",
    }


def test_recipe_loads_without_reading_weights_labels_or_creating_outputs(tmp_path):
    config = load_exploratory_config(RECIPE, project_root=tmp_path)
    assert config.data.source == "BUS-CoT"
    assert config.data.clinical_validation == "pending"
    assert config.training.max_optimizer_steps == 20
    assert config.validation.assessment_locked is True
    assert list(tmp_path.iterdir()) == []


def test_empty_roles_and_both_permission_questions_block_execution(tmp_path):
    config = load_exploratory_config(RECIPE, project_root=tmp_path)
    blockers = preflight(config, synthetic_summary())
    assert "execution_disabled_planning_only" in blockers
    assert "dataset_use_permission_unverified" in blockers
    assert "checkpoint_use_permission_unverified" in blockers
    assert "no_defensible_nonempty_provisional_cohort" in blockers
    assert all(f"empty_partition:{role}" in blockers for role in ROLES)
    assert list(tmp_path.iterdir()) == []


def test_nonempty_synthetic_groups_do_not_bypass_permission_or_adapter_boundary(tmp_path):
    config = load_exploratory_config(RECIPE, project_root=tmp_path)
    summary = synthetic_summary(counts={role: 1 for role in ROLES})
    blockers = preflight(config, summary)
    assert "no_defensible_nonempty_provisional_cohort" not in blockers
    assert "dataset_use_permission_unverified" in blockers
    assert "checkpoint_use_permission_unverified" in blockers
    assert (
        "BUS-CoT_exploratory_training_adapter_not_implemented_old_runner_incompatible" in blockers
    )
    assert "execution_disabled_planning_only" in blockers


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("execution_enabled: false", "execution_enabled: true"),
        ("execution_enabled: false", "execution_enabled: 0"),
        ("clinical_validation: pending", "clinical_validation: approved"),
        ("assessment_locked: true", "assessment_locked: false"),
        ("assessment_locked: true", "assessment_locked: 1"),
        ("train_partitions: [L_seed]", "train_partitions: [T]"),
        ("train_partitions: [L_seed]", "train_partitions: [U0]"),
        ("train_partitions: [L_seed]", "train_partitions: [V_cal]"),
        ("stopping_partition: V_stop", "stopping_partition: T"),
        ("train_partitions: [L_seed]", "train_partitions: []"),
        ("max_optimizer_steps: 20", "max_optimizer_steps: 20000"),
        ("batch_size: 1", "batch_size: true"),
        ("mask_interpolation: nearest", "mask_interpolation: bilinear"),
        ("augmentation: none", "augmentation: hue_jitter"),
        ("learning_rate: 0.0001", "learning_rate: .nan"),
        ("mean: [0.485, 0.456, 0.406]", "mean: [0.0, 0.0, 0.0]"),
        ("schema_version: 1", "schema_version: 1\ninvented_option: true"),
        ("every_optimizer_steps: 5", "every_optimizer_steps: 50"),
        ("status: unverified", "status: verified"),
        ("output_root: runs/exploratory_buscot_baseline", "output_root: ../outside"),
    ],
)
def test_rejects_unsafe_or_ambiguous_recipe_changes(tmp_path, old, new):
    document = RECIPE.read_text(encoding="utf-8")
    assert old in document
    path = tmp_path / "invalid.yaml"
    path.write_text(document.replace(old, new), encoding="utf-8")
    with pytest.raises((ValidationError, ResearchIntegrityError)):
        load_exploratory_config(path, project_root=tmp_path)


def test_duplicate_yaml_keys_fail_before_preflight(tmp_path):
    path = tmp_path / "duplicate.yaml"
    path.write_text(RECIPE.read_text(encoding="utf-8") + "\nschema_version: 1\n")
    with pytest.raises(ResearchIntegrityError, match="Duplicate"):
        load_exploratory_config(path, project_root=tmp_path)


def test_missing_or_forged_partition_summary_is_not_readiness(tmp_path):
    config = load_exploratory_config(RECIPE, project_root=tmp_path)
    assert "invalid_or_missing_group_partition_counts" in preflight(config, {})
    summary = synthetic_summary()
    summary["role_group_counts"]["T"] = True
    assert "invalid_or_missing_group_partition_counts" in preflight(config, summary)
    summary = synthetic_summary(counts={role: 1 for role in ROLES})
    summary["provisional_groups"] = 99
    assert "partition_group_count_inconsistent" in preflight(config, summary)
    summary["clinical_validation"] = "approved"
    assert "unexpected_clinical_validation_claim" in preflight(config, summary)


def test_cli_preflight_is_read_only_and_returns_nonzero_even_for_nonempty_summary(tmp_path, capsys):
    import json

    folder = tmp_path / "reports/exploratory_buscot_20261120/cohort"
    folder.mkdir(parents=True)
    path = folder / "summary.json"
    path.write_text(json.dumps(synthetic_summary(counts={role: 1 for role in ROLES})))
    before = path.read_bytes()
    assert main(["--project-root", str(tmp_path), "--config", str(RECIPE)]) == 2
    output = json.loads(capsys.readouterr().out)
    assert output["execution_allowed"] is False
    assert "dataset_use_permission_unverified" in output["blockers"]
    assert path.read_bytes() == before
    assert not (tmp_path / "runs").exists()
