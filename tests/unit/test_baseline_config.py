"""Research execution must remain closed while the supplied recipe is unresolved."""

import hashlib
from pathlib import Path

import pytest
from pydantic import ValidationError

from tinyusfm_research.errors import ResearchIntegrityError
from tinyusfm_research.segmentation import baseline
from tinyusfm_research.segmentation.config import FileEvidence, load_baseline_config

ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "configs" / "tinyusfm_baseline.yaml"


def test_draft_parses_but_cannot_authorize_research(tmp_path):
    config = load_baseline_config(RECIPE, project_root=tmp_path)
    assert config.model.variant == "frozen"
    with pytest.raises(ResearchIntegrityError, match="approved"):
        config.require_research_evidence(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_no_model_construction_or_outputs_before_gate(monkeypatch, tmp_path, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("An unresolved protocol must fail before model/cohort construction")

    monkeypatch.setattr(baseline, "_initialize", forbidden)
    monkeypatch.setattr(baseline, "load_reviewed_cohort", forbidden)
    with pytest.raises(SystemExit) as exc:
        baseline.main(["train", "--project-root", str(tmp_path), "--config", str(RECIPE)])
    assert exc.value.code == 2
    assert "approved" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("batch_size: 2", "batch_size: true"),
        ("probability_threshold: 0.5", "probability_threshold: .nan"),
        ("train_partitions: [L_seed]", "train_partitions: [T]"),
        ("train_partitions: [L_seed]", "train_partitions: [U0]"),
        ("augmentation: none", "augmentation: hue_jitter"),
        ("learning_rate: 0.0001", "learning_rate: 0.0001\n  invented_option: 1"),
    ],
)
def test_rejects_ambiguous_or_forbidden_settings(tmp_path, old, new):
    path = tmp_path / "invalid.yaml"
    text = RECIPE.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises((ValidationError, ResearchIntegrityError)):
        load_baseline_config(path, project_root=tmp_path)


def test_duplicate_yaml_keys_fail(tmp_path):
    path = tmp_path / "duplicate.yaml"
    path.write_text(RECIPE.read_text(encoding="utf-8") + "\nschema_version: 1\n", encoding="utf-8")
    with pytest.raises(ResearchIntegrityError, match="Duplicate"):
        load_baseline_config(path, project_root=tmp_path)


def test_evidence_is_rehashed_not_trusted_by_filename(tmp_path):
    path = tmp_path / "approved_by_name_only.txt"
    path.write_bytes(b"synthetic review fixture")
    evidence = FileEvidence(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    assert evidence.verify(tmp_path) == path
    path.write_bytes(b"changed bytes")
    with pytest.raises(ResearchIntegrityError, match="pinned hash"):
        evidence.verify(tmp_path)


def test_cli_variant_cannot_override_locked_scientific_recipe(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        baseline.main(
            ["train", "--variant", "full", "--project-root", str(tmp_path), "--config", str(RECIPE)]
        )
    assert exc.value.code == 2
    assert "locked YAML" in capsys.readouterr().err
