"""Fail closed for ambiguous YAML, unintended execution and artifact path escapes."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from tinyusfm_research.config import ExperimentConfig, load_config
from tinyusfm_research.errors import ResearchIntegrityError


@pytest.mark.parametrize("seed", [True, -1, 2**32, "42", 42.5])
def test_invalid_seed_types_and_ranges(config_document, seed):
    config_document["seed"] = seed
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(config_document)


@pytest.mark.parametrize("field", ["deterministic", "research.enabled"])
def test_string_false_is_not_a_boolean(config_document, field):
    if "." in field:
        config_document["research"]["enabled"] = "false"
    else:
        config_document[field] = "false"
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(config_document)


@pytest.mark.parametrize("section", [None, "research", "paths"])
def test_unknown_keys_rejected(config_document, section):
    target = config_document if section is None else config_document[section]
    target["unapproved_option"] = 123
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(config_document)


def test_research_cannot_be_enabled(config_document):
    config_document["research"]["enabled"] = True
    with pytest.raises(ValidationError, match="not implemented"):
        ExperimentConfig.model_validate(config_document)


@pytest.mark.parametrize("duplicate", ["seed: 7\n", "research:\n  enabled: false\n"])
def test_duplicate_yaml_keys_rejected(tmp_path, config_document, duplicate):
    path = tmp_path / "duplicate.yaml"
    path.write_text(yaml.safe_dump(config_document) + duplicate, encoding="utf-8")
    with pytest.raises(ResearchIntegrityError, match="Duplicate"):
        load_config(path, project_root=tmp_path)


def test_unsafe_yaml_constructor_rejected(tmp_path):
    path = tmp_path / "unsafe.yaml"
    path.write_text("!!python/object/apply:os.system ['echo unsafe']", encoding="utf-8")
    with pytest.raises(yaml.constructor.ConstructorError):
        load_config(path, project_root=tmp_path)


def test_missing_required_configuration_rejected(config_document):
    del config_document["seed"]
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(config_document)


def test_boolean_schema_version_rejected(config_document):
    config_document["schema_version"] = True
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(config_document)


@pytest.mark.parametrize("path", ["..", "../outside"])
def test_output_path_escape_rejected(tmp_path, config_document, path):
    config_document["paths"]["runs"] = path
    config = ExperimentConfig.model_validate(config_document)
    with pytest.raises(ResearchIntegrityError):
        config.paths.resolve(tmp_path)


def test_paths_are_anchored_to_explicit_root(configured_project, monkeypatch, tmp_path):
    root, config = configured_project
    other = tmp_path / "unrelated"
    other.mkdir()
    monkeypatch.chdir(other)
    paths = config.paths.resolve(root)
    assert paths["runs"] == root / "runs"
    assert not paths["runs"].exists()  # Validation has no write side effects.
    assert load_config(Path("configs/infrastructure.yaml"), project_root=root) == config


def test_unresolved_scientific_choices_remain_unset(configured_project):
    _, config = configured_project
    assert not config.research.enabled
    assert config.research.task is None
    assert config.research.failure_threshold is None
    assert config.research.checkpoint_path is None
    assert config.research.checkpoint_sha256 is None
