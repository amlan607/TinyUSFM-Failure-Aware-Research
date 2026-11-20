"""All fixtures are software-only. No real patient data or model checkpoints."""

from pathlib import Path

import pytest
import yaml

from tinyusfm_research.config import load_config


@pytest.fixture
def config_document():
    path = Path(__file__).resolve().parents[1] / "configs/infrastructure.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.fixture
def configured_project(tmp_path, config_document):
    (tmp_path / "configs").mkdir()
    path = tmp_path / "configs/infrastructure.yaml"
    path.write_text(yaml.safe_dump(config_document), encoding="utf-8")
    return tmp_path, load_config(path, project_root=tmp_path)
