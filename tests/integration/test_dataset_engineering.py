"""End-to-end synthetic data engineering, not clinical results."""

import json

import pytest
from PIL import Image

from tinyusfm_research.data.engineering import main, synthetic_smoke

pytestmark = pytest.mark.integration


def test_synthetic_pipeline_smoke_and_visualization(tmp_path):
    output = tmp_path / "synthetic"
    result = synthetic_smoke(output, seed=57)
    assert result["synthetic_only"] is True
    assert result["training_performed"] is False
    assert result["batch_mask_shape"] == [2, 1, 224, 224]
    with Image.open(output / "synthetic_preprocessing.png") as image:
        assert image.size == (896, 288)
    audit = json.loads((output / "synthetic_audit.json").read_text())
    assert audit["counts"]["eligible_patients"] == 4
    assert audit["synthetic_only"] is True
    assert result["revealed_pool_patients"] == result["revealed_pool_masks"] == 1
    with pytest.raises(FileExistsError):
        synthetic_smoke(output)


def test_cli_default_config_fails_closed_without_publisher_metadata(tmp_path):
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    with pytest.raises(SystemExit) as error:
        main(["audit-bus", "--project-root", str(root), "--output", "reports/never_written.json"])
    assert error.value.code == 2
    assert not (root / "reports/never_written.json").exists()
