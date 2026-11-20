"""Provenance and append-only structured event integrity; no clinical results."""

import json

import pytest

from tinyusfm_research.experiments import RunLogger
from tinyusfm_research.experiments.logging import source_fingerprint
from tinyusfm_research.reproducibility import seed_everything


def test_run_records_resolved_config_environment_and_no_fake_results(configured_project):
    root, config = configured_project
    seed_everything(config.seed)
    run = RunLogger(config, project_root=root, run_id="synthetic_only")
    snapshot = json.loads((run.directory / "config.json").read_text(encoding="utf-8"))
    metadata = json.loads((run.directory / "metadata.json").read_text(encoding="utf-8"))
    assert snapshot == config.model_dump()
    assert metadata["resolved_paths"]["runs"] == str(root / "runs")
    assert metadata["synthetic_only"] is True
    assert metadata["research_results"] is False
    assert metadata["environment"]["packages"]["torch"].startswith("2.6.0")
    assert metadata["environment"]["deterministic_algorithms"] is True
    assert len(metadata["config_sha256"]) == 64
    assert "git_commit" in metadata["environment"]
    assert list((run.directory / "checkpoints").iterdir()) == []
    run.log_event("software_assertion_passed", fixture="synthetic")
    record = json.loads((run.directory / "events.jsonl").read_text(encoding="utf-8"))
    assert record["fields"]["fixture"] == "synthetic"


def test_existing_run_never_overwritten(configured_project):
    root, config = configured_project
    run = RunLogger(config, project_root=root, run_id="fixed")
    original = (run.directory / "metadata.json").read_bytes()
    with pytest.raises(FileExistsError):
        RunLogger(config, project_root=root, run_id="fixed")
    assert (run.directory / "metadata.json").read_bytes() == original


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_events_rejected_without_partial_append(configured_project, bad_value):
    root, config = configured_project
    run = RunLogger(config, project_root=root)
    run.log_event("software_check", valid=True)
    events = run.directory / "events.jsonl"
    before = events.read_bytes()
    with pytest.raises(ValueError):
        run.log_event("software_check", nested={"value": bad_value})
    assert events.read_bytes() == before


@pytest.mark.parametrize("run_id", ["../escape", "a/b", "", "a\\b"])
def test_invalid_run_identifiers(configured_project, run_id):
    root, config = configured_project
    with pytest.raises(ValueError):
        RunLogger(config, project_root=root, run_id=run_id)


def test_source_fingerprint_detects_uncommitted_edits(configured_project):
    root, _ = configured_project
    source = root / "src/example.py"
    source.parent.mkdir()
    source.write_text("value = 1\n", encoding="utf-8")
    before = source_fingerprint(root)
    source.write_text("value = 2\n", encoding="utf-8")
    assert source_fingerprint(root) != before
