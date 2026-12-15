"""Baseline guard tests; documentary grants below are software fixtures only.

Real-cohort tests inspect recorded identities and label-index metadata, never image
or mask pixels. Synthetic grant fixtures convey no actual permission to use data.
"""

import copy
import json
from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from tinyusfm_research.errors import ResearchIntegrityError
from tinyusfm_research.segmentation import buscot_baseline as workflow

PROJECT = Path(__file__).resolve().parents[2]
EXPECTED_SEED = {"002064", "002199", "002288", "002321", "002337", "002340", "002386", "002633"}
EXPECTED_VALIDATION = {
    "002169",
    "002206",
    "002247",
    "002314",
    "002319",
    "002335",
    "007269",
    "007916",
}


def fail_access(*args, **kwargs):
    pytest.fail("Guard unexpectedly reached asset, permission or copy access")


def registry_rows():
    """Bundle-shaped metadata; no pixels, masks or checkpoint material are created."""
    return [
        {
            "image_id": image_id,
            **{k: v for k, v in value.items() if k != "mask_sha256"},
            "image_path": f"synthetic_unopened/{image_id}.png",
            "masks": [
                {"path": f"synthetic_unopened/{image_id}_{i}.png", "sha256": digest}
                for i, digest in enumerate(value["mask_sha256"])
            ],
        }
        for image_id, value in workflow.permitted_identities().items()
    ]


@pytest.fixture
def synthetic_rows():
    return [
        {"image_id": "software-seed", "source_dataset": "SOFTWARE_TEST"},
        {"image_id": "software-validation", "source_dataset": "SOFTWARE_TEST"},
    ]


def synthetic_documentary_permissions(tmp_path, rows, *, cloud=False):
    """Exercise evidence/schema checks; this fixture is never an actual rights grant."""
    document = tmp_path / "software_fixture_only.txt"
    document.write_text(
        "SOFTWARE TEST FIXTURE ONLY. Not a real rights-holder grant or permission.\n",
        encoding="utf-8",
    )
    actions = ["research_training"] + (["cloud_staging"] if cloud else [])
    grant = {
        "source_dataset": "SOFTWARE_TEST",
        "image_ids": [r["image_id"] for r in rows],
        "provider_url": "https://software-fixture.invalid/terms",
        "review_reference": "SOFTWARE_TEST_ONLY_not_an_actual_independent_review",
        "allowed_actions": actions,
        "evidence": {"path": document.name, "sha256": workflow.sha256(document)},
    }
    value = {
        "schema_version": 1,
        "status": "documented",
        "dataset_grants": [grant],
        "checkpoint_grant": {
            **copy.deepcopy(grant),
            "artifact_sha256": workflow.ENCODER_SHA,
        },
    }
    path = tmp_path / "synthetic_permissions.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path, value, document


@pytest.mark.parametrize(
    ("filename", "device", "resolution", "batch_size"),
    [("m1_baseline.yaml", "mps", 128, 1), ("kaggle_baseline.yaml", "cuda", 224, 2)],
)
def test_checked_in_hardware_configs_preserve_frozen_baseline(
    filename, device, resolution, batch_size
):
    cfg = workflow.load_config(PROJECT / "configs" / filename)
    assert (cfg.device, cfg.resolution, cfg.batch_size) == (device, resolution, batch_size)
    assert cfg.variant == "frozen"
    assert cfg.workers == 0
    assert cfg.precision == "float32"
    assert cfg.seed == 42 and cfg.deterministic is True
    assert (cfg.train_role, cfg.validation_role) == ("L_seed", "V_stop")
    assert cfg.clinical_validation == "pending"
    assert cfg.lambda_ce == 1.0 and cfg.patience > 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("variant", "full"),
        ("precision", "float16"),
        ("workers", 1),
        ("train_role", "P"),
        ("validation_role", "T"),
        ("clinical_validation", "approved"),
        ("batch_size", 0),
        ("seed", -1),
        ("seed", 2**32),
        ("learning_rate", float("nan")),
        ("min_delta", 1.0),
        ("epochs", "20"),
        ("deterministic", "true"),
        ("unknown_override", True),
    ],
)
def test_workflow_config_rejects_unsafe_or_implicit_overrides(field, value):
    cfg = workflow.load_config(PROJECT / "configs/m1_baseline.yaml").model_dump()
    cfg[field] = value
    with pytest.raises(ValidationError):
        workflow.WorkflowConfig.model_validate(cfg)


def test_workflow_yaml_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "duplicate.yaml"
    text = (PROJECT / "configs/m1_baseline.yaml").read_text(encoding="utf-8")
    path.write_text(text + "\ntrain_role: T\n", encoding="utf-8")
    with pytest.raises(ResearchIntegrityError, match="Duplicate YAML key"):
        workflow.load_config(path)


def test_real_identity_registry_matches_source_metadata_without_asset_access(monkeypatch):
    if not (PROJECT / workflow.COHORT / "provisional_cohort.jsonl").is_file():
        pytest.skip("Original private cohort metadata not staged in this code-only checkout")
    real_sha256 = workflow.sha256
    real_read_json = workflow.read_json
    allowed_hashes = {"provisional_cohort.jsonl", "image_manifest.jsonl"}
    allowed_json = {
        "buscot_seed_validation.json",
        "partitions.json",
        "locked_test_group_reservations.json",
        "curator_labels_L_seed.json",
        "curator_labels_V_stop.json",
    }
    read_names = []

    def metadata_hash(path):
        assert Path(path).name in allowed_hashes, "Attempted hashing a dataset asset"
        return real_sha256(path)

    def metadata_json(path):
        assert Path(path).name in allowed_json, "Attempted opening another role's labels"
        read_names.append(Path(path).name)
        return real_read_json(path)

    monkeypatch.setattr(workflow, "sha256", metadata_hash)
    monkeypatch.setattr(workflow, "read_json", metadata_json)
    monkeypatch.setattr(workflow.Image, "open", fail_access)
    rows = workflow.source_records(PROJECT)
    assert len(rows) == 16
    assert len({r["group_id"] for r in rows}) == 16
    assert {r["image_id"] for r in rows if r["partition"] == "L_seed"} == EXPECTED_SEED
    assert {r["image_id"] for r in rows if r["partition"] == "V_stop"} == EXPECTED_VALIDATION
    assert Counter(r["source_dataset"] for r in rows) == {"TUHD": 13, "ROCO": 1, "Web data": 2}
    assert {name for name in read_names if name.startswith("curator_labels_")} == {
        "curator_labels_L_seed.json",
        "curator_labels_V_stop.json",
    }
    workflow.verify_identities(rows)


@pytest.mark.parametrize(
    "reserved",
    ["TinyUSFM.pth", "permissions.json", "bundle.json", "images/grant.txt", "MASKS/grant.txt"],
)
def test_permission_evidence_cannot_overwrite_bundle_assets(tmp_path, synthetic_rows, reserved):
    path, value, _ = synthetic_documentary_permissions(tmp_path, synthetic_rows)
    value["dataset_grants"][0]["evidence"]["path"] = reserved
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ResearchIntegrityError, match="reserved bundle path"):
        workflow.check_permissions(path, synthetic_rows, cloud=False)


def test_checkpoint_pointer_supports_relocation_and_rejects_modified_bytes(tmp_path):
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    checkpoint = checkpoints / "epoch_0001.pt"
    checkpoint.write_bytes(b"SYNTHETIC CHECKPOINT FIXTURE ONLY")
    pointer = tmp_path / "last.json"
    value = {
        "path": "/previous-session/checkpoints/epoch_0001.pt",
        "sha256": workflow.sha256(checkpoint),
    }
    pointer.write_text(json.dumps(value), encoding="utf-8")
    assert workflow.resolve_checkpoint_pointer(pointer) == (checkpoint.resolve(), value["sha256"])
    checkpoint.write_bytes(b"CHANGED SOFTWARE FIXTURE")
    with pytest.raises(ResearchIntegrityError, match="pointer SHA-256"):
        workflow.resolve_checkpoint_pointer(pointer)


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "duplicate",
        "unknown_id",
        "test_role",
        "pool_role",
        "development_role",
        "calibration_role",
        "group",
        "source",
        "image_hash",
        "mask_hash",
        "width",
    ],
)
def test_forged_bundle_rejected_before_permissions_or_pixels(tmp_path, monkeypatch, mutation):
    rows = registry_rows()
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows[-1] = copy.deepcopy(rows[0])
    elif mutation == "unknown_id":
        rows[0]["image_id"] = "not-in-approved-registry"
    elif mutation.endswith("_role"):
        rows[0]["partition"] = {
            "test_role": "T",
            "pool_role": "P",
            "development_role": "D",
            "calibration_role": "V_cal",
        }[mutation]
    elif mutation == "group":
        rows[0]["group_id"] = rows[1]["group_id"]
    elif mutation == "source":
        rows[0]["source_dataset"] = "unverified-source"
    elif mutation == "image_hash":
        rows[0]["image_sha256"] = "0" * 64
    elif mutation == "mask_hash":
        rows[0]["masks"][0]["sha256"] = "0" * 64
    elif mutation == "width":
        rows[0]["width"] += 1
    (tmp_path / "bundle.json").write_text(
        json.dumps({"schema_version": 1, "cohort_sha256": workflow.MANIFEST_SHA, "records": rows}),
        encoding="utf-8",
    )
    monkeypatch.setattr(workflow, "inside", fail_access)
    monkeypatch.setattr(workflow, "check_permissions", fail_access)
    monkeypatch.setattr(workflow.Image, "open", fail_access)
    with pytest.raises(ResearchIntegrityError, match="exact permitted|pinned registry"):
        workflow.preflight(tmp_path, cloud=True)


@pytest.mark.parametrize("evidence_kind", ["unsupported_attestation", "checked_in_template"])
def test_unverified_permissions_deny_staging_before_copy(
    tmp_path, monkeypatch, synthetic_rows, evidence_kind
):
    if evidence_kind == "unsupported_attestation":
        permissions = tmp_path / "attestation.json"
        permissions.write_text(
            json.dumps({"schema_version": 1, "user_statement": "You have all the permissions"}),
            encoding="utf-8",
        )
    else:
        permissions = PROJECT / "configs/training_permissions.template.json"
    monkeypatch.setattr(workflow, "source_records", lambda root: synthetic_rows)
    monkeypatch.setattr(workflow.shutil, "copyfile", fail_access)
    monkeypatch.setattr(workflow, "inside", fail_access)
    monkeypatch.setattr(workflow.Image, "open", fail_access)
    output = tmp_path / "must_not_be_created"
    with pytest.raises(ResearchIntegrityError, match="Documented source-specific"):
        workflow.stage(PROJECT, permissions, output, cloud=True)
    assert not output.exists()


def test_synthetic_local_scope_does_not_authorize_cloud(tmp_path, synthetic_rows):
    path, _, _ = synthetic_documentary_permissions(tmp_path, synthetic_rows)
    assert workflow.check_permissions(path, synthetic_rows, cloud=False)["status"] == "documented"
    with pytest.raises(ResearchIntegrityError, match="allowed operations"):
        workflow.check_permissions(path, synthetic_rows, cloud=True)


def test_synthetic_explicit_cloud_scope_passes_document_checks_only(tmp_path, synthetic_rows):
    path, value, _ = synthetic_documentary_permissions(tmp_path, synthetic_rows, cloud=True)
    assert workflow.check_permissions(path, synthetic_rows, cloud=True) == value


def test_modified_document_hash_is_rejected(tmp_path, synthetic_rows):
    path, _, document = synthetic_documentary_permissions(tmp_path, synthetic_rows)
    document.write_text(
        "CHANGED SOFTWARE FIXTURE: no actual grant or permission.\n", encoding="utf-8"
    )
    with pytest.raises(ResearchIntegrityError, match="document missing, changed or empty"):
        workflow.check_permissions(path, synthetic_rows, cloud=False)


@pytest.mark.parametrize(
    "mutation", ["wrong_source", "unknown_record", "incomplete", "overlap", "wrong_artifact"]
)
def test_synthetic_permission_scope_must_match_exact_records_and_artifact(
    tmp_path, synthetic_rows, mutation
):
    path, value, _ = synthetic_documentary_permissions(tmp_path, synthetic_rows)
    grant = value["dataset_grants"][0]
    if mutation == "wrong_source":
        grant["source_dataset"] = "UNRELATED_TEST_SOURCE"
    elif mutation == "unknown_record":
        grant["image_ids"].append("not-in-records")
    elif mutation == "incomplete":
        grant["image_ids"].pop()
    elif mutation == "overlap":
        value["dataset_grants"].append(copy.deepcopy(grant))
    elif mutation == "wrong_artifact":
        value["checkpoint_grant"]["artifact_sha256"] = "0" * 64
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ResearchIntegrityError):
        workflow.check_permissions(path, synthetic_rows, cloud=False)


def test_blanket_attestation_cannot_be_disguised_as_grant_document(tmp_path, synthetic_rows):
    path, value, document = synthetic_documentary_permissions(tmp_path, synthetic_rows)
    document.write_text("You have all the permissions; this is still only an attestation.\n")
    for grant in [*value["dataset_grants"], value["checkpoint_grant"]]:
        grant["evidence"]["sha256"] = workflow.sha256(document)
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ResearchIntegrityError, match="Blanket user attestation"):
        workflow.check_permissions(path, synthetic_rows, cloud=False)


def test_permission_document_cannot_escape_evidence_directory(tmp_path, synthetic_rows):
    directory = tmp_path / "permissions"
    directory.mkdir()
    path, value, document = synthetic_documentary_permissions(directory, synthetic_rows)
    outside = tmp_path / "outside_fixture.txt"
    outside.write_text(document.read_text(), encoding="utf-8")
    for grant in [*value["dataset_grants"], value["checkpoint_grant"]]:
        grant["evidence"] = {"path": "../outside_fixture.txt", "sha256": workflow.sha256(outside)}
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ResearchIntegrityError, match="remain within"):
        workflow.check_permissions(path, synthetic_rows, cloud=False)


def test_asset_paths_reject_absolute_even_when_target_is_inside_bundle(tmp_path):
    target = tmp_path / "software_fixture.txt"
    target.write_text("synthetic fixture only", encoding="utf-8")
    assert workflow.inside(tmp_path, target.name) == target.resolve()
    with pytest.raises(ResearchIntegrityError, match="remain within"):
        workflow.inside(tmp_path, str(target.resolve()))
