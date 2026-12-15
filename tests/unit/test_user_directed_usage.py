"""Explicit execution-policy tests; instructions never become verified licenses."""

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from tinyusfm_research.errors import ResearchIntegrityError
from tinyusfm_research.models.provenance import CheckpointProvenance, verify_pretrained_artifact
from tinyusfm_research.segmentation import buscot_baseline as workflow


def rows():
    return [
        {
            "image_id": k,
            **{name: value for name, value in v.items() if name != "mask_sha256"},
            "masks": [{"sha256": digest} for digest in v["mask_sha256"]],
        }
        for k, v in workflow.permitted_identities().items()
    ]


def directive(records):
    return {
        "schema_version": 1,
        "status": "unverified_user_directed",
        "permission_verified": False,
        "authority": "user_instruction_not_rights_holder_grant",
        "instruction": "SYNTHETIC POLICY TEST: proceed without independent permission review.",
        "cohort_sha256": workflow.MANIFEST_SHA,
        "encoder_sha256": workflow.ENCODER_SHA,
        "image_ids": [r["image_id"] for r in records],
        "requested_operations": ["packaging", "research_training", "private_cloud_processing"],
    }


def test_explicit_policy_preserves_unverified_status_and_default_still_refuses(tmp_path):
    records = rows()
    value = directive(records)
    path = tmp_path / "instruction.json"
    path.write_text(json.dumps(value))
    returned = workflow.check_permissions(
        path, records, cloud=True, policy="user_directed_unverified"
    )
    assert returned["permission_verified"] is False
    assert returned["status"] == "unverified_user_directed"
    with pytest.raises(ResearchIntegrityError, match="Documented"):
        workflow.check_permissions(path, records, cloud=True)


@pytest.mark.parametrize(
    "change",
    [
        "permission_verified",
        "unknown_image",
        "missing_image",
        "duplicate_image",
        "encoder",
        "cohort",
        "cloud",
        "instruction",
        "status",
    ],
)
def test_user_instruction_cannot_relax_identity_or_cloud_scope(tmp_path, change):
    records = rows()
    value = directive(records)
    if change == "permission_verified":
        value["permission_verified"] = True
    elif change == "unknown_image":
        value["image_ids"][0] = "not-authorized"
    elif change == "missing_image":
        value["image_ids"].pop()
    elif change == "duplicate_image":
        value["image_ids"][-1] = value["image_ids"][0]
    elif change == "encoder":
        value["encoder_sha256"] = "0" * 64
    elif change == "cohort":
        value["cohort_sha256"] = "0" * 64
    elif change == "cloud":
        value["requested_operations"].remove("private_cloud_processing")
    elif change == "instruction":
        value["instruction"] = ""
    else:
        value["status"] = "documented"
    path = tmp_path / "instruction.json"
    path.write_text(json.dumps(value))
    with pytest.raises(ResearchIntegrityError, match="scope/status"):
        workflow.check_permissions(path, records, cloud=True, policy="user_directed_unverified")


def test_user_mode_cannot_enable_a_forbidden_role_or_group(tmp_path):
    records = rows()
    value = {
        "schema_version": 1,
        "cohort_sha256": workflow.MANIFEST_SHA,
        "usage_policy": "user_directed_unverified",
        "records": records,
    }
    for field, replacement in [("partition", "T"), ("group_id", "not-a-permitted-group")]:
        changed = copy.deepcopy(value)
        changed["records"][0][field] = replacement
        (tmp_path / "bundle.json").write_text(json.dumps(changed))
        with pytest.raises(ResearchIntegrityError, match="pinned registry"):
            workflow.preflight(tmp_path, cloud=True, usage_policy="user_directed_unverified")


def test_bundle_cannot_implicitly_choose_unverified_mode(tmp_path):
    (tmp_path / "bundle.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "cohort_sha256": workflow.MANIFEST_SHA,
                "usage_policy": "user_directed_unverified",
                "records": rows(),
            }
        )
    )
    with pytest.raises(ResearchIntegrityError, match="policies differ"):
        workflow.preflight(tmp_path, cloud=True)


def test_actual_kaggle_config_selects_explicit_policy_without_changing_role():
    root = Path(__file__).resolve().parents[2]
    cfg = workflow.load_config(root / "configs/kaggle_baseline.yaml")
    assert cfg.usage_policy == "user_directed_unverified"
    assert (cfg.train_role, cfg.validation_role, cfg.clinical_validation) == (
        "L_seed",
        "V_stop",
        "pending",
    )
    assert (
        workflow.load_config(root / "configs/m1_baseline.yaml").usage_policy
        == "documented_permissions"
    )


def test_unverified_artifact_requires_explicit_reference_and_keeps_hash_guard(tmp_path):
    artifact = tmp_path / "synthetic.bin"
    artifact.write_bytes(b"SYNTHETIC ARTIFACT ONLY; not pretrained weights.")
    provenance = CheckpointProvenance(
        artifact=artifact,
        sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
        source_repository="https://example.invalid/synthetic",
        source_commit="a" * 40,
        initialization="pretrained",
        license_status="unverified",
        license_reference="SYNTHETIC usage record only, not a grant",
    )
    with pytest.raises(ResearchIntegrityError, match="license"):
        verify_pretrained_artifact(provenance)
    verified = verify_pretrained_artifact(
        provenance, user_directed_reference="synthetic-test-record"
    )
    assert verified.sha256 == provenance.sha256
    assert provenance.license_status == "unverified"
    for changes, match in [
        ({"initialization": "untrained"}, "untrained"),
        ({"sha256": "0" * 64}, "SHA-256"),
        ({"source_commit": "main"}, "commit"),
    ]:
        with pytest.raises(ResearchIntegrityError, match=match):
            verify_pretrained_artifact(
                replace(provenance, **changes), user_directed_reference="synthetic-test-record"
            )
