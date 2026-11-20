"""A disabled, strict BUS-CoT exploratory recipe and read-only readiness preflight.

This configuration does not relax the existing reviewed-cohort baseline contract.
It constructs no model, opens no image/mask and cannot authorize a training run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import Field, field_validator, model_validator

from tinyusfm_research.config import StrictConfig, _UniqueLoader
from tinyusfm_research.errors import ResearchIntegrityError

from .config import FileEvidence, load_unique_json

ROLES = ("D_dev", "L_seed", "U0", "V_stop", "V_cal", "T")
Positive = Annotated[int, Field(ge=1)]
ExactlyOne = Annotated[int, Field(ge=1, le=1)]
Seed = Annotated[int, Field(ge=0, lt=2**32)]
FinitePositive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Nonempty = Annotated[str, Field(min_length=1)]


class UsePermission(StrictConfig):
    status: Literal["unverified", "verified"]
    reference: str | None
    evidence: FileEvidence | None

    @model_validator(mode="after")
    def explicit_evidence(self):
        if self.status == "verified" and (
            self.evidence is None or not self.reference or not self.reference.strip()
        ):
            raise ResearchIntegrityError("Verified usage permission needs explicit pinned evidence")
        return self


class ExploratoryEncoder(StrictConfig):
    artifact: FileEvidence
    source_repository: Literal["https://github.com/MacDunno/TinyUSFM"]
    source_commit: Literal["f3096e97da3814011c5f59176b5cc19b5477ac64"]
    usage_permission: UsePermission


class ExploratoryData(StrictConfig):
    source: Literal["BUS-CoT"]
    anatomy: Literal["breast"]
    task: Literal["color_doppler_binary_lesion"]
    segmentation_target: Literal["lesion_not_blood_flow"]
    group_status: Literal["provisional_released_patient_id"]
    clinical_validation: Literal["pending"]
    provisional_manifest: Nonempty
    partitions: Nonempty
    summary: Nonempty
    mask_decoder: Literal["binary_0_1"]
    usage_permission: UsePermission


class ExploratoryInput(StrictConfig):
    channels: Annotated[int, Field(ge=3, le=3)]
    height: Annotated[int, Field(ge=224, le=224)]
    width: Annotated[int, Field(ge=224, le=224)]
    image_interpolation: Literal["bilinear"]
    mask_interpolation: Literal["nearest"]
    normalization: Literal["imagenet"]
    mean: Annotated[list[float], Field(min_length=3, max_length=3)]
    std: Annotated[list[float], Field(min_length=3, max_length=3)]
    augmentation: Literal["none"]

    @model_validator(mode="after")
    def reference_normalization(self):
        if self.mean != [0.485, 0.456, 0.406] or self.std != [0.229, 0.224, 0.225]:
            raise ResearchIntegrityError("Keep the declared TinyUSFM reference normalization")
        return self


class ExploratoryTraining(StrictConfig):
    seed: Seed
    split_seed: Seed
    deterministic: Literal[True]
    device: Literal["cpu"]
    cpu_threads: ExactlyOne
    batch_size: ExactlyOne
    max_optimizer_steps: Annotated[int, Field(ge=1, le=20)]
    optimizer: Literal["adamw"]
    learning_rate: FinitePositive
    weight_decay: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    precision: Literal["float32"]
    sampling: Literal["uniform_images"]
    train_partitions: list[Literal["L_seed"]]
    loss: Literal["soft_dice_plus_binary_cross_entropy_with_logits"]
    lambda_ce: FinitePositive
    dice_epsilon: FinitePositive
    probability_threshold: Annotated[float, Field(gt=0, lt=1, allow_inf_nan=False)]

    @field_validator("deterministic", mode="before")
    @classmethod
    def actual_true(cls, value):
        if value is not True:
            raise ValueError("deterministic must be the YAML boolean true")
        return value

    @model_validator(mode="after")
    def seed_only_labels(self):
        if self.train_partitions != ["L_seed"]:
            raise ResearchIntegrityError("Only one initial labeled training role is permitted")
        return self


class ExploratoryValidation(StrictConfig):
    stopping_partition: Literal["V_stop"]
    calibration_partition: Literal["V_cal"]
    assessment_partition: Literal["T"]
    assessment_locked: Literal[True]
    every_optimizer_steps: Positive
    model_selection: Literal["none_fixed_optimizer_steps"]
    calibration_action: Literal["not_fit_in_this_milestone"]
    metric_grid: Literal["resized_224"]
    metrics: list[Literal["patient_macro_dice", "patient_macro_iou"]]

    @field_validator("assessment_locked", mode="before")
    @classmethod
    def locked_boolean(cls, value):
        if value is not True:
            raise ValueError("assessment_locked must be the YAML boolean true")
        return value

    @model_validator(mode="after")
    def exact_metrics(self):
        if self.metrics != ["patient_macro_dice", "patient_macro_iou"]:
            raise ResearchIntegrityError("Declare both planned patient-macro overlap metrics")
        return self


class ExploratoryConfig(StrictConfig):
    schema_version: ExactlyOne
    stage: Literal["exploratory_buscot_plan"]
    execution_enabled: Literal[False]
    model_variant: Literal["frozen"]
    segmentation_head: Literal["existing_reference_fpn"]
    output_root: Nonempty
    encoder: ExploratoryEncoder
    data: ExploratoryData
    input: ExploratoryInput
    training: ExploratoryTraining
    validation: ExploratoryValidation

    @field_validator("execution_enabled", mode="before")
    @classmethod
    def actually_disabled(cls, value):
        if value is not False:
            raise ValueError("This planning-only configuration cannot enable execution")
        return value

    @model_validator(mode="after")
    def validation_schedule(self):
        if self.validation.every_optimizer_steps > self.training.max_optimizer_steps:
            raise ResearchIntegrityError("Validation interval exceeds the entire planned run")
        return self


def _within(root: Path, value: str, required: str | None = None) -> Path:
    relative = Path(value)
    path = (root / relative).resolve()
    base = (root / required).resolve() if required else root
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or not path.is_relative_to(base)
        or path == base
    ):
        raise ResearchIntegrityError("Exploratory paths must stay in the declared project subtree")
    return path


def load_exploratory_config(path: Path, *, project_root: Path) -> ExploratoryConfig:
    """Parse a plan without reading data, weights, labels, or creating outputs."""
    root = project_root.resolve(strict=True)
    with (root / path).open(encoding="utf-8") as stream:
        config = ExploratoryConfig.model_validate(yaml.load(stream, Loader=_UniqueLoader))
    _within(root, config.output_root, "runs")
    _within(root, config.encoder.artifact.path, "checkpoints")
    for value in (config.data.provisional_manifest, config.data.partitions, config.data.summary):
        _within(root, value, "reports")
    for permission in (config.data.usage_permission, config.encoder.usage_permission):
        if permission.evidence is not None:
            _within(root, permission.evidence.path)
    return config


def preflight(config: ExploratoryConfig, summary: dict) -> list[str]:
    """Return blockers; permission declarations and nonempty roles never start a run.

    This metadata-only assessment deliberately provides no training entry point.
    File authenticity and scope of any eventual grant require independent review.
    """
    if not isinstance(config, ExploratoryConfig):
        raise ResearchIntegrityError("Use the separate strict exploratory planning configuration")
    blockers = [
        "execution_disabled_planning_only",
        "BUS-CoT_exploratory_training_adapter_not_implemented_old_runner_incompatible",
    ]
    for subject, permission in (
        ("dataset", config.data.usage_permission),
        ("checkpoint", config.encoder.usage_permission),
    ):
        if (
            permission.status != "verified"
            or permission.evidence is None
            or not permission.reference
        ):
            blockers.append(f"{subject}_use_permission_unverified")
    if not isinstance(summary, dict):
        return [*blockers, "cohort_summary_missing_or_invalid"]
    if summary.get("permission_status") != "verified":
        blockers.append("cohort_source_permission_not_verified")
    if summary.get("clinical_validation") != "pending":
        blockers.append("unexpected_clinical_validation_claim")
    images, groups = summary.get("provisional_images"), summary.get("provisional_groups")
    if type(images) is not int or type(groups) is not int or groups < 1 or images < groups:
        blockers.append("no_defensible_nonempty_provisional_cohort")
    roles = summary.get("role_group_counts")
    if (
        not isinstance(roles, dict)
        or set(roles) != set(ROLES)
        or any(type(count) is not int or count < 0 for count in roles.values())
    ):
        blockers.append("invalid_or_missing_group_partition_counts")
    else:
        blockers.extend(f"empty_partition:{role}" for role in ROLES if not roles[role])
        if type(groups) is int and sum(roles.values()) != groups:
            blockers.append("partition_group_count_inconsistent")
    return blockers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/exploratory_buscot.yaml"))
    args = parser.parse_args(argv)
    try:
        config = load_exploratory_config(args.config, project_root=args.project_root)
        summary_path = _within(
            args.project_root.resolve(strict=True), config.data.summary, "reports"
        )
        summary = load_unique_json(summary_path)
        blockers = preflight(config, summary)
    except (OSError, ValueError, ResearchIntegrityError) as exc:
        parser.exit(2, f"Exploratory preflight refused: {exc}\n")
    print(json.dumps({"execution_allowed": False, "blockers": blockers}, indent=2))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
