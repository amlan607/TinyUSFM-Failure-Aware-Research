"""Strict, separate baseline configuration; unresolved settings never authorize a run."""

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import Field, StrictBool, model_validator

from tinyusfm_research.config import StrictConfig, _UniqueLoader
from tinyusfm_research.errors import ResearchIntegrityError

Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Nonempty = Annotated[str, Field(min_length=1)]


class FileEvidence(StrictConfig):
    path: Nonempty
    sha256: Digest

    def verify(self, root: Path) -> Path:
        path = (root / self.path).resolve(strict=True)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != self.sha256:
            raise ResearchIntegrityError("Evidence file is missing or differs from its pinned hash")
        return path


class ModelSettings(StrictConfig):
    variant: Literal["frozen", "full", "lora"]
    lora_rank: Annotated[int, Field(ge=1, lt=192)]
    lora_scale: Annotated[float, Field(gt=0, allow_inf_nan=False)]


class EncoderSettings(StrictConfig):
    artifact: FileEvidence | None
    source_repository: Literal["https://github.com/MacDunno/TinyUSFM"]
    source_commit: Literal["f3096e97da3814011c5f59176b5cc19b5477ac64"]
    license_status: Literal["verified", "unverified"]
    license_reference: str | None


class DataSettings(StrictConfig):
    anatomy: Literal["breast", "ovary"]
    source: Literal["BUS-UCLM", "MMOTU-2D"]
    manifest: FileEvidence | None
    mask_index: FileEvidence | None
    cohort_review: FileEvidence | None
    image_root: Nonempty
    mask_root: Nonempty
    train_partitions: list[Literal["S_lab", "L_seed"]]
    validation_partition: Literal["V_stop"]
    assessment_partition: Literal["T", "S_eval"]
    decoder: Literal["bus_uclm_rgb", "binary_0_1", "binary_0_255"]
    augmentation: Literal["none"]

    @model_validator(mode="after")
    def roles(self):
        if (self.anatomy, self.source) not in {("breast", "BUS-UCLM"), ("ovary", "MMOTU-2D")}:
            raise ResearchIntegrityError("Keep each approved anatomical task and dataset separate")
        if not self.train_partitions or len(set(self.train_partitions)) != len(
            self.train_partitions
        ):
            raise ResearchIntegrityError("Declare nonempty unique visible training partitions")
        return self


class ProtocolSettings(StrictConfig):
    status: Literal["unresolved", "approved"]
    document: FileEvidence | None
    task: Literal["color_doppler_binary_lesion"]
    reference_reproduction: Literal[False]
    holdout_locked: StrictBool
    metric_grid: Literal["resized_224"]


class TrainingSettings(StrictConfig):
    seed: Annotated[int, Field(ge=0, lt=2**32)]
    deterministic: Literal[True]
    device: Literal["cpu", "cuda"]
    cpu_threads: Annotated[int, Field(ge=1, le=64)]
    epochs: Annotated[int, Field(ge=1)]
    batch_size: Annotated[int, Field(ge=1)]
    learning_rate: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    weight_decay: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    lambda_ce: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    dice_epsilon: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    probability_threshold: Annotated[float, Field(gt=0, lt=1, allow_inf_nan=False)]
    optimizer: Literal["adamw"]
    precision: Literal["float32"]
    sampling: Literal["uniform_images"]
    stopping: Literal["fixed_epochs"]


class BaselineConfig(StrictConfig):
    schema_version: Literal[1]
    stage: Literal["tinyusfm_segmentation_baseline"]
    output_root: Nonempty
    model: ModelSettings
    encoder: EncoderSettings
    data: DataSettings
    protocol: ProtocolSettings
    training: TrainingSettings

    def output_directory(self, root: Path) -> Path:
        path = (root / self.output_root).resolve()
        if not path.is_relative_to(root.resolve()) or path == root.resolve():
            raise ResearchIntegrityError("Outputs must remain in a project subdirectory")
        return path

    def require_research_evidence(self, root: Path) -> dict:
        """Verify declarations and pinned files, before constructing models or reading labels.

        Review documents are accountable investigator declarations, not automatic proof
        of approval, licensing, clinical eligibility, or patient identity.
        """
        if self.protocol.status != "approved" or self.protocol.document is None:
            raise ResearchIntegrityError("A separately approved, hash-pinned protocol is required")
        if self.encoder.license_status != "verified" or not self.encoder.license_reference:
            raise ResearchIntegrityError("Verified artifact-specific checkpoint terms are required")
        required = {
            "protocol": self.protocol.document,
            "encoder": self.encoder.artifact,
            "manifest": self.data.manifest,
            "mask_index": self.data.mask_index,
            "cohort_review": self.data.cohort_review,
        }
        if any(value is None for value in required.values()):
            raise ResearchIntegrityError(
                "Complete checkpoint, cohort, masks and split evidence first"
            )
        verified = {name: str(value.verify(root)) for name, value in required.items()}
        return {"files": verified, "sha256": {k: v.sha256 for k, v in required.items()}}


def load_baseline_config(path: Path, *, project_root: Path) -> BaselineConfig:
    with (project_root / path).open(encoding="utf-8") as stream:
        config = BaselineConfig.model_validate(yaml.load(stream, Loader=_UniqueLoader))
    config.output_directory(project_root)
    return config


def load_unique_json(path: Path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ResearchIntegrityError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
