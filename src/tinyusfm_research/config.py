"""Strict YAML parsing without hidden defaults, unsafe constructors or cwd-based paths."""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from .errors import ResearchIntegrityError


class _UniqueLoader(yaml.SafeLoader):
    pass


def _unique_mapping(loader, node, deep=False):
    loader.flatten_mapping(node)
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str):
            raise ResearchIntegrityError("YAML keys must be strings")
        if key in mapping:
            raise ResearchIntegrityError(f"Duplicate YAML key: {key}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


class StrictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class PathsConfig(StrictConfig):
    raw_data: Annotated[str, Field(min_length=1)]
    processed_data: Annotated[str, Field(min_length=1)]
    runs: Annotated[str, Field(min_length=1)]
    checkpoints: Annotated[str, Field(min_length=1)]

    def resolve(self, project_root: Path) -> dict[str, Path]:
        root = project_root.resolve(strict=True)
        paths = {name: (root / value).resolve() for name, value in self.model_dump().items()}
        for name in ("runs", "checkpoints"):
            if not paths[name].is_relative_to(root) or paths[name] == root:
                raise ResearchIntegrityError(f"{name} must be inside a project subdirectory")
        return paths


class ResearchConfig(StrictConfig):
    enabled: StrictBool
    protocol_status: Literal["unresolved"]
    task: str | None
    failure_threshold: Annotated[float, Field(gt=0, lt=1)] | None
    checkpoint_path: str | None
    checkpoint_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")] | None

    @model_validator(mode="after")
    def infrastructure_only(self):
        if self.enabled:
            raise ResearchIntegrityError("Research execution is not implemented or enabled")
        return self


class ExperimentConfig(StrictConfig):
    schema_version: Annotated[int, Field(ge=1, le=1)]
    stage: Literal["infrastructure"]
    project_name: Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")]
    seed: Annotated[int, Field(ge=0, lt=2**32)]
    deterministic: StrictBool
    paths: PathsConfig
    research: ResearchConfig


def load_config(path: Path, *, project_root: Path) -> ExperimentConfig:
    """Load a complete configuration; validate paths without creating any directories."""
    config_path = (project_root / path).resolve()
    with config_path.open(encoding="utf-8") as stream:
        document = yaml.load(stream, Loader=_UniqueLoader)
    config = ExperimentConfig.model_validate(document)
    config.paths.resolve(project_root)
    return config
