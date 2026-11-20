"""Authorized image-mask pairs for dataset engineering; no training is performed."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, get_worker_info

from tinyusfm_research.errors import ResearchIntegrityError
from tinyusfm_research.reproducibility import seed_everything, seed_worker

from .labels import LabelPurpose, RestrictedLabelStore
from .manifest import Manifest, Partition
from .transforms import MaskDecoder, PairTransform


class PairedSegmentationDataset(Dataset):
    """Read only labels granted by a method's current role/reveal ledger.

    Keep selector processes image-only. This supervised view deliberately rejects
    DataLoader workers because the in-memory access ledger must remain in the parent.
    """

    def __init__(
        self,
        manifest: Manifest,
        label_store: RestrictedLabelStore,
        *,
        partitions: tuple[Partition, ...],
        purpose: LabelPurpose,
        mask_decoder: MaskDecoder,
        mask_sha256: Mapping[str, str],
        transform: PairTransform = PairTransform(),
        assessment_locked: bool = False,
    ) -> None:
        if (
            not isinstance(partitions, tuple)
            or not partitions
            or any(not isinstance(role, Partition) for role in partitions)
            or len(set(partitions)) != len(partitions)
        ):
            raise ResearchIntegrityError("partitions must be unique explicit Partition values")
        if not isinstance(purpose, LabelPurpose):
            raise ResearchIntegrityError("purpose must be explicit LabelPurpose")
        if not isinstance(mask_decoder, MaskDecoder) or not isinstance(transform, PairTransform):
            raise ResearchIntegrityError("use explicit immutable decoding and transform settings")
        if type(assessment_locked) is not bool:
            raise ResearchIntegrityError("assessment_locked must be boolean")
        training_roles = {Partition.SOURCE_TRAIN, Partition.TARGET_SEED, Partition.POOL}
        allowed = {
            LabelPurpose.TRAINING: training_roles,
            LabelPurpose.DEVELOPMENT: {Partition.DEVELOPMENT},
            LabelPurpose.STOPPING: {Partition.STOPPING},
            LabelPurpose.CALIBRATION: {Partition.CALIBRATION},
            LabelPurpose.EVALUATION: {Partition.SOURCE_EVALUATION, Partition.TEST},
        }
        if not set(partitions).issubset(allowed[purpose]):
            raise ResearchIntegrityError("requested partitions are incompatible with label purpose")
        if Partition.TEST in partitions and not assessment_locked:
            raise ResearchIntegrityError("test images require locked assessment")
        if transform.horizontal_flip_probability and purpose != LabelPurpose.TRAINING:
            raise ResearchIntegrityError("augmentation is prohibited outside training")
        records = tuple(record for record in manifest.records if record.partition in partitions)
        if not records:
            raise ResearchIntegrityError("requested paired partitions are empty")
        for record in records:
            label_store.validate_binding(record)
            digest = mask_sha256.get(record.image_id)
            if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                raise ResearchIntegrityError("each requested mask needs a verified SHA-256")
        self._records = records
        self._label_store = label_store
        self._mask_sha256 = {record.image_id: mask_sha256[record.image_id] for record in records}
        self.mask_decoder = mask_decoder
        self.transform = transform
        self.purpose = purpose

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> dict[str, object]:
        if get_worker_info() is not None:
            raise ResearchIntegrityError(
                "paired labels require num_workers=0 for parent-ledger auditing"
            )
        record = self._records[index]
        # The authorization check occurs before any mask file bytes are read.
        label_path = self._label_store.access_path(record.image_id, purpose=self.purpose)
        if hashlib.sha256(record.image_path.read_bytes()).hexdigest() != record.image_sha256:
            raise ResearchIntegrityError(f"image checksum mismatch: {record.image_id}")
        if (
            hashlib.sha256(label_path.read_bytes()).hexdigest()
            != self._mask_sha256[record.image_id]
        ):
            raise ResearchIntegrityError(f"mask checksum mismatch: {record.image_id}")
        with Image.open(record.image_path) as image, Image.open(label_path) as mask:
            if image.size != (record.width, record.height):
                raise ResearchIntegrityError("image dimensions disagree with manifest")
            if image.mode != "RGB":
                raise ResearchIntegrityError("source image must retain verified RGB color")
            if mask.size != image.size:
                raise ResearchIntegrityError("native image/mask spatial dimensions disagree")
            decoded = self.mask_decoder(np.array(mask, copy=True))
            image_tensor, mask_tensor, geometry = self.transform(
                image, decoded, training=self.purpose == LabelPurpose.TRAINING
            )
        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "image_id": record.image_id,
            "patient_id": record.patient_id,
            "original_size": torch.tensor(geometry.original_size),
            "resized_size": torch.tensor(geometry.resized_size),
            "horizontal_flipped": geometry.horizontal_flipped,
        }


def build_paired_dataloader(
    dataset: PairedSegmentationDataset,
    *,
    batch_size: int,
    seed: int,
    num_workers: int = 0,
) -> DataLoader:
    """Deterministic shuffle for training; complete ordered batches for assessment."""
    if not isinstance(dataset, PairedSegmentationDataset):
        raise ResearchIntegrityError("paired loader requires PairedSegmentationDataset")
    if type(batch_size) is not int or batch_size <= 0:
        raise ResearchIntegrityError("batch_size must be a positive integer")
    if type(num_workers) is not int or num_workers != 0:
        raise ResearchIntegrityError(
            "paired num_workers must be 0 to preserve access-ledger auditing"
        )
    generator = seed_everything(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=dataset.purpose == LabelPurpose.TRAINING,
        num_workers=0,
        generator=generator,
        worker_init_fn=seed_worker,
        drop_last=False,
    )
