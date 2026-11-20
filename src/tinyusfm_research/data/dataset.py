"""Image-only PyTorch dataset; labels are handled by a separate, role-checked store."""

from __future__ import annotations

import hashlib

from PIL import Image
from torch.utils.data import Dataset

from tinyusfm_research.errors import ResearchIntegrityError

from .manifest import CandidateImage, Manifest, Partition
from .preprocessing import rgb_tensor


class ImageOnlyDataset(Dataset):
    """Read explicitly selected image partitions; test images are excluded by default.

    Supplying TEST requires assessment_locked=True. No target labels, class encodings,
    diagnosis or mask paths are returned. This is infrastructure, not a training loader.
    """

    def __init__(
        self,
        manifest: Manifest,
        *,
        partitions: tuple[Partition, ...] = (Partition.POOL,),
        size: tuple[int, int] = (224, 224),
        assessment_locked: bool = False,
    ) -> None:
        if (
            not isinstance(partitions, tuple)
            or not partitions
            or any(not isinstance(role, Partition) for role in partitions)
        ):
            raise ResearchIntegrityError("partitions must be a nonempty tuple of Partition")
        if type(assessment_locked) is not bool:
            raise ResearchIntegrityError("assessment_locked must be boolean")
        if Partition.TEST in partitions and not assessment_locked:
            raise ResearchIntegrityError("test images require a locked assessment")
        if len(size) != 2 or any(type(value) is not int or value <= 0 for value in size):
            raise ResearchIntegrityError("size must contain positive integer height and width")
        self._records = tuple(
            record for record in manifest.records if record.partition in partitions
        )
        if not self._records:
            raise ResearchIntegrityError("requested image partitions are empty")
        self._size = size

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> dict[str, object]:
        record = self._records[index]
        # Detect image changes even when a caller skipped the initial manifest audit.
        if hashlib.sha256(record.image_path.read_bytes()).hexdigest() != record.image_sha256:
            raise ResearchIntegrityError(f"image checksum mismatch: {record.image_id}")
        with Image.open(record.image_path) as image:
            if image.size != (record.width, record.height):
                raise ResearchIntegrityError(f"image dimensions disagree: {record.image_id}")
            tensor = rgb_tensor(image, size=self._size)
        candidate = CandidateImage(record.image_id, record.patient_id, record.image_path)
        return {
            "image": tensor,
            "image_id": candidate.image_id,
            "patient_id": candidate.patient_id,
        }
