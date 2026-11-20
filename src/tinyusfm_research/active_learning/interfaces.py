"""Selection accepts patient IDs and pre-annotation features, never expert masks."""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence


class AcquisitionPolicy(ABC):
    """Future patient-constrained acquisition after the protocol is locked.

    A concrete implementation must record its complete selection before revealing
    masks. Mapping keys are patient IDs; the feature schema must be allowlisted.
    """

    @abstractmethod
    def select(
        self,
        candidate_features: Mapping[str, Sequence[float]],
        *,
        patient_budget: int,
        seed: int,
    ) -> tuple[str, ...]:
        raise NotImplementedError("Active-learning acquisition is not implemented.")
