"""Future metric aggregation must use patient-level independent units."""

from abc import ABC, abstractmethod
from collections.abc import Mapping


class Evaluator(ABC):
    """Metric implementation is deferred until endpoint conventions are locked."""

    @abstractmethod
    def evaluate(self, records: tuple[Mapping[str, object], ...]) -> Mapping[str, object]:
        """Return real measured outputs and provenance, not illustrative scores."""
        raise NotImplementedError("Research metrics and evaluation are not implemented.")
