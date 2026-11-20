"""Shared fail-closed exceptions for research integrity checks."""


class ResearchIntegrityError(ValueError):
    """An operation violates a declared research information/provenance boundary."""
