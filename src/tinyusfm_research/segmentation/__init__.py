"""Contracts for future segmentation training and inference, without a model or loop."""

from .interfaces import SegmentationTrainer, Segmentor

__all__ = ["SegmentationTrainer", "Segmentor"]
