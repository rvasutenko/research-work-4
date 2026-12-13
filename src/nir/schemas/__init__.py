"""Схемы входных и выходных данных системы (раздел 3 spec.md)."""

from nir.schemas.enums import AnalysisStatus, Category, Context
from nir.schemas.models import (
    CategoryProbabilities,
    ContextProbabilities,
    DetectedObject,
    ImageInput,
    ImageResult,
    OcrItem,
    Publication,
    PublicationResult,
)

__all__ = [
    "AnalysisStatus",
    "Category",
    "CategoryProbabilities",
    "Context",
    "ContextProbabilities",
    "DetectedObject",
    "ImageInput",
    "ImageResult",
    "OcrItem",
    "Publication",
    "PublicationResult",
]
