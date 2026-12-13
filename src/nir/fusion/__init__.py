"""Модуль позднего объединения: правило категории публикации (раздел 4 spec.md)."""

from nir.fusion.rule import (
    DESTRUCTIVE_CATEGORIES,
    aggregate_publication,
    max_confidence_strategy,
    publication_category_single,
)

__all__ = [
    "DESTRUCTIVE_CATEGORIES",
    "aggregate_publication",
    "max_confidence_strategy",
    "publication_category_single",
]
