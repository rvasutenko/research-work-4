"""Тесты агрегации по нескольким изображениям (раздел 4.4 и 14.1 spec.md)."""

import pytest

from nir.fusion import aggregate_publication, max_confidence_strategy
from nir.schemas import Category, ImageResult


def _img(image_id: str, category: Category, confidence: float | None) -> ImageResult:
    return ImageResult(
        image_id=image_id, visual_category=category, visual_confidence=confidence
    )


def test_single_destructive_among_safe():
    images = [
        _img("1", Category.K1, 0.8),
        _img("2", Category.K0, 0.9),
        _img("3", Category.K0, 0.5),
    ]
    assert aggregate_publication(images, Category.K2) is Category.K1


def test_several_images_same_category():
    images = [
        _img("1", Category.K2, 0.7),
        _img("2", Category.K2, 0.6),
        _img("3", Category.K2, 0.9),
    ]
    assert aggregate_publication(images, Category.K0) is Category.K2


def test_different_destructive_categories_max_confidence():
    images = [
        _img("1", Category.K1, 0.9),
        _img("2", Category.K2, 0.7),
        _img("3", Category.K3, 0.5),
    ]
    assert aggregate_publication(images, Category.K0) is Category.K1


def test_all_safe_with_destructive_text():
    images = [_img("1", Category.K0, 0.9), _img("2", Category.K0, 0.8)]
    assert aggregate_publication(images, Category.K3) is Category.K3


def test_no_text():
    images = [_img("1", Category.K2, 0.8), _img("2", Category.K0, 0.9)]
    assert aggregate_publication(images, None) is Category.K2


def test_tie_break_prefers_lower_index():
    images = [_img("1", Category.K1, 0.7), _img("2", Category.K3, 0.7)]
    assert aggregate_publication(images, None) is Category.K1

    swapped = [_img("1", Category.K3, 0.7), _img("2", Category.K1, 0.7)]
    assert aggregate_publication(swapped, None) is Category.K3


def test_no_images_returns_none():
    assert aggregate_publication([], Category.K1) is None


def test_text_cannot_replace_destructive_visual():
    images = [_img("1", Category.K1, 0.6), _img("2", Category.K0, 0.9)]
    assert aggregate_publication(images, Category.K3) is Category.K1


def test_partial_processed_uses_only_successful_images():
    # Пост с тремя изображениями; изображение K1 не обработано и не передаётся в агрегацию.
    successful = [_img("2", Category.K0, 0.9), _img("3", Category.K0, 0.8)]
    assert aggregate_publication(successful, Category.K2) is Category.K2


def test_missing_confidence_treated_as_zero():
    images = [_img("1", Category.K1, 0.5), _img("2", Category.K2, None)]
    assert aggregate_publication(images, None) is Category.K1


def test_max_confidence_strategy_requires_nonempty():
    with pytest.raises(ValueError):
        max_confidence_strategy([])
