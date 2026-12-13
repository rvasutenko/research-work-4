"""Тесты правила категории публикации для одного изображения (раздел 4.2, таблицы 4.3 и 14.1)."""

import pytest

from nir.fusion import publication_category_single
from nir.schemas import Category


@pytest.mark.parametrize(
    ("visual", "text", "expected"),
    [
        # Обязательные случаи таблицы 14.1 spec.md.
        (Category.K1, Category.K2, Category.K1),
        (Category.K3, Category.K1, Category.K3),
        (Category.K0, Category.K2, Category.K2),
        (Category.K0, Category.K1, Category.K1),
        (Category.K0, Category.K0, Category.K0),
        (Category.K2, None, Category.K2),
        (Category.K0, None, Category.K0),
    ],
)
def test_required_table_14_1(visual, text, expected):
    assert publication_category_single(visual, text) is expected


# Полный перебор 4 (V) × 5 (T), где T ∈ {K0, K1, K2, K3, null}.
# Сюда же входят все уникальные строки таблицы 4.3 spec.md (контекст на категорию не влияет).
_FULL_CASES = [
    (Category.K1, Category.K0, Category.K1),
    (Category.K1, Category.K1, Category.K1),
    (Category.K1, Category.K2, Category.K1),
    (Category.K1, Category.K3, Category.K1),
    (Category.K1, None, Category.K1),
    (Category.K2, Category.K0, Category.K2),
    (Category.K2, Category.K1, Category.K2),
    (Category.K2, Category.K2, Category.K2),
    (Category.K2, Category.K3, Category.K2),
    (Category.K2, None, Category.K2),
    (Category.K3, Category.K0, Category.K3),
    (Category.K3, Category.K1, Category.K3),
    (Category.K3, Category.K2, Category.K3),
    (Category.K3, Category.K3, Category.K3),
    (Category.K3, None, Category.K3),
    (Category.K0, Category.K0, Category.K0),
    (Category.K0, Category.K1, Category.K1),
    (Category.K0, Category.K2, Category.K2),
    (Category.K0, Category.K3, Category.K3),
    (Category.K0, None, Category.K0),
]


@pytest.mark.parametrize(("visual", "text", "expected"), _FULL_CASES)
def test_full_enumeration(visual, text, expected):
    assert publication_category_single(visual, text) is expected
