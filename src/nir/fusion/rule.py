"""Детерминированное правило формирования категории публикации (раздел 4 spec.md).

Модуль не зависит от моделей машинного обучения: вход — категории и уверенности,
выход — итоговая категория `publication_category`.
"""

from collections.abc import Callable, Sequence

from nir.schemas.enums import Category
from nir.schemas.models import ImageResult

# Категории деструктивности, которым отдаётся приоритет (раздел 4.1 spec.md).
DESTRUCTIVE_CATEGORIES: frozenset[Category] = frozenset(
    {Category.K1, Category.K2, Category.K3}
)

# Стратегия выбора среди нескольких деструктивных изображений: заменяемая функция.
AggregationStrategy = Callable[[Sequence[ImageResult]], ImageResult]


def publication_category_single(visual: Category, text: Category | None) -> Category:
    """Категория публикации для одного изображения (буквально п. 4.2 spec.md).

    ``visual`` — визуальная категория (K0–K3), ``text`` — категория текста (K0–K3 или None).
    """
    if visual in DESTRUCTIVE_CATEGORIES:
        return visual
    if text in DESTRUCTIVE_CATEGORIES:
        return text
    return Category.K0


def max_confidence_strategy(images: Sequence[ImageResult]) -> ImageResult:
    """Выбор изображения с наибольшей ``visual_confidence``.

    При равенстве уверенности выбирается изображение с меньшим индексом в списке
    (детерминированный tie-break). Отсутствующая уверенность трактуется как 0.0.
    """
    if not images:
        raise ValueError("max_confidence_strategy requires at least one image")
    best_index = 0
    best_confidence = _confidence_or_zero(images[0])
    for index in range(1, len(images)):
        confidence = _confidence_or_zero(images[index])
        if confidence > best_confidence:
            best_index = index
            best_confidence = confidence
    return images[best_index]


def aggregate_publication(
    images: Sequence[ImageResult],
    text_category: Category | None,
    strategy: AggregationStrategy = max_confidence_strategy,
) -> Category | None:
    """Категория публикации по правилу раздела 4.4 spec.md.

    - есть деструктивные изображения → выбор только среди них (стратегией);
    - все изображения K0 → текстовая категория, если она деструктивна, иначе K0;
    - пустой список изображений → ``None`` (вызывающий код ставит SKIPPED_NO_IMAGES).

    Успешно не обработанные изображения не передаются сюда: частичную обработку и
    статус PARTIAL/ERROR определяет конвейер (И-10), а не данное правило.
    """
    if not images:
        return None
    destructive = [image for image in images if image.visual_category in DESTRUCTIVE_CATEGORIES]
    if destructive:
        return strategy(destructive).visual_category
    if text_category in DESTRUCTIVE_CATEGORIES:
        return text_category
    return Category.K0


def _confidence_or_zero(image: ImageResult) -> float:
    confidence = image.visual_confidence
    return confidence if confidence is not None else 0.0
