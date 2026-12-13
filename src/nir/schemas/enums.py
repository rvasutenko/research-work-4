"""Перечисления предметной области: категории K0–K3, контексты и статусы анализа."""

from enum import StrEnum


class Category(StrEnum):
    """Единая четырёхклассовая шкала K0–K3 (раздел 2.1 spec.md)."""

    K0 = "K0"
    K1 = "K1"
    K2 = "K2"
    K3 = "K3"


class Context(StrEnum):
    """Контекст подачи темы в тексте публикации (раздел 2.3 spec.md)."""

    INFORMATIONAL = "INFORMATIONAL"
    EDUCATIONAL = "EDUCATIONAL"
    CRITICAL = "CRITICAL"
    SUPPORTIVE = "SUPPORTIVE"
    INCITEMENT = "INCITEMENT"
    OTHER = "OTHER"
    UNCLEAR = "UNCLEAR"


class AnalysisStatus(StrEnum):
    """Технический статус обработки публикации (раздел 3.2 spec.md)."""

    SUCCESS = "SUCCESS"
    PARTIAL = "PARTIAL"
    ERROR = "ERROR"
    SKIPPED_NO_IMAGES = "SKIPPED_NO_IMAGES"
