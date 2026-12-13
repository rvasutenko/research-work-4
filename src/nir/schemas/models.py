"""Pydantic-схемы входных и выходных данных (раздел 3 spec.md)."""

from pydantic import BaseModel, Field

from nir.schemas.enums import AnalysisStatus, Category, Context


class CategoryProbabilities(BaseModel):
    """Вероятности четырёх классов K0–K3 (визуальная или текстовая модель)."""

    K0: float = Field(ge=0.0, le=1.0)
    K1: float = Field(ge=0.0, le=1.0)
    K2: float = Field(ge=0.0, le=1.0)
    K3: float = Field(ge=0.0, le=1.0)


class ContextProbabilities(BaseModel):
    """Вероятности семи контекстных классов."""

    INFORMATIONAL: float = Field(ge=0.0, le=1.0)
    EDUCATIONAL: float = Field(ge=0.0, le=1.0)
    CRITICAL: float = Field(ge=0.0, le=1.0)
    SUPPORTIVE: float = Field(ge=0.0, le=1.0)
    INCITEMENT: float = Field(ge=0.0, le=1.0)
    OTHER: float = Field(ge=0.0, le=1.0)
    UNCLEAR: float = Field(ge=0.0, le=1.0)


class OcrItem(BaseModel):
    """Фрагмент текста, распознанного OCR, с координатами и уверенностью."""

    text: str
    bbox: list[list[float]] = Field(
        description="Координаты рамки: [[x0, y0], [x1, y1], [x2, y2], [x3, y3]]"
    )
    confidence: float = Field(ge=0.0, le=1.0)


class DetectedObject(BaseModel):
    """Объект, обнаруженный детектором (опциональный модуль, раздел 3.2 spec.md)."""

    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: list[float] | None = None


class ImageInput(BaseModel):
    """Входное изображение публикации."""

    image_id: str
    path: str | None = None
    url: str | None = None


class Publication(BaseModel):
    """Входная публикация: текст (опционально) и одно или несколько изображений."""

    post_id: str
    text: str | None = None
    images: list[ImageInput]


class ImageResult(BaseModel):
    """Результат анализа одного изображения."""

    image_id: str
    visual_category: Category
    visual_probabilities: CategoryProbabilities | None = None
    visual_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    ocr_text: str | None = None
    ocr_items: list[OcrItem] = Field(default_factory=list)
    detected_objects: list[DetectedObject] = Field(default_factory=list)
    explanation: str | None = None


class PublicationResult(BaseModel):
    """Итоговый результат анализа публикации (раздел 3.3 spec.md)."""

    post_id: str
    images: list[ImageResult] = Field(default_factory=list)
    text_category: Category | None = None
    text_probabilities: CategoryProbabilities | None = None
    text_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    text_context: Context | None = None
    context_probabilities: ContextProbabilities | None = None
    context_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    publication_category: Category | None = None
    explanation: str | None = None
    model_versions: dict[str, str] = Field(default_factory=dict)
    analysis_status: AnalysisStatus
