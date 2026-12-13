"""OCR-модуль: интерфейс движка, реализация на EasyOCR, порядок чтения."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from importlib.metadata import version as _package_version

from PIL import Image

from nir.schemas.models import OcrItem


@dataclass
class OcrResult:
    """Результат распознавания текста на изображении."""

    text: str = ""
    items: list[OcrItem] = field(default_factory=list)
    error: str | None = None

    @property
    def has_text(self) -> bool:
        return bool(self.text)


class OcrEngine(ABC):
    """Интерфейс OCR-движка."""

    version: str = "unknown"

    @abstractmethod
    def recognize(self, image: Image.Image) -> OcrResult:
        """Распознать текст на изображении; вернуть результат (с ошибкой, а не исключением)."""


class EasyOcrEngine(OcrEngine):
    """Реализация на EasyOCR; модели загружаются лениво при первом использовании."""

    def __init__(
        self,
        languages: list[str] | None = None,
        gpu: bool = False,
        confidence_threshold: float = 0.5,
    ) -> None:
        self.languages = list(languages or ["ru", "en"])
        self.gpu = gpu
        self.confidence_threshold = confidence_threshold
        self._reader = None

    @property
    def version(self) -> str:
        return f"easyocr-{_package_version('easyocr')}"

    @property
    def reader(self):
        if self._reader is None:
            import easyocr

            self._reader = easyocr.Reader(self.languages, gpu=self.gpu, verbose=False)
        return self._reader

    def recognize(self, image: Image.Image) -> OcrResult:
        import numpy as np

        try:
            raw = self.reader.readtext(np.asarray(image.convert("RGB")))
        except Exception as exc:  # noqa: BLE001 — OCR не должен ронять обработку изображения
            return OcrResult(error=f"OCR error: {exc}")

        items: list[OcrItem] = []
        for bbox, text, confidence in raw:
            if float(confidence) < self.confidence_threshold:
                continue
            points = [[float(x), float(y)] for x, y in bbox]
            items.append(OcrItem(text=str(text), bbox=points, confidence=float(confidence)))
        items = sort_reading_order(items)
        return OcrResult(text="\n".join(item.text for item in items), items=items)


def sort_reading_order(items: list[OcrItem]) -> list[OcrItem]:
    """Отсортировать фрагменты в порядке чтения: сверху вниз, затем слева направо.

    Правило: по верхней координате рамки (минимальный y), при равенстве — по
    левой координате (минимальный x).
    """
    return sorted(
        items,
        key=lambda item: (
            min(point[1] for point in item.bbox),
            min(point[0] for point in item.bbox),
        ),
    )
