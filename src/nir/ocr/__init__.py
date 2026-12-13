"""OCR-модуль: движок, кэш, пакетный прогон, отчёт."""

from nir.ocr.cache import OcrCache
from nir.ocr.engine import EasyOcrEngine, OcrEngine, OcrResult, sort_reading_order
from nir.ocr.report import write_report
from nir.ocr.runner import OcrRunStats, run_ocr

__all__ = [
    "EasyOcrEngine",
    "OcrCache",
    "OcrEngine",
    "OcrResult",
    "OcrRunStats",
    "run_ocr",
    "sort_reading_order",
    "write_report",
]
