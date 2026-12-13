"""Тесты OCR-движка (порядок чтения, результат)."""

from nir.ocr import OcrResult, sort_reading_order
from nir.schemas.models import OcrItem


def _item(text: str, top: float, left: float) -> OcrItem:
    return OcrItem(
        text=text,
        bbox=[[left, top], [left + 10, top], [left + 10, top + 10], [left, top + 10]],
        confidence=0.9,
    )


def test_sort_reading_order_top_to_bottom():
    lower = _item("lower", top=100.0, left=0.0)
    upper = _item("upper", top=0.0, left=0.0)
    assert [i.text for i in sort_reading_order([lower, upper])] == ["upper", "lower"]


def test_sort_reading_order_left_to_right_within_line():
    right = _item("right", top=0.0, left=100.0)
    left = _item("left", top=0.0, left=0.0)
    assert [i.text for i in sort_reading_order([right, left])] == ["left", "right"]


def test_ocr_result_has_text():
    assert OcrResult(text="x").has_text is True
    assert OcrResult(text="").has_text is False
    assert OcrResult(error="err").has_text is False
