"""Интеграционный тест EasyOCR (медленный, требует загрузки модели).

Запуск: uv run pytest -m slow
"""

import pytest
from PIL import Image, ImageDraw, ImageFont

from nir.ocr import EasyOcrEngine


@pytest.mark.slow
def test_easyocr_recognizes_clear_text():
    image = Image.new("RGB", (480, 140), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 56)
    except OSError:
        font = ImageFont.load_default()
    draw.text((20, 40), "ПРИМЕР ТЕКСТА", fill="black", font=font)

    engine = EasyOcrEngine(languages=["ru"])
    result = engine.recognize(image)
    assert result.error is None
    assert "пример" in result.text.lower() or "текста" in result.text.lower()
