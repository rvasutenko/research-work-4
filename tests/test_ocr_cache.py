"""Тесты кэша OCR (parquet, инвалидация по версиям)."""

from nir.ocr import OcrCache, OcrResult
from nir.schemas.models import OcrItem


def test_cache_roundtrip(tmp_path):
    cache = OcrCache(tmp_path / "cache.parquet")
    result = OcrResult(
        text="hello",
        items=[OcrItem(text="hello", bbox=[[0, 0], [1, 0], [1, 1], [0, 1]], confidence=0.9)],
    )
    cache.put("sha1", "easyocr-1.7.2", "1", result)
    cache.save()

    reloaded = OcrCache(tmp_path / "cache.parquet")
    got = reloaded.get("sha1", "easyocr-1.7.2", "1")
    assert got is not None
    assert got.text == "hello"
    assert len(got.items) == 1
    assert got.items[0].text == "hello"


def test_cache_version_mismatch_invalidates(tmp_path):
    cache = OcrCache(tmp_path / "cache.parquet")
    cache.put("sha1", "easyocr-1.7.2", "1", OcrResult(text="x"))
    cache.save()

    reloaded = OcrCache(tmp_path / "cache.parquet")
    assert reloaded.get("sha1", "easyocr-1.7.2", "2") is None  # версия конфига изменилась
    assert reloaded.get("sha1", "easyocr-2.0", "1") is None  # версия движка изменилась


def test_cache_unknown_sha(tmp_path):
    cache = OcrCache(tmp_path / "cache.parquet")
    assert cache.get("nope", "v", "c") is None


def test_cache_empty(tmp_path):
    cache = OcrCache(tmp_path / "cache.parquet")
    assert len(cache) == 0
