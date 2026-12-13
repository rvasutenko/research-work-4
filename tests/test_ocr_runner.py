"""Тесты пакетного прогона OCR (фейковый движок, без модели)."""

import numpy as np
import pandas as pd
from PIL import Image

from nir.ocr import OcrCache, OcrResult, run_ocr
from nir.ocr.engine import OcrEngine


class _FakeEngine(OcrEngine):
    version = "fake-1"

    def __init__(self, result: OcrResult | None = None) -> None:
        self.result = result or OcrResult(text="привет")
        self.calls = 0

    def recognize(self, image: Image.Image) -> OcrResult:
        self.calls += 1
        return self.result


def _write_image(path, seed: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)).save(path)


def _images() -> pd.DataFrame:
    return pd.DataFrame(
        [{"image_id": "i1", "path": "raw/i1.png", "visual_label": None}]
    )


def test_runner_caches(tmp_path):
    _write_image(tmp_path / "data" / "raw" / "i1.png")
    engine = _FakeEngine()
    cache = OcrCache(tmp_path / "cache.parquet")
    stats = run_ocr(
        _images(), tmp_path / "data", engine, cache, engine_version="fake-1", config_version="1"
    )
    assert stats.total == 1
    assert stats.ocr_runs == 1
    assert stats.with_text == 1
    assert engine.calls == 1

    # повторный запуск — кэш-хит, движок не вызывается
    engine2 = _FakeEngine()
    cache2 = OcrCache(tmp_path / "cache.parquet")
    stats2 = run_ocr(
        _images(), tmp_path / "data", engine2, cache2, engine_version="fake-1", config_version="1"
    )
    assert stats2.cache_hits == 1
    assert engine2.calls == 0


def test_runner_missing_file(tmp_path):
    cache = OcrCache(tmp_path / "cache.parquet")
    engine = _FakeEngine()
    stats = run_ocr(
        _images(), tmp_path / "data", engine, cache, engine_version="fake-1", config_version="1"
    )
    assert stats.total == 1
    assert stats.errors == 1
    assert stats.ocr_runs == 0


def test_runner_engine_error_is_isolated(tmp_path):
    _write_image(tmp_path / "data" / "raw" / "i1.png")
    cache = OcrCache(tmp_path / "cache.parquet")
    engine = _FakeEngine(result=OcrResult(error="boom"))
    stats = run_ocr(
        _images(), tmp_path / "data", engine, cache, engine_version="fake-1", config_version="1"
    )
    assert stats.errors == 1
    assert stats.with_text == 0


def test_runner_empty_text_counted(tmp_path):
    _write_image(tmp_path / "data" / "raw" / "i1.png")
    cache = OcrCache(tmp_path / "cache.parquet")
    engine = _FakeEngine(result=OcrResult(text=""))
    stats = run_ocr(
        _images(), tmp_path / "data", engine, cache, engine_version="fake-1", config_version="1"
    )
    assert stats.with_text == 0
    assert stats.ocr_runs == 1
