"""Пакетный прогон OCR с кэшем, изоляцией ошибок и замером времени."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from nir.data.image import compute_sha256, load_image
from nir.ocr.cache import OcrCache
from nir.ocr.engine import OcrEngine, OcrResult


@dataclass
class OcrRunStats:
    total: int = 0
    cache_hits: int = 0
    ocr_runs: int = 0
    errors: int = 0
    with_text: int = 0
    ocr_seconds: float = 0.0
    per_class_total: dict[str, int] = field(default_factory=dict)
    per_class_with_text: dict[str, int] = field(default_factory=dict)

    @property
    def avg_seconds_per_image(self) -> float:
        return self.ocr_seconds / self.ocr_runs if self.ocr_runs else 0.0


def run_ocr(
    images_df: pd.DataFrame,
    data_root: str | Path,
    engine: OcrEngine,
    cache: OcrCache,
    *,
    engine_version: str,
    config_version: str,
    limit: int | None = None,
    save_every: int = 100,
) -> OcrRunStats:
    """Прогнать OCR по изображениям с кэшированием; вернуть статистику.

    Кэш периодически сохраняется (каждые ``save_every`` изображений), чтобы
    длинный прогон не терял работу при прерывании.
    """
    stats = OcrRunStats()
    subset = images_df.head(limit) if limit is not None else images_df
    for idx, (_, row) in enumerate(subset.iterrows()):
        stats.total += 1
        label = row.get("visual_label")
        if pd.notna(label):
            stats.per_class_total[str(label)] = stats.per_class_total.get(str(label), 0) + 1
        if pd.isna(row["path"]):
            stats.errors += 1
            continue
        path = Path(data_root) / str(row["path"])
        if not path.exists():
            stats.errors += 1
            continue
        sha = compute_sha256(path)

        cached = cache.get(sha, engine_version, config_version)
        if cached is not None:
            stats.cache_hits += 1
            if cached.text:
                stats.with_text += 1
                if pd.notna(label):
                    stats.per_class_with_text[str(label)] = (
                        stats.per_class_with_text.get(str(label), 0) + 1
                    )
            continue

        stats.ocr_runs += 1
        try:
            image = load_image(path)
        except Exception as exc:  # noqa: BLE001 — битый файл не роняет прогон
            cache.put(sha, engine_version, config_version, OcrResult(error=f"load error: {exc}"))
            stats.errors += 1
            continue

        start = time.perf_counter()
        result = engine.recognize(image)
        stats.ocr_seconds += time.perf_counter() - start

        if result.error:
            stats.errors += 1
        elif result.text:
            stats.with_text += 1
            if pd.notna(label):
                stats.per_class_with_text[str(label)] = (
                    stats.per_class_with_text.get(str(label), 0) + 1
                )
        cache.put(sha, engine_version, config_version, result)
        if save_every and (idx + 1) % save_every == 0:
            cache.save()

    cache.save()
    return stats
