"""Пережатие изображений до максимального размера и перепривязка OCR-кэша."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image

from nir.data.image import compute_sha256, load_image


def resize_images(
    images_df: pd.DataFrame, data_root: str | Path, max_size: int = 1280
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Пережать изображения на месте до ``max_size``; вернуть ``(манифест, old_sha -> new_sha)``.

    Изображения больше ``max_size`` уменьшаются с сохранением пропорций. В
    манифесте обновляются ``sha256``, ``width``, ``height``.
    """
    df = images_df.copy()
    old_to_new: dict[str, str] = {}
    for index, row in df.iterrows():
        path = Path(data_root) / str(row["path"])
        if not path.exists():
            continue
        old_sha = str(row["sha256"]) if pd.notna(row["sha256"]) else None
        image = load_image(path)
        if image.width <= max_size and image.height <= max_size:
            continue
        image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        image.save(path)
        new_sha = compute_sha256(path)
        df.loc[index, "sha256"] = new_sha
        df.loc[index, "width"] = image.width
        df.loc[index, "height"] = image.height
        if old_sha:
            old_to_new[old_sha] = new_sha
    return df, old_to_new


def rekey_cache(cache_df: pd.DataFrame, old_to_new: dict[str, str]) -> pd.DataFrame:
    """Перепривязать OCR-кэш: заменить старые ``sha256`` на новые."""
    df = cache_df.copy()
    df["sha256"] = df["sha256"].map(lambda value: old_to_new.get(value, value))
    return df
