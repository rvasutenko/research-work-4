"""Выборочная проверка маппинга классов (по N изображений на класс)."""

from __future__ import annotations

import pandas as pd

from nir.data.schema import VALID_LABELS


def sample_by_class(images_df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """Отобрать до ``n`` изображений каждого класса (детерминированно)."""
    frames: list[pd.DataFrame] = []
    for label in VALID_LABELS:
        subset = images_df[images_df["visual_label"] == label]
        if subset.empty:
            continue
        count = min(n, len(subset))
        frames.append(subset.sample(n=count, random_state=seed))
    if not frames:
        return pd.DataFrame(columns=list(images_df.columns))
    return pd.concat(frames, ignore_index=True)
