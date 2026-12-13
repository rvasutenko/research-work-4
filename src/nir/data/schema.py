"""Схемы манифестов датасета и каноническое чтение/запись (CSV).

Манифесты хранятся в CSV (допустимо по PLAN, «parquet или CSV»). CSV выбран для
детерминированного хеширования и наглядности при ручной проверке меток.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

VALID_LABELS = ("K0", "K1", "K2", "K3")
VALID_CONTEXTS = (
    "INFORMATIONAL",
    "EDUCATIONAL",
    "CRITICAL",
    "SUPPORTIVE",
    "INCITEMENT",
    "OTHER",
    "UNCLEAR",
)

IMAGES_COLUMNS = [
    "image_id",
    "post_id",
    "source",
    "source_ref",
    "path",
    "sha256",
    "phash",
    "dup_group_id",
    "group_id",
    "width",
    "height",
    "visual_label",
    "label_verified",
    "source_verified",
    "ambiguous",
    "labeler",
    "guide_version",
    "collected_at",
    "labeled_at",
]

POSTS_COLUMNS = [
    "post_id",
    "source",
    "owner_id",
    "vk_post_id",
    "text",
    "text_label",
    "context_label",
    "label_verified",
    "ambiguous",
    "comment",
    "collected_at",
    "labeled_at",
]

_BOOL_COLUMNS = ("label_verified", "source_verified", "ambiguous")
_IMAGES_INT_COLUMNS = ("width", "height", "dup_group_id")


def _parse_bool(value: object) -> bool | object:
    """Преобразовать значение в bool или pd.NA."""
    if pd.isna(value):
        return pd.NA
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "t"):
        return True
    if text in ("false", "0", "no", "f", ""):
        return False
    return pd.NA


def _prepare_write(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    df = df.reindex(columns=columns)
    for column in _BOOL_COLUMNS:
        if column in df.columns:
            df[column] = df[column].map(
                lambda value: "" if pd.isna(value) else ("true" if bool(value) else "false")
            )
    return df


def write_images_manifest(df: pd.DataFrame, path: str | Path) -> None:
    """Записать манифест изображений в CSV."""
    _prepare_write(df, IMAGES_COLUMNS).to_csv(path, index=False)


def write_posts_manifest(df: pd.DataFrame, path: str | Path) -> None:
    """Записать манифест публикаций в CSV."""
    _prepare_write(df, POSTS_COLUMNS).to_csv(path, index=False)


def read_images_manifest(path: str | Path) -> pd.DataFrame:
    """Прочитать манифест изображений с нормализацией типов."""
    return _coerce(pd.read_csv(path), IMAGES_COLUMNS, _IMAGES_INT_COLUMNS)


def read_posts_manifest(path: str | Path) -> pd.DataFrame:
    """Прочитать манифест публикаций с нормализацией типов."""
    return _coerce(pd.read_csv(path), POSTS_COLUMNS, ())


def _coerce(df: pd.DataFrame, columns: list[str], int_columns: tuple[str, ...]) -> pd.DataFrame:
    for column in _BOOL_COLUMNS:
        if column in df.columns:
            df[column] = df[column].map(_parse_bool).astype("boolean")
    for column in int_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce").astype("Int64")
    for column in columns:
        if column in df.columns and column not in _BOOL_COLUMNS and column not in int_columns:
            df[column] = df[column].astype("string")
    return df


def merge_unique(existing: pd.DataFrame | None, new: pd.DataFrame, key: str) -> pd.DataFrame:
    """Объединить два манифеста, удаляя дубликаты по ``key`` (приоритет существующим)."""
    if existing is None or existing.empty:
        return new.reset_index(drop=True)
    combined = pd.concat([existing, new], ignore_index=True)
    return combined.drop_duplicates(subset=key, keep="first").reset_index(drop=True)
