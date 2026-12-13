"""Валидация манифестов и файлов изображений."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from nir.data.image import image_format, load_image
from nir.data.schema import (
    IMAGES_COLUMNS,
    POSTS_COLUMNS,
    VALID_CONTEXTS,
    VALID_LABELS,
)


def validate_images_manifest(df: pd.DataFrame) -> list[str]:
    """Проверить структуру и значения манифеста изображений; вернуть список ошибок."""
    errors = _check_columns(df, IMAGES_COLUMNS, "images")
    if errors:
        return errors
    if df["image_id"].isna().any():
        errors.append("images: image_id не может быть пустым")
    if df["image_id"].duplicated().any():
        errors.append("images: есть повторяющиеся image_id")
    if df["label_verified"].isna().any():
        errors.append("images: label_verified не может быть пустым")
    labels = df["visual_label"].dropna()
    invalid = labels[~labels.isin(VALID_LABELS)]
    if not invalid.empty:
        errors.append(f"images: недопустимые visual_label: {sorted(set(invalid))}")
    return errors


def validate_posts_manifest(df: pd.DataFrame) -> list[str]:
    """Проверить структуру и значения манифеста публикаций; вернуть список ошибок."""
    errors = _check_columns(df, POSTS_COLUMNS, "posts")
    if errors:
        return errors
    if df["post_id"].isna().any():
        errors.append("posts: post_id не может быть пустым")
    if df["post_id"].duplicated().any():
        errors.append("posts: есть повторяющиеся post_id")
    if df["label_verified"].isna().any():
        errors.append("posts: label_verified не может быть пустым")
    text_labels = df["text_label"].dropna()
    invalid_text = text_labels[~text_labels.isin(VALID_LABELS)]
    if not invalid_text.empty:
        errors.append(f"posts: недопустимые text_label: {sorted(set(invalid_text))}")
    contexts = df["context_label"].dropna()
    invalid_context = contexts[~contexts.isin(VALID_CONTEXTS)]
    if not invalid_context.empty:
        errors.append(f"posts: недопустимые context_label: {sorted(set(invalid_context))}")
    return errors


def validate_cross_links(images_df: pd.DataFrame, posts_df: pd.DataFrame) -> list[str]:
    """Проверить, что post_id в images ссылается на существующую запись в posts."""
    if "post_id" not in images_df.columns or "post_id" not in posts_df.columns:
        return []
    image_posts = images_df["post_id"].dropna()
    known = set(posts_df["post_id"].dropna())
    unknown = sorted({p for p in image_posts if p not in known})
    if unknown:
        return [f"images: post_id отсутствуют в posts: {unknown}"]
    return []


def validate_image_files(
    images_df: pd.DataFrame,
    data_root: str | Path,
    min_width: int = 16,
    min_height: int = 16,
    allowed_formats: tuple[str, ...] = ("JPEG", "PNG", "WEBP"),
) -> list[str]:
    """Проверить существование, читаемость, формат и минимальный размер файлов изображений."""
    errors: list[str] = []
    for _, row in images_df.iterrows():
        image_id = row["image_id"]
        if pd.isna(row["path"]):
            errors.append(f"{image_id}: путь не задан")
            continue
        path = Path(data_root) / str(row["path"])
        if not path.exists():
            errors.append(f"{image_id}: файл не найден: {path}")
            continue
        try:
            image = load_image(path)
        except Exception as exc:  # noqa: BLE001 — обрабатываем любые ошибки чтения изображения
            errors.append(f"{image_id}: не удалось прочитать: {exc}")
            continue
        fmt = image_format(path)
        if fmt not in allowed_formats:
            errors.append(f"{image_id}: формат {fmt} не входит в {allowed_formats}")
        if image.width < min_width or image.height < min_height:
            errors.append(
                f"{image_id}: размер {image.width}x{image.height} меньше {min_width}x{min_height}"
            )
    return errors


def _check_columns(df: pd.DataFrame, columns: list[str], name: str) -> list[str]:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        return [f"{name}: отсутствуют колонки: {missing}"]
    return []
