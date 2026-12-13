"""Тесты валидации манифестов и файлов изображений."""

from __future__ import annotations

import pandas as pd

from nir.data import (
    read_images_manifest,
    read_posts_manifest,
    validate_cross_links,
    validate_image_files,
    validate_images_manifest,
    validate_posts_manifest,
)


def test_images_manifest_valid(synthetic_dataset):
    df = read_images_manifest(synthetic_dataset["images"])
    assert validate_images_manifest(df) == []


def test_posts_manifest_valid(synthetic_dataset):
    df = read_posts_manifest(synthetic_dataset["posts"])
    assert validate_posts_manifest(df) == []


def test_images_manifest_bad_label(synthetic_dataset):
    df = read_images_manifest(synthetic_dataset["images"])
    df.loc[0, "visual_label"] = "K5"
    errors = validate_images_manifest(df)
    assert any("visual_label" in e for e in errors)


def test_images_manifest_missing_column(synthetic_dataset):
    df = read_images_manifest(synthetic_dataset["images"]).drop(columns=["label_verified"])
    errors = validate_images_manifest(df)
    assert any("отсутствуют колонки" in e for e in errors)


def test_posts_manifest_bad_context(synthetic_dataset):
    df = read_posts_manifest(synthetic_dataset["posts"])
    df.loc[0, "context_label"] = "NEUTRAL"
    errors = validate_posts_manifest(df)
    assert any("context_label" in e for e in errors)


def test_cross_links_unknown_post(synthetic_dataset):
    images_df = read_images_manifest(synthetic_dataset["images"])
    images_df.loc[0, "post_id"] = "post_999"
    posts_df = read_posts_manifest(synthetic_dataset["posts"])
    errors = validate_cross_links(images_df, posts_df)
    assert any("post_999" in e for e in errors)


def test_image_files_valid(synthetic_dataset):
    df = read_images_manifest(synthetic_dataset["images"])
    assert validate_image_files(df, synthetic_dataset["data_root"]) == []


def test_image_files_missing(synthetic_dataset):
    df = read_images_manifest(synthetic_dataset["images"])
    df.loc[0, "path"] = "raw/synth/does_not_exist.png"
    errors = validate_image_files(df, synthetic_dataset["data_root"])
    assert any("не найден" in e for e in errors)


def test_image_files_corrupt(tmp_path, synthetic_dataset):
    corrupt = tmp_path / "broken.png"
    corrupt.write_bytes(b"not an image")
    df = pd.DataFrame(
        [{"image_id": "x", "post_id": None, "source": "s", "source_ref": "r", "path": "broken.png",
          "visual_label": "K0", "label_verified": True, "ambiguous": False}]
    )
    errors = validate_image_files(df, tmp_path)
    assert any("не удалось прочитать" in e for e in errors)


def test_validate_image_files_empty_returns_empty():
    assert validate_image_files(pd.DataFrame(), "") == []
