"""Тесты построения манифестов и загрузки изображений (без сети)."""

import pandas as pd

from nir.data.schema import merge_unique
from nir.vk import parse_wall_response
from nir.vk.collector import build_manifest_rows, download_images


def test_build_manifest_rows(vk_wall_get_ok):
    posts = [p for p in parse_wall_response(vk_wall_get_ok["response"]) if p.has_images]
    post_rows, image_rows = build_manifest_rows(posts)

    assert len(post_rows) == 2
    assert len(image_rows) == 2
    assert post_rows[0]["post_id"] == "vk_-123_101"
    assert image_rows[0]["image_id"] == "vk_-123_201"
    assert image_rows[0]["post_id"] == "vk_-123_101"
    assert image_rows[0]["label_verified"] is False
    assert image_rows[0]["visual_label"] is None
    assert image_rows[0]["path"] == "raw/vk/-123/vk_-123_201.jpg"


def test_build_manifest_rows_repost(vk_wall_get_ok):
    posts = [p for p in parse_wall_response(vk_wall_get_ok["response"]) if p.has_images]
    post_rows, image_rows = build_manifest_rows(posts)
    # Репост (пост 103) изображение из copy_history владельца -999.
    repost_images = [r for r in image_rows if r["post_id"] == "vk_-123_103"]
    assert len(repost_images) == 1
    assert repost_images[0]["image_id"] == "vk_-999_301"


def test_merge_unique_dedups_and_keeps_existing():
    existing = pd.DataFrame([{"image_id": "a", "path": "x"}, {"image_id": "b", "path": "y"}])
    new = pd.DataFrame([{"image_id": "a", "path": "x2"}, {"image_id": "c", "path": "z"}])
    merged = merge_unique(existing, new, "image_id")
    assert list(merged["image_id"]) == ["a", "b", "c"]
    assert merged.loc[merged["image_id"] == "a", "path"].iloc[0] == "x"


def test_merge_unique_none_existing():
    new = pd.DataFrame([{"image_id": "a"}])
    assert list(merge_unique(None, new, "image_id")["image_id"]) == ["a"]


def test_download_images_idempotent(vk_wall_get_ok, tmp_path):
    posts = [p for p in parse_wall_response(vk_wall_get_ok["response"]) if p.has_images]
    downloaded = []

    def fake_download(url, dest):
        downloaded.append((url, dest))
        dest.write_bytes(b"fake")

    assert download_images(posts, tmp_path, download=fake_download) == (2, 0)
    assert len(downloaded) == 2
    # Повторный запуск не скачивает уже существующие файлы.
    assert download_images(posts, tmp_path, download=fake_download) == (0, 0)
    assert len(downloaded) == 2


def test_download_images_skips_failed(vk_wall_get_ok, tmp_path):
    posts = [p for p in parse_wall_response(vk_wall_get_ok["response"]) if p.has_images]

    def fake_download(url, dest):
        if "w.jpg" in url:
            raise RuntimeError("download failed")
        dest.write_bytes(b"ok")

    downloaded, failed = download_images(posts, tmp_path, download=fake_download)
    assert downloaded == 1
    assert failed == 1
