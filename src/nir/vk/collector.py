"""Построение строк манифестов И-2 и загрузка изображений из собранных публикаций."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import requests

from nir.vk.parser import VkPost

# (url, dest) -> None
Download = Callable[[str, Path], None]


def build_manifest_rows(
    posts: list[VkPost], source: str = "vk"
) -> tuple[list[dict], list[dict]]:
    """Построить строки манифестов ``posts`` и ``images`` (без загрузки файлов)."""
    post_rows: list[dict] = []
    image_rows: list[dict] = []
    for post in posts:
        post_id = f"vk_{post.owner_id}_{post.post_id}"
        post_rows.append(
            {
                "post_id": post_id,
                "source": source,
                "owner_id": str(post.owner_id),
                "vk_post_id": str(post.post_id),
                "text": post.text,
                "text_label": None,
                "context_label": None,
                "label_verified": False,
                "ambiguous": False,
                "collected_at": _now_iso(),
            }
        )
        for image in post.images:
            image_id = f"vk_{image.owner_id}_{image.photo_id}"
            image_rows.append(
                {
                    "image_id": image_id,
                    "post_id": post_id,
                    "source": source,
                    "source_ref": f"photo{image.owner_id}_{image.photo_id}",
                    "path": f"raw/vk/{image.owner_id}/{image_id}.jpg",
                    "visual_label": None,
                    "label_verified": False,
                    "ambiguous": False,
                    "labeler": None,
                    "guide_version": None,
                    "collected_at": _now_iso(),
                }
            )
    return post_rows, image_rows


def download_images(
    posts: list[VkPost], data_root: str | Path, download: Download | None = None
) -> int:
    """Скачать изображения публикаций в ``data_root/raw/vk/...``; вернуть число файлов.

    Уже существующие файлы не скачиваются повторно (идемпотентность).
    """
    download = download or _default_download
    count = 0
    for post in posts:
        for image in post.images:
            dest = (
                Path(data_root)
                / "raw"
                / "vk"
                / str(image.owner_id)
                / f"vk_{image.owner_id}_{image.photo_id}.jpg"
            )
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                download(image.url, dest)
            count += 1
    return count


def merge_unique(existing: pd.DataFrame | None, new: pd.DataFrame, key: str) -> pd.DataFrame:
    """Объединить манифесты, удаляя дубликаты по ``key`` (приоритет существующим записям)."""
    if existing is None or existing.empty:
        return new.reset_index(drop=True)
    combined = pd.concat([existing, new], ignore_index=True)
    return combined.drop_duplicates(subset=key, keep="first").reset_index(drop=True)


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _default_download(url: str, dest: Path) -> None:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    dest.write_bytes(response.content)
