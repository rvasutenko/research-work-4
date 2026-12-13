"""Общие фикстуры: синтетический датасет (сгенерированные изображения, тестовая фикстура)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from nir.data import write_images_manifest, write_posts_manifest

IMAGE_SIZE = 64


def _make_noise_image(seed: int, size: int = IMAGE_SIZE) -> Image.Image:
    """Сгенерировать детерминированное шумовое изображение (тестовая фикстура)."""
    rng = np.random.default_rng(seed)
    array = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
    return Image.fromarray(array)


@pytest.fixture
def synthetic_dataset(tmp_path: Path) -> dict[str, object]:
    """Собрать синтетический датасет: изображения + манифесты images/posts.

    Возвращает словарь с путями и DataFrames. Изображения — сгенерированный шум
    (не реальный контент); помечено как тестовая фикстура.
    """
    data_root = tmp_path / "data"
    raw = data_root / "raw" / "synth"
    raw.mkdir(parents=True)

    # (image_id, seed, post_id, label, verified)
    specs = [
        ("img_vk1_a", 1, "post_1", "K1", True),
        ("img_vk1_b", 2, "post_1", "K0", True),
        ("img_vk2", 3, "post_2", "K2", True),
        ("img_vk3", 4, "post_3", "K3", True),
        ("img_pub1", 5, None, "K0", True),
        ("img_pub2", 6, None, "K0", True),
        ("img_pub3", 7, None, "K1", True),
        ("img_unverified", 8, "post_4", "K1", False),
        ("img_near_orig", 100, "post_5", "K2", True),
        ("img_near_dup", 101, "post_6", "K2", True),
        ("img_exact_a", 200, "post_7", "K0", True),
        ("img_exact_b", 201, "post_8", "K0", True),
        ("img_vk4", 9, "post_9", "K3", True),
        ("img_vk5", 10, "post_10", "K1", True),
    ]
    for image_id, seed, _, _, _ in specs:
        _make_noise_image(seed).save(raw / f"{image_id}.png")

    # Близкий дубликат: img_near_dup = img_near_orig с одним изменённым пикселем.
    near = _make_noise_image(100)
    near_dup = near.copy()
    near_dup.putpixel((0, 0), (0, 0, 0))
    near_dup.save(raw / "img_near_dup.png")

    # Точный дубликат: побайтовая копия.
    exact = _make_noise_image(200)
    exact.save(raw / "img_exact_a.png")
    exact.save(raw / "img_exact_b.png")

    rows = []
    for image_id, _, post_id, label, verified in specs:
        path = raw / f"{image_id}.png"
        rows.append(
            {
                "image_id": image_id,
                "post_id": post_id,
                "source": "synth",
                "source_ref": f"synth:{image_id}",
                "path": str(path.relative_to(data_root)),
                "visual_label": label,
                "label_verified": verified,
                "ambiguous": False,
            }
        )
    images_df = pd.DataFrame(rows)

    manifests = data_root / "manifests"
    manifests.mkdir(parents=True)
    images_path = manifests / "images.csv"
    posts_path = manifests / "posts.csv"
    write_images_manifest(images_df, images_path)

    posts_df = pd.DataFrame(
        [
            {
                "post_id": f"post_{i}",
                "source": "vk",
                "text_label": "K0",
                "context_label": "INFORMATIONAL",
                "label_verified": True,
                "ambiguous": False,
            }
            for i in range(1, 11)
        ]
    )
    write_posts_manifest(posts_df, posts_path)

    return {
        "data_root": data_root,
        "images": images_path,
        "posts": posts_path,
        "images_df": images_df,
        "posts_df": posts_df,
    }


_VK_FIXTURES = Path(__file__).parent / "fixtures" / "vk"


def _load_vk_fixture(name: str) -> dict:
    return json.loads((_VK_FIXTURES / name).read_text(encoding="utf-8"))


@pytest.fixture
def vk_wall_get_ok() -> dict:
    return _load_vk_fixture("wall_get_ok.json")


@pytest.fixture
def vk_rate_limit() -> dict:
    return _load_vk_fixture("wall_get_rate_limit.json")


@pytest.fixture
def vk_denied() -> dict:
    return _load_vk_fixture("wall_get_denied.json")
