"""Тесты пережатия изображений и перепривязки OCR-кэша."""

import numpy as np
import pandas as pd
from PIL import Image

from nir.data.resize import rekey_cache, resize_images


def _write_image(path, size=(2000, 1000), seed=1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)).save(path)


def test_resize_images(tmp_path):
    _write_image(tmp_path / "data" / "raw" / "big.png", size=(2000, 1000))
    df = pd.DataFrame(
        [{"image_id": "i1", "path": "raw/big.png", "sha256": "old", "width": 2000, "height": 1000}]
    )
    new_df, old_to_new = resize_images(df, tmp_path / "data", max_size=1280)
    row = new_df.iloc[0]
    assert row["width"] == 1280
    assert row["height"] == 640  # пропорции сохранены
    assert row["sha256"] != "old"
    assert old_to_new == {"old": row["sha256"]}


def test_resize_small_image_unchanged(tmp_path):
    _write_image(tmp_path / "data" / "raw" / "small.png", size=(100, 100))
    df = pd.DataFrame(
        [{"image_id": "i1", "path": "raw/small.png", "sha256": "x", "width": 100, "height": 100}]
    )
    new_df, old_to_new = resize_images(df, tmp_path / "data", max_size=1280)
    assert old_to_new == {}
    assert new_df.iloc[0]["sha256"] == "x"


def test_rekey_cache():
    cache = pd.DataFrame(
        [{"sha256": "old1", "ocr_text": "a"}, {"sha256": "keep", "ocr_text": "b"}]
    )
    rekeyed = rekey_cache(cache, {"old1": "new1"})
    assert set(rekeyed["sha256"]) == {"new1", "keep"}
