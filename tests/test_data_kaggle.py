"""Тесты упаковки датасета для Kaggle и выборочной проверки маппинга."""

import json
import tarfile

import numpy as np
import pandas as pd
from PIL import Image

from nir.data.kaggle import pack_dataset
from nir.data.sample import sample_by_class


def _write_image(path, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)).save(path)


def test_pack_dataset(tmp_path):
    _write_image(tmp_path / "data" / "raw" / "x" / "i1.png", 1)
    images_df = pd.DataFrame(
        [
            {
                "image_id": "i1",
                "post_id": None,
                "source": "s",
                "source_ref": "r",
                "path": "raw/x/i1.png",
                "visual_label": "K0",
                "label_verified": True,
                "ambiguous": False,
            }
        ]
    )
    archive, meta_path = pack_dataset(
        images_df,
        tmp_path / "data",
        tmp_path / "out.tar.gz",
        metadata={"title": "t", "isPrivate": True},
    )
    assert archive.exists()
    assert meta_path.exists()
    with tarfile.open(archive) as tar:
        names = tar.getnames()
        assert "images.csv" in names
        assert any(name.startswith("images/") for name in names)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["title"] == "t"
    assert meta["isPrivate"] is True


def test_sample_by_class():
    df = pd.DataFrame(
        [{"image_id": f"a{i}", "visual_label": "K0"} for i in range(10)]
        + [{"image_id": f"b{i}", "visual_label": "K1"} for i in range(5)]
    )
    sample = sample_by_class(df, 3)
    assert len(sample) == 6
    assert set(sample["visual_label"]) == {"K0", "K1"}
    sample2 = sample_by_class(df, 3)
    assert list(sample["image_id"]) == list(sample2["image_id"])
