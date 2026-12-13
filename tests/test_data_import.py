"""Тесты импортеров публичных датасетов и group_id в split (синтетические источники)."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from nir.data.importers import (
    CsvImporter,
    DirectoryImporter,
    get_importer,
    validate_source_config,
)
from nir.data.split import split_dataset

RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}


def _write_image(path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)).save(path)


def test_directory_importer(tmp_path):
    source_dir = tmp_path / "src"
    for cls, seed in [("safe", 1), ("safe", 2), ("violence", 3)]:
        _write_image(source_dir / cls / f"{seed}.png", seed)
    cfg = {
        "layout": "directory",
        "path": str(source_dir),
        "labeler": "source:test",
        "mapping": {"safe": "K0", "violence": "K1"},
    }
    df = DirectoryImporter().import_source("test", cfg, tmp_path / "data")
    assert len(df) == 3
    assert set(df["visual_label"]) == {"K0", "K1"}
    assert bool(df["label_verified"].all()) is False
    assert bool(df["source_verified"].all()) is True
    assert (df["labeler"] == "source:test").all()
    assert (df["source"] == "test").all()
    for path in df["path"]:
        assert (tmp_path / "data" / path).exists()


def test_directory_importer_limit_per_class(tmp_path):
    source_dir = tmp_path / "src"
    for seed in range(5):
        _write_image(source_dir / "safe" / f"{seed}.png", seed)
    cfg = {
        "layout": "directory",
        "path": str(source_dir),
        "mapping": {"safe": "K0"},
        "limit_per_class": 2,
    }
    df = DirectoryImporter().import_source("test", cfg, tmp_path / "data")
    assert len(df) == 2


def test_csv_importer(tmp_path):
    base = tmp_path / "src"
    _write_image(base / "a.png", 1)
    _write_image(base / "b.png", 2)
    csv_path = tmp_path / "labels.csv"
    pd.DataFrame([{"path": "a.png", "label": "adult"}, {"path": "b.png", "label": "safe"}]).to_csv(
        csv_path, index=False
    )
    cfg = {
        "layout": "csv",
        "path": str(csv_path),
        "base_dir": str(base),
        "mapping": {"safe": "K0", "adult": "K2"},
    }
    df = CsvImporter().import_source("test", cfg, tmp_path / "data")
    assert set(df["visual_label"]) == {"K0", "K2"}


def test_csv_importer_group_id(tmp_path):
    base = tmp_path / "src"
    _write_image(base / "f1.png", 1)
    _write_image(base / "f2.png", 2)
    csv_path = tmp_path / "frames.csv"
    pd.DataFrame(
        [
            {"path": "f1.png", "label": "safe", "video_id": "v1"},
            {"path": "f2.png", "label": "safe", "video_id": "v1"},
        ]
    ).to_csv(csv_path, index=False)
    cfg = {
        "layout": "csv",
        "path": str(csv_path),
        "base_dir": str(base),
        "mapping": {"safe": "K0"},
        "group_column": "video_id",
    }
    df = CsvImporter().import_source("test", cfg, tmp_path / "data")
    assert (df["group_id"] == "v1").all()


def test_mapping_is_config_driven(tmp_path):
    source_dir = tmp_path / "src"
    _write_image(source_dir / "cat" / "1.png", 1)
    base = {"layout": "directory", "path": str(source_dir)}
    df_k0 = DirectoryImporter().import_source(
        "s1", {**base, "mapping": {"cat": "K0"}}, tmp_path / "d1"
    )
    df_k1 = DirectoryImporter().import_source(
        "s2", {**base, "mapping": {"cat": "K1"}}, tmp_path / "d2"
    )
    assert df_k0["visual_label"].iloc[0] == "K0"
    assert df_k1["visual_label"].iloc[0] == "K1"


def test_validate_source_config():
    valid = {"layout": "directory", "path": "x", "mapping": {"a": "K0"}}
    assert validate_source_config(valid) == []
    errors = validate_source_config({"layout": "directory", "path": "x", "mapping": {"a": "K5"}})
    assert any("K5" in e for e in errors)
    assert any("layout" in e for e in validate_source_config({"path": "x"}))


def test_get_importer():
    assert isinstance(get_importer("directory"), DirectoryImporter)
    assert isinstance(get_importer("csv"), CsvImporter)


def test_split_groups_by_group_id():
    rows = [
        {
            "image_id": f"{vid}_{i}",
            "post_id": None,
            "source": "s",
            "source_ref": "r",
            "path": "p",
            "visual_label": "K0",
            "label_verified": True,
            "ambiguous": False,
            "group_id": vid,
        }
        for vid in ("v1", "v2")
        for i in range(3)
    ]
    df = pd.DataFrame(rows)
    split_df, _ = split_dataset(df, seed=42, ratios=RATIOS)
    for vid in ("v1", "v2"):
        splits = set(split_df[split_df["image_id"].str.startswith(vid)]["split"])
        assert len(splits) == 1, f"кадры {vid} попали в разные выборки"


def test_source_verified_images_enter_train_val_not_test():
    rows = [
        {
            "image_id": f"pub{i}",
            "post_id": None,
            "source": "s",
            "source_ref": "r",
            "path": "p",
            "visual_label": "K0",
            "label_verified": False,
            "source_verified": True,
            "ambiguous": False,
        }
        for i in range(5)
    ]
    df = pd.DataFrame(rows)
    split_df, stats = split_dataset(df, seed=42, ratios=RATIOS)
    assert len(split_df) == 5
    assert set(split_df["split"]) <= {"train", "val"}
    assert stats["excluded_unverified_or_unlabeled"] == 0
