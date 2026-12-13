"""Упаковка датасета в архив для Kaggle Dataset."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pandas as pd


def pack_dataset(
    images_df: pd.DataFrame,
    data_root: str | Path,
    out_archive: str | Path,
    *,
    posts_df: pd.DataFrame | None = None,
    split_df: pd.DataFrame | None = None,
    metadata: dict | None = None,
) -> tuple[Path, Path]:
    """Создать tar.gz с изображениями и манифестами + ``dataset-metadata.json``.

    Возвращает пути ``(архив, dataset-metadata.json)``. ``metadata`` — словарь
    для dataset-metadata.json (title, licenses, isPrivate, description, ...).
    """
    archive = Path(out_archive)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "w:gz") as tar:
        _add_bytes(tar, "images.csv", images_df.to_csv(index=False).encode("utf-8"))
        if posts_df is not None:
            _add_bytes(tar, "posts.csv", posts_df.to_csv(index=False).encode("utf-8"))
        if split_df is not None:
            _add_bytes(tar, "split.csv", split_df.to_csv(index=False).encode("utf-8"))
        for path in images_df["path"].dropna():
            full = Path(data_root) / str(path)
            if full.exists():
                tar.add(full, arcname=f"images/{full.name}")

    meta_path = archive.with_name("dataset-metadata.json")
    meta_path.write_text(
        json.dumps(metadata or {}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return archive, meta_path


def _add_bytes(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))
