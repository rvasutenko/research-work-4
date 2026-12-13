"""Дедупликация: точная по sha256, близкая по pHash (расстояние Хэмминга)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from nir.data.image import image_info


def compute_image_hashes(
    images_df: pd.DataFrame,
    data_root: str | Path,
    hash_size: int = 8,
    highfreq_factor: int = 4,
) -> pd.DataFrame:
    """Заполнить sha256, phash, width, height для всех изображений манифеста.

    Битые/отсутствующие файлы пропускаются (их строки исключаются из результата).
    """
    df = images_df.copy()
    hashes: list[str] = []
    phashes: list[str] = []
    widths: list[int] = []
    heights: list[int] = []
    keep: list[int] = []
    for index, (_, row) in enumerate(df.iterrows()):
        path = Path(data_root) / str(row["path"])
        try:
            info = image_info(path, hash_size, highfreq_factor)
        except Exception:  # noqa: BLE001 — битый/отсутствующий файл пропускаем
            continue
        keep.append(index)
        hashes.append(info["sha256"])
        phashes.append(info["phash"])
        widths.append(info["width"])
        heights.append(info["height"])
    df = df.iloc[keep].copy()
    df["sha256"] = hashes
    df["phash"] = phashes
    df["width"] = widths
    df["height"] = heights
    return df


def assign_dup_groups(df: pd.DataFrame, hamming_threshold: int = 8) -> pd.DataFrame:
    """Присвоить ``dup_group_id``: кластеры близких дубликатов (union-find по pHash).

    ``phash`` — 16-символьная hex-строка; близкими считаются изображения с
    расстоянием Хэмминга не более ``hamming_threshold``.
    """
    result = df.copy()
    n = len(result)
    if n == 0:
        result["dup_group_id"] = pd.Series(dtype="Int64")
        return result
    phashes = result["phash"].tolist()
    ints = [int(value, 16) for value in phashes]
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    for i in range(n):
        for j in range(i + 1, n):
            if (ints[i] ^ ints[j]).bit_count() <= hamming_threshold:
                union(i, j)

    root_to_id: dict[int, int] = {}
    group_ids: list[int] = []
    for i in range(n):
        root = find(i)
        if root not in root_to_id:
            root_to_id[root] = len(root_to_id)
        group_ids.append(root_to_id[root])
    result["dup_group_id"] = group_ids
    return result


def exact_duplicate_count(df: pd.DataFrame) -> int:
    """Число изображений, являющихся точными дубликатами (не первые в своей группе sha256)."""
    if "sha256" not in df.columns:
        return 0
    return int(df.duplicated(subset="sha256").sum())


def near_duplicate_clusters(df: pd.DataFrame) -> list[list[str]]:
    """Кластеры близких дубликатов размером больше одного: списки image_id."""
    if "dup_group_id" not in df.columns or df.empty:
        return []
    grouped = df.groupby("dup_group_id")["image_id"].apply(list)
    return [sorted(ids) for ids in grouped if len(ids) > 1]
