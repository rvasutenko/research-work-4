"""Разбиение на train/val/test: группировка, стратификация, замороженный тест."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pandas as pd

from nir.data.schema import VALID_LABELS

SPLITS = ("train", "val", "test")


class FrozenTestChangedError(RuntimeError):
    """Замороженный тест изменился по сравнению с записанной контрольной суммой."""


def split_dataset(
    images_df: pd.DataFrame,
    *,
    seed: int,
    ratios: dict[str, float],
    frozen_test_ids: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Разбить проверенные размеченные изображения на train/val/test.

    Возвращает ``(split_df, stats)``, где ``split_df`` содержит колонки
    ``image_id, split, visual_label, post_id``; ``stats`` — число исключённых
    примеров и счётчики по выборкам.
    """
    df = images_df.reset_index(drop=True)
    verified = df["label_verified"].eq(True).fillna(False)
    source_verified = (
        df["source_verified"].eq(True).fillna(False)
        if "source_verified" in df.columns
        else pd.Series(False, index=df.index)
    )
    labeled = df["visual_label"].isin(VALID_LABELS).fillna(False)
    usable = (verified | source_verified) & labeled
    excluded = int((~usable).sum())
    work = df[usable].reset_index(drop=True)

    empty = pd.DataFrame(columns=["image_id", "split", "visual_label", "post_id"])
    if work.empty:
        return empty, {
            "excluded_unverified_or_unlabeled": excluded,
            "counts": {s: 0 for s in SPLITS},
        }

    n = len(work)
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

    # Объединяем изображения одного поста.
    post_to_idx: dict[object, int] = {}
    for i, post_id in enumerate(work["post_id"].tolist()):
        if pd.isna(post_id):
            continue
        if post_id in post_to_idx:
            union(post_to_idx[post_id], i)
        else:
            post_to_idx[post_id] = i

    # Объединяем близкие дубликаты по dup_group_id.
    if "dup_group_id" in work.columns:
        group_to_idx: dict[object, int] = {}
        for i, group_id in enumerate(work["dup_group_id"].tolist()):
            if pd.isna(group_id):
                continue
            if group_id in group_to_idx:
                union(group_to_idx[group_id], i)
            else:
                group_to_idx[group_id] = i

    # Объединяем кадры одного видео/группы по group_id (для видеодатасетов).
    if "group_id" in work.columns:
        group_to_idx: dict[object, int] = {}
        for i, group_id in enumerate(work["group_id"].tolist()):
            if pd.isna(group_id):
                continue
            if group_id in group_to_idx:
                union(group_to_idx[group_id], i)
            else:
                group_to_idx[group_id] = i

    components: list[dict[str, object]] = []
    comp_to_indices: dict[int, list[int]] = {}
    for i in range(n):
        comp_to_indices.setdefault(find(i), []).append(i)
    for root, indices in comp_to_indices.items():
        sub = work.iloc[indices]
        label = sub["visual_label"].mode().iloc[0]
        components.append(
            {
                "id": root,
                "indices": indices,
                "label": label,
                "is_public": bool(sub["post_id"].isna().all()),
                "count": len(indices),
            }
        )

    rng = random.Random(seed)

    # Замороженный тест: компоненты замороженных image_id идут в test.
    frozen_roots: set[int] = set()
    if frozen_test_ids:
        id_to_idx = {str(value): i for i, value in enumerate(work["image_id"].tolist())}
        for image_id in frozen_test_ids:
            if image_id not in id_to_idx:
                raise ValueError(f"frozen test image_id не найден в манифесте: {image_id}")
            frozen_roots.add(find(id_to_idx[image_id]))

    assignment: dict[int, str] = {}
    for component in components:
        if component["id"] in frozen_roots:
            assignment[component["id"]] = "test"

    vk_components = [c for c in components if not c["is_public"] and c["id"] not in assignment]
    public_components = [c for c in components if c["is_public"] and c["id"] not in assignment]

    vk_allowed = ["train", "val"] if frozen_test_ids else ["train", "val", "test"]
    assignment.update(_assign_stratified(vk_components, ratios, vk_allowed, rng))
    assignment.update(_assign_stratified(public_components, ratios, ["train", "val"], rng))

    split_of_idx = {}
    for component in components:
        for idx in component["indices"]:
            split_of_idx[idx] = assignment[component["id"]]

    split_df = work[["image_id", "post_id", "visual_label"]].copy()
    split_df["split"] = [split_of_idx[i] for i in range(n)]
    split_df = split_df[["image_id", "split", "visual_label", "post_id"]]
    split_df = split_df.sort_values("image_id").reset_index(drop=True)

    counts = split_df["split"].value_counts().to_dict()
    stats = {
        "excluded_unverified_or_unlabeled": excluded,
        "counts": {s: int(counts.get(s, 0)) for s in SPLITS},
    }
    return split_df, stats


def _assign_stratified(
    components: list[dict[str, object]],
    ratios: dict[str, float],
    allowed_splits: list[str],
    rng: random.Random,
) -> dict[int, str]:
    """Жадно распределить компоненты по сплитам, сохраняя пропорции внутри каждого класса."""
    result: dict[int, str] = {}
    if not components:
        return result
    by_label: dict[object, list[dict[str, object]]] = {}
    for component in components:
        by_label.setdefault(component["label"], []).append(component)
    total_weight = sum(ratios[s] for s in allowed_splits)
    target_frac = {s: ratios[s] / total_weight for s in allowed_splits}
    for comps in by_label.values():
        rng.shuffle(comps)
        total = sum(int(c["count"]) for c in comps)
        assigned = {s: 0 for s in allowed_splits}
        for component in comps:
            best = max(allowed_splits, key=lambda s: target_frac[s] * total - assigned[s])
            assigned[best] += int(component["count"])
            result[int(component["id"])] = best
    return result


def read_frozen_test(path: str | Path) -> list[str]:
    """Прочитать список замороженных image_id (по одному на строку, ``#`` — комментарий)."""
    ids: list[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            ids.append(line)
    return ids


def sha256_file(path: str | Path) -> str:
    """SHA-256 содержимого файла."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_or_record_frozen_checksum(frozen_file: str | Path) -> str:
    """Проверить контрольную сумму замороженного теста; записать при первом запуске.

    Возвращает текущую контрольную сумму. Поднимает :class:`FrozenTestChangedError`,
    если файл изменился после записи контрольной суммы.
    """
    checksum = sha256_file(frozen_file)
    sidecar = Path(str(frozen_file) + ".sha256")
    if sidecar.exists() and sidecar.read_text(encoding="utf-8").strip() != checksum:
        raise FrozenTestChangedError(f"замороженный тест изменён: {frozen_file}")
    sidecar.write_text(checksum + "\n", encoding="utf-8")
    return checksum


def build_meta(
    *,
    dataset_version: str,
    images_sha256: str | None,
    posts_sha256: str | None,
    seed: int,
    ratios: dict[str, float],
    frozen_test_sha256: str | None,
    stats: dict[str, object],
) -> dict[str, object]:
    """Собрать детерминированный meta.json (без временных меток)."""
    return {
        "dataset_version": dataset_version,
        "images_manifest_sha256": images_sha256,
        "posts_manifest_sha256": posts_sha256,
        "seed": seed,
        "split_ratios": ratios,
        "frozen_test_sha256": frozen_test_sha256,
        "excluded_unverified_or_unlabeled": stats["excluded_unverified_or_unlabeled"],
        "split_counts": stats["counts"],
    }


def write_split_output(
    split_df: pd.DataFrame, meta: dict[str, object], out_dir: str | Path
) -> None:
    """Записать split.csv и meta.json в каталог разбиения (детерминированно)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(out_dir / "split.csv", index=False)
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
