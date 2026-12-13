"""Тесты разбиения на train/val/test."""

from __future__ import annotations

import pytest

from nir.data import (
    assign_dup_groups,
    compute_image_hashes,
    read_images_manifest,
    split_dataset,
)
from nir.data.split import (
    FrozenTestChangedError,
    build_meta,
    verify_or_record_frozen_checksum,
    write_split_output,
)

RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}


def _prepared(synthetic_dataset):
    df = read_images_manifest(synthetic_dataset["images"])
    df = compute_image_hashes(df, synthetic_dataset["data_root"])
    return assign_dup_groups(df, hamming_threshold=8)


def _split_of(split_df, image_id):
    return split_df.loc[split_df["image_id"] == image_id, "split"].iloc[0]


def test_determinism(synthetic_dataset):
    df = _prepared(synthetic_dataset)
    split_a, _ = split_dataset(df, seed=42, ratios=RATIOS)
    split_b, _ = split_dataset(df, seed=42, ratios=RATIOS)
    assert split_a.equals(split_b)


def test_output_files_identical(synthetic_dataset, tmp_path):
    df = _prepared(synthetic_dataset)
    split_a, stats = split_dataset(df, seed=42, ratios=RATIOS)
    meta = build_meta(
        dataset_version="v1",
        images_sha256="h",
        posts_sha256=None,
        seed=42,
        ratios=RATIOS,
        frozen_test_sha256=None,
        stats=stats,
    )
    write_split_output(split_a, meta, tmp_path / "a")
    write_split_output(split_a, meta, tmp_path / "b")
    split_a_bytes = (tmp_path / "a" / "split.csv").read_bytes()
    split_b_bytes = (tmp_path / "b" / "split.csv").read_bytes()
    assert split_a_bytes == split_b_bytes
    meta_a = (tmp_path / "a" / "meta.json").read_bytes()
    meta_b = (tmp_path / "b" / "meta.json").read_bytes()
    assert meta_a == meta_b


def test_same_post_grouped(synthetic_dataset):
    df = _prepared(synthetic_dataset)
    split_df, _ = split_dataset(df, seed=42, ratios=RATIOS)
    assert _split_of(split_df, "img_vk1_a") == _split_of(split_df, "img_vk1_b")


def test_near_duplicates_grouped(synthetic_dataset):
    df = _prepared(synthetic_dataset)
    split_df, _ = split_dataset(df, seed=42, ratios=RATIOS)
    assert _split_of(split_df, "img_near_orig") == _split_of(split_df, "img_near_dup")


def test_unverified_excluded_and_counted(synthetic_dataset):
    df = _prepared(synthetic_dataset)
    split_df, stats = split_dataset(df, seed=42, ratios=RATIOS)
    assert "img_unverified" not in set(split_df["image_id"])
    assert stats["excluded_unverified_or_unlabeled"] == 1


def test_public_images_not_in_test(synthetic_dataset):
    df = _prepared(synthetic_dataset)
    split_df, _ = split_dataset(df, seed=42, ratios=RATIOS)
    for image_id in ("img_pub1", "img_pub2", "img_pub3"):
        assert _split_of(split_df, image_id) != "test"


def test_frozen_test_assignment_and_idempotency(synthetic_dataset):
    df = _prepared(synthetic_dataset)
    frozen = ["img_vk3", "img_vk4"]
    split_a, _ = split_dataset(df, seed=42, ratios=RATIOS, frozen_test_ids=frozen)
    for image_id in frozen:
        assert _split_of(split_a, image_id) == "test"
    split_b, _ = split_dataset(df, seed=42, ratios=RATIOS, frozen_test_ids=frozen)
    assert split_a.equals(split_b)


def test_frozen_test_unknown_id_raises(synthetic_dataset):
    df = _prepared(synthetic_dataset)
    with pytest.raises(ValueError):
        split_dataset(df, seed=42, ratios=RATIOS, frozen_test_ids=["nope"])


def test_frozen_checksum_detects_tamper(tmp_path):
    frozen_file = tmp_path / "test_frozen.txt"
    frozen_file.write_text("img_vk3\n", encoding="utf-8")
    verify_or_record_frozen_checksum(frozen_file)
    verify_or_record_frozen_checksum(frozen_file)  # повторный вызов не должен падать
    frozen_file.write_text("img_vk4\n", encoding="utf-8")
    with pytest.raises(FrozenTestChangedError):
        verify_or_record_frozen_checksum(frozen_file)


def test_all_verified_unlabeled_excluded(tmp_path, synthetic_dataset):
    df = _prepared(synthetic_dataset)
    # Снять метку у одного проверенного изображения — оно тоже исключается из split.
    df.loc[df["image_id"] == "img_vk2", "visual_label"] = None
    split_df, stats = split_dataset(df, seed=42, ratios=RATIOS)
    assert "img_vk2" not in set(split_df["image_id"])
    assert stats["excluded_unverified_or_unlabeled"] == 2
