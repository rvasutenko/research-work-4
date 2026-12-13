"""Тесты дедупликации (точная по sha256, близкая по pHash)."""

from __future__ import annotations

from nir.data import (
    assign_dup_groups,
    compute_image_hashes,
    read_images_manifest,
)
from nir.data.dedup import exact_duplicate_count


def _hashed(synthetic_dataset):
    df = read_images_manifest(synthetic_dataset["images"])
    return compute_image_hashes(df, synthetic_dataset["data_root"])


def test_hashes_filled(synthetic_dataset):
    df = _hashed(synthetic_dataset)
    assert df["sha256"].notna().all()
    assert df["phash"].notna().all()
    assert df["width"].eq(64).all()
    assert df["height"].eq(64).all()


def test_exact_duplicates_detected(synthetic_dataset):
    df = _hashed(synthetic_dataset)
    assert exact_duplicate_count(df) == 1
    a = df.loc[df["image_id"] == "img_exact_a", "sha256"].iloc[0]
    b = df.loc[df["image_id"] == "img_exact_b", "sha256"].iloc[0]
    assert a == b


def test_near_duplicates_same_group(synthetic_dataset):
    df = assign_dup_groups(_hashed(synthetic_dataset), hamming_threshold=8)
    g1 = df.loc[df["image_id"] == "img_near_orig", "dup_group_id"].iloc[0]
    g2 = df.loc[df["image_id"] == "img_near_dup", "dup_group_id"].iloc[0]
    assert g1 == g2


def test_near_duplicates_different_sha256(synthetic_dataset):
    df = _hashed(synthetic_dataset)
    a = df.loc[df["image_id"] == "img_near_orig", "sha256"].iloc[0]
    b = df.loc[df["image_id"] == "img_near_dup", "sha256"].iloc[0]
    assert a != b


def test_distinct_images_different_groups(synthetic_dataset):
    df = assign_dup_groups(_hashed(synthetic_dataset), hamming_threshold=8)
    g1 = df.loc[df["image_id"] == "img_vk1_a", "dup_group_id"].iloc[0]
    g2 = df.loc[df["image_id"] == "img_vk2", "dup_group_id"].iloc[0]
    assert g1 != g2
