"""Тесты отчёта о распределении классов."""

from __future__ import annotations

import pandas as pd

from nir.data.report import build_class_distribution, table_to_markdown, write_report


def _split_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": ["a", "b", "c"],
            "split": ["train", "test", "train"],
            "visual_label": ["K0", "K1", "K0"],
            "post_id": ["p1", "p2", "p3"],
        }
    )


def test_build_class_distribution():
    table = build_class_distribution(_split_df())
    assert table.loc["train", "K0"] == 2
    assert table.loc["test", "K1"] == 1
    assert table.loc["test", "K0"] == 0
    assert list(table.columns) == ["K0", "K1", "K2", "K3"]
    assert list(table.index) == ["train", "val", "test"]


def test_table_to_markdown_contains_headers():
    md = table_to_markdown(build_class_distribution(_split_df()))
    assert "| split | K0 |" in md
    assert "| train |" in md


def test_write_report_files(tmp_path):
    table = build_class_distribution(_split_df())
    md_path, png_path = write_report(table, tmp_path)
    assert md_path.exists()
    assert png_path.exists()
    assert png_path.stat().st_size > 0
