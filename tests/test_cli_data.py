"""Smoke-тесты CLI `nir data ...`."""

from __future__ import annotations

from typer.testing import CliRunner

from nir.cli.main import app

runner = CliRunner()


def test_validate_cli(synthetic_dataset):
    result = runner.invoke(
        app,
        [
            "data",
            "validate",
            "--images",
            str(synthetic_dataset["images"]),
            "--data-root",
            str(synthetic_dataset["data_root"]),
        ],
    )
    assert result.exit_code == 0, result.stderr


def test_dedup_cli(synthetic_dataset, tmp_path):
    report = tmp_path / "dedup_report.md"
    result = runner.invoke(
        app,
        [
            "data",
            "dedup",
            "--images",
            str(synthetic_dataset["images"]),
            "--data-root",
            str(synthetic_dataset["data_root"]),
            "--report",
            str(report),
        ],
    )
    assert result.exit_code == 0, result.stderr
    assert "удалено точных дубликатов: 1" in result.stdout
    assert report.exists()


def test_split_cli(synthetic_dataset, tmp_path):
    out = tmp_path / "splits"
    result = runner.invoke(
        app,
        [
            "data",
            "split",
            "--images",
            str(synthetic_dataset["images"]),
            "--out",
            str(out),
            "--seed",
            "42",
        ],
    )
    assert result.exit_code == 0, result.stderr
    assert (out / "split.csv").exists()
    assert (out / "meta.json").exists()


def test_report_cli(synthetic_dataset, tmp_path):
    out = tmp_path / "splits"
    runner.invoke(
        app,
        [
            "data",
            "split",
            "--images",
            str(synthetic_dataset["images"]),
            "--out",
            str(out),
            "--seed",
            "42",
        ],
    )
    reports = tmp_path / "reports"
    result = runner.invoke(
        app,
        ["data", "report", "--split", str(out / "split.csv"), "--out", str(reports)],
    )
    assert result.exit_code == 0, result.stderr
    assert (reports / "class_distribution.md").exists()
    assert (reports / "class_distribution.png").exists()
