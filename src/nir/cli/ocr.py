"""Подкоманды CLI `nir ocr ...` (распознавание текста)."""

from __future__ import annotations

from pathlib import Path

import typer

from nir.data import read_images_manifest
from nir.ocr import EasyOcrEngine, OcrCache, run_ocr, write_report
from nir.utils.config import load_yaml

ocr_app = typer.Typer(name="ocr", help="Распознавание текста на изображениях.")

_DEFAULT_CONFIG = "configs/ocr.yaml"


@ocr_app.command("run")
def run(
    images: Path = typer.Option(
        "data/manifests/images.csv", "--images", help="Манифест изображений"
    ),
    data_root: Path = typer.Option("data", "--data-root"),
    config: Path = typer.Option(_DEFAULT_CONFIG, "--config"),
    cache: Path | None = typer.Option(None, "--cache", help="Путь к кэшу (parquet)"),
    limit: int | None = typer.Option(
        None, "--limit", help="Обработать только первые N изображений"
    ),
    out_dir: Path = typer.Option("reports/ocr", "--out"),
) -> None:
    """Прогнать OCR по изображениям с кэшированием по sha256."""
    cfg = load_yaml(config)
    engine = EasyOcrEngine(
        languages=cfg.get("languages", ["ru", "en"]),
        gpu=bool(cfg.get("gpu", False)),
        confidence_threshold=float(cfg.get("confidence_threshold", 0.5)),
    )
    default_cache = "data/processed/ocr_cache.parquet"
    cache_path = cache if cache is not None else Path(str(cfg.get("cache_path", default_cache)))
    ocr_cache = OcrCache(cache_path)
    images_df = read_images_manifest(images)

    stats = run_ocr(
        images_df,
        data_root,
        engine,
        ocr_cache,
        engine_version=engine.version,
        config_version=str(cfg.get("version", 1)),
        limit=limit,
    )
    report_path = write_report(stats, out_dir)
    typer.echo(
        f"всего: {stats.total}; из кэша: {stats.cache_hits}; обработано OCR: {stats.ocr_runs}; "
        f"ошибок: {stats.errors}; с текстом: {stats.with_text}"
    )
    typer.echo(f"отчёт: {report_path}")
