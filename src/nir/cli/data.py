"""Подкоманды CLI `nir data ...` (валидация, дедупликация, разбиение, отчёт)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import typer

from nir.data import (
    assign_dup_groups,
    compute_image_hashes,
    near_duplicate_clusters,
    read_images_manifest,
    read_posts_manifest,
    split_dataset,
    validate_cross_links,
    validate_image_files,
    validate_images_manifest,
    validate_posts_manifest,
    write_images_manifest,
)
from nir.data.dedup import exact_duplicate_count
from nir.data.importers import get_importer, validate_source_config
from nir.data.report import build_class_distribution, write_report
from nir.data.resize import rekey_cache, resize_images
from nir.data.sample import sample_by_class
from nir.data.schema import merge_unique
from nir.data.split import (
    FrozenTestChangedError,
    build_meta,
    read_frozen_test,
    verify_or_record_frozen_checksum,
    write_split_output,
)
from nir.data.version import manifest_sha256
from nir.utils.config import load_yaml

data_app = typer.Typer(
    name="data",
    help="Работа с датасетом: валидация, дедупликация, разбиение, отчёт.",
)

_DEFAULT_CONFIG = "configs/data.yaml"


@data_app.command()
def validate(
    images: Path = typer.Option(..., "--images", help="Манифест изображений (CSV)"),
    posts: Path | None = typer.Option(None, "--posts", help="Манифест публикаций (CSV)"),
    data_root: Path = typer.Option("data", "--data-root", help="Корень данных"),
    config: Path = typer.Option(_DEFAULT_CONFIG, "--config"),
    check_files: bool = typer.Option(True, "--check-files/--no-check-files"),
) -> None:
    """Проверить манифесты и (опционально) файлы изображений."""
    cfg = load_yaml(config)
    images_df = read_images_manifest(images)
    errors = validate_images_manifest(images_df)
    if posts is not None:
        posts_df = read_posts_manifest(posts)
        errors += validate_posts_manifest(posts_df)
        errors += validate_cross_links(images_df, posts_df)
    if check_files:
        image_cfg = cfg.get("image", {})
        errors += validate_image_files(
            images_df,
            data_root,
            min_width=int(image_cfg.get("min_width", 16)),
            min_height=int(image_cfg.get("min_height", 16)),
            allowed_formats=tuple(image_cfg.get("allowed_formats", ["JPEG", "PNG", "WEBP"])),
        )
    if errors:
        for error in errors:
            typer.echo(f"ERROR: {error}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"OK: манифест изображений валиден ({len(images_df)} записей)")


@data_app.command()
def dedup(
    images: Path = typer.Option(..., "--images", help="Манифест изображений (CSV)"),
    data_root: Path = typer.Option("data", "--data-root"),
    config: Path = typer.Option(_DEFAULT_CONFIG, "--config"),
    threshold: int | None = typer.Option(None, "--threshold", help="Порог Хэмминга для pHash"),
    report: Path = typer.Option("reports/data/dedup_report.md", "--report"),
) -> None:
    """Вычислить sha256/pHash, удалить точные дубликаты, присвоить группы близких."""
    cfg = load_yaml(config)
    phash_cfg = cfg.get("phash", {})
    hash_size = int(phash_cfg.get("hash_size", 8))
    highfreq_factor = int(phash_cfg.get("highfreq_factor", 4))
    threshold = threshold if threshold is not None else int(phash_cfg.get("hamming_threshold", 8))

    df = read_images_manifest(images)
    df = compute_image_hashes(df, data_root, hash_size, highfreq_factor)
    exact = exact_duplicate_count(df)
    df = df.drop_duplicates(subset="sha256", keep="first").reset_index(drop=True)
    df = assign_dup_groups(df, threshold)
    write_images_manifest(df, images)

    clusters = near_duplicate_clusters(df)
    report.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "## Отчёт о дубликатах\n",
        f"- точных дубликатов удалено: {exact}",
        f"- кластеров близких дубликатов: {len(clusters)}",
    ]
    for cluster in clusters:
        lines.append(f"  - {', '.join(cluster)}")
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    typer.echo(
        f"удалено точных дубликатов: {exact}; "
        f"кластеров близких дубликатов: {len(clusters)}; осталось записей: {len(df)}"
    )


@data_app.command()
def split(
    images: Path = typer.Option(..., "--images", help="Манифест изображений (CSV)"),
    out_dir: Path = typer.Option(..., "--out", help="Каталог для split.csv и meta.json"),
    posts: Path | None = typer.Option(None, "--posts", help="Манифест публикаций (CSV)"),
    config: Path = typer.Option(_DEFAULT_CONFIG, "--config"),
    seed: int | None = typer.Option(None, "--seed"),
    frozen: Path | None = typer.Option(None, "--frozen", help="Файл замороженного теста"),
) -> None:
    """Разбить проверенные размеченные изображения на train/val/test."""
    cfg = load_yaml(config)
    split_cfg = cfg.get("split", {})
    seed = seed if seed is not None else int(cfg.get("seed", 42))
    ratios = split_cfg.get("ratios", {"train": 0.7, "val": 0.15, "test": 0.15})
    dataset_version = str(cfg.get("dataset_version", "v1"))

    images_df = read_images_manifest(images)
    images_hash = manifest_sha256(images_df, "image_id")
    posts_hash = None
    if posts is not None:
        posts_hash = manifest_sha256(read_posts_manifest(posts), "post_id")

    frozen_ids = None
    frozen_sha = None
    frozen_file = frozen if frozen is not None else Path(
        split_cfg.get("frozen_test_file", "data/splits/test_frozen.txt")
    )
    if frozen_file.exists():
        try:
            frozen_sha = verify_or_record_frozen_checksum(frozen_file)
        except FrozenTestChangedError as exc:
            typer.echo(f"ERROR: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        frozen_ids = read_frozen_test(frozen_file)

    split_df, stats = split_dataset(
        images_df, seed=seed, ratios=ratios, frozen_test_ids=frozen_ids
    )
    meta = build_meta(
        dataset_version=dataset_version,
        images_sha256=images_hash,
        posts_sha256=posts_hash,
        seed=seed,
        ratios=ratios,
        frozen_test_sha256=frozen_sha,
        stats=stats,
    )
    write_split_output(split_df, meta, out_dir)
    typer.echo(
        f"split записан в {out_dir}: {stats['counts']}; "
        f"исключено (label_verified=false или без метки): "
        f"{stats['excluded_unverified_or_unlabeled']}"
    )


@data_app.command()
def report(
    split: Path = typer.Option(..., "--split", help="split.csv из `nir data split`"),
    out_dir: Path = typer.Option("reports/data", "--out"),
) -> None:
    """Сформировать отчёт о распределении классов по выборкам (markdown + PNG)."""
    split_df = pd.read_csv(split)
    table = build_class_distribution(split_df)
    md_path, png_path = write_report(table, out_dir)
    typer.echo(f"отчёт: {md_path}\nграфик: {png_path}")


@data_app.command("import")
def import_source(
    source: str = typer.Option(..., "--source", help="ID источника из configs/sources.yaml"),
    config: Path = typer.Option("configs/sources.yaml", "--config"),
    data_root: Path = typer.Option("data", "--data-root"),
    images: Path = typer.Option("data/manifests/images.csv", "--images"),
) -> None:
    """Импортировать публичный датасет в манифест изображений (маппинг из конфига)."""
    cfg = load_yaml(config)
    sources = cfg.get("sources", {})
    if source not in sources:
        typer.echo(f"ERROR: источник {source!r} не найден в {config}", err=True)
        raise typer.Exit(code=1)
    source_cfg = sources[source]
    errors = validate_source_config(source_cfg)
    if errors:
        for error in errors:
            typer.echo(f"ERROR: {source}: {error}", err=True)
        raise typer.Exit(code=1)
    new_df = get_importer(source_cfg["layout"]).import_source(source, source_cfg, data_root)
    if images.exists():
        new_df = merge_unique(read_images_manifest(images), new_df, "image_id")
    write_images_manifest(new_df, images)
    typer.echo(f"импортировано изображений: {len(new_df)}")


@data_app.command("sample-check")
def sample_check(
    images: Path = typer.Option(..., "--images", help="Манифест изображений (CSV)"),
    n: int = typer.Option(5, "--n", help="Число изображений на класс"),
    seed: int = typer.Option(42, "--seed"),
    out: Path = typer.Option(..., "--out", help="Выходной CSV"),
) -> None:
    """Отобрать N изображений каждого класса для ручной проверки маппинга."""
    images_df = read_images_manifest(images)
    sample = sample_by_class(images_df, n, seed)
    sample.to_csv(out, index=False)
    typer.echo(f"отобрано изображений: {len(sample)} -> {out}")


@data_app.command("resize")
def resize_cmd(
    images: Path = typer.Option(..., "--images", help="Манифест изображений (CSV)"),
    data_root: Path = typer.Option("data", "--data-root"),
    max_size: int = typer.Option(1280, "--max-size", help="Максимальный размер стороны"),
    cache: Path | None = typer.Option(None, "--cache", help="OCR-кэш для перепривязки (parquet)"),
) -> None:
    """Пережать изображения до max_size и перепривязать OCR-кэш по sha256."""
    images_df = read_images_manifest(images)
    images_df, old_to_new = resize_images(images_df, data_root, max_size)
    write_images_manifest(images_df, images)
    if cache is not None and cache.exists() and old_to_new:
        cache_df = pd.read_parquet(cache)
        cache_df = rekey_cache(cache_df, old_to_new)
        cache_df.to_parquet(cache, index=False)
    typer.echo(f"пережато изображений: {len(old_to_new)}")
