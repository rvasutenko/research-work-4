"""Подкоманды CLI `nir kaggle ...` (упаковка датасета для Kaggle)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import typer

from nir.data import read_images_manifest, read_posts_manifest
from nir.data.kaggle import pack_dataset

kaggle_app = typer.Typer(name="kaggle", help="Упаковка датасета для Kaggle.")


@kaggle_app.command()
def pack_dataset_cmd(
    images: Path = typer.Option(..., "--images", help="Манифест изображений (CSV)"),
    data_root: Path = typer.Option("data", "--data-root"),
    out: Path = typer.Option(..., "--out", help="Выходной архив .tar.gz"),
    posts: Path | None = typer.Option(None, "--posts", help="Манифест публикаций (CSV)"),
    split: Path | None = typer.Option(None, "--split", help="split.csv"),
    title: str = typer.Option(..., "--title", help="Название датасета"),
    description: str = typer.Option("", "--description"),
    private: bool = typer.Option(True, "--private/--public"),
) -> None:
    """Упаковать изображения и манифесты в архив + dataset-metadata.json."""
    images_df = read_images_manifest(images)
    posts_df = read_posts_manifest(posts) if posts else None
    split_df = pd.read_csv(split) if split else None
    metadata = {
        "title": title,
        "licenses": [{"name": "CC0-1.0"}],
        "isPrivate": private,
        "keywords": [],
        "description": description,
    }
    archive, meta_path = pack_dataset(
        images_df, data_root, out, posts_df=posts_df, split_df=split_df, metadata=metadata
    )
    typer.echo(f"архив: {archive}\nметаданные: {meta_path}")
