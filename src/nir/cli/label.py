"""Подкоманды CLI `nir label ...` (инструмент разметки)."""

from __future__ import annotations

from pathlib import Path

import typer
import uvicorn

from nir.data import read_posts_manifest
from nir.label.api import LabelingConfig, create_app
from nir.label.store import export_batch as _export_batch
from nir.label.store import import_suggestions as _import_suggestions

label_app = typer.Typer(name="label", help="Инструмент разметки.")


@label_app.command()
def serve(
    posts: Path = typer.Option("data/manifests/posts.csv", "--posts"),
    images: Path = typer.Option("data/manifests/images.csv", "--images"),
    suggestions: Path = typer.Option("data/manifests/suggestions.csv", "--suggestions"),
    data_root: Path = typer.Option("data", "--data-root"),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
    labeler: str = typer.Option("user", "--labeler"),
    guide_version: str = typer.Option("0.1", "--guide-version"),
) -> None:
    """Запустить веб-инструмент разметки."""
    config = LabelingConfig(
        posts_path=posts,
        images_path=images,
        data_root=data_root,
        suggestions_path=suggestions,
        labeler=labeler,
        guide_version=guide_version,
    )
    uvicorn.run(create_app(config), host=host, port=port)


@label_app.command("export-batch")
def export_batch_cmd(
    posts: Path = typer.Option(..., "--posts", help="Манифест публикаций (CSV)"),
    out: Path = typer.Option(..., "--out", help="Выходной JSONL"),
    limit: int | None = typer.Option(None, "--limit", help="Ограничить число публикаций"),
    offset: int = typer.Option(0, "--offset", help="Пропустить первые N неразмеченных"),
) -> None:
    """Выгрузить неразмеченные тексты публикаций в JSONL для предразметки."""
    posts_df = read_posts_manifest(posts)
    count = _export_batch(posts_df, out, limit, offset)
    typer.echo(f"выгружено публикаций: {count} -> {out}")


@label_app.command("import-suggestions")
def import_suggestions_cmd(
    batch: Path = typer.Option(..., "--batch", help="JSONL с предложениями"),
    out: Path = typer.Option(..., "--out", help="Куда сохранить предложения (CSV)"),
) -> None:
    """Импортировать предложения предразметки; недопустимые значения отклоняются."""
    accepted, errors = _import_suggestions(batch, out)
    for error in errors:
        typer.echo(f"ERROR: {error}", err=True)
    typer.echo(f"принято предложений: {accepted}; отклонено: {len(errors)}")
    if errors:
        raise typer.Exit(code=1)
