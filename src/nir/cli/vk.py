"""Подкоманды CLI `nir vk ...` (сбор публикаций из VK)."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import typer
from dotenv import load_dotenv

from nir.data import (
    read_images_manifest,
    read_posts_manifest,
    write_images_manifest,
    write_posts_manifest,
)
from nir.data.schema import merge_unique
from nir.utils.config import load_yaml
from nir.vk import VkClient, VKSource
from nir.vk.collector import build_manifest_rows, download_images, drop_failed_images

vk_app = typer.Typer(name="vk", help="Сбор публикаций из VK.")

_DEFAULT_CONFIG = "configs/vk.yaml"


def _load_token() -> str:
    load_dotenv()
    token = os.environ.get("VK_SERVICE_TOKEN")
    if not token:
        typer.echo("ERROR: не задан VK_SERVICE_TOKEN (см. .env)", err=True)
        raise typer.Exit(code=1)
    return token


def _make_client(config_path: Path, token: str) -> VkClient:
    cfg = load_yaml(config_path)
    rate_limit = cfg.get("rate_limit", {})
    return VkClient(
        token,
        api_version=str(cfg.get("api_version", "5.199")),
        base_url=str(cfg.get("base_url", "https://api.vk.com/method/")),
        requests_per_second=int(rate_limit.get("requests_per_second", 3)),
        retry_count=int(rate_limit.get("retry_count", 5)),
        backoff_base_seconds=float(rate_limit.get("backoff_base_seconds", 0.5)),
    )


@vk_app.command()
def collect(
    owner: str = typer.Option(..., "--owner", help="ID или короткий адрес сообщества/пользователя"),
    count: int = typer.Option(100, "--count", help="Число публикаций (макс. 100 за запрос)"),
    data_root: Path = typer.Option("data", "--data-root"),
    config: Path = typer.Option(_DEFAULT_CONFIG, "--config"),
    images: Path = typer.Option("data/manifests/images.csv", "--images"),
    posts: Path = typer.Option("data/manifests/posts.csv", "--posts"),
    filter_: str = typer.Option("all", "--filter"),
) -> None:
    """Собрать публикации с изображениями и записать их в манифесты И-2."""
    token = _load_token()
    client = _make_client(config, token)
    source = VKSource(client)
    collected = source.fetch_posts(owner, count=count, filter_=filter_)
    with_images = [post for post in collected if post.has_images]
    skipped = len(collected) - len(with_images)

    if with_images:
        downloaded, failed, failed_keys = download_images(with_images, data_root)
        kept = drop_failed_images(with_images, failed_keys)
        post_rows, image_rows = build_manifest_rows(kept)
        new_posts = pd.DataFrame(post_rows)
        new_images = pd.DataFrame(image_rows)
        if posts.exists():
            new_posts = merge_unique(read_posts_manifest(posts), new_posts, "post_id")
        if images.exists():
            new_images = merge_unique(read_images_manifest(images), new_images, "image_id")
        posts.parent.mkdir(parents=True, exist_ok=True)
        images.parent.mkdir(parents=True, exist_ok=True)
        write_posts_manifest(new_posts, posts)
        write_images_manifest(new_images, images)

    typer.echo(
        f"получено постов: {len(collected)}; с изображениями: {len(with_images)}; "
        f"пропущено (нет изображений): {skipped}; не скачано изображений: "
        f"{failed if with_images else 0}"
    )


@vk_app.command()
def fetch_post(
    post_ref: str = typer.Argument(..., help="Идентификатор вида <owner_id>_<post_id>"),
    config: Path = typer.Option(_DEFAULT_CONFIG, "--config"),
) -> None:
    """Показать одну публикацию VK по идентификатору."""
    token = _load_token()
    client = _make_client(config, token)
    post = VKSource(client).fetch_post(post_ref)
    if post is None:
        typer.echo("пост не найден или недоступен", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"пост {post_ref}: изображений {len(post.images)}, текст: {post.text or '(нет)'}")
    for image in post.images:
        typer.echo(f"  - {image.url} ({image.width}x{image.height}, {image.size_type})")
