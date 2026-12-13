"""Веб-инструмент разметки (FastAPI + Jinja2)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from nir.data import (
    read_images_manifest,
    read_posts_manifest,
    write_images_manifest,
    write_posts_manifest,
)
from nir.data.schema import VALID_CONTEXTS, VALID_LABELS
from nir.label.store import apply_labels, read_suggestions

TEMPLATES_DIR = Path(__file__).parent / "templates"


def _plain(row) -> dict:
    """Преобразовать строку pandas в словарь, заменяя NA на None (для шаблонов)."""
    return {str(key): (None if pd.isna(value) else value) for key, value in row.items()}


@dataclass
class LabelingConfig:
    """Пути и параметры инструмента разметки."""

    posts_path: Path
    images_path: Path
    data_root: Path
    suggestions_path: Path
    labeler: str = "user"
    guide_version: str = "0.1"


def create_app(config: LabelingConfig) -> FastAPI:
    """Создать FastAPI-приложение инструмента разметки."""
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    app = FastAPI(title="Разметка НИР")

    def _load() -> tuple:
        return read_posts_manifest(config.posts_path), read_images_manifest(config.images_path)

    @app.get("/")
    def index(request: Request, filter_: str | None = None):
        posts, images = _load()
        verified = posts["label_verified"].eq(True).fillna(False)
        total = len(posts)
        unlabeled = int((~verified).sum())
        ambiguous_posts = posts[posts["ambiguous"].eq(True).fillna(False)]
        class_counts = {
            str(cls): int(images["visual_label"].eq(cls).sum())
            for cls in VALID_LABELS
        }
        if filter_ == "ambiguous":
            listing = [_plain(row) for _, row in ambiguous_posts.iterrows()]
        else:
            listing = [_plain(row) for _, row in posts.head(50).iterrows()]
        next_id = _next_unlabeled(posts)
        return templates.TemplateResponse(
            request,
            "list.html",
            {
                "total": total,
                "unlabeled": unlabeled,
                "ambiguous_count": len(ambiguous_posts),
                "class_counts": class_counts,
                "listing": listing,
                "next_id": next_id,
                "filter_": filter_ or "",
            },
        )

    @app.get("/label/{post_id}")
    def card(request: Request, post_id: str):
        posts, images = _load()
        post = posts[posts["post_id"] == post_id]
        if post.empty:
            raise HTTPException(404, "публикация не найдена")
        post_row = _plain(post.iloc[0])
        post_images = images[images["post_id"] == post_id]
        suggestion = read_suggestions(config.suggestions_path).get(post_id)
        return templates.TemplateResponse(
            request,
            "card.html",
            {
                "post": post_row,
                "images": [_plain(row) for _, row in post_images.iterrows()],
                "classes": list(VALID_LABELS),
                "contexts": list(VALID_CONTEXTS),
                "suggestion": suggestion,
            },
        )

    @app.post("/label/{post_id}")
    async def save(post_id: str, request: Request):
        posts, images = _load()
        form = await request.form()
        visual_labels = {
            key.removeprefix("visual_label_"): str(value)
            for key, value in form.multi_items()
            if key.startswith("visual_label_") and value
        }
        text_label = form.get("text_label") or None
        context_label = form.get("context_label") or None
        ambiguous = form.get("ambiguous") == "on"
        comment = form.get("comment") or None
        posts, images = apply_labels(
            posts,
            images,
            post_id,
            visual_labels=visual_labels,
            text_label=text_label,
            context_label=context_label,
            ambiguous=ambiguous,
            comment=comment,
            labeler=config.labeler,
            guide_version=config.guide_version,
        )
        write_posts_manifest(posts, config.posts_path)
        write_images_manifest(images, config.images_path)
        next_id = _next_unlabeled(posts)
        if next_id:
            return RedirectResponse(f"/label/{next_id}", status_code=303)
        return RedirectResponse("/", status_code=303)

    @app.get("/image/{image_id}")
    def image(image_id: str):
        _, images = _load()
        row = images[images["image_id"] == image_id]
        if row.empty:
            raise HTTPException(404, "изображение не найдено")
        path = config.data_root / str(row.iloc[0]["path"])
        if not path.exists():
            raise HTTPException(404, "файл изображения отсутствует")
        return FileResponse(path)

    @app.get("/next")
    def next_post():
        posts, _ = _load()
        next_id = _next_unlabeled(posts)
        if next_id:
            return RedirectResponse(f"/label/{next_id}", status_code=303)
        return RedirectResponse("/", status_code=303)

    return app


def _next_unlabeled(posts) -> str | None:
    verified = posts["label_verified"].eq(True).fillna(False)
    unlabeled = posts[~verified]
    if unlabeled.empty:
        return None
    return str(unlabeled.iloc[0]["post_id"])
