"""Базовый импортер публичных датасетов и общие помощники."""

from __future__ import annotations

import hashlib
import shutil
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nir.data.schema import VALID_LABELS

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


class Importer(ABC):
    """Интерфейс импортера публичного датасета изображений."""

    @abstractmethod
    def import_source(self, source_id: str, cfg: dict, data_root: Path) -> pd.DataFrame:
        """Импортировать источник; вернуть строки images-манифеста."""


def validate_source_config(cfg: dict) -> list[str]:
    """Проверить конфигурацию источника; вернуть список ошибок."""
    errors: list[str] = []
    if not cfg.get("layout"):
        errors.append("отсутствует layout")
    if not cfg.get("path"):
        errors.append("отсутствует path")
    for source_label, target in cfg.get("mapping", {}).items():
        if target not in VALID_LABELS:
            errors.append(f"mapping[{source_label}] = {target!r} не является K0–K3")
    return errors


def map_label(source_label: object, mapping: dict[str, str]) -> str | None:
    """Отобразить исходную метку на K0–K3; None, если метки нет в маппинге или она недопустима."""
    label = mapping.get(str(source_label))
    return label if label in VALID_LABELS else None


def make_image_id(source: str, key: str) -> str:
    """Детерминированный идентификатор изображения по ключу источника."""
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
    return f"{source}_{digest}"


def copy_image(src: Path, data_root: Path, source: str, image_id: str) -> str:
    """Скопировать изображение в data/raw/<source>/<image_id>.<ext>; вернуть относительный путь."""
    ext = src.suffix.lower() or ".img"
    dest = Path(data_root) / "raw" / source / f"{image_id}{ext}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        shutil.copy2(src, dest)
    return str(dest.relative_to(data_root))


def rows_to_frame(records: list[dict], source: str, labeler: str) -> pd.DataFrame:
    """Собрать DataFrame images-манифеста из записей импортера.

    Метки публичного датасета помечаются ``label_verified=False`` (не проверены
    автором вручную) и ``source_verified=True`` (доверие ground-truth источника),
    ``labeler=source:<name>``.
    """
    now = datetime.now(UTC).isoformat()
    rows = [
        {
            "image_id": record["image_id"],
            "post_id": None,
            "source": source,
            "source_ref": record["source_ref"],
            "path": record["path"],
            "visual_label": record["visual_label"],
            "label_verified": False,
            "source_verified": True,
            "ambiguous": False,
            "labeler": labeler,
            "guide_version": None,
            "group_id": record.get("group_id"),
            "collected_at": now,
        }
        for record in records
    ]
    return pd.DataFrame(rows)
