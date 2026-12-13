"""Импортер датасета с раскладкой «подкаталоги по классам»."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from nir.data.importers.base import (
    IMAGE_EXTENSIONS,
    Importer,
    copy_image,
    make_image_id,
    rows_to_frame,
)
from nir.data.schema import VALID_LABELS


class DirectoryImporter(Importer):
    """Импортирует изображения из подкаталогов, названных по исходным классам."""

    def import_source(self, source_id: str, cfg: dict, data_root: Path) -> pd.DataFrame:
        source_dir = Path(cfg["path"])
        if not source_dir.is_absolute():
            source_dir = data_root / source_dir
        mapping = cfg.get("mapping", {})
        limit = cfg.get("limit_per_class")
        labeler = cfg.get("labeler", f"source:{source_id}")

        records: list[dict] = []
        for source_label, target in mapping.items():
            if target not in VALID_LABELS:
                continue
            class_dir = source_dir / source_label
            if not class_dir.is_dir():
                continue
            files = sorted(
                path
                for path in class_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            if limit is not None:
                files = files[: int(limit)]
            for file in files:
                relative = str(file.relative_to(source_dir))
                image_id = make_image_id(source_id, relative)
                path = copy_image(file, data_root, source_id, image_id)
                records.append(
                    {
                        "image_id": image_id,
                        "source_ref": relative,
                        "path": path,
                        "visual_label": target,
                    }
                )
        return rows_to_frame(records, source_id, labeler)
