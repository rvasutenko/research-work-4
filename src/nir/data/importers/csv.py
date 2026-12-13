"""Импортер датасета из CSV (колонки: путь/метка, опционально группа)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from nir.data.importers.base import Importer, copy_image, make_image_id, map_label, rows_to_frame


class CsvImporter(Importer):
    """Импортирует изображения по CSV со столбцами пути и исходной метки."""

    def import_source(self, source_id: str, cfg: dict, data_root: Path) -> pd.DataFrame:
        csv_path = Path(cfg["path"])
        if not csv_path.is_absolute():
            csv_path = data_root / csv_path
        df = pd.read_csv(csv_path)

        image_column = cfg.get("image_column", "path")
        label_column = cfg.get("label_column", "label")
        group_column = cfg.get("group_column")
        mapping = cfg.get("mapping", {})
        limit = cfg.get("limit_per_class")
        labeler = cfg.get("labeler", f"source:{source_id}")

        base_dir = Path(cfg["base_dir"]) if cfg.get("base_dir") else csv_path.parent
        if not base_dir.is_absolute():
            base_dir = data_root / base_dir

        records: list[dict] = []
        per_class: dict[str, int] = {}
        for _, row in df.iterrows():
            target = map_label(row[label_column], mapping)
            if target is None:
                continue
            if limit is not None:
                if per_class.get(target, 0) >= int(limit):
                    continue
                per_class[target] = per_class.get(target, 0) + 1

            image_path = Path(str(row[image_column]))
            if not image_path.is_absolute():
                image_path = base_dir / image_path
            if not image_path.exists():
                continue

            key = str(image_path)
            image_id = make_image_id(source_id, key)
            path = copy_image(image_path, data_root, source_id, image_id)
            record = {
                "image_id": image_id,
                "source_ref": key,
                "path": path,
                "visual_label": target,
            }
            if group_column:
                record["group_id"] = str(row[group_column])
            records.append(record)

        return rows_to_frame(records, source_id, labeler)
