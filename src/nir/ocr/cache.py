"""Кэш результатов OCR по sha256 (parquet), с версией движка и конфига."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from nir.ocr.engine import OcrResult
from nir.schemas.models import OcrItem

COLUMNS = ["sha256", "engine_version", "config_version", "ocr_text", "ocr_items", "error"]


class OcrCache:
    """Кэш OCR-результатов: ``sha256 + версии -> (text, items, error)``."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._df = self._load()

    def _load(self) -> pd.DataFrame:
        if self.path.exists():
            return pd.read_parquet(self.path)
        return pd.DataFrame(columns=COLUMNS)

    def get(self, sha256: str, engine_version: str, config_version: str) -> OcrResult | None:
        mask = (
            (self._df["sha256"] == sha256)
            & (self._df["engine_version"] == engine_version)
            & (self._df["config_version"] == config_version)
        )
        match = self._df[mask]
        if match.empty:
            return None
        row = match.iloc[0]
        items = (
            [OcrItem(**item) for item in json.loads(row["ocr_items"])]
            if row["ocr_items"]
            else []
        )
        return OcrResult(text=row["ocr_text"] or "", items=items, error=row["error"] or None)

    def put(self, sha256: str, engine_version: str, config_version: str, result: OcrResult) -> None:
        self._df = self._df[self._df["sha256"] != sha256]
        self._df = pd.concat(
            [
                self._df,
                pd.DataFrame(
                    [
                        {
                            "sha256": sha256,
                            "engine_version": engine_version,
                            "config_version": config_version,
                            "ocr_text": result.text,
                            "ocr_items": json.dumps([item.model_dump() for item in result.items]),
                            "error": result.error,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._df.to_parquet(self.path, index=False)

    def __len__(self) -> int:
        return len(self._df)
