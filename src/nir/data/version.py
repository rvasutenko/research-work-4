"""Хеширование манифестов для версионирования датасета."""

from __future__ import annotations

import hashlib

import pandas as pd


def sha256_bytes(data: bytes) -> str:
    """SHA-256 произвольных байт."""
    return hashlib.sha256(data).hexdigest()


def manifest_sha256(df: pd.DataFrame, sort_by: str) -> str:
    """Канонический хеш манифеста: отсортированные колонки и строки → CSV → SHA-256."""
    columns = sorted(df.columns)
    canonical = df[columns].sort_values(by=sort_by).to_csv(index=False)
    return sha256_bytes(canonical.encode("utf-8"))
