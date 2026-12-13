"""Минимальная загрузка YAML-конфигов (полноценная конфиг-система отложена)."""

from pathlib import Path

import yaml


def load_yaml(path: str | Path) -> dict:
    """Прочитать YAML-файл в словарь; пустой файл — пустой словарь."""
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data or {}
