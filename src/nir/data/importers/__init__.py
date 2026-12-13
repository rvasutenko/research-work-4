"""Импортеры публичных датасетов изображений."""

from nir.data.importers.base import Importer, validate_source_config
from nir.data.importers.csv import CsvImporter
from nir.data.importers.directory import DirectoryImporter


def get_importer(layout: str) -> Importer:
    """Вернуть импортер по типу раскладки источника."""
    if layout == "directory":
        return DirectoryImporter()
    if layout == "csv":
        return CsvImporter()
    raise ValueError(f"неизвестный layout: {layout!r}")


__all__ = [
    "CsvImporter",
    "DirectoryImporter",
    "Importer",
    "get_importer",
    "validate_source_config",
]
