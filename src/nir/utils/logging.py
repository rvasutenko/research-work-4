"""Настройка логирования (без записи токенов и персональных данных)."""

import logging
import sys

DEFAULT_FORMAT = "%(asctime)s %(levelname)-8s %(name)s %(message)s"


def setup_logging(level: int | str = logging.INFO) -> None:
    """Настроить корневой логгер с единым форматом и выводом в stderr."""
    logging.basicConfig(level=level, format=DEFAULT_FORMAT, stream=sys.stderr)


def get_logger(name: str) -> logging.Logger:
    """Вернуть логгер с указанным именем."""
    return logging.getLogger(name)
