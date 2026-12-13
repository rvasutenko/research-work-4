"""Общие утилиты: логирование, выбор устройства, фиксация seed."""

from nir.utils.device import resolve_device
from nir.utils.logging import get_logger, setup_logging
from nir.utils.seed import set_seed

__all__ = ["get_logger", "resolve_device", "set_seed", "setup_logging"]
