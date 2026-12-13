"""Загрузка и проверка изображений: sha256, pHash, размеры, конвертация в RGB."""

from __future__ import annotations

import hashlib
from pathlib import Path

import imagehash
from PIL import Image


def load_image(path: str | Path) -> Image.Image:
    """Открыть и проверить изображение, вернуть RGB-копию.

    Вызывает ошибку при повреждённом или нечитаемом файле.
    """
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        rgb.load()
        return rgb


def image_format(path: str | Path) -> str | None:
    """Формат изображения (по исходному файлу, до конвертации в RGB)."""
    with Image.open(path) as image:
        return image.format


def compute_sha256(path: str | Path) -> str:
    """SHA-256 содержимого файла."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_phash(
    image: Image.Image, hash_size: int = 8, highfreq_factor: int = 4
) -> str:
    """Перцептивный хеш pHash (imagehash.phash) как 16-символьная hex-строка (64 бита)."""
    value = imagehash.phash(image, hash_size=hash_size, highfreq_factor=highfreq_factor)
    packed = 0
    for bit in value.hash.flatten():
        packed = (packed << 1) | (1 if bit else 0)
    return f"{packed:016x}"


def image_info(
    path: str | Path, hash_size: int = 8, highfreq_factor: int = 4
) -> dict[str, object]:
    """Вернуть ширину, высоту, sha256 и phash изображения."""
    image = load_image(path)
    return {
        "width": image.width,
        "height": image.height,
        "sha256": compute_sha256(path),
        "phash": compute_phash(image, hash_size, highfreq_factor),
    }
