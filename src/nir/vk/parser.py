"""Разбор ответа wall.get в публикации и изображения."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VkImage:
    """Изображение публикации VK (выбранный наибольший размер)."""

    owner_id: int
    photo_id: int
    url: str
    width: int
    height: int
    size_type: str


@dataclass(frozen=True)
class VkPost:
    """Публикация VK: метаданные и список изображений."""

    post_id: int
    owner_id: int
    date: int
    text: str | None
    images: tuple[VkImage, ...]

    @property
    def has_images(self) -> bool:
        return bool(self.images)


def parse_wall_response(response: dict) -> list[VkPost]:
    """Разобрать ``response`` из wall.get в список публикаций (без отбрасывания пустых)."""
    return [_parse_post(item) for item in response.get("items", [])]


def _parse_post(item: dict) -> VkPost:
    return VkPost(
        post_id=int(item.get("id", 0)),
        owner_id=int(item.get("owner_id", 0)),
        date=int(item.get("date", 0)),
        text=item.get("text") or None,
        images=tuple(_collect_images(item)),
    )


def _collect_images(item: dict) -> list[VkImage]:
    """Собрать изображения поста.

    Правило обработки репостов (задокументировано): изображения берутся из
    собственных ``attachments``; если у поста-репоста нет собственных изображений,
    берутся изображения из первого элемента ``copy_history`` (оригинал). Более
    глубокие уровни ``copy_history`` не разворачиваются.
    """
    images = _photos_from_attachments(item.get("attachments", []))
    if not images and item.get("copy_history"):
        images = _photos_from_attachments(item["copy_history"][0].get("attachments", []))
    return images


def _photos_from_attachments(attachments: list[dict]) -> list[VkImage]:
    result: list[VkImage] = []
    for attachment in attachments or []:
        if attachment.get("type") != "photo" or "photo" not in attachment:
            continue
        photo = attachment["photo"]
        size = _largest_size(photo.get("sizes", []))
        if size is None:
            continue
        result.append(
            VkImage(
                owner_id=int(photo.get("owner_id", 0)),
                photo_id=int(photo.get("id", 0)),
                url=size.get("url", ""),
                width=int(size.get("width", 0)),
                height=int(size.get("height", 0)),
                size_type=size.get("type", ""),
            )
        )
    return result


def _largest_size(sizes: list[dict], max_size: int = 1280) -> dict | None:
    """Выбрать наибольший доступный размер, не превышающий ``max_size``.

    2560px («w») избыточен для OCR и визуальной модели (вход 224px), поэтому
    ограничиваем выбор ~1280px.
    """
    if not sizes:
        return None
    candidates = [
        size
        for size in sizes
        if size.get("width", 0) <= max_size and size.get("height", 0) <= max_size
    ]
    pool = candidates or sizes
    return max(pool, key=lambda size: size.get("width", 0) * size.get("height", 0))
