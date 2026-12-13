"""Источники публикаций: общий интерфейс и реализации (VK, локальная заготовка)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from nir.vk.client import VkClient
from nir.vk.parser import VkPost, parse_wall_response


class PublicationSource(ABC):
    """Общий интерфейс источника публикаций (локальный и VK-режим)."""

    @abstractmethod
    def fetch_posts(self, *args, **kwargs) -> list[VkPost]:
        """Получить список публикаций."""

    @abstractmethod
    def fetch_post(self, post_ref: str) -> VkPost | None:
        """Получить одну публикацию по идентификатору ``<owner_id>_<post_id>``."""


class VKSource(PublicationSource):
    """Источник публикаций из VK через :class:`VkClient`."""

    def __init__(self, client: VkClient) -> None:
        self.client = client

    def fetch_posts(
        self, owner_id: str | int, count: int = 100, filter_: str = "all"
    ) -> list[VkPost]:
        posts: list[VkPost] = []
        offset = 0
        while len(posts) < count:
            batch = min(100, count - len(posts))
            response = self.client.wall_get(owner_id, count=batch, offset=offset, filter_=filter_)
            items = parse_wall_response(response)
            if not items:
                break
            posts.extend(items)
            offset += len(items)
        return posts[:count]

    def fetch_post(self, post_ref: str) -> VkPost | None:
        response = self.client.wall_get_by_id([post_ref])
        posts = parse_wall_response(response)
        return posts[0] if posts else None


class LocalSource(PublicationSource):
    """Заготовка локального источника (реализуется в И-10)."""

    def fetch_posts(self, *args, **kwargs) -> list[VkPost]:
        raise NotImplementedError("LocalSource будет реализован в И-10")

    def fetch_post(self, post_ref: str) -> VkPost | None:
        raise NotImplementedError("LocalSource будет реализован в И-10")
