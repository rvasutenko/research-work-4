"""VK-адаптер: клиент API, разбор ответов, источники публикаций, сбор."""

from nir.vk.client import VkClient
from nir.vk.errors import VkApiError, VkError
from nir.vk.parser import VkImage, VkPost, parse_wall_response
from nir.vk.source import LocalSource, PublicationSource, VKSource

__all__ = [
    "LocalSource",
    "PublicationSource",
    "VKSource",
    "VkApiError",
    "VkClient",
    "VkError",
    "VkImage",
    "VkPost",
    "parse_wall_response",
]
