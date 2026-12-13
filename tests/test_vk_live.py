"""Живой smoke-тест VK API (запускается вручную, требует токен).

Запуск: VK_SERVICE_TOKEN=... VK_LIVE_OWNER=-<id> uv run pytest -m vk_live
"""

import os

import pytest

from nir.vk import VkClient

pytestmark = pytest.mark.vk_live


def test_vk_live_wall_get_smoke():
    token = os.environ.get("VK_SERVICE_TOKEN")
    owner = os.environ.get("VK_LIVE_OWNER")
    if not token or not owner:
        pytest.skip("нужны переменные окружения VK_SERVICE_TOKEN и VK_LIVE_OWNER")

    client = VkClient(token)
    response = client.wall_get(owner, count=5)
    assert "items" in response
