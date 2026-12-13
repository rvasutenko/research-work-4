"""Тесты клиента VK API (инъектируемый HTTP, без сети)."""

import pytest

from nir.vk import VkApiError, VkClient


def _make_client(responses: list[dict], retry_count: int = 2):
    calls = {"n": 0}

    def http_get(url, params):
        calls["n"] += 1
        index = min(calls["n"] - 1, len(responses) - 1)
        return responses[index]

    client = VkClient(
        "token",
        requests_per_second=0,
        retry_count=retry_count,
        http_get=http_get,
        sleep=lambda _: None,
    )
    return client, calls


def test_wall_get_ok(vk_wall_get_ok):
    client, _ = _make_client([vk_wall_get_ok])
    response = client.wall_get(-123)
    assert response["count"] == 3


def test_rate_limit_retries_then_ok(vk_rate_limit, vk_wall_get_ok):
    client, calls = _make_client([vk_rate_limit, vk_wall_get_ok])
    response = client.wall_get(-123)
    assert response["count"] == 3
    assert calls["n"] == 2


def test_rate_limit_exhausted(vk_rate_limit):
    client, calls = _make_client([vk_rate_limit], retry_count=2)
    with pytest.raises(VkApiError) as exc:
        client.wall_get(-123)
    assert exc.value.code == 6
    assert calls["n"] == 3  # исходный запрос + 2 повтора


def test_denied_raises_without_retry(vk_denied):
    client, calls = _make_client([vk_denied], retry_count=2)
    with pytest.raises(VkApiError) as exc:
        client.wall_get(-123)
    assert exc.value.code == 15
    assert calls["n"] == 1
