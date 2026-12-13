"""Клиент VK API: wall.get / wall.getById с пагинацией, retry и обработкой ошибок."""

from __future__ import annotations

import time
from collections.abc import Callable

import requests

from nir.vk.errors import VkApiError

# (url, params) -> JSON-словарь ответа VK API.
HttpGet = Callable[[str, dict], dict]


class VkClient:
    """Тонкий клиент VK API с повторными попытками при частотных ограничениях."""

    def __init__(
        self,
        token: str,
        *,
        api_version: str = "5.199",
        base_url: str = "https://api.vk.com/method/",
        requests_per_second: int = 3,
        retry_count: int = 5,
        backoff_base_seconds: float = 0.5,
        http_get: HttpGet | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.token = token
        self.api_version = api_version
        self.base_url = base_url
        self.retry_count = retry_count
        self.backoff_base_seconds = backoff_base_seconds
        self._http_get = http_get or _default_http_get
        self._sleep = sleep
        self._min_interval = 1.0 / requests_per_second if requests_per_second > 0 else 0.0
        self._last_request = 0.0

    def wall_get(
        self, owner_id: str | int, *, count: int = 100, offset: int = 0, filter_: str = "all"
    ) -> dict:
        """Получить записи стены: ``wall.get``. Возвращает ``response`` (без ``error``)."""
        params = {
            "owner_id": owner_id,
            "count": count,
            "offset": offset,
            "filter": filter_,
            "extended": 0,
            "v": self.api_version,
            "access_token": self.token,
        }
        return self._call("wall.get", params)["response"]

    def wall_get_by_id(self, post_refs: list[str]) -> dict:
        """Получить записи по идентификаторам ``<owner_id>_<post_id>``: ``wall.getById``."""
        params = {
            "posts": ",".join(post_refs),
            "extended": 1,
            "v": self.api_version,
            "access_token": self.token,
        }
        return self._call("wall.getById", params)["response"]

    def _call(self, method: str, params: dict) -> dict:
        url = self.base_url + method
        for attempt in range(self.retry_count + 1):
            self._throttle()
            payload = self._http_get(url, params)
            if "error" not in payload:
                return payload
            error = VkApiError(
                payload["error"].get("error_code"), payload["error"].get("error_msg")
            )
            if not error.is_rate_limit or attempt >= self.retry_count:
                raise error
            self._sleep(self.backoff_base_seconds * (2**attempt))
        raise VkApiError(-1, "unreachable")  # pragma: no cover

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request
        if elapsed < self._min_interval:
            self._sleep(self._min_interval - elapsed)
        self._last_request = time.monotonic()


def _default_http_get(url: str, params: dict) -> dict:
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    return response.json()
