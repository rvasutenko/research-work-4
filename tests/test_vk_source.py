"""Тесты источника публикаций VK (фейковый клиент, без сети)."""

from nir.vk import VKSource


def _post_dict(post_id: int) -> dict:
    return {
        "id": post_id,
        "owner_id": -1,
        "date": 0,
        "text": "t",
        "attachments": [
            {
                "type": "photo",
                "photo": {
                    "id": post_id,
                    "owner_id": -1,
                    "sizes": [{"type": "s", "url": "u", "width": 1, "height": 1}],
                },
            }
        ],
    }


class _FakeClient:
    def __init__(self, wall_get_fn, wall_get_by_id_fn=None):
        self._wall_get = wall_get_fn
        self._wall_get_by_id = wall_get_by_id_fn

    def wall_get(self, owner_id, count=100, offset=0, filter_="all"):
        return self._wall_get(owner_id, count, offset, filter_)

    def wall_get_by_id(self, post_refs):
        if self._wall_get_by_id is None:
            return {"items": []}
        return self._wall_get_by_id(post_refs)


def test_fetch_posts_pagination():
    calls = []

    def wall_get(owner_id, count, offset, filter_):
        calls.append((count, offset))
        if offset == 0:
            return {"items": [_post_dict(1), _post_dict(2), _post_dict(3)]}
        if offset == 3:
            return {"items": [_post_dict(4), _post_dict(5)]}
        return {"items": []}

    source = VKSource(_FakeClient(wall_get))
    posts = source.fetch_posts(-1, count=5)
    assert [p.post_id for p in posts] == [1, 2, 3, 4, 5]
    assert calls == [(5, 0), (2, 3)]


def test_fetch_posts_stops_on_empty():
    source = VKSource(_FakeClient(lambda *a, **k: {"items": []}))
    assert source.fetch_posts(-1, count=10) == []


def test_fetch_post():
    def wall_get_by_id(post_refs):
        return {"items": [_post_dict(42)]}

    source = VKSource(_FakeClient(lambda *a, **k: {"items": []}, wall_get_by_id))
    post = source.fetch_post("-1_42")
    assert post is not None
    assert post.post_id == 42
