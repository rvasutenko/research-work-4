"""Тесты разбора ответов VK API (синтетические фикстуры, без сети)."""

from nir.vk import parse_wall_response


def test_parse_wall_response_count(vk_wall_get_ok):
    posts = parse_wall_response(vk_wall_get_ok["response"])
    assert len(posts) == 3
    assert sum(p.has_images for p in posts) == 2


def test_largest_size_selection(vk_wall_get_ok):
    posts = parse_wall_response(vk_wall_get_ok["response"])
    image = posts[0].images[0]
    assert image.size_type == "w"
    assert image.url == "https://example.com/w.jpg"
    assert (image.width, image.height) == (1280, 720)


def test_repost_copy_history(vk_wall_get_ok):
    posts = parse_wall_response(vk_wall_get_ok["response"])
    repost = posts[2]
    assert repost.post_id == 103
    assert len(repost.images) == 1
    assert repost.images[0].owner_id == -999
    assert repost.images[0].photo_id == 301


def test_post_without_images(vk_wall_get_ok):
    posts = parse_wall_response(vk_wall_get_ok["response"])
    assert posts[1].post_id == 102
    assert not posts[1].has_images


def test_parse_empty_response():
    assert parse_wall_response({"items": []}) == []
