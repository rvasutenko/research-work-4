"""Тесты веб-инструмента разметки (TestClient)."""

import pandas as pd
from fastapi.testclient import TestClient

from nir.data import (
    read_images_manifest,
    read_posts_manifest,
    write_images_manifest,
    write_posts_manifest,
)
from nir.label.api import LabelingConfig, create_app


def _fixture(tmp_path):
    data_root = tmp_path / "data"
    manifests = data_root / "manifests"
    manifests.mkdir(parents=True)

    posts = pd.DataFrame(
        [
            {"post_id": "p1", "text": "текст", "label_verified": False, "ambiguous": False},
            {"post_id": "p2", "text": "другой", "label_verified": False, "ambiguous": False},
        ]
    )
    images = pd.DataFrame(
        [
            {"image_id": "i1", "post_id": "p1", "path": "raw/i1.png", "visual_label": None,
             "label_verified": False, "ambiguous": False},
            {"image_id": "i2", "post_id": "p2", "path": "raw/i2.png", "visual_label": None,
             "label_verified": False, "ambiguous": False},
        ]
    )
    posts_path = manifests / "posts.csv"
    images_path = manifests / "images.csv"
    write_posts_manifest(posts, posts_path)
    write_images_manifest(images, images_path)
    config = LabelingConfig(
        posts_path=posts_path,
        images_path=images_path,
        data_root=data_root,
        suggestions_path=manifests / "suggestions.csv",
    )
    return config, posts_path, images_path


def test_card_renders(tmp_path):
    config, _, _ = _fixture(tmp_path)
    client = TestClient(create_app(config))
    response = client.get("/label/p1")
    assert response.status_code == 200
    assert "p1" in response.text


def test_save_sets_verified_and_writes(tmp_path):
    config, posts_path, images_path = _fixture(tmp_path)
    client = TestClient(create_app(config))
    response = client.post(
        "/label/p1",
        data={
            "visual_label_i1": "K2",
            "text_label": "K1",
            "context_label": "CRITICAL",
            "ambiguous": "on",
            "comment": "пояснение",
        },
        follow_redirects=False,
    )
    assert response.status_code == 303

    posts = read_posts_manifest(posts_path)
    images = read_images_manifest(images_path)
    post = posts.loc[posts["post_id"] == "p1"].iloc[0]
    assert bool(post["label_verified"]) is True
    assert post["text_label"] == "K1"
    assert post["context_label"] == "CRITICAL"
    assert bool(post["ambiguous"]) is True
    img = images.loc[images["image_id"] == "i1"].iloc[0]
    assert img["visual_label"] == "K2"
    assert bool(img["label_verified"]) is True


def test_save_redirects_to_next_unlabeled(tmp_path):
    config, posts_path, _ = _fixture(tmp_path)
    client = TestClient(create_app(config))
    response = client.post(
        "/label/p1",
        data={"visual_label_i1": "K0", "text_label": "K0", "context_label": "INFORMATIONAL"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert response.headers["location"].endswith("/label/p2")


def test_index_shows_stats(tmp_path):
    config, _, _ = _fixture(tmp_path)
    client = TestClient(create_app(config))
    response = client.get("/")
    assert response.status_code == 200
    assert "Неразмечено" in response.text
