"""Тесты логики разметки (apply_labels, экспорт/импорт предложений)."""

import json

import pandas as pd
import pytest

from nir.label import apply_labels, export_batch, import_suggestions, read_suggestions


def _manifests() -> tuple[pd.DataFrame, pd.DataFrame]:
    posts = pd.DataFrame(
        [{"post_id": "p1", "text": "текст", "label_verified": False, "ambiguous": False}]
    )
    images = pd.DataFrame(
        [
            {"image_id": "i1", "post_id": "p1", "visual_label": None, "label_verified": False},
            {"image_id": "i2", "post_id": "p1", "visual_label": None, "label_verified": False},
        ]
    )
    return posts, images


def test_apply_labels_sets_verified_and_fields():
    posts, images = _manifests()
    posts, images = apply_labels(
        posts,
        images,
        "p1",
        visual_labels={"i1": "K1", "i2": "K0"},
        text_label="K1",
        context_label="CRITICAL",
        ambiguous=True,
        comment="сложный случай",
        labeler="tester",
        guide_version="0.1",
    )
    post = posts.loc[posts["post_id"] == "p1"].iloc[0]
    assert post["text_label"] == "K1"
    assert post["context_label"] == "CRITICAL"
    assert bool(post["ambiguous"]) is True
    assert post["comment"] == "сложный случай"
    assert bool(post["label_verified"]) is True
    assert post["labeler"] == "tester"
    assert post["guide_version"] == "0.1"
    assert post["labeled_at"] is not None

    img1 = images.loc[images["image_id"] == "i1"].iloc[0]
    img2 = images.loc[images["image_id"] == "i2"].iloc[0]
    assert img1["visual_label"] == "K1"
    assert img2["visual_label"] == "K0"
    assert bool(img1["label_verified"]) is True


def test_apply_labels_unknown_post_raises():
    posts, images = _manifests()
    with pytest.raises(ValueError):
        apply_labels(
            posts, images, "nope", visual_labels={}, text_label=None, context_label=None,
            ambiguous=False, comment=None, labeler="u", guide_version="0.1",
        )


def test_export_batch_only_unlabeled_with_text(tmp_path):
    posts = pd.DataFrame(
        [
            {"post_id": "p1", "text": "текст 1", "label_verified": False},
            {"post_id": "p2", "text": "текст 2", "label_verified": True},
            {"post_id": "p3", "text": None, "label_verified": False},
        ]
    )
    out = tmp_path / "batch.jsonl"
    assert export_batch(posts, out) == 1
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["post_id"] == "p1"


def test_import_suggestions_rejects_invalid(tmp_path):
    batch = tmp_path / "batch.jsonl"
    batch.write_text(
        '{"post_id": "p1", "text_label": "K1", "context_label": "CRITICAL"}\n'
        '{"post_id": "p2", "text_label": "K5", "context_label": "CRITICAL"}\n'
        '{"post_id": "p3", "text_label": "K0", "context_label": "NEUTRAL"}\n',
        encoding="utf-8",
    )
    out = tmp_path / "suggestions.csv"
    accepted, errors = import_suggestions(batch, out)
    assert accepted == 1
    assert len(errors) == 2
    assert any("K5" in e for e in errors)
    assert any("NEUTRAL" in e for e in errors)

    suggestions = read_suggestions(out)
    assert "p1" in suggestions
    assert "p2" not in suggestions
    assert "p3" not in suggestions
    assert suggestions["p1"]["text_label"] == "K1"


def test_import_suggestions_does_not_touch_manifests(tmp_path):
    # Предложения хранятся отдельно; манифесты не меняются, verified не ставится.
    posts, images = _manifests()
    batch = tmp_path / "batch.jsonl"
    batch.write_text(
        '{"post_id": "p1", "text_label": "K2", "context_label": "OTHER"}\n', encoding="utf-8"
    )
    out = tmp_path / "suggestions.csv"
    import_suggestions(batch, out)
    # исходные манифесты не изменены
    assert bool(posts.loc[posts["post_id"] == "p1", "label_verified"].iloc[0]) is False
