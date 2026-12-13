"""Логика разметки: применение меток, экспорт/импорт предложений предразметки."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nir.data.schema import VALID_CONTEXTS, VALID_LABELS

SUGGESTIONS_COLUMNS = ["post_id", "text_label", "context_label"]


def apply_labels(
    posts_df: pd.DataFrame,
    images_df: pd.DataFrame,
    post_id: str,
    *,
    visual_labels: dict[str, str],
    text_label: str | None,
    context_label: str | None,
    ambiguous: bool,
    comment: str | None,
    labeler: str,
    guide_version: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Применить метки к публикации; возвращает обновлённые манифесты.

    Метка становится проверенной только здесь (``label_verified=True``),
    при явном сохранении пользователем. Импорт предложений ``verified`` не ставит.
    """
    posts = posts_df.copy()
    images = images_df.copy()
    now = datetime.now(UTC).isoformat()

    post_idx = posts.index[posts["post_id"] == post_id]
    if len(post_idx) == 0:
        raise ValueError(f"post_id не найден: {post_id}")
    i = post_idx[0]
    _set(posts, i, "text_label", text_label)
    _set(posts, i, "context_label", context_label)
    _set(posts, i, "ambiguous", ambiguous)
    _set(posts, i, "comment", comment)
    _stamp(posts, i, labeler, guide_version, now)

    for image_id, visual_label in visual_labels.items():
        image_idx = images.index[images["image_id"] == image_id]
        if len(image_idx) == 0:
            raise ValueError(f"image_id не найден: {image_id}")
        j = image_idx[0]
        _set(images, j, "visual_label", visual_label)
        _stamp(images, j, labeler, guide_version, now)

    return posts, images


def export_batch(
    posts_df: pd.DataFrame, out_path: str | Path, limit: int | None = None, offset: int = 0
) -> int:
    """Выгрузить неразмеченные посты с текстом в JSONL (``post_id``, ``text``)."""
    with_text = posts_df[posts_df["text"].notna() & (posts_df["text"] != "")]
    verified = with_text["label_verified"].eq(True).fillna(False)
    unlabeled = with_text[~verified]
    if offset:
        unlabeled = unlabeled.iloc[offset:]
    if limit is not None:
        unlabeled = unlabeled.head(limit)
    rows = [{"post_id": str(r["post_id"]), "text": str(r["text"])} for _, r in unlabeled.iterrows()]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    out.write_text(content, encoding="utf-8")
    return len(rows)


def import_suggestions(batch_path: str | Path, out_path: str | Path) -> tuple[int, list[str]]:
    """Импортировать предложения предразметки из JSONL; вернуть ``(принято, ошибки)``.

    Недопустимые ``text_label`` (не K0–K3) и ``context_label`` (не из перечня)
    отклоняются с сообщением. Предложения сохраняются отдельно от проверенных меток.
    """
    errors: list[str] = []
    rows: list[dict[str, str]] = []
    for line_no, line in enumerate(Path(batch_path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"строка {line_no}: не JSON: {exc}")
            continue
        post_id = obj.get("post_id")
        text_label = obj.get("text_label")
        context_label = obj.get("context_label")
        if not post_id:
            errors.append(f"строка {line_no}: отсутствует post_id")
            continue
        if text_label not in VALID_LABELS:
            errors.append(f"строка {line_no}: недопустимый text_label: {text_label!r}")
            continue
        if context_label not in VALID_CONTEXTS:
            errors.append(f"строка {line_no}: недопустимый context_label: {context_label!r}")
            continue
        rows.append(
            {"post_id": str(post_id), "text_label": text_label, "context_label": context_label}
        )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=SUGGESTIONS_COLUMNS)
    if out.exists():
        existing = pd.read_csv(out, dtype="string")
        df = pd.concat([existing, df], ignore_index=True)
        df = df.drop_duplicates(subset="post_id", keep="last").reset_index(drop=True)
    df.to_csv(out, index=False)
    return len(rows), errors


def read_suggestions(path: str | Path) -> dict[str, dict[str, str]]:
    """Прочитать предложения: ``{post_id: {"text_label": ..., "context_label": ...}}``."""
    p = Path(path)
    if not p.exists():
        return {}
    df = pd.read_csv(p, dtype="string")
    result: dict[str, dict[str, str]] = {}
    for _, row in df.iterrows():
        result[str(row["post_id"])] = {
            "text_label": row["text_label"],
            "context_label": row["context_label"],
        }
    return result


def _set(df: pd.DataFrame, index: int, column: str, value: object) -> None:
    df.loc[index, column] = value


def _stamp(df: pd.DataFrame, index: int, labeler: str, guide_version: str, now: str) -> None:
    for column, value in {
        "label_verified": True,
        "labeler": labeler,
        "guide_version": guide_version,
        "labeled_at": now,
    }.items():
        df.loc[index, column] = value
