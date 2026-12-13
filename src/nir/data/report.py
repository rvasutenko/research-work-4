"""Отчёт о распределении классов по выборкам (markdown-таблица + график)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # неинтерактивный backend

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SPLIT_ORDER = ["train", "val", "test"]
CLASS_ORDER = ["K0", "K1", "K2", "K3"]

# Категориальная палитра (слоты 1–4 из референсной палитры dataviz, light-режим):
# фиксированный порядок по классам K0–K3.
CATEGORY_COLORS = {"K0": "#2a78d6", "K1": "#eb6834", "K2": "#1baf7a", "K3": "#eda100"}


def build_class_distribution(split_df: pd.DataFrame) -> pd.DataFrame:
    """Сводная таблица «число изображений класса в выборке» (индексы — выборки).

    Ожидается ``split_df`` с колонками ``split`` и ``visual_label`` (результат
    ``nir data split``).
    """
    table = pd.crosstab(split_df["split"], split_df["visual_label"], dropna=False)
    return table.reindex(index=SPLIT_ORDER, columns=CLASS_ORDER, fill_value=0).astype(int)


def table_to_markdown(table: pd.DataFrame) -> str:
    """Преобразовать таблицу распределения в markdown."""
    headers = ["split", *list(table.columns), "всего"]
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for split, row in table.iterrows():
        cells = [str(split), *[str(int(row[c])) for c in table.columns], str(int(row.sum()))]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_chart(table: pd.DataFrame, path: str | Path) -> None:
    """Сохранить групповую столбчатую диаграмму распределения классов по выборкам."""
    fig, ax = plt.subplots(figsize=(8, 5))
    positions = range(len(SPLIT_ORDER))
    width = 0.2
    for i, cls in enumerate(CLASS_ORDER):
        values = [int(table.loc[split, cls]) for split in SPLIT_ORDER]
        ax.bar(
            [p + i * width for p in positions],
            values,
            width=width,
            label=cls,
            color=CATEGORY_COLORS[cls],
        )
    ax.set_xticks([p + (len(CLASS_ORDER) - 1) * width / 2 for p in positions])
    ax.set_xticklabels(SPLIT_ORDER)
    ax.set_ylabel("Число изображений")
    ax.set_title("Распределение классов K0–K3 по выборкам")
    ax.legend(title="Класс", ncols=len(CLASS_ORDER), frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color="#e1e0d9", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="#fcfcfb")
    plt.close(fig)


def write_report(table: pd.DataFrame, out_dir: str | Path) -> tuple[Path, Path]:
    """Записать markdown-таблицу и PNG-график; вернуть пути к файлам."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "class_distribution.md"
    png_path = out_dir / "class_distribution.png"
    md_path.write_text(
        "## Распределение классов по выборкам\n\n" + table_to_markdown(table) + "\n",
        encoding="utf-8",
    )
    write_chart(table, png_path)
    return md_path, png_path
