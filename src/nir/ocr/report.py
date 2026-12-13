"""Отчёт по OCR: общая статистика и доля изображений с текстом по классам."""

from __future__ import annotations

from pathlib import Path

from nir.ocr.runner import OcrRunStats


def render_report(stats: OcrRunStats) -> str:
    """Сформировать markdown-отчёт по OCR."""
    lines = [
        "## OCR — статистика распознавания текста",
        "",
        "| Показатель | Значение |",
        "|---|---|",
        f"| всего изображений | {stats.total} |",
        f"| из кэша (без повторного OCR) | {stats.cache_hits} |",
        f"| обработано OCR | {stats.ocr_runs} |",
        f"| ошибок | {stats.errors} |",
        f"| с распознанным текстом | {stats.with_text} |",
        f"| среднее время OCR на изображение, с | {stats.avg_seconds_per_image:.2f} |",
        "",
    ]
    if stats.per_class_total:
        lines.append("### Доля изображений с текстом по классам")
        lines.append("")
        lines.append("| Класс | Всего | С текстом | Доля, % |")
        lines.append("|---|---|---|---|")
        for label in sorted(stats.per_class_total):
            total = stats.per_class_total[label]
            with_text = stats.per_class_with_text.get(label, 0)
            share = 100.0 * with_text / total if total else 0.0
            lines.append(f"| {label} | {total} | {with_text} | {share:.1f} |")
        lines.append("")
    else:
        lines.append("_Разбивка по классам появится после разметки (Р-2): метки пока не заданы._")
        lines.append("")
    return "\n".join(lines)


def write_report(stats: OcrRunStats, out_dir: str | Path) -> Path:
    """Записать markdown-отчёт в каталог; вернуть путь к файлу."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "ocr_report.md"
    path.write_text(render_report(stats) + "\n", encoding="utf-8")
    return path
