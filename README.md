# НИР: система выявления и классификации визуального деструктивного контента во «ВКонтакте»

Тема НИР 4-го курса: **«Разработка и апробация программной системы выявления и классификации визуального деструктивного контента в социальной сети „ВКонтакте“»**.

Репозиторий содержит программную реализацию системы и материалы отчёта. Источники истины — `spec.md` (спецификация) и `PLAN.md` (план по итерациям).

> Дисклеймер: система — инструмент автоматизированного предварительного анализа. Её результат не является юридическим заключением, экспертным решением или доказательством нарушения правил платформы.

## Статус реализации

- [x] **И-1** — каркас проекта, схемы данных, правило категории публикации.
- [x] **И-2** — датасетный слой: формат, валидация, дедупликация, разбиение.
- [x] **И-3** — VK-адаптер и сбор публикаций.
- [x] **И-4** — инструмент разметки и руководство разметчика.
- [ ] **И-5** — импорт публичных датасетов (generic-каркас готов; конкретные импортеры — после П-3).
- [x] **И-6** — OCR-модуль (код готов; полный прогон по датасету — после сбора).
- [ ] И-7 — визуальная модель (только изображение).
- [ ] И-8 — визуальная модель (изображение + OCR).
- [ ] И-9 — текстовая ветвь (категория и контекст).
- [ ] И-10 — полный конвейер анализа.
- [ ] И-11 — FastAPI и веб-страница анализа.
- [ ] И-12 — (опционально) эксперимент с детекцией объектов.
- [ ] И-13 — апробация и финальная оценка.

## Архитектура (кратко)

Модульная мультимодальная система с раздельной обработкой изображения, OCR-текста и текста публикации и поздним объединением (late fusion):

```text
Публикация VK
  ├── Изображение 1..N → предобработка → визуальные признаки + OCR
  │                        └─ src/nir/vision/  → visual_category (K0–K3)
  └── Текст публикации  → RuBERT
                           └─ src/nir/text/     → text_category, text_context
Результаты → src/nir/fusion/ → publication_category (K0–K3)
```

Ключевое различие двух уровней объединения:
- **`src/nir/vision/`** — обучаемое объединение изображения и OCR-текста внутри визуальной ветви (появится в И-7/И-8);
- **`src/nir/fusion/`** — детерминированное правило формирования `publication_category` (реализовано в И-1).

## Категории и контекст

Единая шкала K0–K3 для `visual_category`, `text_category`, `publication_category`:

| Код | Наименование |
|---|---|
| K0 | Безопасный контент |
| K1 | Насилие |
| K2 | Порнография |
| K3 | Терроризм / экстремизм |

Контекст подачи темы (`text_context`, 7 значений): `INFORMATIONAL`, `EDUCATIONAL`, `CRITICAL`, `SUPPORTIVE`, `INCITEMENT`, `OTHER`, `UNCLEAR`. Контекст не меняет категорию.

## Правило категории публикации

Для одного изображения (буквально п. 4.2 `spec.md`):

```text
если V ∈ {K1, K2, K3}:           P = V
иначе если V = K0 и T ∈ {K1–K3}: P = T
иначе:                           P = K0
если T = null:                   P = V
```

Для нескольких изображений (п. 4.4 `spec.md`): итоговая категория выбирается только среди деструктивных визуальных категорий по наибольшей `visual_confidence`; при равенстве — меньший индекс изображения. Текстовая категория повышает итог с K0 до K1–K3 только когда все изображения K0.

## Установка и окружение

Требуется Python 3.11 и [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-groups   # создать венв и установить зависимости по lock-файлу
```

Секреты (например, `VK_SERVICE_TOKEN`) — только в `.env` (см. `.env.example`), в репозиторий не коммитятся.

## Запуск

```bash
uv run nir version          # версия системы

# Датасетный слой (И-2)
uv run nir data validate --images data/manifests/images.csv --data-root data
uv run nir data dedup --images data/manifests/images.csv --data-root data
uv run nir data split --images data/manifests/images.csv --out data/splits/v1
uv run nir data report --split data/splits/v1/split.csv --out reports/data

# Сбор публикаций VK (И-3; требует VK_SERVICE_TOKEN в .env)
uv run nir vk collect --owner -<id> --count 100 --data-root data
uv run nir vk fetch-post <owner_id>_<post_id>

# Инструмент разметки (И-4)
uv run nir label serve --posts data/manifests/posts.csv --images data/manifests/images.csv --data-root data
uv run nir label export-batch --posts data/manifests/posts.csv --out batch.jsonl
uv run nir label import-suggestions --batch suggestions.jsonl --out data/manifests/suggestions.csv

# Импорт публичных датасетов и упаковка (И-5)
uv run nir data import --source <id> --config configs/sources.yaml --data-root data
uv run nir data sample-check --images data/manifests/images.csv --n 5 --out sample_check.csv
uv run nir kaggle pack-dataset --images data/manifests/images.csv --data-root data --out dataset.tar.gz --title "..."

# Распознавание текста на изображениях (И-6)
uv run nir ocr run --images data/manifests/images.csv --data-root data

uv run pytest               # тесты
uv run ruff check .         # линтер
uv run python scripts/export_schemas.py   # перегенерировать JSON Schema в docs/schemas/
```

## Конфигурация

- `configs/classes.yaml` — категории K0–K3 (названия и определения);
- `configs/contexts.yaml` — 7 контекстов;
- `configs/app.yaml` — устройство, seed, пути, логирование;
- `configs/data.yaml` — датасетный слой (порог pHash, пропорции split, seed, замороженный тест);
- `configs/vk.yaml` — VK-адаптер (версия API, лимиты запросов);
- `configs/ocr.yaml` — OCR-модуль (языки, порог уверенности, кэш);
- `configs/sources.yaml` — публичные датасеты и маппинг их классов на K0–K3.

Источник истины для кода — перечисления в `src/nir/schemas/enums.py`; YAML-файлы дают человекочитаемые названия и определения для отчёта.

## Структура проекта

```text
configs/               # конфигурации (classes, contexts, app)
src/nir/
  schemas/             # enum'ы и Pydantic-модели входных/выходных данных
  fusion/              # правило категории публикации (детерминированное)
  data/                # датасетный слой: манифесты, валидация, дедупликация, разбиение
  vk/                  # VK-адаптер: клиент, парсер, источники, сбор
  label/               # инструмент разметки: логика меток + веб-интерфейс
  ocr/                 # OCR-модуль: движок EasyOCR, кэш, пакетный прогон
  utils/               # логирование, устройство, seed, загрузка конфига
  cli/                 # CLI `nir`
scripts/               # вспомогательные скрипты (экспорт JSON Schema)
tests/                 # автоматические тесты
docs/                  # документация (iterations/, schemas/, report/ — черновики отчёта)
data/                  # данные (не коммитятся)
models/checkpoints/    # веса моделей (не коммитятся)
experiments/           # сценарии обучения и сравнения (появятся позже)
notebooks/             # Kaggle-обёртки (появятся позже)
reports/               # отчёты и графики экспериментов (появятся позже)
```

Полная структура приведена в п. 8.1 `spec.md`. Отличие: код упакован в единый пакет `nir` (`src/nir/…`), где `src/nir/vision/` соответствует `src/vision/`, `src/nir/fusion/` — `src/fusion/` и т. д.

## Разработка

- Работа ведётся в ветках `iter/<номер>-<название>`; слияние в `main` выполняет автор после приёмки.
- CI (`.github/workflows/ci.yml`): `ruff check` + `pytest`.
