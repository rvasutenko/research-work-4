"""Экспорт JSON Schema для моделей в docs/schemas/.

Запуск: ``uv run python scripts/export_schemas.py``
"""

import json
from pathlib import Path

from nir.schemas import ImageInput, ImageResult, Publication, PublicationResult

SCHEMAS_DIR = Path("docs/schemas")


def main() -> None:
    SCHEMAS_DIR.mkdir(parents=True, exist_ok=True)
    models = {
        "publication": Publication,
        "image_input": ImageInput,
        "image_result": ImageResult,
        "publication_result": PublicationResult,
    }
    for name, model in models.items():
        schema = model.model_json_schema()
        path = SCHEMAS_DIR / f"{name}.schema.json"
        path.write_text(json.dumps(schema, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
