"""Тесты валидации схем данных (раздел 3 spec.md)."""

import pytest
from pydantic import ValidationError

from nir.schemas import AnalysisStatus, Category, Context, PublicationResult

EXAMPLE = {
    "post_id": "vk_post_example",
    "images": [
        {
            "image_id": "vk_image_example",
            "visual_category": "K1",
            "visual_probabilities": {"K0": 0.02, "K1": 0.91, "K2": 0.03, "K3": 0.04},
            "visual_confidence": 0.91,
            "ocr_text": "Пример текста на изображении",
        }
    ],
    "text_category": "K1",
    "text_probabilities": {"K0": 0.05, "K1": 0.85, "K2": 0.03, "K3": 0.07},
    "text_confidence": 0.85,
    "text_context": "INFORMATIONAL",
    "context_confidence": 0.88,
    "publication_category": "K1",
    "analysis_status": "SUCCESS",
}


def test_spec_example_validates():
    result = PublicationResult.model_validate(EXAMPLE)
    assert result.publication_category is Category.K1
    assert result.analysis_status is AnalysisStatus.SUCCESS


def test_unknown_category_rejected():
    bad_image = {**EXAMPLE["images"][0], "visual_category": "K4"}
    with pytest.raises(ValidationError):
        PublicationResult.model_validate({**EXAMPLE, "images": [bad_image]})


def test_null_text_fields_allowed():
    result = PublicationResult.model_validate(
        {
            "post_id": "p1",
            "images": [{"image_id": "i1", "visual_category": "K0"}],
            "text_category": None,
            "text_context": None,
            "publication_category": "K0",
            "analysis_status": "SUCCESS",
        }
    )
    assert result.text_category is None
    assert result.text_context is None


def test_analysis_status_enum_values():
    assert {s.value for s in AnalysisStatus} == {
        "SUCCESS",
        "PARTIAL",
        "ERROR",
        "SKIPPED_NO_IMAGES",
    }


def test_context_enum_values():
    assert {c.value for c in Context} == {
        "INFORMATIONAL",
        "EDUCATIONAL",
        "CRITICAL",
        "SUPPORTIVE",
        "INCITEMENT",
        "OTHER",
        "UNCLEAR",
    }


def test_confidence_out_of_range_rejected():
    bad_image = {**EXAMPLE["images"][0], "visual_confidence": 1.5}
    with pytest.raises(ValidationError):
        PublicationResult.model_validate({**EXAMPLE, "images": [bad_image]})


def test_publication_category_nullable_for_error():
    result = PublicationResult.model_validate(
        {
            "post_id": "p1",
            "images": [],
            "publication_category": None,
            "analysis_status": "ERROR",
        }
    )
    assert result.publication_category is None
    assert result.analysis_status is AnalysisStatus.ERROR
