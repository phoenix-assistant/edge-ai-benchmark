"""Tests for model registry."""

import pytest
from eaibench.registry import MODEL_REGISTRY, get_model_info


def test_registry_has_models():
    assert len(MODEL_REGISTRY) >= 6


def test_get_model_info():
    info = get_model_info("gpt-4o-mini")
    assert info["provider"] == "openai"
    assert info["type"] == "cloud"


def test_get_model_info_edge():
    info = get_model_info("llama-3-8b")
    assert info["provider"] == "ollama"
    assert info["type"] == "edge"
    assert info["cost_per_1k_tokens"] == 0.0


def test_get_model_info_unknown():
    with pytest.raises(ValueError, match="Unknown model"):
        get_model_info("nonexistent-model")


def test_all_models_have_required_fields():
    for name, info in MODEL_REGISTRY.items():
        assert "provider" in info, f"{name} missing provider"
        assert "type" in info, f"{name} missing type"
        assert "cost_per_1k_tokens" in info, f"{name} missing cost"
