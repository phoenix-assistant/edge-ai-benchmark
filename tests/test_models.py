"""Tests for models and config."""

from eaibench.models import TaskType, BenchmarkConfig, ModelResult, HardwareInfo


def test_task_types():
    assert TaskType.SUMMARIZATION.value == "summarization"
    assert TaskType.CODE_GEN.value == "code-gen"
    assert TaskType.CLASSIFICATION.value == "classification"
    assert TaskType.EXTRACTION.value == "extraction"


def test_benchmark_config():
    config = BenchmarkConfig(models=["gpt-4o-mini"], task=TaskType.SUMMARIZATION, samples=3)
    assert config.models == ["gpt-4o-mini"]
    assert config.samples == 3


def test_model_result():
    result = ModelResult(
        model="test", avg_latency=1.5, quality_score=0.8, cost_per_1k=0.001, overall_score=0.75
    )
    assert result.model == "test"
    assert result.overall_score == 0.75


def test_hardware_info():
    hw = HardwareInfo(
        platform="Darwin 24.0.0 (arm64)", cpu="Apple M4", cpu_cores=10,
        memory_gb=32.0, gpu="Apple Silicon", accelerator="apple_silicon",
    )
    assert hw.accelerator == "apple_silicon"
    panel = hw.to_rich()
    assert panel is not None
