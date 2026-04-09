"""Benchmark runner - orchestrates model evaluation."""

import logging
from typing import Optional

from rich.progress import Progress

from eaibench.models import BenchmarkConfig, ModelResult, TaskType
from eaibench.registry import get_model_info
from eaibench.providers.base import BaseProvider, ProviderResponse
from eaibench.providers.ollama import OllamaProvider
from eaibench.providers.openai import OpenAIProvider
from eaibench.providers.anthropic import AnthropicProvider
from eaibench.providers.google import GoogleProvider
from eaibench.tasks.base import BaseTask
from eaibench.tasks.summarization import SummarizationTask
from eaibench.tasks.code_gen import CodeGenTask
from eaibench.tasks.classification import ClassificationTask
from eaibench.tasks.extraction import ExtractionTask

logger = logging.getLogger(__name__)

TASK_MAP: dict[TaskType, type[BaseTask]] = {
    TaskType.SUMMARIZATION: SummarizationTask,
    TaskType.CODE_GEN: CodeGenTask,
    TaskType.CLASSIFICATION: ClassificationTask,
    TaskType.EXTRACTION: ExtractionTask,
}


def _create_provider(model_name: str) -> BaseProvider:
    info = get_model_info(model_name)
    provider = info["provider"]
    if provider == "ollama":
        return OllamaProvider(info["ollama_model"])
    elif provider == "openai":
        return OpenAIProvider(info["api_model"])
    elif provider == "anthropic":
        return AnthropicProvider(info["api_model"])
    elif provider == "google":
        return GoogleProvider(info["api_model"])
    else:
        raise ValueError(f"Unknown provider: {provider}")


class BenchmarkRunner:
    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.task = TASK_MAP[config.task]()

    def run(self) -> list[ModelResult]:
        samples = self.task.get_samples(self.config.samples)
        results = []

        for model_name in self.config.models:
            try:
                result = self._benchmark_model(model_name, samples)
                results.append(result)
            except Exception as e:
                logger.warning(f"Failed to benchmark {model_name}: {e}")
                results.append(ModelResult(
                    model=model_name,
                    avg_latency=-1,
                    quality_score=-1,
                    cost_per_1k=-1,
                    overall_score=-1,
                ))

        # Sort by overall score descending
        results.sort(key=lambda r: r.overall_score, reverse=True)
        return results

    def _benchmark_model(self, model_name: str, samples: list[dict]) -> ModelResult:
        provider = _create_provider(model_name)
        info = get_model_info(model_name)

        if not provider.is_available():
            raise RuntimeError(f"Provider for {model_name} is not available")

        latencies = []
        quality_scores = []
        total_tokens = 0
        raw_outputs = []

        for sample in samples:
            response = provider.generate(sample["prompt"], sample.get("system", ""))
            latencies.append(response.latency)
            total_tokens += response.input_tokens + response.output_tokens

            score = self.task.evaluate(response.text, sample["reference"])
            quality_scores.append(score)

            raw_outputs.append({
                "prompt": sample["prompt"][:100] + "...",
                "output": response.text[:200],
                "reference": sample["reference"][:200],
                "score": score,
                "latency": response.latency,
            })

        avg_latency = sum(latencies) / len(latencies)
        avg_quality = sum(quality_scores) / len(quality_scores)
        cost = info["cost_per_1k_tokens"]

        # Overall score: weighted combination (quality 50%, speed 30%, cost 20%)
        # Normalize latency: lower is better, cap at 30s
        speed_score = max(0, 1 - (avg_latency / 30))
        # Normalize cost: lower is better, cap at $0.01/1K
        cost_score = max(0, 1 - (cost / 0.01))

        overall = 0.5 * avg_quality + 0.3 * speed_score + 0.2 * cost_score

        return ModelResult(
            model=model_name,
            avg_latency=avg_latency,
            quality_score=avg_quality,
            cost_per_1k=cost,
            overall_score=overall,
            raw_outputs=raw_outputs,
        )
