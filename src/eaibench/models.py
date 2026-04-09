"""Data models for eaibench."""

from enum import Enum
from typing import Optional

from pydantic import BaseModel


class TaskType(str, Enum):
    SUMMARIZATION = "summarization"
    CODE_GEN = "code-gen"
    CLASSIFICATION = "classification"
    EXTRACTION = "extraction"


class BenchmarkConfig(BaseModel):
    models: list[str]
    task: TaskType
    samples: int = 5


class ModelResult(BaseModel):
    model: str
    avg_latency: float
    quality_score: float
    cost_per_1k: float
    overall_score: float
    raw_outputs: list[dict] = []

    def model_dump(self, **kwargs):
        d = super().model_dump(**kwargs)
        # Don't serialize raw outputs by default for cleaner reports
        if "raw_outputs" not in kwargs.get("include", {"raw_outputs"}):
            d.pop("raw_outputs", None)
        return d


class HardwareInfo(BaseModel):
    platform: str
    cpu: str
    cpu_cores: int
    memory_gb: float
    gpu: Optional[str] = None
    accelerator: Optional[str] = None  # "apple_silicon", "cuda", etc.

    def to_rich(self):
        from rich.panel import Panel
        from rich.text import Text

        lines = [
            f"Platform:    {self.platform}",
            f"CPU:         {self.cpu}",
            f"Cores:       {self.cpu_cores}",
            f"Memory:      {self.memory_gb:.1f} GB",
            f"GPU:         {self.gpu or 'None detected'}",
            f"Accelerator: {self.accelerator or 'None'}",
        ]
        return Panel("\n".join(lines), title="Hardware Info", border_style="cyan")
