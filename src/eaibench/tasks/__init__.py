"""Benchmark tasks package."""

from eaibench.tasks.base import BaseTask
from eaibench.tasks.summarization import SummarizationTask
from eaibench.tasks.code_gen import CodeGenTask
from eaibench.tasks.classification import ClassificationTask
from eaibench.tasks.extraction import ExtractionTask

__all__ = ["BaseTask", "SummarizationTask", "CodeGenTask", "ClassificationTask", "ExtractionTask"]
