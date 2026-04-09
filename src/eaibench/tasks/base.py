"""Base task interface."""

from abc import ABC, abstractmethod


class BaseTask(ABC):
    @abstractmethod
    def get_samples(self, n: int) -> list[dict]:
        """Return n benchmark samples, each with 'prompt', 'system', and 'reference'."""
        ...

    @abstractmethod
    def evaluate(self, output: str, reference: str) -> float:
        """Score output against reference. Returns 0-1."""
        ...
