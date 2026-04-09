"""Base provider interface."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class ProviderResponse:
    text: str
    latency: float  # seconds
    input_tokens: int
    output_tokens: int


class BaseProvider(ABC):
    @abstractmethod
    def generate(self, prompt: str, system: str = "") -> ProviderResponse:
        """Generate a response from the model."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if the provider is available."""
        ...
