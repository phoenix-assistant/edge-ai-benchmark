"""Anthropic provider."""

import os
import time
from eaibench.providers.base import BaseProvider, ProviderResponse


class AnthropicProvider(BaseProvider):
    def __init__(self, model: str):
        self.model = model
        self._client = None

    @property
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()
        return self._client

    def generate(self, prompt: str, system: str = "") -> ProviderResponse:
        kwargs = {"model": self.model, "max_tokens": 1024, "messages": [{"role": "user", "content": prompt}]}
        if system:
            kwargs["system"] = system

        start = time.monotonic()
        resp = self.client.messages.create(**kwargs)
        latency = time.monotonic() - start

        text = resp.content[0].text if resp.content else ""
        return ProviderResponse(
            text=text,
            latency=latency,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
        )

    def is_available(self) -> bool:
        return bool(os.environ.get("ANTHROPIC_API_KEY"))
