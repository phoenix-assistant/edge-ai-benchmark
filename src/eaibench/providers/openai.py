"""OpenAI provider."""

import os
import time
from eaibench.providers.base import BaseProvider, ProviderResponse


class OpenAIProvider(BaseProvider):
    def __init__(self, model: str):
        self.model = model
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI()
        return self._client

    def generate(self, prompt: str, system: str = "") -> ProviderResponse:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        start = time.monotonic()
        resp = self.client.chat.completions.create(model=self.model, messages=messages, max_tokens=1024)
        latency = time.monotonic() - start

        return ProviderResponse(
            text=resp.choices[0].message.content or "",
            latency=latency,
            input_tokens=resp.usage.prompt_tokens if resp.usage else 0,
            output_tokens=resp.usage.completion_tokens if resp.usage else 0,
        )

    def is_available(self) -> bool:
        return bool(os.environ.get("OPENAI_API_KEY"))
