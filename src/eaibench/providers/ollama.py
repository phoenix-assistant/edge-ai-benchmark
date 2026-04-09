"""Ollama provider for local/edge models."""

import time
import httpx
from eaibench.providers.base import BaseProvider, ProviderResponse


class OllamaProvider(BaseProvider):
    def __init__(self, model: str, base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url
        self.client = httpx.Client(timeout=120.0)

    def generate(self, prompt: str, system: str = "") -> ProviderResponse:
        start = time.monotonic()
        resp = self.client.post(
            f"{self.base_url}/api/generate",
            json={"model": self.model, "prompt": prompt, "system": system, "stream": False},
        )
        latency = time.monotonic() - start
        resp.raise_for_status()
        data = resp.json()
        return ProviderResponse(
            text=data.get("response", ""),
            latency=latency,
            input_tokens=data.get("prompt_eval_count", len(prompt.split())),
            output_tokens=data.get("eval_count", len(data.get("response", "").split())),
        )

    def is_available(self) -> bool:
        try:
            resp = self.client.get(f"{self.base_url}/api/tags")
            return resp.status_code == 200
        except Exception:
            return False
