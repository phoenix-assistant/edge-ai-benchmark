"""Google Generative AI provider."""

import os
import time
from eaibench.providers.base import BaseProvider, ProviderResponse


class GoogleProvider(BaseProvider):
    def __init__(self, model: str):
        self.model_name = model
        self._model = None

    @property
    def model(self):
        if self._model is None:
            import google.generativeai as genai
            genai.configure(api_key=os.environ.get("GOOGLE_API_KEY", ""))
            self._model = genai.GenerativeModel(self.model_name)
        return self._model

    def generate(self, prompt: str, system: str = "") -> ProviderResponse:
        full_prompt = f"{system}\n\n{prompt}" if system else prompt

        start = time.monotonic()
        resp = self.model.generate_content(full_prompt)
        latency = time.monotonic() - start

        text = resp.text if resp.text else ""
        # Estimate tokens from text length
        input_tokens = len(full_prompt.split())
        output_tokens = len(text.split())

        return ProviderResponse(
            text=text,
            latency=latency,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    def is_available(self) -> bool:
        return bool(os.environ.get("GOOGLE_API_KEY"))
