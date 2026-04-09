"""Model registry with cost and provider info."""

MODEL_REGISTRY: dict[str, dict] = {
    # Edge models (via Ollama)
    "gemma-4-2b": {
        "provider": "ollama",
        "type": "edge",
        "ollama_model": "gemma3:4b",
        "cost_per_1k_tokens": 0.0,
    },
    "phi-4-mini": {
        "provider": "ollama",
        "type": "edge",
        "ollama_model": "phi4-mini",
        "cost_per_1k_tokens": 0.0,
    },
    "llama-3-8b": {
        "provider": "ollama",
        "type": "edge",
        "ollama_model": "llama3.1:8b",
        "cost_per_1k_tokens": 0.0,
    },
    # Cloud models
    "claude-sonnet": {
        "provider": "anthropic",
        "type": "cloud",
        "api_model": "claude-sonnet-4-20250514",
        "cost_per_1k_tokens": 0.003,
    },
    "claude-haiku": {
        "provider": "anthropic",
        "type": "cloud",
        "api_model": "claude-3-5-haiku-20241022",
        "cost_per_1k_tokens": 0.001,
    },
    "gpt-4o-mini": {
        "provider": "openai",
        "type": "cloud",
        "api_model": "gpt-4o-mini",
        "cost_per_1k_tokens": 0.00015,
    },
    "gpt-4o": {
        "provider": "openai",
        "type": "cloud",
        "api_model": "gpt-4o",
        "cost_per_1k_tokens": 0.005,
    },
    "gemini-flash": {
        "provider": "google",
        "type": "cloud",
        "api_model": "gemini-2.0-flash",
        "cost_per_1k_tokens": 0.000075,
    },
    "gemini-pro": {
        "provider": "google",
        "type": "cloud",
        "api_model": "gemini-1.5-pro",
        "cost_per_1k_tokens": 0.00125,
    },
}


def get_model_info(name: str) -> dict:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {name}. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name]
