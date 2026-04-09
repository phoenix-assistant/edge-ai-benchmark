# Edge AI Benchmark (`eaibench`)

Benchmark edge AI models against cloud APIs with automated latency, cost, and quality scoring.

Compare models like Gemma 4, Phi-4, and Llama 3 running locally via Ollama against cloud APIs (Claude, GPT-4o, Gemini) across standardized tasks.

## Install

```bash
pip install -e .
```

## Quick Start

```bash
# Compare models on summarization
eaibench compare "gemma-4-2b,claude-sonnet,gpt-4o-mini" --task summarization

# Run code generation benchmark
eaibench compare "llama-3-8b,gpt-4o,claude-haiku" --task code-gen --samples 10

# Classification benchmark with JSON output
eaibench compare "phi-4-mini,gemini-flash" --task classification -o results.json

# Check hardware capabilities
eaibench hardware

# List available tasks
eaibench tasks

# List supported models
eaibench models
```

## Supported Models

| Model | Provider | Type | Cost/1K tokens |
|-------|----------|------|----------------|
| gemma-4-2b | Ollama | Edge | $0.0000 |
| phi-4-mini | Ollama | Edge | $0.0000 |
| llama-3-8b | Ollama | Edge | $0.0000 |
| claude-sonnet | Anthropic | Cloud | $0.0030 |
| claude-haiku | Anthropic | Cloud | $0.0010 |
| gpt-4o | OpenAI | Cloud | $0.0050 |
| gpt-4o-mini | OpenAI | Cloud | $0.0002 |
| gemini-flash | Google | Cloud | $0.0001 |
| gemini-pro | Google | Cloud | $0.0013 |

## Benchmark Tasks

- **summarization** — Summarize technical passages, scored with ROUGE-L
- **code-gen** — Generate Python functions, scored with semantic similarity
- **classification** — Categorize news text, scored with exact/partial match
- **extraction** — Extract entities from text, scored with JSON field matching

## Quality Metrics

- **ROUGE-L** — Longest common subsequence for summarization
- **BLEU** — N-gram precision for generation tasks
- **Semantic Similarity** — Sentence-transformer embeddings cosine similarity
- **Exact Match** — For classification tasks

## Overall Scoring

Models are ranked by a weighted composite score:
- **Quality (50%)** — Task-specific metric score
- **Speed (30%)** — Normalized latency (lower is better)
- **Cost (20%)** — Normalized cost (lower is better, edge = free)

## Example Output

```
┌──────────────────────────────────────────────────────────────┐
│                  Benchmark: summarization                     │
├──────────────┬─────────────────┬──────────────┬──────────────┤
│ Model        │ Avg Latency (s) │ Quality Score│ Cost (per 1K)│
├──────────────┼─────────────────┼──────────────┼──────────────┤
│ gemma-4-2b   │            2.31 │        0.412 │       $0.0000│
│ gpt-4o-mini  │            1.05 │        0.523 │       $0.0002│
│ claude-sonnet│            1.82 │        0.567 │       $0.0030│
└──────────────┴─────────────────┴──────────────┴──────────────┘
```

## Prerequisites

- **Edge models**: [Ollama](https://ollama.ai/) running locally
- **Cloud models**: Set API keys as environment variables:
  - `OPENAI_API_KEY`
  - `ANTHROPIC_API_KEY`
  - `GOOGLE_API_KEY`

## Docker

```bash
docker build -t eaibench .
docker run eaibench compare "gpt-4o-mini,gemini-flash" --task classification
```

## Development

```bash
pip install -e ".[dev]"
pytest tests/ -v
ruff check src/ tests/
```

## License

MIT
