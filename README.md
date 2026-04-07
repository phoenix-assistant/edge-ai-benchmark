# Edge AI Benchmark

**One-line pitch:** CLI tool that benchmarks edge models (Gemma 4, Phi-4, Llama 3) against cloud APIs (Claude, GPT-4o, Gemini) with automated latency/cost/quality scoring to help developers pick the right model for production.

---

## Problem

### Who Feels the Pain
- **ML Engineers** deploying AI features who can't justify cloud API costs at scale
- **Startups** building AI products who need to decide: "Do we run Llama locally or pay OpenAI?"
- **Enterprise teams** with latency requirements (sub-100ms) or data privacy constraints
- **Edge/IoT developers** building on devices with limited compute (mobile, Raspberry Pi, embedded)

### How Bad Is It
- **No standardized comparison exists.** Teams spend 2-4 weeks running ad-hoc benchmarks
- **Hidden costs kill projects.** A startup burning $50K/mo on OpenAI discovers Mistral-7B works 80% as well
- **Latency math is wrong.** Cloud benchmarks don't include network overhead (adds 50-200ms)
- **Quality comparisons are vibes-based.** "Claude feels better" isn't a business case

### Real Examples
- Company runs GPT-4o at $0.15/1K tokens, could use Gemma 4 locally at $0.002/1K (inferred cost)
- Mobile app with 2s response time discovers 400ms is network latency to OpenAI
- Healthcare startup can't use cloud APIs due to HIPAA but has no way to validate local model quality

---

## Solution

### What We Build
A **CLI + library** that runs standardized benchmarks across edge and cloud models:

```bash
# Quick comparison
$ eaibench compare "gemma-4-2b,claude-sonnet,gpt-4o-mini" --task summarization --dataset cnn-dailymail

Model           | Latency (p50) | Latency (p99) | Cost/1K tok | Quality (ROUGE-L) | Memory
----------------|---------------|---------------|-------------|-------------------|--------
gemma-4-2b      | 45ms          | 89ms          | $0.0018*    | 0.41              | 4.2GB
claude-sonnet   | 380ms         | 890ms         | $0.015      | 0.52              | cloud
gpt-4o-mini     | 290ms         | 620ms         | $0.00015    | 0.48              | cloud

* Inferred cost based on GPU/compute usage
```

### How It Works
1. **Model Registry** - Unified interface to load local (Ollama, llama.cpp, vLLM) and cloud (OpenAI, Anthropic, Google) models
2. **Task Benchmarks** - Pre-built suites: summarization, code-gen, RAG Q&A, classification, extraction
3. **Quality Metrics** - Automated scoring (ROUGE, BLEU, code-eval, semantic similarity)
4. **Cost Calculator** - Cloud API costs + inferred edge costs (GPU-hours, memory, power)
5. **Report Generator** - Markdown/HTML reports with recommendations

### Key Features
- **Hardware-aware**: Detects GPU/CPU/Apple Silicon and adjusts baselines
- **Custom datasets**: Bring your own prompts/responses for domain-specific benchmarks
- **CI integration**: GitHub Actions workflow for model regression testing
- **Leaderboard**: Optional public benchmark submission for community comparisons

---

## Why Now

### Timing
1. **Edge models are finally good enough.** Gemma 4 (Feb 2025), Phi-4 (Dec 2024), Llama 3.2 close the gap with cloud models
2. **Cost pressure is real.** GPT-4 bills are hitting engineering budgets hard ($100K+/mo common)
3. **Local inference is commoditized.** Ollama has 500K+ users, llama.cpp runs on M1 MacBooks
4. **No incumbent.** LMSys is research-focused, Hugging Face benchmarks are stale

### Tech Readiness
- ✅ Ollama/llama.cpp provide consistent local inference APIs
- ✅ GGUF/GGML formats standardize model loading
- ✅ Apple MLX enables efficient M-series benchmarking
- ✅ Cloud APIs have stable pricing and rate limits

---

## Market Landscape

### TAM/SAM/SOM
- **TAM:** $4.2B - ML Tooling market (2025, Gartner)
- **SAM:** $800M - Model evaluation and deployment tools
- **SOM Year 1:** $2M - Teams actively evaluating edge vs cloud
- **SOM Year 3:** $15M - Standard tool for AI deployment decisions

### Competitors

| Competitor | What They Do | Gap |
|------------|--------------|-----|
| **LMSys Chatbot Arena** | Crowdsourced human preference rankings | Research-only, no cost/latency, no custom datasets |
| **Hugging Face Open LLM Leaderboard** | Academic benchmarks (MMLU, etc.) | Cloud-only, stale updates, no production metrics |
| **Weights & Biases** | Experiment tracking | Doesn't benchmark external APIs, enterprise-priced |
| **MLPerf** | Hardware benchmarks | Research-focused, no cost analysis, complex |
| **Ollama** | Local model runner | No benchmarking, no cloud comparison |
| **LiteLLM** | Unified API | Proxy only, no benchmarking |

### Gap Analysis
**Nobody offers:** Edge vs Cloud comparison + Cost analysis + Quality metrics + CI/CD integration in one CLI.

---

## Competitive Advantages

### Moats
1. **Benchmark datasets** - Curated, versioned test suites become industry standard (network effect)
2. **Community leaderboard** - User-submitted benchmarks create unique dataset (crowdsourcing moat)
3. **Hardware calibration data** - Performance profiles for 100+ GPU/CPU configs (data moat)
4. **Integration depth** - First-class support for Ollama, vLLM, TGI creates ecosystem lock-in

### Differentiation
- **Production-first:** Measures what matters (latency, cost, quality trade-offs), not academic metrics
- **Developer experience:** Single command to benchmark, not a Jupyter notebook
- **Actionable output:** "Use Gemma 4 for 80% of requests, fall back to Claude for complex ones"

---

## Technical Architecture

### Components
```
┌─────────────────────────────────────────────────────────────┐
│                        CLI Interface                         │
│  eaibench compare | benchmark | report | leaderboard        │
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│                     Benchmark Engine                         │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐   │
│  │  Task    │  │  Model   │  │  Metrics │  │   Cost   │   │
│  │  Runner  │  │  Adapter │  │  Scorer  │  │ Calculator│   │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘   │
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│                      Model Adapters                          │
│  ┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐           │
│  │ Ollama │  │ vLLM   │  │ OpenAI │  │Anthropic│           │
│  └────────┘  └────────┘  └────────┘  └────────┘           │
└─────────────────────────────────────────────────────────────┘
```

### Stack
- **Language:** Rust (CLI) + Python (benchmark engine, for ML ecosystem compat)
- **Local inference:** Ollama, llama.cpp, vLLM, MLX
- **Cloud SDKs:** OpenAI, Anthropic, Google AI, Mistral
- **Metrics:** ROUGE, BLEU, code-eval, sentence-transformers similarity
- **Output:** Markdown, HTML, JSON, CSV
- **Distribution:** Homebrew, pip, cargo, Docker

### Data Flow
1. User specifies models + task + dataset
2. Engine loads models (local) or configures clients (cloud)
3. Runs N iterations with warm-up, measures latency at p50/p95/p99
4. Scores outputs against ground truth or reference model
5. Calculates costs (API pricing + inferred compute costs)
6. Generates comparison report with recommendations

---

## Build Plan

### Phase 1: MVP (8 weeks)
**Goal:** CLI that compares 3 local + 3 cloud models on summarization task

- Week 1-2: Model adapter framework (Ollama, OpenAI, Anthropic)
- Week 3-4: Benchmark runner with latency measurement
- Week 5-6: ROUGE/BLEU scoring, cost calculator
- Week 7-8: CLI interface, markdown report output

**Deliverable:** `eaibench compare "gemma-4,claude-sonnet,gpt-4o"` produces useful report
**Validation:** 50 beta users run benchmarks, 10 share results publicly

### Phase 2: Production Ready (12 weeks)
**Goal:** Full-featured tool with CI integration and community leaderboard

- Weeks 9-12: Additional tasks (code-gen, RAG, classification)
- Weeks 13-16: Custom dataset support, hardware profiling
- Weeks 17-20: GitHub Actions integration, leaderboard site

**Deliverable:** Teams use in CI/CD, leaderboard has 500+ submissions
**Validation:** 500 weekly active users, 20 GitHub stars > 100

### Phase 3: Scale (6 months)
**Goal:** Standard tool for AI deployment decisions

- Enterprise features (private leaderboards, SSO)
- Managed benchmark-as-a-service (run benchmarks on our infra)
- Model recommendation engine ("Given your use case, use X")
- Integration with deployment platforms (Modal, Replicate, AWS)

---

## Risks & Challenges

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| **Cloud API rate limits** | High | Medium | Implement smart queuing, cache results, partner with providers |
| **Model proliferation** | Medium | Medium | Focus on top 20 models, community adapters for long tail |
| **Quality metrics are subjective** | High | Medium | Multiple metrics, user-defined criteria, human eval option |
| **Commoditization** | Medium | High | Move fast, build community data moat, integrate deeply with ecosystems |
| **Enterprise skepticism** | Medium | Medium | Case studies, open-source credibility, SOC2 for enterprise tier |

### Technical Challenges
- **Consistent hardware measurement:** Need to account for thermal throttling, background processes
- **Cost attribution for edge:** Calculating true cost of local inference is complex (amortized GPU, power)
- **Benchmark validity:** Ensuring benchmarks reflect real production workloads

---

## Monetization

### Pricing Model
| Tier | Price | Features |
|------|-------|----------|
| **Open Source** | Free | CLI, local benchmarks, public leaderboard |
| **Pro** | $29/mo | Custom datasets, private results, CI/CD integration, priority support |
| **Team** | $99/mo per seat | Team dashboards, shared benchmarks, API access |
| **Enterprise** | $499/mo+ | SSO, private leaderboard, dedicated support, SLA |

### Path to $1M ARR
- **Month 6:** 1,000 free users, 50 Pro ($1.5K MRR)
- **Month 12:** 5,000 free users, 200 Pro, 20 Teams ($11K MRR)
- **Month 18:** 15,000 free users, 500 Pro, 100 Teams, 5 Enterprise ($40K MRR)
- **Month 24:** 30,000 free users, 1,000 Pro, 300 Teams, 20 Enterprise ($83K MRR → $1M ARR)

### Revenue Accelerators
- **Managed benchmarks:** $0.10 per benchmark run on our infrastructure
- **Model vendor partnerships:** Referral fees from cloud providers
- **Training data:** Anonymized benchmark data valuable to model providers

---

## Verdict

# 🟢 BUILD

### Reasoning
1. **Clear pain point:** Every team evaluating AI models does ad-hoc benchmarking. Standardization is overdue.
2. **Perfect timing:** Edge models just became good enough, cost pressure is real, no incumbent owns this.
3. **Strong distribution:** CLI + open-source = organic growth. Developers share benchmarks naturally.
4. **Data moat potential:** Community leaderboard creates defensible asset.
5. **Clear path to revenue:** Free → Pro → Enterprise funnel works for dev tools.
6. **Technical feasibility:** Can build MVP in 8 weeks with existing libraries.

### Why Not Skip
- Not a crowded market (unlike observability, testing frameworks)
- Timing is ideal (edge models just reached quality threshold)
- Low competition means first-mover can establish standard

### Risks to Monitor
- Watch for Hugging Face or LMSys to ship production-focused tool
- Monitor cloud provider tooling (if OpenAI ships this, pivot)
- Ensure benchmarks remain credible (avoid gaming)

**Confidence: 8/10** — Clear problem, good timing, achievable MVP.
