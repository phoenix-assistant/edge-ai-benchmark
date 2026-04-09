"""Summarization benchmark task."""

from eaibench.tasks.base import BaseTask
from eaibench.metrics.rouge import compute_rouge


SAMPLES = [
    {
        "text": "Artificial intelligence has transformed numerous industries. In healthcare, AI assists in diagnosing diseases from medical images with accuracy rivaling expert physicians. In finance, machine learning algorithms detect fraudulent transactions in milliseconds. Transportation is being revolutionized by autonomous vehicles that use deep learning for perception and decision-making. Natural language processing enables virtual assistants to understand and respond to human queries. Despite these advances, challenges remain including bias in training data, energy consumption of large models, and the need for explainable AI in critical applications.",
        "reference": "AI transforms healthcare, finance, and transportation through medical imaging, fraud detection, and autonomous vehicles. NLP powers virtual assistants. Challenges include bias, energy use, and explainability.",
    },
    {
        "text": "Edge computing brings computation closer to data sources, reducing latency and bandwidth usage. Unlike cloud computing which processes data in centralized data centers, edge computing distributes processing to local devices. This is critical for IoT applications where real-time responses are necessary. Smart factories use edge computing for quality control, analyzing product images locally rather than sending them to the cloud. Autonomous vehicles process sensor data at the edge for split-second decisions. However, edge devices have limited computational resources compared to cloud infrastructure, requiring optimized models and efficient algorithms.",
        "reference": "Edge computing processes data locally instead of in the cloud, reducing latency. Used in IoT, smart factories, and autonomous vehicles. Limited resources require optimized models.",
    },
    {
        "text": "Large language models have grown exponentially in size and capability. GPT-3 with 175 billion parameters demonstrated emergent abilities in reasoning and code generation. Subsequent models like GPT-4 and Claude showed further improvements. However, running these models requires significant computational resources. This has sparked interest in smaller, efficient models that can run on edge devices. Models like Phi, Gemma, and Llama offer competitive performance at a fraction of the size. Quantization and distillation techniques further reduce model size while maintaining quality. The trend toward smaller models democratizes AI access.",
        "reference": "LLMs have grown in size and capability but require significant compute. Smaller models like Phi, Gemma, and Llama offer competitive performance on edge devices. Quantization and distillation help maintain quality at reduced size.",
    },
    {
        "text": "Benchmark suites for AI models evaluate performance across multiple dimensions. Traditional benchmarks focus on accuracy metrics like F1 score and perplexity. Modern benchmarks also consider latency, throughput, memory usage, and energy consumption. For edge deployment, inference speed and model size are critical metrics. Quality metrics include ROUGE for summarization, BLEU for translation, and pass@k for code generation. Cost analysis compares API pricing for cloud models against hardware costs for edge deployment. A comprehensive benchmark should balance all these factors to guide deployment decisions.",
        "reference": "AI benchmarks evaluate accuracy, latency, throughput, memory, and energy. Edge deployment prioritizes speed and size. Quality metrics include ROUGE, BLEU, and pass@k. Cost analysis compares cloud API vs edge hardware costs.",
    },
    {
        "text": "Apple Silicon has revolutionized on-device AI processing. The Neural Engine in M-series chips performs up to 15.8 trillion operations per second. This enables running billion-parameter models locally without cloud dependency. The unified memory architecture allows efficient model loading and inference. Combined with Core ML optimizations, developers can deploy sophisticated AI models on MacBooks and iPhones. The M4 chip further improves AI performance with enhanced Neural Engine and GPU capabilities. This positions Apple devices as viable edge AI platforms, reducing reliance on cloud APIs and improving privacy.",
        "reference": "Apple Silicon's Neural Engine enables on-device AI with 15.8 TOPS. Unified memory and Core ML optimize local model inference. M4 chip further improves AI performance, making Apple devices viable edge AI platforms with better privacy.",
    },
]


class SummarizationTask(BaseTask):
    def get_samples(self, n: int) -> list[dict]:
        samples = []
        for i in range(min(n, len(SAMPLES))):
            s = SAMPLES[i % len(SAMPLES)]
            samples.append({
                "prompt": f"Summarize the following text in 2-3 sentences:\n\n{s['text']}",
                "system": "You are a concise summarizer. Produce brief, accurate summaries.",
                "reference": s["reference"],
            })
        return samples

    def evaluate(self, output: str, reference: str) -> float:
        return compute_rouge(output, reference)
