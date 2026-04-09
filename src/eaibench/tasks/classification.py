"""Classification benchmark task."""

from eaibench.tasks.base import BaseTask


SAMPLES = [
    {"text": "The stock market crashed today with the S&P 500 dropping 3%.", "label": "finance"},
    {"text": "Scientists discovered a new species of deep-sea fish near hydrothermal vents.", "label": "science"},
    {"text": "The Lakers won the championship in a thrilling overtime game.", "label": "sports"},
    {"text": "New legislation aims to regulate AI systems used in hiring decisions.", "label": "politics"},
    {"text": "Apple released its latest M4 MacBook Pro with improved Neural Engine.", "label": "technology"},
    {"text": "A magnitude 6.2 earthquake struck the Pacific coast early this morning.", "label": "science"},
    {"text": "The Federal Reserve announced another interest rate hike to combat inflation.", "label": "finance"},
    {"text": "Barcelona signed a new midfielder from the Brazilian league for €50 million.", "label": "sports"},
]

VALID_LABELS = {"finance", "science", "sports", "politics", "technology"}


class ClassificationTask(BaseTask):
    def get_samples(self, n: int) -> list[dict]:
        samples = []
        for i in range(min(n, len(SAMPLES))):
            s = SAMPLES[i % len(SAMPLES)]
            samples.append({
                "prompt": f"Classify the following text into one of these categories: {sorted(VALID_LABELS)}. Respond with only the category name.\n\nText: {s['text']}",
                "system": "You are a text classifier. Respond with exactly one word: the category.",
                "reference": s["label"],
            })
        return samples

    def evaluate(self, output: str, reference: str) -> float:
        cleaned = output.strip().lower().rstrip(".")
        if cleaned == reference:
            return 1.0
        if reference in cleaned:
            return 0.8
        return 0.0
