"""Extraction benchmark task."""

import json
from eaibench.tasks.base import BaseTask


SAMPLES = [
    {
        "text": "John Smith, CEO of Acme Corp, announced on March 15, 2024 that the company would invest $500 million in AI research. The headquarters in San Francisco will house the new AI lab.",
        "reference": {"person": "John Smith", "organization": "Acme Corp", "date": "March 15, 2024", "amount": "$500 million", "location": "San Francisco"},
    },
    {
        "text": "Dr. Sarah Chen published her findings in Nature on January 8, 2024. The research from MIT showed that the new drug reduced symptoms by 67% in clinical trials involving 1,200 patients.",
        "reference": {"person": "Dr. Sarah Chen", "organization": "MIT", "date": "January 8, 2024", "percentage": "67%", "count": "1,200"},
    },
    {
        "text": "Tesla reported Q3 2024 revenue of $25.2 billion, up 8% year-over-year. CEO Elon Musk said the Austin, Texas Gigafactory produced 500,000 vehicles in the quarter.",
        "reference": {"person": "Elon Musk", "organization": "Tesla", "revenue": "$25.2 billion", "growth": "8%", "location": "Austin, Texas", "count": "500,000"},
    },
    {
        "text": "Amazon Web Services launched 3 new regions in Tokyo, Mumbai, and São Paulo on February 20, 2024, adding 12 availability zones and supporting over 200 services.",
        "reference": {"organization": "Amazon Web Services", "locations": ["Tokyo", "Mumbai", "São Paulo"], "date": "February 20, 2024", "zones": "12", "services": "200"},
    },
    {
        "text": "The European Union fined Google €4.3 billion on July 18, 2024 for antitrust violations related to Android. Competition Commissioner Margrethe Vestager called it a landmark case.",
        "reference": {"person": "Margrethe Vestager", "organization": ["European Union", "Google"], "amount": "€4.3 billion", "date": "July 18, 2024"},
    },
]


class ExtractionTask(BaseTask):
    def get_samples(self, n: int) -> list[dict]:
        samples = []
        for i in range(min(n, len(SAMPLES))):
            s = SAMPLES[i % len(SAMPLES)]
            samples.append({
                "prompt": f"Extract all named entities, dates, numbers, and key facts from this text as JSON:\n\n{s['text']}",
                "system": "You are an information extraction system. Return a flat JSON object with labeled fields.",
                "reference": json.dumps(s["reference"]),
            })
        return samples

    def evaluate(self, output: str, reference: str) -> float:
        try:
            ref_data = json.loads(reference)
        except json.JSONDecodeError:
            return 0.0

        # Extract JSON from output
        try:
            # Try to find JSON in output
            start = output.find("{")
            end = output.rfind("}") + 1
            if start >= 0 and end > start:
                out_data = json.loads(output[start:end])
            else:
                return 0.1  # Partial credit for attempting
        except json.JSONDecodeError:
            return 0.1

        # Score based on how many reference values appear in output
        ref_values = set()
        for v in ref_data.values():
            if isinstance(v, list):
                ref_values.update(str(x).lower() for x in v)
            else:
                ref_values.add(str(v).lower())

        out_str = json.dumps(out_data).lower()
        matches = sum(1 for v in ref_values if v in out_str)
        return matches / len(ref_values) if ref_values else 0.0
