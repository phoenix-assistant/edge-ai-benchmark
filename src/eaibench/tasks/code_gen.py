"""Code generation benchmark task."""

from eaibench.tasks.base import BaseTask
from eaibench.metrics.similarity import compute_similarity


SAMPLES = [
    {
        "prompt": "Write a Python function that checks if a string is a palindrome. Include type hints.",
        "reference": 'def is_palindrome(s: str) -> bool:\n    cleaned = s.lower().replace(" ", "")\n    return cleaned == cleaned[::-1]',
    },
    {
        "prompt": "Write a Python function to find the nth Fibonacci number using dynamic programming.",
        "reference": "def fibonacci(n: int) -> int:\n    if n <= 1:\n        return n\n    dp = [0, 1]\n    for i in range(2, n + 1):\n        dp.append(dp[-1] + dp[-2])\n    return dp[n]",
    },
    {
        "prompt": "Write a Python function that flattens a nested list of arbitrary depth.",
        "reference": "def flatten(lst: list) -> list:\n    result = []\n    for item in lst:\n        if isinstance(item, list):\n            result.extend(flatten(item))\n        else:\n            result.append(item)\n    return result",
    },
    {
        "prompt": "Write a Python function to merge two sorted lists into one sorted list.",
        "reference": "def merge_sorted(a: list, b: list) -> list:\n    result, i, j = [], 0, 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            result.append(a[i]); i += 1\n        else:\n            result.append(b[j]); j += 1\n    result.extend(a[i:])\n    result.extend(b[j:])\n    return result",
    },
    {
        "prompt": "Write a Python function that counts word frequencies in a string and returns a dictionary.",
        "reference": "def word_freq(text: str) -> dict[str, int]:\n    freq = {}\n    for word in text.lower().split():\n        freq[word] = freq.get(word, 0) + 1\n    return freq",
    },
]


class CodeGenTask(BaseTask):
    def get_samples(self, n: int) -> list[dict]:
        samples = []
        for i in range(min(n, len(SAMPLES))):
            s = SAMPLES[i % len(SAMPLES)]
            samples.append({
                "prompt": s["prompt"],
                "system": "You are a Python expert. Write clean, efficient code. Return only the function, no explanation.",
                "reference": s["reference"],
            })
        return samples

    def evaluate(self, output: str, reference: str) -> float:
        return compute_similarity(output, reference)
