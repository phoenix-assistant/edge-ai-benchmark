"""ROUGE metric for summarization evaluation."""


def compute_rouge(hypothesis: str, reference: str) -> float:
    """Compute ROUGE-L F1 score between hypothesis and reference."""
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        scores = scorer.score(reference, hypothesis)
        return scores["rougeL"].fmeasure
    except ImportError:
        # Fallback: simple word overlap
        hyp_words = set(hypothesis.lower().split())
        ref_words = set(reference.lower().split())
        if not ref_words:
            return 0.0
        overlap = hyp_words & ref_words
        precision = len(overlap) / len(hyp_words) if hyp_words else 0
        recall = len(overlap) / len(ref_words)
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)
