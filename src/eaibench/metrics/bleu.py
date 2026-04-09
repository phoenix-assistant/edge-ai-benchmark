"""BLEU metric for translation/generation evaluation."""


def compute_bleu(hypothesis: str, reference: str) -> float:
    """Compute BLEU score between hypothesis and reference."""
    try:
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        ref_tokens = reference.lower().split()
        hyp_tokens = hypothesis.lower().split()
        smoothie = SmoothingFunction().method1
        return sentence_bleu([ref_tokens], hyp_tokens, smoothing_function=smoothie)
    except ImportError:
        # Fallback: simple bigram overlap
        def bigrams(tokens):
            return set(zip(tokens[:-1], tokens[1:]))
        hyp_tokens = hypothesis.lower().split()
        ref_tokens = reference.lower().split()
        hyp_bi = bigrams(hyp_tokens)
        ref_bi = bigrams(ref_tokens)
        if not hyp_bi:
            return 0.0
        return len(hyp_bi & ref_bi) / len(hyp_bi)
