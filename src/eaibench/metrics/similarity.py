"""Semantic similarity metric."""


def compute_similarity(text1: str, text2: str) -> float:
    """Compute semantic similarity between two texts."""
    try:
        from sentence_transformers import SentenceTransformer, util
        model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = model.encode([text1, text2], convert_to_tensor=True)
        score = util.cos_sim(embeddings[0], embeddings[1]).item()
        return max(0.0, min(1.0, score))
    except ImportError:
        # Fallback: simple token overlap (Jaccard)
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        if not words1 or not words2:
            return 0.0
        intersection = words1 & words2
        union = words1 | words2
        return len(intersection) / len(union)
