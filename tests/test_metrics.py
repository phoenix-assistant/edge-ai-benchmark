"""Tests for metrics."""

from eaibench.metrics.rouge import compute_rouge
from eaibench.metrics.bleu import compute_bleu
from eaibench.metrics.similarity import compute_similarity


def test_rouge_identical():
    score = compute_rouge("the cat sat on the mat", "the cat sat on the mat")
    assert score > 0.9


def test_rouge_different():
    score = compute_rouge("hello world", "the cat sat on the mat")
    assert score < 0.5


def test_rouge_empty():
    score = compute_rouge("", "reference text")
    assert score == 0.0


def test_bleu_identical():
    score = compute_bleu("the cat sat on the mat", "the cat sat on the mat")
    assert score > 0.5


def test_similarity_identical():
    score = compute_similarity("the cat sat on the mat", "the cat sat on the mat")
    assert score > 0.9


def test_similarity_different():
    score = compute_similarity("hello", "completely different text about space")
    assert score < 0.8
