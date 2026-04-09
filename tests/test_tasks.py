"""Tests for benchmark tasks."""

from eaibench.tasks.summarization import SummarizationTask
from eaibench.tasks.code_gen import CodeGenTask
from eaibench.tasks.classification import ClassificationTask
from eaibench.tasks.extraction import ExtractionTask


def test_summarization_samples():
    task = SummarizationTask()
    samples = task.get_samples(3)
    assert len(samples) == 3
    assert "prompt" in samples[0]
    assert "reference" in samples[0]


def test_summarization_evaluate():
    task = SummarizationTask()
    score = task.evaluate("AI transforms healthcare and finance", "AI transforms healthcare and finance")
    assert score > 0.5


def test_code_gen_samples():
    task = CodeGenTask()
    samples = task.get_samples(2)
    assert len(samples) == 2


def test_classification_evaluate_exact():
    task = ClassificationTask()
    assert task.evaluate("finance", "finance") == 1.0


def test_classification_evaluate_contained():
    task = ClassificationTask()
    assert task.evaluate("The category is finance.", "finance") == 0.8


def test_classification_evaluate_wrong():
    task = ClassificationTask()
    assert task.evaluate("sports", "finance") == 0.0


def test_extraction_samples():
    task = ExtractionTask()
    samples = task.get_samples(3)
    assert len(samples) == 3


def test_extraction_evaluate_valid_json():
    task = ExtractionTask()
    import json
    ref = json.dumps({"person": "John", "org": "Acme"})
    output = '{"person": "John", "organization": "Acme"}'
    score = task.evaluate(output, ref)
    assert score > 0
