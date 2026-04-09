"""Tests for hardware detection."""

from eaibench.hardware import detect_hardware


def test_detect_hardware():
    hw = detect_hardware()
    assert hw.cpu_cores > 0
    assert hw.memory_gb > 0
    assert hw.platform != ""
