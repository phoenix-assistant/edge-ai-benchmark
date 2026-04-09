"""Hardware detection for edge AI benchmarking."""

import platform
import subprocess

import psutil

from eaibench.models import HardwareInfo


def detect_hardware() -> HardwareInfo:
    system = platform.system()
    machine = platform.machine()
    cpu = platform.processor() or machine
    cores = psutil.cpu_count(logical=True)
    memory_gb = psutil.virtual_memory().total / (1024**3)

    gpu = None
    accelerator = None

    if system == "Darwin" and machine == "arm64":
        accelerator = "apple_silicon"
        try:
            result = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0:
                cpu = result.stdout.strip()
        except Exception:
            pass
        gpu = "Apple Silicon (integrated)"
    elif system == "Linux":
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10,
            )
            if result.returncode == 0:
                gpu = result.stdout.strip()
                accelerator = "cuda"
        except FileNotFoundError:
            pass

    return HardwareInfo(
        platform=f"{system} {platform.release()} ({machine})",
        cpu=cpu,
        cpu_cores=cores,
        memory_gb=memory_gb,
        gpu=gpu,
        accelerator=accelerator,
    )
