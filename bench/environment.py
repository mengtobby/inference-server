"""Collect machine metadata without identifying the user or host."""

import os
import platform
import subprocess


def git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def environment(dtype: str) -> dict[str, object]:
    import torch

    status = git("status", "--porcelain")
    return {
        "cpu": platform.processor() or platform.machine(),
        "cores": os.cpu_count(),
        "os": platform.system() + " " + platform.release(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "dtype": dtype,
        "git_sha": git("rev-parse", "HEAD"),
        "dirty": None if status == "unknown" else bool(status),
    }
