"""Run worker and SDK checks in a subprocess to isolate them from parser tests."""

import os
import subprocess
import sys
from pathlib import Path


def test_parallel_runtime_and_native_streaming():
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("parallel_checks.py"))],
        cwd=root,
        env=dict(os.environ, PYTHONPATH=str(root), DEPTHAI_TELEMETRY="0"),
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert result.returncode == 0, result.stdout + result.stderr
