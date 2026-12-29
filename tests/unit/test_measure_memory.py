"""The memory that a script measures of itself is its own, not that of the process that starts it."""

import subprocess
import sys

import pytest

_CHILD = """
before = held_bytes()
block = bytearray(64 << 20)
print(peak_bytes() - before)
"""

_PARENT = """
import subprocess, sys
block = bytearray(256 << 20)
del block
subprocess.run([sys.executable, "-c", sys.argv[1]], check=True)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="needs the resource module")
def test_the_peak_of_the_parent_does_not_count(measure_memory: str) -> None:
    """A parent that held 256 MiB starts a script that takes 64 MiB."""
    run = subprocess.run(
        [sys.executable, "-c", _PARENT, measure_memory + _CHILD],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert 60 < int(run.stdout) / 2**20 < 80
