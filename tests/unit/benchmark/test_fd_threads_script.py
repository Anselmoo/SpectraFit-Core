"""``scripts/bench_fd_threads.py`` on a problem too small to time.

The run shows that the script works and that the results are the same at every
thread count. It has no target: speed is measured by hand on a quiet host.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts/bench_fd_threads.py"


def test_a_small_run_records_equal_results_and_no_target(tmp_path: Path) -> None:
    out = tmp_path / "record.json"
    size = ["--points", "300", "--repeats", "1", "--threads", "1", "2"]
    done = subprocess.run(
        [sys.executable, str(_SCRIPT), *size, "--json", str(out)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    record = json.loads(out.read_text(encoding="utf-8"))
    assert [timing["threads"] for timing in record["timings"]] == [1, 2]
    assert record["columns"] == 25
    assert record["equal_results"] is True
    assert (record["target"], record["met"]) == (None, None)
