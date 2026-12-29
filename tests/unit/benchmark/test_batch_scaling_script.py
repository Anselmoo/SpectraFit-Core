"""``scripts/bench_batch_scaling.py`` on a problem too small to time.

The run shows that the script works and that the results are the same at every
thread count. It has no target: speed is measured by hand on a quiet host.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts/bench_batch_scaling.py"


def test_a_small_run_records_equal_results_and_no_target(tmp_path: Path) -> None:
    out = tmp_path / "record.json"
    size = ["--spectra", "4", "--points", "200", "--repeats", "1", "--threads", "2"]
    done = subprocess.run(
        [sys.executable, str(_SCRIPT), *size, "--json", str(out)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    record = json.loads(out.read_text(encoding="utf-8"))
    assert [step["threads"] for step in record["steps"]] == [1, 2]
    assert record["digests_equal"] is True
    assert all(step["target"] is None and step["met"] is None for step in record["steps"])
