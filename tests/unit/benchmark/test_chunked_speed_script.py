"""``benchmark/chunked_speed.py`` on a problem too small to time.

The run shows that the script works and that both fits give the same values. It has no target: speed is
measured by hand on a quiet host.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[3] / "benchmark/chunked_speed.py"


def test_a_small_run_records_both_fits_and_no_target(tmp_path: Path) -> None:
    out = tmp_path / "record.json"
    size = ["--n", "9000", "--p", "8", "--repeats", "1", "--threads", "2"]
    done = subprocess.run(
        [sys.executable, str(_SCRIPT), *size, "--json", str(out)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["machine"].keys() >= {"cpu_model", "physical_cores"}
    assert (record["points"], record["parameters"]) == (9000, 8)
    for side in (record["dense"], record["chunked"]):
        assert side["success"] is True
        assert side["seconds"] > 0.0
        assert side["peak_rss_bytes"] >= side["resident_before_bytes"] > 0
    assert record["largest_relative_difference"] <= 1e-8
    assert (record["target"], record["met"]) == (None, None)
