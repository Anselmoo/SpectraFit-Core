"""``mypy.stubtest`` holds ``_core.pyi`` to the built extension, without exceptions.

The comparison needs the built module, so it runs in the CI job
``lint:stubtest`` on the release build; this test keeps that job and its empty
allowlist in place. The package is not installed in the CI
environment, so the job has to name ``PYTHONPATH=python``: stubtest reports
success for a private module that it cannot find.
"""

from __future__ import annotations

import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def test_the_allowlist_is_empty() -> None:
    assert (_ROOT / "scripts/stubtest_allowlist.txt").read_bytes() == b""


def test_the_job_runs_stubtest_on_the_release_build() -> None:
    text = (_ROOT / ".gitlab/20-lint.yml").read_text(encoding="utf-8")
    job = re.split(r"\n(?=[a-z][\w:.-]*:\n)", text.split("\nlint:stubtest:\n", 1)[1])[0]
    assert re.search(
        r"\n\s*PYTHONPATH=python UV_CACHE_DIR=\S+ uv run --no-sync "
        r"--with mypy==[0-9.]+ python -m mypy\.stubtest spectrafit_core\._core \\\n"
        r"\s+--allowlist scripts/stubtest_allowlist\.txt\n",
        job,
    ), job
    # The build of a wheel, without the features that only the tests switch on.
    assert "build:ext:release" in job
    assert "allow_failure" not in job
