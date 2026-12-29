"""What the tests put on ``PATH`` when they run a step of a workflow on this machine.

The steps are written for the Linux runners. macOS has no ``sha256sum``, and without a substitute the
same steps would fail there for a reason that has nothing to do with them.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

_SHA256SUM = '''\
#!{python} -I
"""``sha256sum`` for ``[--] FILE...`` and ``--strict --check LIST``, with the output of GNU."""
import hashlib
import re
import sys

words = [word for word in sys.argv[1:] if word != "--"]
options = {{word for word in words if word.startswith("--")}}
files = [word for word in words if word not in options]
if options not in (set(), {{"--check", "--strict"}}) or not files:
    sys.exit(f"sha256sum: this substitute does not know {{words}}")


def digest(name):
    with open(name, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


bad = 0
if not options:
    for name in files:
        try:
            print(f"{{digest(name)}}  {{name}}")
        except OSError as exc:
            bad = 1
            print(f"sha256sum: {{name}}: {{exc.strerror}}", file=sys.stderr)
    sys.exit(bad)
good = 0
for line in open(files[0], encoding="utf-8").read().splitlines():
    found = re.fullmatch(r"([0-9a-fA-F]{{64}}) [ *](.+)", line)
    if not found:
        bad += 1
        continue
    try:
        same = digest(found[2]) == found[1].lower()
        print(f"{{found[2]}}: {{'OK' if same else 'FAILED'}}")
    except OSError as exc:
        same = False
        print(f"sha256sum: {{found[2]}}: {{exc.strerror}}", file=sys.stderr)
        print(f"{{found[2]}}: FAILED open or read")
    good += same
    bad += not same
sys.exit(1 if bad or not good else 0)
'''


def write_sha256sum(folder: Path) -> Path:
    """Write the substitute into ``folder`` and return its path."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "sha256sum"
    path.write_text(_SHA256SUM.format(python=sys.executable), encoding="utf-8")
    path.chmod(0o755)
    return path


def search_path(folder: Path, base: str = "/usr/bin:/bin") -> str:
    """Return a ``PATH`` that has every program the steps need.

    Args:
        folder: Where a substitute may be written; it is searched last.
        base: The ``PATH`` of the test.

    Returns:
        ``base``, with ``folder`` behind it if ``base`` has no ``sha256sum``.
    """
    if shutil.which("sha256sum", path=base):
        return base
    write_sha256sum(folder)
    return f"{base}{os.pathsep}{folder}"
