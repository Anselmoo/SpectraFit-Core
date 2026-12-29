#!/usr/bin/env python3
"""Check what the built wheels ask to be installed beside them.

A wheel of this package needs NumPy and pydantic at run time and nothing else. What an extra
asks for is free, except for a program that only the tests compare with: that must
not appear in a wheel at all, not even behind an extra.

Usage: ``python scripts/check_wheel_requirements.py <wheel or folder> ...``. Exit code 1 for a wheel
that asks for more, for a file that is no wheel, and for a folder without one. Only the
standard library is used, so the check runs in every build image.
"""

from __future__ import annotations

import email
import re
import sys
import zipfile
from pathlib import Path

RUNTIME = frozenset({"numpy", "pydantic"})
TESTS_ONLY = frozenset({"pybaselines"})


def problems(requirements: list[str]) -> list[str]:
    """What is wrong with the ``Requires-Dist`` lines of one wheel."""
    found = []
    needed = set()
    for line in requirements:
        match = re.match(r"[A-Za-z0-9._-]+", line)
        name = re.sub(r"[-_.]+", "-", match[0]).lower() if match else line
        if name in TESTS_ONLY:
            found.append(f"{line!r} is a dependency of the tests only")
        elif not re.search(r";.*\bextra\s*==", line):
            needed.add(name)
            if name not in RUNTIME:
                found.append(f"{line!r} is no run-time dependency of this package")
    found.extend(f"{name} is not asked for" for name in sorted(RUNTIME - needed))
    return found


def requirements_of(wheel: Path) -> list[str]:
    """The ``Requires-Dist`` lines in the metadata of a wheel."""
    with zipfile.ZipFile(wheel) as archive:
        (name,) = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
        text = archive.read(name).decode("utf-8")
    return email.message_from_string(text).get_all("Requires-Dist") or []


def main(arguments: list[str]) -> int:
    """Check every wheel that is named or lies in a named folder."""
    wheels: list[Path] = []
    for argument in arguments:
        path = Path(argument)
        wheels.extend(sorted(path.glob("*.whl")) if path.is_dir() else [path])
    if not wheels:
        print("ERROR check_wheel_requirements: no wheel to check", file=sys.stderr)
        return 1
    failed = False
    for wheel in wheels:
        try:
            wrong = problems(requirements_of(wheel))
        except (OSError, ValueError, zipfile.BadZipFile) as error:
            wrong = [f"cannot be read: {error}"]
        for problem in wrong:
            print(f"ERROR {wheel.name}: {problem}", file=sys.stderr)
        failed = failed or bool(wrong)
        if not wrong:
            print(f"{wheel.name}: requirements OK")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
