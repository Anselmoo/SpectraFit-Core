#!/usr/bin/env python3
"""Stop a poe task with one sentence when the access it needs is missing.

Some tasks run on the maintainers' benchmark host or compare the primary repository with the GitHub
mirror. The repository is public, so others see these tasks too. They run this script first, which
asks for the access without ever waiting for a password:

* ``server``: the host named by ``REMOTE``, in the environment or in ``.env``, answers over ssh;
* ``repositories``: the git remote ``gitlab`` and the mirror (the remote ``github``, or its public
  address) both answer.

Standard library only, because the tasks start it with the plain ``python3``.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

MIRROR_URL = "https://github.com/Anselmoo/SpectraFit-Core.git"
"""The address of the mirror where no remote ``github`` is set up."""

TIMEOUT = 60
"""So long a host may take to answer, in seconds."""


def bench_host() -> str:
    """Read the benchmark host as ``scripts/remote_bench.sh`` does; empty if there is none."""
    host = os.environ.get("REMOTE", "")
    env_file = Path(".env")
    if not host and env_file.is_file():
        found = re.findall(r"(?m)^[ \t]*REMOTE[ \t]*=[ \t]*(.*)$", env_file.read_text("utf-8"))
        host = found[-1].strip().strip("\"'") if found else ""
    return host


def answers(*command: str) -> bool:
    """Tell whether a command succeeds in time and without asking for anything."""
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    env.setdefault("GIT_SSH_COMMAND", "ssh -o BatchMode=yes -o ConnectTimeout=15")
    try:
        done = subprocess.run(
            command,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            timeout=TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


def missing(need: str) -> str | None:
    """Say what is missing for ``need``, or return None if everything answers."""
    if need == "server":
        host = bench_host()
        if host and answers("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, "true"):
            return None
        return "it needs ssh access to the benchmark host that REMOTE names in .env"
    if not answers("git", "ls-remote", "--heads", "gitlab"):
        return "it needs access to the primary repository as the git remote gitlab"
    has_remote = answers("git", "remote", "get-url", "github")
    if not answers("git", "ls-remote", "--heads", "github" if has_remote else MIRROR_URL):
        return "it needs access to the GitHub mirror"
    return None


def main(argv: list[str]) -> int:
    """Return 0 if the access is there, else print one sentence and return 1; 2 for a wrong call."""
    if argv not in (["server"], ["repositories"]):
        print("usage: need_access.py server|repositories", file=sys.stderr)
        return 2
    reason = missing(argv[0])
    if reason is None:
        return 0
    print(f"This task is for maintainers: {reason}.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
