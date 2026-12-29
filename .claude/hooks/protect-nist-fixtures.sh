#!/usr/bin/env bash
set -euo pipefail

# PreToolUse — BLOCKING (exit 2).
# Guards python/oracles/nist_strd/** and its copy for the Rust tests against accidental edits.
#
# Context: NIST StRD (Statistical Reference Datasets) fixture files contain
# verbatim certified numerical data sourced from itl.nist.gov. Any
# "formatting improvement" or reformatting corrupts the V&V chain used to
# certify spectrafit's solver accuracy.
#
# These files must only change via a
# controlled fresh fetch from the NIST server — never by hand-editing.
#
# The only fields allowed to change (and only via fresh NIST fetch) are:
#   _RAW, CERTIFIED, START1, START2, RSS, DOF, N_OBS
#
# The way to update them is in .claude/skills/verification/references/nist.md.

_tmpf=$(mktemp)
trap 'rm -f "$_tmpf"' EXIT
cat > "$_tmpf"

HOOK_STDIN_FILE="$_tmpf" python3 - <<'PYEOF'
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def allow() -> None:
    raise SystemExit(0)


with open(os.environ["HOOK_STDIN_FILE"], encoding="utf-8") as _fh:
    raw = _fh.read().strip()

if not raw:
    allow()

try:
    payload = json.loads(raw)
except json.JSONDecodeError:
    allow()

tool_input = payload.get("tool_input", {}) if isinstance(payload, dict) else {}
path_value = (tool_input.get("file_path") or tool_input.get("path")) if isinstance(tool_input, dict) else None
if not isinstance(path_value, str):
    allow()

# Without this a detour such as audit/../nist_strd/ would pass
normalized = Path(os.path.normpath(path_value)).as_posix()

# A relative or an absolute path
COPY = "crates/spectrafit-solver/tests/fixtures/nist_strd_regression.json"
if "python/oracles/nist_strd/" not in normalized and not normalized.endswith(COPY):
    allow()

# It is a NIST fixture file — block the edit.
msg = (
    "[protect-nist-fixtures] BLOCKED: {path}\n"
    "\n"
    "  This file contains *verbatim NIST StRD certified data*\n"
    "  (itl.nist.gov). Editing it by hand corrupts the spectrafit V&V\n"
    "  chain (solver accuracy certification).\n"
    "\n"
    "  Its values change only via a fresh fetch from itl.nist.gov.\n"
    "\n"
    "  How to update them: .claude/skills/verification/references/nist.md"
).format(path=normalized)

print(msg, file=sys.stderr)
raise SystemExit(2)
PYEOF
