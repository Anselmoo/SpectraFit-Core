"""Guard: agent files name only agents, paths and a GitLab host that exist.

An agent file that routes to a deleted agent, or sends its reader to a moved
source file, fails silently: the agent runs and gives wrong directions. This
module reads every ``.claude/agents/*.md`` file and reports three kinds of
stale reference.

**Agent names.** A hyphenated lower-case name counts as a reference in four
places only: after a routing phrase ("route to", "belongs to", "escalate to",
"MUST NOT call", ...); in a table column headed "Route to", "Use instead" or
"belongs to"; alone in parentheses after "DO NOT USE" or "Not for"; and in
backticks directly before "agent", "skill" or "specialist". It must be an agent
in the same directory, a skill under ``.claude/skills/``, or an entry in
``EXTERNAL_AGENTS``.

**Paths.** A token with a slash counts when it starts at a tracked top-level
directory or ends in a source-file suffix. Without a source-file suffix it must
also stand in backticks, because prose uses slashes as "or". The path must
exist or be ignored by git (build output). Paths marked "if present" in the
same sentence are skipped.

**Host.** Every GitLab host must be the one that ``CLAUDE.md`` names.

Limits, chosen to avoid false alarms: a name outside those four places, a
one-word name, a bare file name without a directory, and a path with a
placeholder, variable or wildcard are not checked. Neither are commands, job
names and project slugs. A green run therefore means "no stale reference of
these kinds", not "every statement in the file is true".
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Agents that a file may name although the repository does not ship them. Add a
#: name here only if the agent file also says what to do when it is missing.
EXTERNAL_AGENTS: frozenset[str] = frozenset()

_NAME = r"[a-z][a-z0-9]*(?:-[a-z0-9]+)+"
_NAME_RE = re.compile(rf"(?<![\w./:-]){_NAME}(?![\w/:-]|\.\w)")
_LIST = rf"`?{_NAME}`?(?:(?:,\s*(?:or\s+|and\s+)?|\s+or\s+|\s+and\s+)`?{_NAME}`?)*"
_ROUTING_RE = re.compile(
    r"\b(?:routes? to|hands? (?:over )?to|handed (?:over )?to|belongs to|owned by|"
    rf"escalate to|MUST NOT call)\s+(?:the\s+)?({_LIST})",
    re.IGNORECASE,
)
_ROLE_RE = re.compile(rf"`({_NAME})`\s+(?:agent|skill|specialist)\b")
_NEGATIVE_RE = re.compile(r"(?:DO NOT USE|Not for)\b.*", re.DOTALL)
_PARENTHESISED_RE = re.compile(rf"\(`?({_NAME})`?\)")
_ROUTING_HEADER_RE = re.compile(r"route to|use instead|belongs to", re.IGNORECASE)

_SOURCE_SUFFIXES = (
    ".json",
    ".md",
    ".py",
    ".rs",
    ".sh",
    ".toml",
    ".ts",
    ".tsx",
    ".yaml",
    ".yml",
)
_PROJECT_DIR_RE = re.compile(r"\"?\$\{?CLAUDE_PROJECT_DIR\}?\"?/")
_URL_RE = re.compile(r"\bhttps?://\S+")
_TOKEN_RE = re.compile(r"[^\s`\"'()\[\],;|]+")
_NOT_LITERAL_RE = re.compile(r"[*<>{}$%~=…]")
_OPTIONAL_RE = re.compile(r"(?:(?!\.\s|\n\s*\n).)*?\b(?:if|when) present\b", re.DOTALL)

_HOST_RE = re.compile(r"(?<![\w.-])gitlab(?:\.[a-z0-9-]+)+", re.IGNORECASE)


def _git(root: Path, *args: str, stdin: str | None = None) -> list[str]:
    done = subprocess.run(
        ["git", "-C", str(root), *args],
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
    )
    # `check-ignore` exits 1 when nothing is ignored.
    assert done.returncode in {0, 1}, done.stderr
    return done.stdout.splitlines()


def _agent_files(root: Path) -> list[Path]:
    return sorted((root / ".claude" / "agents").glob("*.md"))


def _known_names(root: Path) -> set[str]:
    agents = {path.name.removesuffix(".md").removesuffix(".agent") for path in _agent_files(root)}
    skills = {path.parent.name for path in (root / ".claude" / "skills").glob("*/SKILL.md")}
    return agents | skills | EXTERNAL_AGENTS


def _table_names(text: str) -> set[str]:
    names: set[str] = set()
    columns: list[int] | None = None
    for line in text.splitlines():
        if not line.lstrip().startswith("|"):
            columns = None
            continue
        cells = line.strip().strip("|").split("|")
        if columns is None:
            columns = [i for i, cell in enumerate(cells) if _ROUTING_HEADER_RE.search(cell)]
            continue
        for i in columns:
            if i < len(cells):
                names.update(_NAME_RE.findall(cells[i]))
    return names


def _referenced_names(text: str) -> set[str]:
    names = _table_names(text)
    for block in re.split(r"\n\s*\n|\n(?=\s*(?:[-|*#]|\d+\.)\s)|\n(?=\w+:\s)", text):
        for match in _ROUTING_RE.finditer(block):
            names.update(_NAME_RE.findall(match.group(1)))
        names.update(_ROLE_RE.findall(block))
        for negative in _NEGATIVE_RE.findall(block):
            names.update(_PARENTHESISED_RE.findall(negative))
    return names


def _referenced_paths(text: str, top_level: set[str]) -> set[str]:
    text = _URL_RE.sub(" ", _PROJECT_DIR_RE.sub("", text))
    code = [match.span() for match in re.finditer(r"`[^`\n]+`", text)]
    paths: set[str] = set()
    for match in _TOKEN_RE.finditer(text):
        token = re.sub(r":\d+(?:-\d+)?$", "", match.group().rstrip(".:"))
        if "/" not in token.rstrip("/") or token.startswith("/") or _NOT_LITERAL_RE.search(token):
            continue
        is_source = token.endswith(_SOURCE_SUFFIXES)
        in_code = any(start <= match.start() < end for start, end in code)
        if not is_source and not (in_code and token.split("/")[0] in top_level):
            continue
        if not _OPTIONAL_RE.match(text, match.end()):
            paths.add(token)
    return paths


def _hosts(text: str) -> set[str]:
    hosts = {match.group().lower() for match in _HOST_RE.finditer(text)}
    return {host for host in hosts if not host.endswith(_SOURCE_SUFFIXES)}


def find_stale_references(root: Path) -> list[str]:
    """Return one ``file: kind: reference`` line per stale reference."""
    tracked = _git(root, "ls-files")
    top_level = {path.split("/")[0] for path in tracked if "/" in path}
    known = _known_names(root)
    allowed_hosts = _hosts((root / "CLAUDE.md").read_text(encoding="utf-8"))
    stale: list[str] = []
    for path in _agent_files(root):
        text = path.read_text(encoding="utf-8")
        missing = sorted(p for p in _referenced_paths(text, top_level) if not (root / p).exists())
        ignored = set(_git(root, "check-ignore", "--stdin", stdin="\n".join(missing)))
        stale += [f"{path.name}: agent: {n}" for n in sorted(_referenced_names(text) - known)]
        stale += [f"{path.name}: path: {p}" for p in missing if p not in ignored]
        stale += [f"{path.name}: host: {h}" for h in sorted(_hosts(text) - allowed_hosts)]
    return stale


def test_agent_files_name_only_what_exists() -> None:
    """No shipped agent file holds a stale agent name, path or GitLab host."""
    assert _agent_files(REPO_ROOT), "no agent files found: this guard would check nothing"
    stale = find_stale_references(REPO_ROOT)
    assert not stale, "stale references in .claude/agents:\n  " + "\n  ".join(stale)


def test_claude_md_names_one_gitlab_host() -> None:
    """The host rule needs exactly one reference value."""
    assert len(_hosts((REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8"))) == 1


def _tiny_repo(root: Path, agent_text: str) -> Path:
    files = {
        "CLAUDE.md": "Use gitlab.example.org.\n",
        ".gitignore": "web/node_modules/\n",
        "web/app.ts": "",
        ".claude/skills/web-stream/SKILL.md": "",
        ".claude/agents/other-agent.md": "",
        ".claude/agents/probe.agent.md": agent_text,
    }
    for name, content in files.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    return root


def test_each_rule_finds_a_stale_reference(tmp_path: Path) -> None:
    """One stale reference per rule is reported, and nothing else."""
    text = (
        "description: Reads. DO NOT USE for: plans (gone-one).\n\n"
        "Route to `gone-two` or gone-three.\n\n"
        "The `gone-four` agent helps.\n\n"
        "| Goal | Use instead |\n|---|---|\n| fix | gone-five |\n\n"
        "Read `src/types.rs`, `web/gone/` and web/gone.ts on gitlab.example.com.\n"
    )
    assert find_stale_references(_tiny_repo(tmp_path, text)) == [
        "probe.agent.md: agent: gone-five",
        "probe.agent.md: agent: gone-four",
        "probe.agent.md: agent: gone-one",
        "probe.agent.md: agent: gone-three",
        "probe.agent.md: agent: gone-two",
        "probe.agent.md: path: src/types.rs",
        "probe.agent.md: path: web/gone.ts",
        "probe.agent.md: path: web/gone/",
        "probe.agent.md: host: gitlab.example.com",
    ]


def test_near_misses_are_not_reported(tmp_path: Path) -> None:
    """Existing targets, tool names, placeholders and build output stay quiet."""
    text = (
        "Route to web-stream or `other-agent`. A read-only agent (non-blocking).\n\n"
        "| Log | Use instead |\n|---|---|\n| `cargo-clippy` missing | web-stream |\n\n"
        "Read `web/app.ts:12`, `web/node_modules/`, `web/<name>.ts`, `web/*.tsx`,\n"
        "`target/out/lcov.info`, web/docs prose and `group/project` on\n"
        "gitlab.example.org, see https://docs.gitlab.com/ci/x.md and .gitlab.yml.\n\n"
        "Read `web/OPTIONAL.md` if present.\n"
    )
    assert find_stale_references(_tiny_repo(tmp_path, text)) == []
