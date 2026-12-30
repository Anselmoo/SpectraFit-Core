"""Structure checks for the GitHub CI and the review workflow.

The CI once tested Linux/CPython 3.13 only, while the classifiers promise macOS, Windows and
``requires-python >=3.13`` (so 3.14) -- ``test-matrix`` covers the rest.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

_WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"


def _load(name: str) -> dict:
    return yaml.safe_load((_WORKFLOWS / name).read_text())


def test_test_matrix_covers_every_platform_and_python() -> None:
    include = _load("ci.yml")["jobs"]["test-matrix"]["strategy"]["matrix"]["include"]
    pairs = {(leg["os"], leg["python-version"]) for leg in include}
    for os_ in ("macos-latest", "windows-latest"):
        for py in ("3.13", "3.14"):
            assert (os_, py) in pairs, f"missing {os_} / {py}"
    assert ("ubuntu-latest", "3.14") in pairs
    assert any(leg["os"] == "ubuntu-latest" and leg["scope"] == "full" for leg in include)


def test_no_workflow_step_or_job_runs_on_cancel() -> None:
    """``always()`` keeps a cancelled run alive, which blocks the concurrency group.

    Every ``ci-${{ github.ref }}`` run cancelled by a newer push kept executing
    its ``if: always()`` summary steps (and the ``coverage-atlas-fused`` job),
    so the new run sat at "Expected — waiting for status" on the required
    ``lint`` check. ``!cancelled()`` still runs after a failure, not after a
    cancel.
    """
    offenders = [
        f"{path.name}:{lineno}"
        for path in sorted(_WORKFLOWS.glob("*.yml"))
        for lineno, line in enumerate(path.read_text().splitlines(), start=1)
        if "always()" in line and not line.lstrip().startswith("#")
    ]
    assert not offenders, f"use !cancelled() instead of always(): {offenders}"


def _review() -> tuple[dict, dict]:
    """The review job and its step that runs the action."""
    job = _load("review.yml")["jobs"]["review"]
    (step,) = [s for s in job["steps"] if s["uses"].startswith("Anselmoo/pr-review-gate@")]
    return job, step


def test_exactly_one_workflow_reviews_a_pull_request() -> None:
    """Two reviewers bill twice, and one can take the comment of the other for its own."""
    texts = {path.name: path.read_text(encoding="utf-8") for path in _WORKFLOWS.glob("*.yml")}
    assert [name for name, text in texts.items() if "pr-review-gate@" in text] == ["review.yml"]
    assert [
        name
        for name, text in texts.items()
        if "claude-code-action@" in text and re.search(r"(?m)^  pull_request:", text)
    ] == []


def test_the_review_searches_with_sonnet_and_opus_only_checks() -> None:
    """Opus looks at serious findings, or at a whole pull request with the label for it."""
    inputs = _review()[1]["with"]
    assert "opus" not in inputs.get("model", "claude-sonnet-5-6")
    assert inputs.get("second_opinion", "label") in {"label", "never"}


def test_the_review_signs_in_without_a_stored_key() -> None:
    job, step = _review()
    assert re.fullmatch(r"Anselmoo/pr-review-gate@[0-9a-f]{40}", step["uses"])
    assert job["permissions"]["id-token"] == "write"
    assert job["permissions"]["contents"] == "read"
    inputs = step["with"]
    assert not {"anthropic_api_key", "claude_code_oauth_token"} & inputs.keys()
    identifiers = {name: value for name, value in inputs.items() if name.startswith("anthropic_")}
    assert len(identifiers) == 4
    for name, value in identifiers.items():
        assert value == f"${{{{ secrets.{name.upper()} }}}}"


def test_the_review_skips_the_sync_and_the_update_bot_alike_in_both_places() -> None:
    """The condition starts a run after a push for these authors only, the input lets them pass."""
    job, step = _review()
    listed = re.search(r"fromJSON\('(\[[^']*\])'\)", job["if"])
    assert listed is not None
    skipped = step["with"]["skip_authors"].split(",")
    assert json.loads(listed[1]) == skipped
    assert sorted(skipped) == ["renovate[bot]", "spectrafit-core-sync[bot]"]


def test_the_agent_that_reviews_exists() -> None:
    """The action goes on without a missing agent and only mentions it in the comment."""
    for line in _review()[1]["with"]["agents"].splitlines():
        name = line.partition(":")[0].strip()
        folder = _WORKFLOWS.parents[1] / ".claude" / "agents"
        assert (folder / f"{name}.agent.md").is_file(), name


def test_macos_job_runs_the_tests_of_the_exponential_backend() -> None:
    """Only macOS compiles the Accelerate backend, so only a macOS job can test it."""
    job = _load("ci.yml")["jobs"]["macos-check"]
    assert job["runs-on"] == "macos-latest"
    commands = [step.get("run", "").strip() for step in job["steps"]]
    assert "cargo test --locked -p spectrafit-models --lib math_backend::tests" in commands
    # A filter that matches nothing passes, so the test has to be where the filter looks.
    source = _WORKFLOWS.parents[1] / "crates" / "spectrafit-models" / "src" / "math_backend.rs"
    tests = source.read_text(encoding="utf-8").partition("mod tests {")[2]
    assert "fn pieces_have_the_bits_of_the_whole_slice()" in tests


def test_every_workflow_installs_uv_with_the_pinned_action() -> None:
    """One commit of the action everywhere, and no script piped from the network into a shell."""
    texts = {path.name: path.read_text(encoding="utf-8") for path in _WORKFLOWS.glob("*.yml")}
    assert [
        name for name, text in texts.items() if re.search(r"curl[^\n]*\|\s*(ba)?sh", text)
    ] == []
    uses = {
        name: re.findall(r"uses: astral-sh/setup-uv@(\S+)", text) for name, text in texts.items()
    }
    pins = {pin for found in uses.values() for pin in found}
    assert len(pins) == 1
    assert re.fullmatch(r"[0-9a-f]{40}", pins.pop())
    runs_uv = {
        name for name, text in texts.items() if re.search(r"(?m)^[^#\n]*\buv (run|sync)\b", text)
    }
    assert {name for name in runs_uv if not uses[name]} == set()
