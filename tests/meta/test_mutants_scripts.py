"""The shell of the mutation tests, run with stand-ins for cargo and curl (no network).

The scripts of the jobs are taken from the CI configuration and run as GitLab runs
them: all entries in one bash that stops at the first error.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from tests.meta.test_develop_pytest_junit import _jobs
from tests.meta.test_mutants_summary import CRATE, MIXED, _run

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _stand_in(directory: Path, name: str, body: str) -> None:
    """Write an executable shell script.

    Args:
        directory (Path): Where to put it; created when missing.
        name (str): Its name.
        body (str): Its text after the first line.
    """
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(f"#!/usr/bin/env bash\n{body}\n")
    (directory / name).chmod(0o755)


def _bash(
    arguments: list[str],
    cwd: Path,
    tools: Path,
    **variables: str,
) -> subprocess.CompletedProcess[str]:
    """Run bash with the stand-ins in front of ``PATH``.

    Args:
        arguments (list[str]): Arguments of bash.
        cwd (Path): Working directory.
        tools (Path): Directory of the stand-ins.
        **variables (str): Environment on top of a clean one.

    Returns:
        subprocess.CompletedProcess[str]: The finished process.
    """
    path = f"{tools}:{os.environ['PATH']}"
    return subprocess.run(
        ["bash", *arguments],
        cwd=cwd,
        env={"PATH": path, "HOME": str(cwd), "TMPDIR": str(cwd), **variables},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


# --- run_mutants_shard.sh ---------------------------------------------------------------


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """A git repository with the scripts; its cargo hands out a finished run and logs."""
    if sys.platform == "darwin":
        pytest.skip("the script runs on Linux and needs timeout, which macOS does not have")
    root = tmp_path / "repository"
    (root / "scripts").mkdir(parents=True)
    for name in ("run_mutants_shard.sh", "mutants_summary.py"):
        shutil.copy(SCRIPTS / name, root / "scripts" / name)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    _run(tmp_path / "finished", MIXED)
    _stand_in(
        tmp_path / "tools",
        "cargo",
        f"""echo "$*" > {tmp_path}/arguments
echo "$TMPDIR $CARGO_HOME" > {tmp_path}/places
while [ "$1" != --output ]; do shift; done
cp -r {tmp_path}/finished/mutants.out "$2/"
[ -z "$HANG" ] || exec sleep 50
exit "$STATUS\"""",
    )
    return root


def _shard(repository: Path, **variables: str) -> tuple[int, dict[str, object]]:
    """Run shard 1 of 3 of the crate.

    Args:
        repository (Path): The fixture.
        **variables (str): Environment of the script.

    Returns:
        tuple[int, dict[str, object]]: Exit code and ``shard.json``.
    """
    done = _bash(
        ["scripts/run_mutants_shard.sh", CRATE, "1/3", "report"],
        repository,
        repository.parent / "tools",
        **{"HANG": "", "STATUS": "0", "CARGO_HOME": str(repository / ".cargo"), **variables},
    )
    record = json.loads((repository / "report" / f"{CRATE}-1-of-3" / "shard.json").read_text())
    return done.returncode, record


def test_a_shard_is_an_even_sample_of_one_crate(repository: Path) -> None:
    """Without round-robin a shard would be one corner of the crate."""
    assert _shard(repository)[0] == 0
    arguments = (repository.parent / "arguments").read_text()
    assert f"mutants --package {CRATE} --shard 1/3 --sharding round-robin " in arguments


@pytest.mark.parametrize("status", ["2", "3"])
def test_survivors_and_timeouts_leave_the_shard_green(repository: Path, status: str) -> None:
    code, record = _shard(repository, STATUS=status)
    assert (code, record["broken"]) == (0, None)


@pytest.mark.parametrize("status", ["1", "4"])
def test_the_status_of_cargo_mutants_reaches_the_record(repository: Path, status: str) -> None:
    code, record = _shard(repository, STATUS=status)
    assert code == 1
    assert record["broken"] == f"cargo-mutants ended with exit status {status}"


def test_a_shard_over_the_time_limit_is_broken(repository: Path) -> None:
    code, record = _shard(repository, HANG="1", MUTANTS_MAX_MINUTES="0.01")
    assert code == 1
    # GNU timeout reports 124 here, that of Ubuntu 26.04 (uutils) 137.
    ended = "cargo-mutants ended with exit status"
    assert record["broken"] in {f"{ended} 124", f"{ended} 137"}


def test_the_copies_are_beside_the_repository_and_removed(repository: Path) -> None:
    (repository / ".cargo").mkdir()
    _shard(repository, STATUS="4")
    copies, cargo_home = (Path(p) for p in (repository.parent / "places").read_text().split())
    assert copies.parent == cargo_home.parent
    assert copies.parent.parent == repository.parent
    assert not copies.parent.exists()


# --- install_cargo_mutants.sh -----------------------------------------------------------


def _install(tmp_path: Path, *, matching: bool) -> tuple[int, bool, bool]:
    """Install from a made-up archive.

    Args:
        tmp_path (Path): Empty directory.
        matching (bool): Whether the script names the checksum of that archive.

    Returns:
        tuple[int, bool, bool]: The exit code, whether cargo was called and whether
            the binary is there.
    """
    script = (SCRIPTS / "install_cargo_mutants.sh").read_text()
    pins = dict(line.split("=", 1) for line in script.splitlines() if line.startswith("MUTANTS_"))
    version, checksum = (pins[f"MUTANTS_{key}"].strip('"') for key in ("VERSION", "SHA256"))
    source = tmp_path / f"cargo-mutants-{version}"
    source.mkdir()
    (source / "Cargo.toml").touch()
    archive = tmp_path / "archive"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(source, source.name)
    if matching:
        script = script.replace(checksum, hashlib.sha256(archive.read_bytes()).hexdigest())
    (tmp_path / "install.sh").write_text(script)
    tools = tmp_path / "tools"
    _stand_in(tools, "curl", f'while [ "$1" != -o ]; do shift; done; cp {archive} "$2"')
    _stand_in(
        tools,
        "cargo",
        f"""touch {tmp_path}/called
while [ "$1" != --root ]; do shift; done
mkdir -p "$2/bin"; cp "$(type -P true)" "$2/bin/cargo-mutants\"""",
    )
    done = _bash(["install.sh"], tmp_path, tools, MUTANTS_ROOT=str(tmp_path / "root"))
    installed = (tmp_path / "root" / "bin" / "cargo-mutants").exists()
    return done.returncode, (tmp_path / "called").exists(), installed


def test_an_archive_with_another_checksum_is_never_built(tmp_path: Path) -> None:
    code, called, installed = _install(tmp_path, matching=False)
    assert code != 0
    assert not called
    assert not installed


def test_an_archive_with_the_named_checksum_is_built(tmp_path: Path) -> None:
    assert _install(tmp_path, matching=True) == (0, True, True)


# --- the request, from the manual job to the shards ---------------------------------------


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """A checkout with one crate of 14 shards, so three parts, and a second small one."""
    _stand_in(tmp_path / "scripts", "install_cargo_mutants.sh", 'mkdir -p "$MUTANTS_ROOT"')
    _stand_in(tmp_path / "scripts", "run_mutants_shard.sh", 'echo "shard: $*"')
    shutil.copy(SCRIPTS / "mutants_plan.py", tmp_path / "scripts")
    packages = {"spectrafit-a": 10, "spectrafit-solver": 1000}
    for crate in packages:
        (tmp_path / "crates" / crate).mkdir(parents=True)
        (tmp_path / "crates" / crate / "Cargo.toml").touch()
    listed = [{"package": crate} for crate, count in packages.items() for _ in range(count)]
    (tmp_path / "list.json").write_text(json.dumps(listed))
    _stand_in(tmp_path / "tools", "cargo", f"cat {tmp_path}/list.json")
    return tmp_path


def _job(name: str, checkout: Path, **variables: str) -> subprocess.CompletedProcess[str]:
    """Run the script of a CI job.

    Args:
        name (str): The job.
        checkout (Path): The fixture.
        **variables (str): Variables of the job.

    Returns:
        subprocess.CompletedProcess[str]: The finished process.
    """
    script = "\n".join(_jobs()[name]["script"])
    return _bash(
        ["-eo", "pipefail", "-c", script],
        checkout,
        checkout / "tools",
        CI_PROJECT_DIR=str(checkout),
        CI_PIPELINE_CREATED_AT="2026-12-05T01:02:03Z",
        **variables,
    )


def test_the_crate_and_the_part_asked_for_reach_the_shards(checkout: Path) -> None:
    asked = {"MUTATION_CRATE": "spectrafit-solver", "MUTATION_PART": "3"}
    assert _job("mutants:start", checkout, **asked).returncode == 0
    done = _job("mutants:plan", checkout)
    assert done.returncode == 0, done.stderr
    plan = json.loads((checkout / "mutants-plan.json").read_text())
    assert (plan["crate"], plan["part"], plan["shards"]) == (
        "spectrafit-solver",
        3,
        ["12/14", "13/14"],
    )
    second = _job("mutants:shard", checkout, CI_NODE_INDEX="2").stdout
    assert second == "shard: spectrafit-solver 13/14 mutants-report\n"
    third = _job("mutants:shard", checkout, CI_NODE_INDEX="3")
    assert (third.returncode, "nothing to do" in third.stdout) == (0, True)


def test_without_a_request_the_day_decides(checkout: Path) -> None:
    assert _job("mutants:start", checkout).returncode == 0
    assert _job("mutants:plan", checkout).returncode == 0
    assert (checkout / "mutants-plan.json").exists()


@pytest.mark.parametrize("lost", ["crate", "part", "both"])
def test_a_lost_request_stops_the_plan(checkout: Path, lost: str) -> None:
    """The turn of the day must not run in place of the crate somebody asked for."""
    _job("mutants:start", checkout, MUTATION_CRATE="spectrafit-solver")
    for name in ("crate", "part"):
        if lost in {name, "both"}:
            (checkout / "mutants-request" / name).unlink()
    assert _job("mutants:plan", checkout).returncode != 0
    assert not (checkout / "mutants-plan.json").exists()
