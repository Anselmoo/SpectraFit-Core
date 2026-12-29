"""Tests for scripts/mutants_plan.py, which picks the crate and the shards of a run."""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import mutants_plan as mp

DAY = dt.date(2026, 12, 5)
SMALL = {"spectrafit-a": 10, "spectrafit-solver": 1000}
"""One shard for the first crate; 14 shards, so three parts, for the second."""


def test_a_shard_is_sized_by_the_time_of_a_mutant() -> None:
    # Two at a time for 75 minutes: 300 mutants of 30 s, 75 of 120 s.
    assert mp.shard_count("spectrafit-a", 300) == 1
    assert mp.shard_count("spectrafit-a", 301) == 2
    assert mp.shard_count("spectrafit-solver", 75) == 1
    assert mp.shard_count("spectrafit-solver", 76) == 2
    assert mp.shard_count("spectrafit-a", 0) == 1


def test_the_parts_of_a_crate_hold_every_shard_once() -> None:
    plans = [mp.make_plan(SMALL, "spectrafit-solver", part, DAY) for part in ("1", "2", "3")]
    assert [len(plan["shards"]) for plan in plans] == [6, 6, 2]
    assert [shard for plan in plans for shard in plan["shards"]] == [f"{k}/14" for k in range(14)]
    assert all((plan["parts"], plan["mutants"]) == (3, 1000) for plan in plans)


def test_consecutive_days_go_through_all_turns() -> None:
    turns = mp.list_turns(SMALL)
    assert turns == [("spectrafit-a", 1), *(("spectrafit-solver", part) for part in (1, 2, 3))]
    plans = [mp.make_plan(SMALL, "", "", DAY + dt.timedelta(days=n)) for n in range(len(turns))]
    assert sorted((plan["crate"], plan["part"]) for plan in plans) == turns


def test_a_crate_asked_for_does_not_depend_on_the_day() -> None:
    plans = [
        mp.make_plan(SMALL, "spectrafit-solver", "", DAY + dt.timedelta(days=n)) for n in range(4)
    ]
    assert all(plan["part"] == 1 for plan in plans)


@pytest.mark.parametrize(
    ("crate", "part", "reason"),
    [
        ("spectrafit-b", "", "no crate 'spectrafit-b'"),
        ("spectrafit-solver", "4", "parts 1 to 3"),
        ("spectrafit-solver", "0", "parts 1 to 3"),
        ("spectrafit-solver", "x", "parts 1 to 3"),
        ("", "2", "needs a crate"),
    ],
)
def test_a_request_that_cannot_be_met_is_refused(crate: str, part: str, reason: str) -> None:
    with pytest.raises(mp.PlanError, match=reason):
        mp.make_plan(SMALL, crate, part, DAY)


def _workspace(tmp_path: Path, packages: list[str]) -> list[str]:
    """Write two crates and a list of mutants.

    Args:
        tmp_path (Path): Empty directory.
        packages (list[str]): Package of each mutant.

    Returns:
        list[str]: Arguments of ``make`` for them.
    """
    for crate in ("spectrafit-a", "spectrafit-b"):
        (tmp_path / "crates" / crate).mkdir(parents=True)
        (tmp_path / "crates" / crate / "Cargo.toml").touch()
    (tmp_path / "list.json").write_text(json.dumps([{"package": name} for name in packages]))
    return [
        "make",
        f"--mutants={tmp_path / 'list.json'}",
        f"--crates-dir={tmp_path / 'crates'}",
        f"--date={DAY}",
        f"--json={tmp_path / 'plan.json'}",
    ]


def test_make_writes_the_plan_and_shard_hands_it_out(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    make = _workspace(tmp_path, ["spectrafit-b"] * 301)
    assert mp.main([*make, "--crate=spectrafit-b", "--part="]) == 0
    assert "spectrafit-b, part 1 of 1: shards 0/2, 1/2 of 301 mutants" in capsys.readouterr().out
    printed = []
    for index in range(1, mp.RUN_SHARDS + 1):
        assert mp.main(["shard", f"--plan={tmp_path / 'plan.json'}", f"--index={index}"]) == 0
        printed.append(capsys.readouterr().out)
    assert printed == ["spectrafit-b 0/2\n", "spectrafit-b 1/2\n", "", "", "", ""]


def test_turns_lists_every_turn_of_the_schedule(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    make = _workspace(tmp_path, ["spectrafit-b"] * 301)
    assert mp.main(["turns", *make[1:3]]) == 0
    assert capsys.readouterr().out == (
        "spectrafit-a: 0 mutants, 1 shards, 1 parts\n"
        "spectrafit-b: 301 mutants, 2 shards, 1 parts\n"
        "2 turns\n"
    )


def test_a_mutant_outside_the_crates_is_an_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert mp.main(_workspace(tmp_path, ["spectrafit-a", "other"])) == 1
    assert "mutants outside" in capsys.readouterr().err
    assert not (tmp_path / "plan.json").exists()


def test_every_crate_of_the_repository_has_a_turn(tmp_path: Path) -> None:
    (tmp_path / "list.json").write_text("[]")
    mutants = mp.count_mutants(tmp_path / "list.json", ROOT / "crates")
    directories = {path.name for path in (ROOT / "crates").iterdir() if path.is_dir()}
    assert {crate for crate, _part in mp.list_turns(mutants)} == directories
    assert set(mp.SECONDS_PER_MUTANT) <= directories
