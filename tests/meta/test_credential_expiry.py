"""Tests for scripts/credential_expiry.py, against a fake GitLab API (no network)."""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import credential_expiry as ce

API = "https://gitlab.example.invalid/api/v4"
PROJECT = "group/project"
TODAY = dt.date(2026, 12, 5)


class FakeGitLab:
    """Answers /personal_access_tokens/self and the issues endpoints; records calls."""

    def __init__(
        self,
        token: tuple[int, object] = (
            200,
            {"name": "backport", "expires_at": "2027-06-01", "active": True},
        ),
        issues: list[dict[str, object]] | None = None,
        create_status: int = 201,
    ) -> None:
        self.token = token
        self.issues = issues or []
        self.create_status = create_status
        self.calls: list[tuple[str, str, dict[str, object] | None]] = []

    def __call__(self, method: str, url: str, body: dict[str, object] | None) -> tuple[int, object]:
        self.calls.append((method, url, body))
        if url.endswith("/personal_access_tokens/self"):
            return self.token
        if method == "GET":
            return 200, self.issues
        return self.create_status, {}

    @property
    def created(self) -> list[dict[str, object] | None]:
        return [body for method, _url, body in self.calls if method == "POST"]


def _expiring(date: str) -> FakeGitLab:
    return FakeGitLab(token=(200, {"name": "backport", "expires_at": date, "active": True}))


def test_far_expiry_opens_nothing() -> None:
    fake = FakeGitLab()
    summary = ce.check(API, PROJECT, TODAY, 30, fake)
    assert "2027-06-01" in summary
    assert fake.created == []


def test_no_expiry_opens_nothing() -> None:
    fake = FakeGitLab(token=(200, {"name": "backport", "expires_at": None, "active": True}))
    assert "no expiry" in ce.check(API, PROJECT, TODAY, 30, fake)
    assert fake.created == []


@pytest.mark.parametrize(
    ("date", "opens"),
    [("2027-01-04", True), ("2027-01-05", False), ("2026-12-05", True)],
)
def test_issue_opens_within_the_lead_time(date: str, opens: bool) -> None:
    fake = _expiring(date)
    ce.check(API, PROJECT, TODAY, 30, fake)
    assert bool(fake.created) is opens


def test_issue_carries_title_body_and_labels() -> None:
    fake = _expiring("2026-12-20")
    summary = ce.check(API, PROJECT, TODAY, 30, fake)
    assert "opened an issue" in summary
    (body,) = fake.created
    assert body is not None
    assert body["title"] == "Credential backport expires on 2026-12-20: renew it"
    assert "in 15 days" in str(body["description"])
    assert body["labels"] == "ci,credentials"
    assert fake.calls[-1][1] == f"{API}/projects/group%2Fproject/issues"


def test_existing_open_issue_is_not_duplicated() -> None:
    fake = _expiring("2026-12-20")
    fake.issues = [{"title": "Credential backport expires on 2026-12-20: renew it"}]
    assert "already open" in ce.check(API, PROJECT, TODAY, 30, fake)
    assert fake.created == []


def test_a_similar_title_does_not_count_as_existing() -> None:
    fake = _expiring("2026-12-20")
    fake.issues = [{"title": "Credential backport expires on 2026-12-19: renew it"}]
    ce.check(API, PROJECT, TODAY, 30, fake)
    assert len(fake.created) == 1


@pytest.mark.parametrize(
    "token",
    [
        (401, {"message": "401 Unauthorized"}),
        (200, {"name": "backport", "expires_at": "2027-06-01", "revoked": True}),
        (200, {"name": "backport", "expires_at": "2027-06-01", "active": False}),
    ],
)
def test_dead_token_fails_red(token: tuple[int, object]) -> None:
    with pytest.raises(ce.ExpiryError, match="renew it now"):
        ce.check(API, PROJECT, TODAY, 30, FakeGitLab(token=token))


def test_failed_issue_creation_fails_red() -> None:
    fake = _expiring("2026-12-20")
    fake.create_status = 403
    with pytest.raises(ce.ExpiryError, match="HTTP 403"):
        ce.check(API, PROJECT, TODAY, 30, fake)


def test_main_fails_without_token(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("BACKPORT_TOKEN", raising=False)
    monkeypatch.setenv("CI_API_V4_URL", API)
    monkeypatch.setenv("CI_PROJECT_PATH", PROJECT)
    assert ce.main([], FakeGitLab()) == 1
    assert "BACKPORT_TOKEN is not set" in capsys.readouterr().err


def test_main_fails_outside_ci(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("BACKPORT_TOKEN", "glpat-test-value")
    monkeypatch.delenv("CI_API_V4_URL", raising=False)
    monkeypatch.delenv("CI_PROJECT_PATH", raising=False)
    assert ce.main([], FakeGitLab()) == 1
    assert "run in GitLab CI" in capsys.readouterr().err


def test_main_succeeds_and_never_prints_the_token(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("BACKPORT_TOKEN", "glpat-test-value")
    monkeypatch.setenv("CI_API_V4_URL", API)
    monkeypatch.setenv("CI_PROJECT_PATH", PROJECT)
    assert ce.main(["--days", "30"], FakeGitLab()) == 0
    out, err = capsys.readouterr()
    assert "days left" in out
    assert "glpat-test-value" not in out + err
