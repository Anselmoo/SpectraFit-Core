#!/usr/bin/env python3
"""Warn 30 days ahead before the GitLab backport token expires.

The GitHub direction needs no expiry watch any more: the GitHub App's private
key does not expire and every job mints a one-hour token
(``scripts/github_app_token.py``). The one credential left that expires is
``BACKPORT_TOKEN``, the GitLab project access token ``backport:github`` uses
(at most one year). This script, run by the scheduled ``credentials:expiry``
job (``.gitlab/75-backport.yml``):

1. reads the token's own record with ``GET /personal_access_tokens/self``
   (project access tokens are personal access tokens of the project's bot
   user, so the endpoint answers for them);
2. if it expires within ``--days`` (default 30), opens one issue on the project
   whose title names the expiry date, unless an open issue with that title
   already exists (so a daily schedule never opens duplicates);
3. fails red (exit 1) when the token no longer authenticates, is revoked or
   inactive, or when the issue cannot be opened, so a dead credential is never
   a green pipeline.

Stdlib-only, like every script these jobs run with bare ``python3``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable

#: (method, url, JSON body or None) -> (HTTP status, parsed JSON).
Requester = Callable[[str, str, "dict[str, object] | None"], "tuple[int, object]"]

DEFAULT_DAYS = 30
LABELS = "ci,credentials"


class ExpiryError(RuntimeError):
    """A failure that must turn the job red; its message is safe to print."""


def make_request(token: str) -> Requester:
    """A GitLab REST requester authenticated with ``token`` (never logged)."""

    def request(method: str, url: str, body: dict[str, object] | None) -> tuple[int, object]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={"PRIVATE-TOKEN": token, "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
                return resp.status, (json.loads(raw) if raw else {})
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            try:
                return exc.code, (json.loads(raw) if raw else {})
            except json.JSONDecodeError:
                return exc.code, {"message": raw.decode("utf-8", errors="replace")}
        except urllib.error.URLError as exc:
            raise ExpiryError(f"GitLab API unreachable: {exc.reason}") from exc

    return request


def issue_title(name: str, expires: dt.date) -> str:
    """The issue title; it carries the date, so a renewed token gets a new issue."""
    return f"Credential {name} expires on {expires.isoformat()}: renew it"


def token_expiry(api: str, request: Requester) -> tuple[str, dt.date | None]:
    """(token name, expiry date or None for no expiry) of the calling token."""
    status, payload = request("GET", f"{api}/personal_access_tokens/self", None)
    if status != 200 or not isinstance(payload, dict):
        raise ExpiryError(f"the token does not authenticate (HTTP {status}); renew it now")
    if payload.get("revoked") or payload.get("active") is False:
        raise ExpiryError("the token is revoked or inactive; renew it now")
    name = str(payload.get("name") or "BACKPORT_TOKEN")
    raw = payload.get("expires_at")
    return name, (dt.date.fromisoformat(str(raw)) if raw else None)


def ensure_issue(api: str, project: str, title: str, body: str, request: Requester) -> bool:
    """Open the issue unless an open one with this title exists; True if opened."""
    base = f"{api}/projects/{urllib.parse.quote(project, safe='')}/issues"
    query = urllib.parse.urlencode(
        {"state": "opened", "search": title, "in": "title", "per_page": 100},
    )
    status, payload = request("GET", f"{base}?{query}", None)
    if status != 200 or not isinstance(payload, list):
        raise ExpiryError(f"could not list issues (HTTP {status})")
    if any(isinstance(item, dict) and item.get("title") == title for item in payload):
        return False
    status, _ = request("POST", base, {"title": title, "description": body, "labels": LABELS})
    if status != 201:
        raise ExpiryError(f"could not open the expiry issue (HTTP {status})")
    return True


def check(api: str, project: str, today: dt.date, days: int, request: Requester) -> str:
    """Run the check; return a one-line summary, or raise ExpiryError."""
    name, expires = token_expiry(api, request)
    if expires is None:
        return f"credential_expiry: {name} has no expiry date"
    left = (expires - today).days
    if left > days:
        return f"credential_expiry: {name} expires on {expires.isoformat()} ({left} days left)"
    body = "\n".join(
        [
            f"The GitLab project access token `{name}` (CI/CD variable `BACKPORT_TOKEN`)",
            f"expires on {expires.isoformat()}, in {left} days.",
            "",
            "Renew it: create a new project access token (role Developer, scopes `api` and",
            "`write_repository`), replace the `BACKPORT_TOKEN` variable (masked, protected),",
            "then revoke the old token. Opened by the scheduled `credentials:expiry` job.",
        ],
    )
    opened = ensure_issue(api, project, issue_title(name, expires), body, request)
    state = "opened an issue" if opened else "issue already open"
    return f"credential_expiry: {name} expires on {expires.isoformat()} ({left} days left); {state}"


def main(argv: list[str] | None = None, request: Requester | None = None) -> int:
    """Exit 0 after the check (issue opened if due), 1 on any failure."""
    parser = argparse.ArgumentParser(description="Warn before BACKPORT_TOKEN expires.")
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS, help="warning lead time in days")
    args = parser.parse_args(argv)
    try:
        token = os.environ.get("BACKPORT_TOKEN", "")
        api = os.environ.get("CI_API_V4_URL", "")
        project = os.environ.get("CI_PROJECT_PATH", "")
        if not token:
            raise ExpiryError("BACKPORT_TOKEN is not set")
        if not api or not project:
            raise ExpiryError("CI_API_V4_URL and CI_PROJECT_PATH must be set (run in GitLab CI)")
        summary = check(
            api,
            project,
            dt.datetime.now(dt.UTC).date(),
            args.days,
            request or make_request(token),
        )
    except ExpiryError as exc:
        print(f"credential_expiry: FAILED: {exc}", file=sys.stderr)
        return 1
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
