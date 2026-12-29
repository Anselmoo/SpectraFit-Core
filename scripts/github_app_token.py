#!/usr/bin/env python3
"""Mint a short-lived GitHub App installation token for one repository.

Replaces the personal access token the GitHub-facing CI jobs used to read from
the ``GITHUB_TOKEN`` CI/CD variable (such a token expires
without warning, and the sync then failed silently). The App's private key does not
expire and is stored once in GitLab; every job mints its own token, which
GitHub revokes after one hour, scoped to one repository and to the permissions
that job needs.

Steps (GitHub REST API, authenticating as a GitHub App installation):

1. Build a JSON Web Token: header ``{"alg": "RS256", "typ": "JWT"}``, claims
   ``iat`` (60 s in the past, against clock drift), ``exp`` (at most 10 min
   ahead) and ``iss`` (the App's client ID). The standard library has no RS256,
   so the signature comes from ``openssl dgst -sha256 -sign`` (the CI image
   installs ``openssl`` explicitly, see ``.gitlab/docker/Dockerfile.ci``).
2. ``GET /repos/{owner}/{repo}/installation`` with the JWT: the installation id.
3. ``POST /app/installations/{id}/access_tokens`` with the JWT, the repository
   and the requested permissions: the installation token.

The token is the only thing written to stdout, so a job captures it with
``GITHUB_TOKEN="$(python3 scripts/github_app_token.py ...)"`` and never echoes
it (GitLab cannot mask a value created at runtime). Every failure exits 1 with
a message on stderr that names neither the key nor a token, so the job fails
red instead of carrying on without a credential.

Inputs: ``GITHUB_APP_CLIENT_ID`` (plain CI/CD variable) and
``GITHUB_APP_PRIVATE_KEY`` (File variable: its value is the path of the PEM
key). Stdlib-only, like every script the publish jobs run with bare
``python3``.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

API_ROOT = "https://api.github.com"
#: Seconds the ``iat`` claim is back-dated, against clock drift.
IAT_SKEW = 60
#: JWT lifetime in seconds; GitHub accepts at most 600.
JWT_LIFETIME = 540
#: Access levels GitHub accepts for an installation-token permission.
LEVELS = ("read", "write")

#: (method, url, bearer, JSON body or None) -> (HTTP status, parsed JSON).
Requester = Callable[[str, str, str, "dict[str, object] | None"], "tuple[int, object]"]


class TokenError(RuntimeError):
    """A failure to mint the token; its message is safe to print."""


def b64url(data: bytes) -> str:
    """Base64url without padding, as JWT requires."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def jwt_signing_input(client_id: str, now: int) -> str:
    """The ``header.claims`` part of the App JWT, ready to be signed."""
    header = {"alg": "RS256", "typ": "JWT"}
    claims = {"iat": now - IAT_SKEW, "exp": now + JWT_LIFETIME, "iss": client_id}
    return ".".join(
        b64url(json.dumps(part, separators=(",", ":"), sort_keys=True).encode("utf-8"))
        for part in (header, claims)
    )


def sign_rs256(message: str, key_path: Path) -> bytes:
    """RSASSA-PKCS1-v1_5 with SHA-256 over ``message``, via the openssl CLI."""
    try:
        result = subprocess.run(
            ["openssl", "dgst", "-sha256", "-sign", str(key_path)],
            input=message.encode("ascii"),
            capture_output=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise TokenError("openssl is not installed; it signs the App JWT") from exc
    if result.returncode != 0 or not result.stdout:
        raise TokenError("openssl could not sign the App JWT (is the key a valid PEM RSA key?)")
    return result.stdout


def build_jwt(client_id: str, key_path: Path, now: int) -> str:
    """The signed App JWT."""
    signing_input = jwt_signing_input(client_id, now)
    return f"{signing_input}.{b64url(sign_rs256(signing_input, key_path))}"


def parse_permissions(spec: str) -> dict[str, str]:
    """``contents=read,pull_requests=write`` -> ``{"contents": "read", ...}``."""
    permissions: dict[str, str] = {}
    for item in filter(None, (part.strip() for part in spec.split(","))):
        name, sep, level = item.partition("=")
        if not sep or not name or level not in LEVELS:
            raise TokenError(f"bad permission {item!r}: expected name=read or name=write")
        permissions[name] = level
    if not permissions:
        raise TokenError("no permissions requested: name each one the job needs")
    return permissions


def http_request(
    method: str,
    url: str,
    bearer: str,
    body: dict[str, object] | None,
) -> tuple[int, object]:
    """One GitHub REST call; returns (status, parsed JSON or {})."""
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {bearer}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json",
        },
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
        raise TokenError(f"GitHub API unreachable: {exc.reason}") from exc


def _message(payload: object) -> str:
    return str(payload.get("message", "")) if isinstance(payload, dict) else ""


def mint_token(
    repo: str,
    permissions: dict[str, str],
    jwt: str,
    request: Requester = http_request,
) -> tuple[str, str]:
    """Return (installation token, expires_at) for the ``owner/name`` ``repo``."""
    owner, sep, name = repo.partition("/")
    if not sep or not owner or not name or "/" in name:
        raise TokenError(f"bad repository {repo!r}: expected owner/name")
    status, payload = request("GET", f"{API_ROOT}/repos/{owner}/{name}/installation", jwt, None)
    installation = payload.get("id") if isinstance(payload, dict) else None
    if status != 200 or not isinstance(installation, int):
        raise TokenError(
            f"no App installation found for {repo} (HTTP {status}: {_message(payload)}); "
            "is the App installed on it, and are the client ID and key the App's?",
        )
    status, payload = request(
        "POST",
        f"{API_ROOT}/app/installations/{installation}/access_tokens",
        jwt,
        {"repositories": [name], "permissions": permissions},
    )
    token = payload.get("token") if isinstance(payload, dict) else None
    expires = payload.get("expires_at") if isinstance(payload, dict) else None
    if status != 201 or not isinstance(token, str) or not token:
        raise TokenError(
            f"installation token refused for {repo} (HTTP {status}: {_message(payload)}); "
            f"does the App hold every requested permission ({', '.join(sorted(permissions))})?",
        )
    return token, str(expires)


def key_path(raw: str) -> tuple[Path, bool]:
    """The PEM key's path, and whether it is a temporary copy to delete.

    A GitLab File variable holds the path of a file whose content may lack the
    trailing newline (glab strips it), which some openssl builds reject; a
    normalised private copy is used whenever the newline is missing.
    """
    path = Path(raw)
    if not raw or not path.is_file():
        raise TokenError("GITHUB_APP_PRIVATE_KEY must be a File variable holding the App's PEM key")
    text = path.read_text(encoding="utf-8")
    if text.endswith("\n"):
        return path, False
    fd, name = tempfile.mkstemp(suffix=".pem")
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    return Path(name), True


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mint a GitHub App installation token.")
    parser.add_argument(
        "--repo",
        required=True,
        help="owner/name of the one repository the token may reach",
    )
    parser.add_argument(
        "--permissions",
        required=True,
        help="comma-separated name=read|write, e.g. contents=read,pull_requests=write",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, request: Requester = http_request) -> int:
    """Print an installation token for ``--repo`` on stdout, or fail with exit 1."""
    args = _parse_args(argv)
    try:
        client_id = os.environ.get("GITHUB_APP_CLIENT_ID", "").strip()
        if not client_id:
            raise TokenError("GITHUB_APP_CLIENT_ID is not set")
        permissions = parse_permissions(args.permissions)
        path, temporary = key_path(os.environ.get("GITHUB_APP_PRIVATE_KEY", ""))
        try:
            jwt = build_jwt(client_id, path, int(time.time()))
        finally:
            if temporary:
                path.unlink(missing_ok=True)
        token, expires = mint_token(args.repo, permissions, jwt, request)
    except TokenError as exc:
        print(f"github_app_token: FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"github_app_token: token for {args.repo} expires {expires}", file=sys.stderr)
    print(token)
    return 0


if __name__ == "__main__":
    sys.exit(main())
