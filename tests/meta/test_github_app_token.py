"""Tests for scripts/github_app_token.py.

The JWT is signed with a throwaway RSA key made by openssl and verified with
openssl against its public half; the GitHub API is replaced by a recording
fake, so no test touches the network or a real credential.
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(_SCRIPTS))

import github_app_token as gat

pytestmark = pytest.mark.skipif(shutil.which("openssl") is None, reason="openssl CLI not installed")

FAKE_TOKEN = "ghs_fake-installation-token"


def _unb64url(part: str) -> bytes:
    return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))


@pytest.fixture(scope="module")
def keypair(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    folder = tmp_path_factory.mktemp("key")
    private, public = folder / "app.pem", folder / "app.pub"
    subprocess.run(
        ["openssl", "genrsa", "-out", str(private), "2048"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["openssl", "rsa", "-in", str(private), "-pubout", "-out", str(public)],
        check=True,
        capture_output=True,
    )
    return private, public


class FakeGitHub:
    """Records calls; answers with the configured statuses and payloads."""

    def __init__(
        self,
        installation: tuple[int, object] = (200, {"id": 42}),
        token: tuple[int, object] = (
            201,
            {"token": FAKE_TOKEN, "expires_at": "2026-12-05T08:00:00Z"},
        ),
    ) -> None:
        self.installation = installation
        self.token = token
        self.calls: list[tuple[str, str, str, dict[str, object] | None]] = []

    def __call__(
        self,
        method: str,
        url: str,
        bearer: str,
        body: dict[str, object] | None,
    ) -> tuple[int, object]:
        self.calls.append((method, url, bearer, body))
        return self.installation if method == "GET" else self.token


# --- JWT -------------------------------------------------------------------------


def test_jwt_claims_follow_githubs_rules(keypair: tuple[Path, Path]) -> None:
    jwt = gat.build_jwt("Iv23client", keypair[0], now=1_000_000)
    header, claims, _signature = jwt.split(".")
    assert json.loads(_unb64url(header)) == {"alg": "RS256", "typ": "JWT"}
    body = json.loads(_unb64url(claims))
    assert body == {"iat": 1_000_000 - 60, "exp": 1_000_000 + 540, "iss": "Iv23client"}
    assert body["exp"] - body["iat"] <= 600


def test_jwt_signature_verifies_with_the_public_key(
    keypair: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    private, public = keypair
    jwt = gat.build_jwt("Iv23client", private, now=1_000_000)
    signing_input, signature = jwt.rsplit(".", 1)
    message, sig = tmp_path / "msg", tmp_path / "sig"
    message.write_bytes(signing_input.encode("ascii"))
    sig.write_bytes(_unb64url(signature))
    verified = subprocess.run(
        [
            "openssl",
            "dgst",
            "-sha256",
            "-verify",
            str(public),
            "-signature",
            str(sig),
            str(message),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert verified.returncode == 0, verified.stdout + verified.stderr


def test_signing_with_a_non_key_fails_cleanly(tmp_path: Path) -> None:
    bogus = tmp_path / "not-a-key.pem"
    bogus.write_text("this is not a key\n")
    with pytest.raises(gat.TokenError, match="could not sign"):
        gat.build_jwt("Iv23client", bogus, now=1)


# --- permissions -----------------------------------------------------------------


def test_parse_permissions() -> None:
    assert gat.parse_permissions("contents=read, pull_requests=write") == {
        "contents": "read",
        "pull_requests": "write",
    }


@pytest.mark.parametrize("spec", ["", "contents", "contents=admin", "=read", ",,"])
def test_parse_permissions_rejects_bad_specs(spec: str) -> None:
    with pytest.raises(gat.TokenError):
        gat.parse_permissions(spec)


# --- minting ---------------------------------------------------------------------


def test_mint_token_scopes_to_one_repo_and_the_requested_permissions() -> None:
    fake = FakeGitHub()
    token, expires = gat.mint_token("Owner/Repo", {"contents": "read"}, "jwt", fake)
    assert (token, expires) == (FAKE_TOKEN, "2026-12-05T08:00:00Z")
    assert fake.calls == [
        ("GET", "https://api.github.com/repos/Owner/Repo/installation", "jwt", None),
        (
            "POST",
            "https://api.github.com/app/installations/42/access_tokens",
            "jwt",
            {"repositories": ["Repo"], "permissions": {"contents": "read"}},
        ),
    ]


@pytest.mark.parametrize("repo", ["Repo", "/Repo", "Owner/", "a/b/c"])
def test_mint_token_rejects_a_bad_repo(repo: str) -> None:
    with pytest.raises(gat.TokenError, match="bad repository"):
        gat.mint_token(repo, {"contents": "read"}, "jwt", FakeGitHub())


def test_mint_token_fails_when_the_app_is_not_installed() -> None:
    fake = FakeGitHub(installation=(404, {"message": "Not Found"}))
    with pytest.raises(gat.TokenError, match=r"no App installation .*HTTP 404: Not Found"):
        gat.mint_token("Owner/Repo", {"contents": "read"}, "jwt", fake)
    assert len(fake.calls) == 1


def test_mint_token_fails_when_a_permission_is_refused() -> None:
    fake = FakeGitHub(token=(422, {"message": "permissions not granted"}))
    with pytest.raises(gat.TokenError, match=r"HTTP 422.*actions, contents"):
        gat.mint_token("Owner/Repo", {"contents": "read", "actions": "write"}, "jwt", fake)


def test_mint_token_fails_on_a_201_without_token() -> None:
    with pytest.raises(gat.TokenError, match="refused"):
        gat.mint_token("Owner/Repo", {"contents": "read"}, "jwt", FakeGitHub(token=(201, {})))


# --- main ------------------------------------------------------------------------


def _env(monkeypatch: pytest.MonkeyPatch, client_id: str, key: str) -> None:
    monkeypatch.setenv("GITHUB_APP_CLIENT_ID", client_id)
    monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY", key)


def test_main_prints_only_the_token_on_stdout(
    keypair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _env(monkeypatch, "Iv23client", str(keypair[0]))
    fake = FakeGitHub()
    assert gat.main(["--repo", "Owner/Repo", "--permissions", "contents=read"], fake) == 0
    out, err = capsys.readouterr()
    assert out == f"{FAKE_TOKEN}\n"
    assert FAKE_TOKEN not in err
    assert "expires 2026-12-05T08:00:00Z" in err


def test_main_accepts_a_key_file_without_trailing_newline(
    keypair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stripped = tmp_path / "stripped.pem"
    stripped.write_text(keypair[0].read_text().rstrip("\n"))
    _env(monkeypatch, "Iv23client", str(stripped))
    assert gat.main(["--repo", "Owner/Repo", "--permissions", "contents=read"], FakeGitHub()) == 0
    assert capsys.readouterr().out == f"{FAKE_TOKEN}\n"
    leftovers = [
        p
        for p in Path(gat.tempfile.gettempdir()).glob("*.pem")
        if p.stat().st_size and p != stripped
    ]
    assert all(p.read_text().rstrip("\n") != stripped.read_text() for p in leftovers)


@pytest.mark.parametrize(
    ("client_id", "key", "expected"),
    [
        ("", "KEY", "GITHUB_APP_CLIENT_ID is not set"),
        ("Iv23client", "", "File variable"),
        ("Iv23client", "/nonexistent/app.pem", "File variable"),
    ],
)
def test_main_fails_red_without_credentials(
    keypair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    client_id: str,
    key: str,
    expected: str,
) -> None:
    _env(monkeypatch, client_id, str(keypair[0]) if key == "KEY" else key)
    fake = FakeGitHub()
    assert gat.main(["--repo", "Owner/Repo", "--permissions", "contents=read"], fake) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert expected in err
    assert fake.calls == []


def test_main_fails_red_when_github_refuses(
    keypair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _env(monkeypatch, "Iv23client", str(keypair[0]))
    fake = FakeGitHub(installation=(401, {"message": "Bad credentials"}))
    assert gat.main(["--repo", "Owner/Repo", "--permissions", "contents=read"], fake) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert "Bad credentials" in err
