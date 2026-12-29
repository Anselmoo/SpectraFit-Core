#!/usr/bin/env bash
# Orphan-snapshot publish sequence for the GitHub mirror (manual reset only).
#
# Extracted from the formerly-inline `script:` block in publish:github
# (.gitlab/70-publish.yml) so publish:github and publish:github:fast call the
# exact same sequence and cannot drift apart. See that file's header comment
# for the full rationale behind each safety measure below (dependencies: [],
# rrt pinning, git identity, manual exclusion removal).
#
# Both `git remote add` calls below are idempotent (`|| true`) because
# publish:github:fast already adds the `github` remote itself (to read its
# current SHA for the diff-gate) before calling this script.
#
# Requires: $GITHUB_TOKEN (masked/protected CI variable) and
# $CI_REPOSITORY_URL (GitLab-provided) in the environment. Run from the repo
# root, on a checkout of `main`.
#
# CWE-522 hardening: GITHUB_TOKEN is never embedded in the `github` remote
# URL (that would persist it in plaintext in this checkout's `.git/config`,
# re-exposed by any later `git remote -v`/debug step or cache/artifact
# upload). Instead it's injected as an `http.extraheader` via the
# GIT_CONFIG_COUNT/KEY/VALUE environment mechanism (git >=2.31) — scoped to
# `https://github.com/` requests only, applied transparently to every child
# git invocation for the lifetime of this process (including the ones `rrt`
# issues internally), and never written to any file.
set -euo pipefail

# Publish hold (scripts/publish_hold.py): refuse before any network call.
python3 "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/publish_hold.py" "the orphan-snapshot reset"

echo "Smoke-testing GITHUB_TOKEN before any destructive action..."
HTTP_CODE=$(curl -sS -o /dev/null -w "%{http_code}" -H "Authorization: Bearer ${GITHUB_TOKEN}" -H "Accept: application/vnd.github+json" https://api.github.com/repos/Anselmoo/SpectraFit-Core)
if [ "$HTTP_CODE" != "200" ]; then
  echo "GITHUB_TOKEN smoke test failed (HTTP $HTTP_CODE) — aborting before touching git remotes."
  exit 1
fi
echo "Smoke test OK (HTTP 200)."

git config user.email "334580965+spectrafit-core-sync[bot]@users.noreply.github.com"
git config user.name "spectrafit-core-sync[bot]"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python3 "$SCRIPT_DIR/publish_remove_excluded.py"

# The snapshot commit carries a `GitLab-Commit:` trailer naming the GitLab
# `main` SHA it was cut from, so later sync tooling (bi-directional
# GitHub<->GitLab merge bookkeeping) can find the boundary between "content
# inherited from a previous snapshot" and "content this snapshot commit
# introduced" without guessing from timestamps. `--message` is passed
# explicitly (rather than relying on [tool.rrt.publish_targets.github].message
# in pyproject.toml) because the trailer's SHA is only known at publish time.
# `rrt` passes this string straight through to `git commit -m` via argv (no
# shell involved on its side), so the embedded newlines below survive intact
# — confirmed against a throwaway local clone/bare-repo pair before landing
# this change.
SNAPSHOT_SHA="${CI_COMMIT_SHA:-$(git rev-parse HEAD)}"
SNAPSHOT_MESSAGE="$(printf 'Initial commit\n\nGitLab-Commit: %s' "$SNAPSHOT_SHA")"

# rrt commits the index after `git add -u`. The same commit is made here first, on no branch, and
# checked for private content and for files that the owner has not approved. HEAD still is the
# commit of `main`, which holds the private files of the check.
git add -u
SNAPSHOT_TREE="$(git write-tree)"
# `git add -u` takes the working tree. Only the state of the commit may go out, so the tree has to be
# the one that publish_sync.py builds from the commit alone.
COMMIT_TREE="$(PYTHONPATH="$SCRIPT_DIR" python3 -c \
  'import pathlib, publish_sync; print(publish_sync.build_filtered_tree(pathlib.Path.cwd(), "HEAD"))')"
if [ "$SNAPSHOT_TREE" != "$COMMIT_TREE" ]; then
  echo "publish_snapshot: REFUSED: the working tree or the index is not the state of the commit" >&2
  exit 1
fi
SNAPSHOT_COMMIT="$(git commit-tree "$SNAPSHOT_TREE" -m "$SNAPSHOT_MESSAGE")"
python3 "$SCRIPT_DIR/check_export.py" commit "$SNAPSHOT_COMMIT" --settings-from HEAD

AUTH_HEADER="Authorization: Basic $(printf '%s' "x-access-token:${GITHUB_TOKEN}" | base64 | tr -d '\n')"
export GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0="http.https://github.com/.extraheader"
export GIT_CONFIG_VALUE_0="$AUTH_HEADER"

git remote add gitlab "$CI_REPOSITORY_URL" 2>/dev/null || true
git remote add github "https://github.com/Anselmoo/SpectraFit-Core.git" 2>/dev/null || true

uvx --from 'repo-release-tools==1.11.2' rrt git publish-snapshot github \
  --message "$SNAPSHOT_MESSAGE" \
  --yes-i-know-this-overwrites-remote-history

echo "Purging stale GitHub Actions run history from the previous snapshot..."
GITHUB_TOKEN="$GITHUB_TOKEN" python3 "$SCRIPT_DIR/purge_github_actions_runs.py" --repo Anselmoo/SpectraFit-Core \
  || echo "WARNING: Actions-run purge failed (see above) — publish itself succeeded; check GITHUB_TOKEN's Actions:Read-and-write scope."
