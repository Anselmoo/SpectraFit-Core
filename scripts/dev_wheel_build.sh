#!/usr/bin/env bash
set -euo pipefail
# Build a development wheel from a clean tree at HEAD.
#
# The wheel carries its provenance twice: the full commit SHA is compiled into the
# binary (SPECTRAFIT_CORE_SHA, read by option_env! in crates/spectrafit-core) and
# written as `Project-URL: Source-Commit` in METADATA. The version is
# <next_version>.dev<YYYYMMDDHHMMSS> from the UTC commit time of HEAD (the base
# is [tool.spectrafit] next_version in pyproject.toml; the version, the rewrite
# and the metadata and binary checks are scripts/stamp_dev_version.py), so the
# same commit always yields the same version and two commits in one minute do
# not collide. SOURCE_DATE_EPOCH is set to the commit time for the build. Goldens must come from registry
# wheels, never from this script's output.
#
# Only a temporary rewrite of pyproject.toml is made ([project].version and one
# added `Source-Commit` line under [project.urls]); it is undone on every exit
# path with `git checkout -- pyproject.toml`, which is safe because a dirty tree
# is refused before the rewrite. scripts/rc_wheel_publish.sh is not touched; it
# keeps its own one-line numstat guard.
#
# The GitLab commit URL is never written into this file (scripts/ is published).
# It is derived from DEV_WHEEL_REPO_URL, else from the URL of git remote
# DEV_WHEEL_REMOTE (default `gitlab`), as https://<host>/<path>/-/commit/<sha>.
# Credentials are removed; scp-style (git@host:grp/repo.git) and ssh:// remotes
# are rewritten to https (an ssh port is dropped); any other form is an error.
#
# The build runs in the official PyO3 maturin image, pinned by digest below, so the
# toolchain (maturin, glibc baseline) is fixed per wheel and the host glibc
# does not matter. The image is printed as `image:`. rustc is RUST_VERSION below,
# which rustup installs into the container. Never use 1.98.0: it can leave the methods of
# a trait object undefined (rust-lang/rust issue 161441, repaired in 1.98.1), and a wheel
# built with it crashed in every fit. The image's maturin must equal the
# uv.lock version, or the build stops. The wheel is built for the stable ABI (cp313-abi3) with
# CPython 3.13 (/opt/python/cp313-cp313), the project's development interpreter. The container
# runs as root (the image's toolchain lives under /root) and chowns target/ and the
# output directory back to the calling user on exit, so nothing is left root-owned;
# cargo state and build output go under the ignored target/, the output in a folder of its own:
# with the same rustc on the host, cargo would run the host's build scripts, which need a newer glibc.
#
# After the build the wheel is installed into a throwaway uv venv (CPython 3.13)
# and the imported binary must report capabilities()["core_sha"] equal to HEAD;
# METADATA alone is not accepted as proof of identity. The same environment then
# runs an evaluation, a description and three fits on the binary, because one
# that imports can still crash there. uv installs a
# manylinux_2_28 wheel only on a host whose glibc is 2.28 or newer, and the
# pinned image is manylinux2014 (glibc 2.17), so the binary check cannot run in
# the image that builds the wheel. CI therefore runs two phases in two jobs:
# `--build-only` in the pinned image, then `--from-artifact` in a digest-pinned
# uv image (Debian trixie, glibc 2.41) on the wheel the first job left in
# DEV_WHEEL_OUT; `image:` below always names the build image.
# Without either flag one run does everything, as before; the binary check then
# runs on the calling host.
#
# DEV_WHEEL_DOCKER=none builds without docker, for a caller that already runs
# inside that pinned image (CI job `dev-wheel:build`, .gitlab/72-rc-wheel.yml;
# its `image:` digest must equal IMAGE below, tests/meta checks that). In this mode
# the image's maturin must equal the uv.lock version, and PYTHON_BIN must exist.
#
# Usage: scripts/dev_wheel_build.sh [--dry-run] [--upload] [--build-only | --from-artifact]
#   --dry-run  clean-tree check, version, URL and a rewrite self-check on a copy
#              of pyproject.toml; no edit of the tree, no build, no upload.
#   --build-only     build and check METADATA, then stop: no binary check, no
#              upload. Refused together with --upload, so a wheel whose binary
#              was never imported cannot be published from this phase.
#   --from-artifact  build nothing: take the single wheel in DEV_WHEEL_OUT (left
#              by a --build-only run of the same commit), check its METADATA
#              against HEAD, run the binary check, then upload if --upload is
#              given. The tree, pyproject.toml and DEV_WHEEL_OUT are not modified.
#   --upload   before building, read the registry's simple index at
#              DEV_WHEEL_PUBLISH_URL/simple/spectrafit-core/: if the manylinux_2_28
#              cp313-abi3 wheel of this version is already there, download it and
#              print `skip:` and exit 0 without building only if its METADATA has
#              this version and `Source-Commit` for HEAD (same commit, same
#              version: nothing new to publish); a published wheel without them
#              fails, and so does an unreadable index or download. After verification, `uv
#              publish` the wheel (credentials from uv's own UV_PUBLISH_USERNAME and
#              UV_PUBLISH_PASSWORD, also used for the index read). Off by default.
#              With --from-artifact the registry check runs before the wheel is
#              looked for, so a skipped version needs no wheel.
#
# Environment: DEV_WHEEL_OUT (default
#   target/dev-wheel; must resolve strictly inside the checkout's ignored target/,
#   checked before anything is removed), DEV_WHEEL_REPO_URL,
#   DEV_WHEEL_REMOTE, DEV_WHEEL_PUBLISH_URL, DEV_WHEEL_DOCKER (default `docker`;
#   `none` builds in the current environment, see above).
# Outputs: $DEV_WHEEL_OUT/<wheel>.whl; stdout lines `wheel:`, `version:`, `sha256:`.
# Exit codes: 0 done or wheel already published; 1 dirty tree, registry index
#   unreadable, the published wheel of this version unreadable or lacking
#   Source-Commit for HEAD, image maturin differs from uv.lock, no commit URL, rewrite failed, build failed,
#   --build-only given with --upload or with --from-artifact, DEV_WHEEL_OUT
#   holds no wheel or more than one,
#   wheel METADATA lacks the version or Source-Commit, the installed binary's
#   core_sha differs from HEAD, a call on the installed binary fails, DEV_WHEEL_OUT is outside target/, the remote URL
#   is unparsable, or upload refused.

STAMP=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/stamp_dev_version.py
OUT_DIR=${DEV_WHEEL_OUT:-target/dev-wheel}
IMAGE=ghcr.io/pyo3/maturin:v1.17.0@sha256:6e723130120ea0835868c53a3f216dd9bc89c95a5c9a90a3cb9377a08b6613cc
RUST_VERSION=1.100.1
PYTHON_BIN=/opt/python/cp313-cp313/bin/python
DOCKER=${DEV_WHEEL_DOCKER:-docker}
REMOTE=${DEV_WHEEL_REMOTE:-gitlab}
DRY_RUN=0
UPLOAD=0
BUILD_ONLY=0
FROM_ARTIFACT=0
TMP_FILE=

die() {
  echo "ERROR dev_wheel_build: $*" >&2
  exit 1
}

parse_args() {
  local arg
  for arg in "$@"; do
    case "$arg" in
      --dry-run) DRY_RUN=1 ;;
      --upload) UPLOAD=1 ;;
      --build-only) BUILD_ONLY=1 ;;
      --from-artifact) FROM_ARTIFACT=1 ;;
      *) die "unknown argument: $arg" ;;
    esac
  done
  ((!BUILD_ONLY || !UPLOAD)) || die "--build-only cannot upload; upload with --from-artifact"
  ((!BUILD_ONLY || !FROM_ARTIFACT)) || die "--build-only and --from-artifact exclude each other"
}

require_clean_tree() {
  [[ -z "$(git status --porcelain --untracked-files=normal)" ]] ||
    die "working tree is not clean; commit or stash first (nothing was rewritten)"
}

# Print <next_version>.dev<YYYYMMDDHHMMSS> from the UTC commit time of HEAD.
dev_version() {
  python3 -I "$STAMP" version
}

# Print the https commit URL: credentials stripped, scp/ssh forms rewritten to
# https, no trailing `.git`; die on a remote that matches none of these forms.
commit_url() {
  local sha=$1 base host path
  base=${DEV_WHEEL_REPO_URL:-$(git remote get-url "$REMOTE" 2>/dev/null)} ||
    die "no DEV_WHEEL_REPO_URL and no git remote '$REMOTE'"
  if [[ $base =~ ^https?://([^/@]*@)?([^/@:]+)(:[0-9]+)?/(.+)$ ]]; then
    host=${BASH_REMATCH[2]}
    path=${BASH_REMATCH[4]}
    host+=${BASH_REMATCH[3]}
  elif [[ $base =~ ^ssh://([^/@]*@)?([^/@:]+)(:[0-9]+)?/(.+)$ ]]; then
    host=${BASH_REMATCH[2]}
    path=${BASH_REMATCH[4]}
  elif [[ $base =~ ^([^/@:]+@)?([^/@:]+):([^/].*)$ ]]; then
    host=${BASH_REMATCH[2]}
    path=${BASH_REMATCH[3]}
  else
    die "cannot parse the remote URL of '$REMOTE'; set DEV_WHEEL_REPO_URL"
  fi
  path=$(sed -E 's#(\.git)?/*$##' <<<"$path")
  [[ -n $path && $path != */ ]] || die "remote URL has no repository path"
  echo "https://$host/$path/-/commit/$sha"
}

# Resolve OUT_DIR and die unless it lies strictly inside the checkout's target/
# and git ignores it; runs before any rm -rf.
require_safe_out_dir() {
  local abs root
  root=$(pwd -P)
  abs=$(realpath -m -- "$OUT_DIR")
  [[ $abs == "$root"/target/?* ]] ||
    die "DEV_WHEEL_OUT must be inside $root/target/, got: $abs"
  git check-ignore -q -- "$abs" ||
    die "DEV_WHEEL_OUT is not git-ignored: $abs"
  OUT_DIR=${abs#"$root"/}
}

# Rewrite version and add Source-Commit in the given pyproject.toml; fails unless
# both can be read back from it.
rewrite_pyproject() {
  local file=$1 version=$2 url=$3
  python3 -I "$STAMP" stamp --pyproject "$file" --version "$version" --source-commit "$url" ||
    die "rewrite of $file failed verification"
}

# The build itself, the same with and without docker. RUSTUP_TOOLCHAIN makes cargo
# and rustc the given version; rustup checks the download against its manifest.
BUILD_SCRIPT=$(
  cat <<'EOS'
set -euo pipefail
got=$(maturin --version | cut -d' ' -f2)
[[ $got == "$MATURIN_VERSION" ]] || { echo "ERROR maturin $got here, uv.lock has $MATURIN_VERSION" >&2; exit 1; }
rustup toolchain install "$RUSTUP_TOOLCHAIN" --profile minimal --no-self-update
rustc --version | grep -F "rustc $RUSTUP_TOOLCHAIN "
maturin build --release --locked --compatibility manylinux_2_28 \
  --interpreter "$PYTHON_BIN" --out "$OUT"
EOS
)
CONTAINER_SCRIPT="trap 'chown -R \"\$OWNER\" /work/target \"\$OUT\"' EXIT
$BUILD_SCRIPT"

locked_maturin() {
  python3 -I -c 'import tomllib; d=tomllib.load(open("uv.lock","rb")); print(next(p["version"] for p in d["package"] if p["name"]=="maturin"))' ||
    die "cannot read the maturin version from uv.lock"
}

# Without docker: check that this environment is the pinned image's, as far as a
# script can (its CPython 3.13; BUILD_SCRIPT checks its maturin), then build.
build_wheel_here() {
  [[ -x $PYTHON_BIN ]] || die "DEV_WHEEL_DOCKER=none needs $PYTHON_BIN (run inside $IMAGE)"
  MATURIN_VERSION=$1 RUSTUP_TOOLCHAIN=$RUST_VERSION PYTHON_BIN=$PYTHON_BIN OUT=$OUT_DIR bash -c "$BUILD_SCRIPT"
}

build_wheel() {
  local maturin
  maturin=$(locked_maturin)
  rm -rf "$OUT_DIR"
  mkdir -p "$OUT_DIR"
  if [[ $DOCKER == none ]]; then
    build_wheel_here "$maturin"
    return
  fi
  mkdir -p target/.cargo-home
  "$DOCKER" run --rm \
    -e CARGO_HOME=/work/target/.cargo-home -e RUSTUP_HOME=/root/.rustup -e CARGO_TARGET_DIR=/work/target/manylinux \
    -e SPECTRAFIT_CORE_SHA -e SOURCE_DATE_EPOCH -e OWNER="$(id -u):$(id -g)" -e OUT="/work/$OUT_DIR" \
    -e PYTHON_BIN="$PYTHON_BIN" -e RUSTUP_TOOLCHAIN="$RUST_VERSION" -e MATURIN_VERSION="$maturin" -v "$PWD:/work" -w /work --entrypoint bash "$IMAGE" \
    -c "$CONTAINER_SCRIPT"
}

# Return 0 if the wheel's METADATA has `Version: <version>` and
# `Project-URL: Source-Commit, <url>`, else 1. The file need not end in .whl.
check_metadata() {
  local wheel=$1 version=$2 url=$3
  python3 -I "$STAMP" check-metadata "$wheel" "$version" "$url"
}

# Print the path of the single wheel in OUT_DIR after checking its METADATA for
# version and Source-Commit; die if OUT_DIR holds no wheel or more than one.
verify_wheel() {
  local version=$1 url=$2 wheels
  shopt -s nullglob
  wheels=("$OUT_DIR"/*.whl)
  shopt -u nullglob
  ((${#wheels[@]} == 1)) ||
    die "expected exactly one wheel in $OUT_DIR, found ${#wheels[@]}"
  check_metadata "${wheels[0]}" "$version" "$url" || die "wheel METADATA check failed"
  echo "${wheels[0]}"
}

# Install the wheel into a throwaway venv and die unless the imported binary
# reports the given commit SHA as capabilities()["core_sha"] and evaluates,
# describes and fits.
verify_binary() {
  local wheel=$1 sha=$2
  python3 -I "$STAMP" verify-binary "$wheel" "$sha" || die "binary check of $wheel failed"
}

# Write a curl config file with the registry credentials and print its path; the
# credentials never go on a command line. The caller removes it.
registry_curl_config() {
  local cfg
  cfg=$(mktemp)
  chmod 600 "$cfg"
  printf 'user = "%s:%s"\n' "${UV_PUBLISH_USERNAME:?}" "${UV_PUBLISH_PASSWORD:?}" >"$cfg"
  echo "$cfg"
}

# Return 0 if the registry already lists the manylinux_2_28 cp313-abi3 wheel of the
# given version, 1 if not; die if the index cannot be read. On 0, PUBLISHED_URL
# is the wheel's absolute download URL (fragment removed). Redirects are not
# followed: an unknown package may be forwarded to pypi.org.
PUBLISHED_URL=
already_published() {
  local version=$1 index cfg page status href
  index="${DEV_WHEEL_PUBLISH_URL%/}/simple/spectrafit-core/"
  cfg=$(registry_curl_config)
  page=$(mktemp)
  # shellcheck disable=SC2064 # expand now: both are local
  trap "rm -f '$cfg' '$page'" RETURN
  status=$(curl --silent --show-error --config "$cfg" --output "$page" \
    --write-out '%{http_code}' "$index") || die "registry index unreachable: $index"
  case $status in
    200)
      href=$(grep -Eo "href=\"[^\"]*spectrafit_core-${version//./\\.}-cp313-abi3-manylinux_2_28_x86_64\.whl[^\"]*\"" "$page" |
        head -n 1) || return 1
      href=${href#href=\"}
      href=${href%\"}
      PUBLISHED_URL=$(python3 -I -c 'import sys, urllib.parse as u; print(u.urljoin(sys.argv[1], sys.argv[2]).split("#")[0])' \
        "$index" "$href")
      ;;
    301 | 302 | 303 | 307 | 308 | 404) return 1 ;;
    *) die "registry index returned HTTP $status for $index" ;;
  esac
}

# Download PUBLISHED_URL and return 0 if its METADATA has the given version and
# Source-Commit URL, 1 if not; die if it cannot be downloaded. Redirects are
# followed (a registry may serve files from object storage); curl sends the
# credentials only to the original host.
published_matches() {
  local version=$1 url=$2 cfg wheel
  cfg=$(registry_curl_config)
  wheel=$(mktemp)
  # shellcheck disable=SC2064 # expand now: both are local
  trap "rm -f '$cfg' '$wheel'" RETURN
  curl --silent --show-error --fail --location --config "$cfg" \
    --output "$wheel" "$PUBLISHED_URL" || die "cannot download the published wheel: $PUBLISHED_URL"
  check_metadata "$wheel" "$version" "$url"
}

upload() {
  uv publish --publish-url "$DEV_WHEEL_PUBLISH_URL" "$OUT_DIR"/*.whl
}

report_wheel() {
  local wheel=$1 version=$2
  echo "wheel: $wheel"
  echo "version: $version"
  echo "sha256: $(sha256sum "$wheel" | cut -d' ' -f1)"
}

# Check the wheel in OUT_DIR, prove its binary is HEAD's, report it and upload
# it if asked; dies before the upload if any check fails.
publish_wheel() {
  local version=$1 url=$2 sha=$3 wheel
  wheel=$(verify_wheel "$version" "$url")
  verify_binary "$wheel" "$sha"
  report_wheel "$wheel" "$version"
  if ((UPLOAD)); then
    upload
  fi
}

main() {
  parse_args "$@"
  cd "$(git rev-parse --show-toplevel)"
  require_clean_tree
  require_safe_out_dir
  local sha epoch version url wheel
  sha=$(git rev-parse HEAD)
  epoch=$(git show -s --format=%ct HEAD)
  version=$(dev_version)
  url=$(commit_url "$sha")
  echo "commit: $sha"
  echo "version: $version"
  echo "source-commit: $url"
  echo "image: $IMAGE"
  if ((UPLOAD)); then
    : "${DEV_WHEEL_PUBLISH_URL:?--upload needs DEV_WHEEL_PUBLISH_URL}"
    if already_published "$version"; then
      published_matches "$version" "$url" ||
        die "published wheel $version lacks Source-Commit $url"
      echo "skip: the manylinux_2_28 cp313-abi3 wheel of $version is already in the registry with Source-Commit $url"
      return 0
    fi
  fi
  if ((DRY_RUN)); then
    TMP_FILE=$(mktemp)
    trap 'rm -f "$TMP_FILE"' EXIT
    cp pyproject.toml "$TMP_FILE"
    rewrite_pyproject "$TMP_FILE" "$version" "$url"
    echo "dry-run: rewrite self-check passed; no build, no upload"
    return 0
  fi
  if ((FROM_ARTIFACT)); then
    publish_wheel "$version" "$url" "$sha"
    return 0
  fi
  trap 'git checkout -- pyproject.toml' EXIT
  rewrite_pyproject pyproject.toml "$version" "$url"
  SPECTRAFIT_CORE_SHA=$sha SOURCE_DATE_EPOCH=$epoch build_wheel
  if ((BUILD_ONLY)); then
    wheel=$(verify_wheel "$version" "$url")
    report_wheel "$wheel" "$version"
    echo "build-only: binary check and upload are left to --from-artifact"
    return 0
  fi
  publish_wheel "$version" "$url" "$sha"
}

# Run main only when executed, so tests can source the functions.
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
