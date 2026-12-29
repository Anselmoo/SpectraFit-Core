#!/usr/bin/env bash
set -euo pipefail
# run_mutants_shard.sh — run cargo-mutants on one crate, or one shard of it, and count.
#
# Usage: run_mutants_shard.sh <crate> <k/n> <output directory>
#   e.g. run_mutants_shard.sh spectrafit-graph 0/7 mutants-report
#
# Used by the GitLab job `mutants:shard` (.gitlab/35-mutants.yml).
# Only the tests of the crate itself run against its mutants, which is the default of
# cargo-mutants. Shard k of n takes every n-th mutant, so each is an even sample.
#
# cargo-mutants copies the source tree once per parallel job and builds in the copy,
# which takes several GB. The copies go to a new directory beside the repository,
# so on a runner they are on the build volume and not in /tmp; it is removed at the
# end. A CARGO_HOME inside the repository is moved there too, because cargo-mutants
# would copy it with the tree.
#
# Inputs (environment, all optional):
#   MUTANTS_JOBS          mutants tested at the same time (default 2)
#   MUTANTS_MAX_MINUTES   limit for the whole run (default 110); a run that is
#                         stopped is incomplete and therefore broken
#   MUTANTS_SCRATCH_ROOT  directory for the copies (default: parent of the repository)
# Outputs in <output directory>/<crate>-<k>-of-<n>/:
#   shard.json            the counts, written by scripts/mutants_summary.py
#   mutants.out/          lists, logs and diffs of cargo-mutants
# Exit codes: 0 a complete run, however many mutants survived; any other value a
# broken run.

SCRATCH=""

main() {
  if [[ $# -ne 3 || ! "$2" =~ ^[0-9]+/[0-9]+$ ]]; then
    echo "usage: run_mutants_shard.sh <crate> <k/n> <output directory>" >&2
    exit 2
  fi
  local crate="$1" shard="$2" repo out status=0
  repo="$(git rev-parse --show-toplevel)"
  out="$3/${crate}-${shard%/*}-of-${shard#*/}"
  mkdir -p "$out"

  SCRATCH="$(mktemp -d "${MUTANTS_SCRATCH_ROOT:-$(dirname "$repo")}/mutants-scratch.XXXXXX")"
  trap 'rm -rf "$SCRATCH"' EXIT
  mkdir "$SCRATCH/copies"
  if [[ "${CARGO_HOME:-}" == "$repo"/* ]]; then
    if [[ -d "$CARGO_HOME" ]]; then mv "$CARGO_HOME" "$SCRATCH/cargo-home"; fi
    export CARGO_HOME="$SCRATCH/cargo-home"
  fi

  TMPDIR="$SCRATCH/copies" timeout --signal=INT --kill-after=60s "${MUTANTS_MAX_MINUTES:-110}m" \
    cargo mutants --package "$crate" --shard "$shard" \
    --sharding round-robin --jobs "${MUTANTS_JOBS:-2}" \
    --no-times --colors never --output "$out" || status=$?

  python3 "$repo/scripts/mutants_summary.py" shard --crate "$crate" --shard "$shard" \
    --cargo-status "$status" --mutants-out "$out/mutants.out" --json "$out/shard.json"
}

main "$@"
