---
icon: lucide/workflow
description: Why the GitLab CI cache architecture and pipeline plumbing look the way they do — the incident history behind each design decision.
tags:
  - CI
  - Rust
---

# CI pipeline & cache architecture

GitLab CI (`.gitlab/*.yml`) is the primary pipeline (see
[Remote topology](architecture.md)); GitHub Actions (`.github/workflows/ci.yml`) mirrors
the same gates for the downstream publish target. This page collects the *why* behind
the current cache-bucket layout and a few non-obvious job dependencies — history that
used to be duplicated, near-verbatim, across three separate `.gitlab/*.yml` files.

## Cache buckets

`10-setup.yml` is the only job with `policy: pull-push`; every downstream job declares
`policy: pull` on only the bucket(s) it needs:

| Bucket | Contents | Written by |
| --- | --- | --- |
| `rust-*` | `.cargo/` (registry index) | `setup` |
| `static-*` | `.uv-cache/` (uv wheel cache) + `.venv/` | `setup` |
| `web-*` | `web/node_modules/` | `setup` |

The `*` is `$CI_COMMIT_REF_SLUG`, so caches are branch-scoped and don't cross-contaminate
MR branches.

??? note "`rust-*` does not carry `target/`"
    A pipeline once hit `ENOSPC` mid-`rustc` (on `syn`/`serde_derive`) because a cached
    1–2 GB `target/` was pulled *and* written back on every Rust job, overflowing GWDG
    runner disk. The fix: `rust-*` was narrowed to `.cargo/` only — each Rust job now
    rebuilds from a warm cargo registry instead of a warm `target/`. Cost: ~2–3 min extra
    per Rust job; benefit: bounded disk use. This applies uniformly to `lint:rust`
    (`20-lint.yml`), `setup`/`test:python` (`10-setup.yml`), and `test:rust`
    (`30-test.yml`) — all three narrowed together as one fix, which is why the same
    rationale used to appear three times.

## Baked CI image

All `apt`/`rustup`/`cargo-llvm-cov` installation happens once, at **image build time**,
in `.gitlab/docker/Dockerfile.ci` (built by the `build:ci-image` `.pre` job) — not per
job. `00-defaults.yml`'s `before_script` is intentionally a thin ~10-line tool-check that
surfaces a missing binary in the first 5 lines of any job log, nothing more.

One consequence worth noting explicitly: the GPG-repair sequence for flaky Debian
mirrors (a workaround needed inside the `nikolaik` base image) is deliberately absent
from `before_script` — `apt` now only ever runs at image-build time, inside
`Dockerfile.ci`, where that race can't occur in a pipeline job.

The linear algebra is pure Rust. Two checks keep it that way. `scripts/check_native_dependencies.sh` reads the
dependency tree for Linux and macOS (`test:rust`, and `ci.yml` on GitHub) and fails
when a BLAS or LAPACK crate is in it. `build:no-fortran` builds
the workspace on a stock Rust image with neither a Fortran compiler nor CMake
(`scripts/build_without_fortran.sh`).

The same two jobs run `scripts/third_party_notices.py --check`: `THIRD_PARTY_NOTICES` must hold the
licence text of every crate of `Cargo.lock` that a wheel links. A copyright holder that a source names must
be in it too, or have a reason in `scripts/third_party_notices.toml` why not. After a change of `Cargo.lock`
that makes the check fail, `python3 scripts/third_party_notices.py --write` writes the file anew. A crate that
ships no text, an unknown licence or a further notice needs a decision and an entry in the TOML file first.
The section of Rust's standard library is kept by hand in the TOML file. The check fails when a wheel build names
another version of Rust than the section.

`spectrafit-ode`, which solves the equations of the model `kinetic_ode`, is not in the wheel and brings twelve further crates, so every job that builds
the whole workspace leaves it out (`--exclude spectrafit-ode`). One job builds it, runs its tests
and those of the model, and checks the bindings with the feature `ode`: `test:rust:ode` on GitLab, `ode-crate` on GitHub.
Both run `scripts/check_ode_crate.sh`, and then `scripts/check_ode_python.sh`, which builds the bindings with the feature and runs the Python tests of `kinetic_ode`. The job that builds the documentation keeps the crate,
because its API pages are published. The hook `cargo clippy` names the features it switches on, since
`--all-features` would bring the crate in.

## Fingerprint stage: fast signal ahead of `setup`

GitLab has no per-job priority setting, so the `fingerprint` stage
(`.gitlab/15-fingerprint.yml`) gets its jobs to the front of the pipeline
structurally instead: it sits before `setup` in `stages:`, and its two jobs
(`fingerprint:rust-fmt`, `fingerprint:python-static`) declare `needs: []`, so
they start immediately rather than waiting for `setup` to install the full
toolchain. Both duplicate the cheapest checks `lint:rust` / `lint:python`
already run (`cargo fmt --check`, `ruff format --check`, `ruff check`) plus
the PyO3/schema-sync boundary hooks — the heavier `lint:*` jobs remain the
authority; this stage only exists to turn the most common MR-blocking
mistake (a formatting or lint drift) into a red/green result in a couple of
minutes instead of after `setup` finishes.

## `build:web` needs `setup`, not just `test:web`

`build:web` (`50-build.yml`) depends on `setup` directly (in addition to `test:web`, kept
for stage ordering) because GWDG runners have no shared cache server — a cache hit on one
runner is invisible to another. A pipeline once failed with `sh: 1: tsc: not found` because
`build:web` landed on a runner that had never populated the `web-*` cache. **Artifacts**
(unlike caches) *are* cross-runner on GitLab, so depending on `setup` pulls
`web/node_modules/` as an artifact regardless of which runner picks up the job.

## Rust coverage moved into `test:python`

The merged Rust `lcov` + workspace/per-crate coverage gates live inside
`test:python:rust-cov`, not a separate job — `profraw` files and instrumented binaries
must be produced and consumed on the *same* runner, and (per the point above) GitLab
gives no such guarantee across two jobs on GWDG. `40-coverage.yml` is reduced to
promoting the resulting `lcov.info` to a longer-lived (14-day, vs. `test:python`'s 1-day)
artifact, then fusing python + rust + web coverage into the coverage Atlas.

## Mutation tests of the Rust crates

The jobs `mutants:*` (`.gitlab/35-mutants.yml`) change the Rust code in one small place at a time and run
the tests of the crate on each change, with [cargo-mutants](https://mutants.rs/). A change that no test notices
points at a gap in the tests. The result is information: no score is required, and surviving mutants do not
fail the pipeline.

One run covers one crate on at most six jobs. All crates at once would need more than 100 jobs and about 150
hours on the shared runners. A crate too large for one run is split into parts. Each part takes its mutants evenly from the
whole crate, so it shows how well the crate is tested, but its counts are not those of the whole crate.
The number of parts follows the number of mutants. To list the parts of every crate and the turns of a full round:

```bash
cargo mutants --list --json --workspace > target/mutants-list.json
python3 scripts/mutants_plan.py turns --mutants target/mutants-list.json
```

### Start a run

- **By hand.** In a branch or merge request pipeline, open the manual job `mutants:start`, set the variable
  `MUTATION_CRATE` to the name of a directory in `crates/`, and run it. `MUTATION_PART` chooses a part of a large
  crate; without it the first one runs. Without a crate the run takes the turn of the day. The other
  jobs follow on their own, and none of them starts before that.
- **By a schedule** that sets `MUTATION_TESTS=true`, and neither `CI_IMAGE_REBUILD` nor `CREDENTIAL_CHECK`. Only the mutation jobs run in
  its pipeline. The day picks the crate or part, in turn over all of them, so the schedule is meant to
  run once a day; a full round takes as many days as there are turns. Set the schedule on a branch, not on a tag. While
  that branch is the source of an open merge request, GitLab creates no branch pipeline for it, so the schedule does not run either.

A job is planned to take about 75 minutes after the first build, and stops after 110. The plan rests on an
assumed time per mutant: correct `SECONDS_PER_MUTANT` in `scripts/mutants_plan.py` when the jobs take much longer or shorter.

### Read the result

`mutants:summary` prints a table with a line for each job of the run and one for the sum. `mutants-summary.json`
among its artifacts also names every mutant that survived or timed out.

| Count | Meaning |
| --- | --- |
| Killed | A test of the crate failed on the mutant, as it should. |
| Survived | Every test of the crate passed. Code that no test reaches lands here too. |
| Timeout | The build or the tests of the mutant ran past its time limit. |
| No tests | The mutant does not compile, so no test ran on it. It says nothing about the tests. |

Two limits make the number of survivors too high. Only the Rust tests of the crate itself run, not those of other
crates and not the Python tests. And the crate is built with its default features: code behind an optional feature, such as `ode`,
is compiled out, so its mutants survive although another job may test that code.

A run is **broken**, and `mutants:summary` red, when a job was stopped, has no result, tested other mutants than planned, or its tests fail without a
mutant. A broken `mutants:shard` job shows only a warning itself, so that the summary still runs and shows the
counts of the others. Retry the broken job first and then `mutants:summary`.

## GitHub Actions mirrors the same gates, cheaper

`ci.yml`'s coverage job installs `cargo-llvm-cov` via `taiki-e/install-action` (a
prebuilt, signed-attestation tarball matching the runner arch, cached via the GH Actions
tool cache) instead of `cargo install --locked` compiling from source — the same
single-source-of-truth trick (`taiki-e` releases) as GitLab's own prebuilt tarball fetch
in `.gitlab/docker/Dockerfile.ci`. Per-module coverage percentages in the PR step summary come from a
single `uv run coverage json` call, sliced per module with `jq` — avoiding a `uv run`
re-resolution shell-out per module (~30 s/pipeline saved).

=== "GitLab (primary)"

    - `cargo-llvm-cov` prebuilt via a baked CI image (`.gitlab/docker/Dockerfile.ci`),
      not fetched per job.
    - Rust coverage lives inside `test:python:rust-cov` (profraw + binaries share a
      runner — GWDG has no shared cache server).
    - Rustdoc publishes to `public/rust-api/`.

=== "GitHub (downstream mirror)"

    - `cargo-llvm-cov` fetched per run via `taiki-e/install-action` (no baked image on
      this side).
    - Rust coverage runs inside `build-and-test`, uploaded as an artifact for the
      separate Coverage Atlas fusion job.
    - Rustdoc publishes to `site/rust-api/`.

## Next steps

- **Follow the pipeline to its mirror** — [GitHub mirror workflow](github-mirror-workflow.md)
  says how a pull request on GitHub lands.
- **See where the coverage floors come from** — [`pyproject.toml`,
  explained](project-configuration.md#coverage) covers where the coverage
  percentages the Atlas job fuses actually come from.
