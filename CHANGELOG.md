# Changelog

All notable changes to `spectrafit-core` will be documented in this file.

This project follows repository release policy enforced by `repo-release-tools`.

> **Release status — `0.1.0` is the first release.** Tag `v0.1.0` is the first
> version published to PyPI, as a GitHub release archived on Zenodo; its date
> is the `date-released` in `CITATION.cff`. Before it, `v0.1.0rc1` was a
> release candidate with the same content, published to TestPyPI only as a
> GitHub pre-release. The `[0.1.0b1]` and `[0.1.0a1]` sections below record the
> dates on which those version bumps were *prepared in-tree*; neither was ever
> cut as a release, so neither date is a release date. `0.1.1` is a patch
> release of the repository's reproducibility material; its compiled library is
> built from the same sources as `0.1.0`. `0.1.2` adds the benchmark harness's JAX
> compile budget; the compiled library is unchanged again. `0.1.3` changes the
> compiled library: the meaning of `success` and the bound handling of the LM
> solvers (#93), the tied-parameter finite-difference step (#92) and the true
> Voigt profile (#106).
>
> **Scope note.** `[0.1.0]` below collects everything since the `0.1.0b1` bump
> and summarises the development log by theme rather than reproducing it entry
> by entry.

## [Unreleased]

### Changed

- **Cite the SoftwareX article.** The article describing SpectraFit-Core is
  published: A. W. Hahn, *SoftwareX* 37 (2027) 103310,
  doi:10.1016/j.softx.2026.103310. `CITATION.cff` gives it as
  `preferred-citation`, so GitHub's "Cite this repository" button returns the
  article; the software entry and its Zenodo concept DOI stay for citing a
  specific release. The README and the documentation home page cite the article
  with a BibTeX entry, `codemeta.json` records it as `referencePublication`,
  and `.zenodo.json` links it with `isDescribedBy` from the next release on.

- **Benchmark gate summary in the documentation.** The homepage proof strip
  and the performance page recompute the default gate verdict with the
  known-failure list of `benchmark_gate` (`oracles.known_failures`) and show
  the listed cases that regress in the run separately (the performance page
  with their failure class); the timing figures are labelled as CI-runner
  measurements when the docs are built in CI. The performance page notes
  that the interactive report (report.html) still counts these cases as
  regressions. The README links the reproducibility archive (concept DOI
  10.5281/zenodo.23171640).

## [0.1.3] - 2026-11-16

### Added

- **An option to force finite-difference Jacobians (#93).**
  `FitOptions(jacobian="finite_difference")` (Rust `FitOptionsSpec.jacobian`,
  default `"analytic"`) replaces every kernel's Jacobian with the forward
  difference of the weighted residual vector in the Levenberg-Marquardt-family
  solvers (`lm`, `lm-legacy`, `trf`, `geodesic`, `dogleg`, `newton-cg`, the
  inner fits of `irls` and the refinement of `global`) and in the post-fit
  covariance. `varpro` rejects it, and `auto` does not route to VarPro while it
  is set. Payloads without the field deserialize as before, and the default
  path is unchanged. The benchmark runs it as the opt-in backend
  `spectrafit_fd` (`--backends spectrafit,spectrafit_fd,...`).
- **A fit graph's JSON runs in lmfit, and its JSON Schema ships with the
  package (#93).** `reproducibility/interop/graph_to_lmfit.py` reads a
  `FitGraph.model_dump_json()` file without importing SpectraFit-Core and
  builds the same model in lmfit, every expression edge an lmfit `expr`; 20
  kernels map onto `lmfit.lineshapes`, and any other kernel or construct
  outside the expression grammar raises with its name. `fe_l23_lmfit.py` fits
  the Fe L2,3 EELS constrained model from one graph file with both libraries.
  `python/spectrafit_core/graph.schema.json` is written by
  `scripts/export_graph_schema.py` (`--check` exits 1 when the file is stale);
  open `min`/`max` bounds are `null`, so graphs with open bounds validate
  against it.
- **Benchmark at a common stopping tolerance.**
  `python -m oracles.cli run --tolerance-mode common` hands every backend the
  same setting, ftol = xtol = gtol = 1e-8, for each stopping test its library
  has, and records it in `tolerances.json` next to the results; tests a library
  does not have keep their defaults. The default, `--tolerance-mode default`,
  makes exactly the library calls it made before. The contributor guide tables
  every backend's defaults and what `common` passes.
- **NIST StRD table from both certified starts.**
  `reproducibility/figures/nist_table2.py --start {START1,START2,both}`.
  `START2`, the default, writes `nist_table2.json` exactly as before; `START1`
  writes the same table from NIST's Start 1; `both` writes
  `nist_table2_both.json` with, for every dataset, start and implementation
  (spectrafit-core, lmfit, scipy lm, scipy trf), the least accurately recovered
  parameter and standard error, the log relative error of the residual sum of
  squares against the certified value, the success flag and the termination
  reason, and one summary line per start and implementation.
- **`TrustRegionProblem::bounds()` (#93).** The Rust trust-region problem
  contract gains a defaulted accessor that returns the box per free parameter
  in the solver's working units, or `None` when nothing is bounded; `LmProblem`
  implements it as the physical bounds divided by `Parameter.scale`.

### Changed

- **`success` means a convergence stop at a verified stationary end point
  (#93).** The LM-family solvers (`lm`, `lm-legacy`, `trf`, `geodesic`,
  `dogleg`, `newton-cg`, `auto` when it does not route to VarPro, and the LM
  refinement inside `global` and `irls`) report `success=True` only when the
  solver stopped on a convergence test (`gtol`, `ftol`, `xtol` or zero
  residuals) or on `no_improvement_possible`, **and** the end point is
  stationary: the Gauss-Newton predicted decrease of the weighted RSS, over
  the parameters not held at an active bound, is at most 1e-6 of the RSS. A
  convergence test that fires at a non-stationary point gives `success=False`,
  and a `max_iterations` stop never gives `success=True`. An end point whose
  weighted RSS is at round-off level counts as stationary, so a converged fit
  to noise-free data stays a success. The termination message is unchanged,
  no result field is added, and VarPro results are not gated. The measure is
  the Gauss-Newton model decrease (Dennis and Schnabel 1996, ch. 10) with the
  bound rule of Bertsekas (1982). The r² soft-stop upgrade is removed: r²
  plays no part in `success`, a `no_improvement_possible` or `max_iterations`
  stop is no longer promoted to `success=True` because r² ≥ 0.9, and the
  `_accepted_at_r2_<value>` suffix of the termination message is gone; code
  that matched it sees the plain termination key.
- **`benchmark_gate` reads a shrink-only known-failure list (#93).**
  `python/oracles/known_failures.py` names, per entry, the case, the issue, the
  failure class and the condition for its removal. A listed case that
  regresses is reported as a known failure and is not counted as a regression;
  a listed case that runs without regressing fails the gate with
  `remove <case> from the known-failure list (<issue>)`, so the list cannot go
  stale. `--json` output gains a `known_failures` key. The gate thresholds are
  unchanged.
- **Claude PR review on current models.** The review workflow now runs on
  `claude-sonnet-5-5` (was `claude-sonnet-5`) and sets
  `ANTHROPIC_DEFAULT_HAIKU_MODEL` to `claude-haiku-5-5`, so Claude Code's
  background and `haiku` tasks no longer fall back to the bundled
  `claude-haiku-4-5`. CI only.

### Fixed

- **Bounds in the faer LM solvers: projected step with an active set (#93).**
  In `lm`, `trf`, `geodesic`, and `auto` when it does not route to VarPro, a
  trial point that crosses a bound is projected onto the box instead of being
  reflected, and a component on a bound whose gradient points out of the box is
  held: the damped step is solved on the free components only. A step that the
  projection reduces to zero, or a point where every component is held, ends
  as `Gtol` (projected gradient zero) instead of `NoImprovement`. Geodesic
  acceleration is not applied while a component is held. With no bound active
  the iteration is unchanged. `lm-legacy`, `dogleg` and `newton-cg` keep the
  reflection. Sources: Bertsekas, SIAM J. Control Optim. 20(2):221–246, 1982;
  Kanzow, Yamashita, Fukushima, J. Comput. Appl. Math. 172:375–397, 2004.
- **Tied-parameter Jacobian no longer collapses at zero (#92).** The
  forward-difference step for expression-tied fits was `1e-7·max(|θ|, 1e-7)`,
  i.e. `1e-14` at θ = 0. It is now `√ε·max(|θ'|, 1)` in scaled units, so
  `Parameter.scale` sets the floor; bound intervals narrower than the step are
  handled explicitly.
- **The true Voigt profile is evaluated at full double precision (#106).**
  `true_voigt` uses a full-precision Faddeeva function in place of the
  Hui–Armstrong–Wray approximation; the function and its derivative agree with
  a 50-digit reference to 1e-12.
- **Documentation of `success`, bound handling and `solver="trf"` (#93).**
  `FitResult.success`, the fitting and failed-fit gallery pages and LIMITATIONS
  describe success as a convergence stop at a verified stationary end point.
  The parameter-model and architecture pages say that the faer LM family
  (`lm`, `trf`, `geodesic`) projects trial points onto the bounds and holds an
  at-bound parameter, and that only `lm-legacy`, `dogleg` and `newton-cg`
  reflect. `"trf"`, and the `"auto"` fallback to it, is described as the
  Levenberg-Marquardt core with Coleman–Li bound-distance scaling, which acts
  on parameters with two finite bounds; the solver guide and the
  bounded-fitting gallery page no longer present it as an active-bounds solver.
- **Docs layout: section-index heroes and wide tables span the content
  column.** The hero banner on the six section-index pages (and, on the
  gallery index, all content inside it) ended 3.8rem short of the column
  next to the floated "View source"/"Edit this page" buttons; it is now in
  normal block flow with the same vertical rhythm. Wide tables ended 1.6rem
  before the right edge of the surrounding text because the reading-width
  cap clamped their scroll wrapper; they now reach it. CSS only.
- **The trust block in `results.json` uses the contract's field names.** The
  audit wrote the fields of `trustBlock` under their Python names (`wire_id`,
  `n_claims_audited`, `nist_validation`, ...); it now writes the camelCase
  aliases that `BenchReport` emits (`wireId`, `nClaimsAudited`,
  `nistValidation`, ...), so the file round-trips through the contract
  unchanged. `trust.json` keeps the snake_case names. No values change.
- **Wheel smoke finds the macOS universal2 wheel again.** maturin 1.16 sorts
  the compressed platform tags, so the wheel is now named
  `...-macosx_10_12_universal2.macosx_10_12_x86_64.macosx_11_0_arm64.whl`
  instead of ending in `universal2.whl`, and the smoke job's filename pattern
  matched nothing. The pattern now accepts either order. The wheel itself is
  unchanged: its extension module carries `x86_64` and `arm64`, and it
  declares the same three tags as `0.1.2`. CI only.
- **The tolerance golden tests that need `jax` skip without the extra.**
  `test_tolerance_default_golden.py` records a jax row and the jax and
  optimistix versions, but the full-suite `test-matrix` job installs without
  the optional `jax` extra on purpose, so three of its tests failed there. The
  two tests that compare the installed roster and versions with the golden now
  skip when `jax` or `optimistix` is missing; the rest of the file still runs
  everywhere, and all of it runs wherever the extra is installed. Tests only.

## [0.1.2] - 2026-10-05

### Fixed

- **The benchmark's JAX backend no longer aborts a full run.** Every distinct
  compiled JAX executable costs memory mappings, and JAX keeps them for the life
  of the process; a full six-backend run compiles about 360 of them, which
  crosses the kernel's `vm.max_map_count` (65530 by default) and aborts with
  `LLVM ERROR: Unable to allocate section memory` while most of the RAM is still
  free. The JAX backend now drops its compiled-executable cache after 64 distinct
  executables (`SPECTRAFIT_BENCH_JAX_COMPILE_BUDGET` overrides it), and
  `oracles.cli run` reports peak RSS, mapping count, cache clears and the budget.
  The archived timing measurement in `reproducibility/` was taken with exactly
  this code (commit `990a4c7`), which had never been merged; a full run of the
  released 0.1.1 harness on the same host aborted after 58 minutes. The cap acts
  on the JAX backend only. `scripts/bench_ladder.py` no longer sets two
  `XLA_FLAGS` that were measured to have no effect (one was never parsed), and
  records `vm.max_map_count` instead.

## [0.1.1] - 2026-10-05

### Added

- **Zenodo concept DOI.** v0.1.0 is archived on Zenodo; its concept DOI
  `10.5281/zenodo.23043544` (always the latest version) now sits in
  `CITATION.cff` (`identifiers`), `codemeta.json` (`@id`) and a README badge,
  and `tests/meta/test_citation_metadata_consistency.py` fails if the three
  disagree.

- **The NIST agreement table records the machine that produced it.**
  `reproducibility/figures/nist_table2.py` now writes, next to the lmfit, SciPy
  and NumPy versions, the spectrafit-core build (version, wheel tag, and whether
  it came from the package index, a wheel file or a local build), the Python
  version, and a `host` block: platform, kernel, C library with its
  distribution patch level, CPU model and vector instructions, and the
  BLAS/LAPACK that NumPy and SciPy were built against and actually loaded. The
  last significant figures of the ill-conditioned NIST fits depend on all of
  these, so a table without them cannot be reproduced on purpose. No timestamp
  is written: a rerun on the same host produces the same bytes.

### Changed

- **The release date moved to the day the tag was cut.** The tag slipped past
  2026-10-04, the date the release commit set, so `CITATION.cff`,
  `codemeta.json`, the docs home and this heading now say 2026-10-05, as the
  release guide requires before tagging.

- **Release guide from the v0.1.0 run.** `docs/contributor-guide/releasing.md`
  now spells out the hand-set tags on both remotes (GitHub: bot tagger, deploy
  key, sync commit; GitLab: the `GitLab-Commit:` trailer SHA), the dates to
  move if a tag slips, and what a slow step looks like: TestPyPI index lag in
  `verify-testpypi`, the `pypi` approval, Zenodo's *Received* queue and DOI
  resolution lag. The GitHub repository is never deleted again; restarts go
  through `publish:github:reset` only.
- **The citation names the software, not an unpublished article.**
  `CITATION.cff` drops its `preferred-citation` (a journal article with
  `status: in-preparation`), which GitHub's "Cite this repository" showed in
  place of the release; it comes back once the article is accepted, and a
  meta test holds that line. The concept DOI is also the top-level `doi`, so
  the citation carries it.
- **Docs, README and citation metadata may start as a GitHub PR.** The
  mirror and release guides no longer require them on GitLab; a
  squash-merged GitHub PR reaches GitLab through `backport:github`. Release
  bumps stay on GitLab.

### Fixed

- **The archived NIST tables did not match what the release produces.**
  The three files v0.1.0 shipped in `reproducibility/figures/`
  (`nist_table2.json`, `nist_table2_tol1e15.json`, `nist_head_to_head.json`)
  were made on macOS arm64 and recorded no host. Regenerated from the same
  release on Linux x86-64, 38 and 39 of the 108 cells of `nist_table2.json` (on
  two different hosts) moved by 0.05 significant figures or more: spectrafit-core on Misra1b by 2.27
  (10.30 to 8.03) and on Kirby2 by 1.08, Hahn1 by 1.57 in the other direction,
  and lmfit and SciPy as well. The cause is the platform, not a change of code:
  the v0.1.0 wheel on an Apple M1 reproduces the archived spectrafit-core, sigma,
  lmfit and SciPy `lm` columns bit for bit (88 of 108 cells; the 20 SciPy `trf`
  cells depend on the LAPACK, which the archive did not record), and on two
  different x86-64 Linux CPUs spectrafit-core's columns are bit-identical while
  the comparators move. The tables are now regenerated on one recorded host
  (Linux x86-64, AMD EPYC, glibc 2.35, OpenBLAS) with the release workflow's own
  0.1.1 manylinux wheel (`spectrafit_core-0.1.1-cp313-cp313-manylinux_2_28_x86_64.whl`,
  sha256 `9f87f8d98346397a7459bbca9c882a7e126e28703f406b3297d851761830d45c`),
  which gives the same 108 cells as the v0.1.0 PyPI wheel on that host. Every
  figure that reads them (`fig_nist_dual`, `fig_nist_head_to_head`,
  `fig_weighted_win`) and the two whose scripts changed (`fig_nist_catalogue`,
  `fig_architecture`) were redrawn on the same host. The macOS tables are kept,
  byte-unchanged, in `reproducibility/figures/comparison/macos-arm64/` with an
  account of what is known about them. Quotes that change with the host are
  updated from the new tables: spectrafit-core is the most accurate on 15 of 22
  (was 16), SciPy-trf on five, SciPy-lm on two, lmfit on none; the 1e-15 rerun
  raises spectrafit-core on 17 of 22 (was 20) and lowers none. The worst-case
  agreement (6.496, Thurber), lmfit's worst case (4.630, Rat43) and the
  four-figure threshold results are unchanged.
- **`LIMITATIONS.md` names the platform dependence, and its NIST provenance
  points at files that exist.** A new entry states that the last digits, and
  with them the per-dataset ranking of the four solvers, change from host to
  host. The provenance line cited `reproducibility/nist/nist_table2.json`, which
  never existed, and credited `nist_table2.py` with a count it does not derive;
  it now cites the `_RECIPES` roster and
  `reproducibility/nist_unimplemented/datasets.json`.
- **`docs/explanation/nist-validation.md` no longer says the only sub-four cells
  belong to SciPy.** spectrafit-core's standard error on Lanczos1 agrees to
  0.599 figures, as the same page discusses; the sentence now separates
  recovered values from standard errors.
- **`reproducibility/figures/README.md` lists the scripts that exist.** It named
  three that are not in the repository and omitted four that are; it now also
  documents how to regenerate the NIST tables and why they record their host.
- **The status line no longer calls every release the first public one.**
  The README status and the docs announcement banner said "beta (`X.Y.Z`) —
  first public release", and `rrt bump` rewrites only the version inside that
  sentence, so 0.1.1 would have announced itself as the first public release.
  Both now read "Status: beta (`X.Y.Z`).", and their `[tool.rrt]` patterns in
  `pyproject.toml` changed with them.

- **The docs home page no longer says 0.1.0 is unreleased.** Its *Citing*
  section claimed no tag or archive existed and described the in-preparation
  article; it now gives the release date and the concept DOI.

- **The figure scripts in `reproducibility/figures/` find the repository again.**
  After the scripts moved into `reproducibility/figures/`, one directory
  shallower than before, `fig_architecture.py`, `extract_bench_summary.py` and
  `measure_audit_bias.py` still resolved the repository root one directory too
  high. From a plain checkout of v0.1.0, `fig_architecture.py` stopped with
  "no crate manifests" and `fig_nist_dual.py` with "no NIST difficulty tier",
  because `nist_difficulty_tiers()` returned an empty dict; `fig_nist_catalogue.py`
  would have drawn every dataset in the "Lower" band without a warning, and now
  stops instead. `tests/meta/test_reproducibility_paths.py` pins the tier roster
  (all 22 implemented datasets), the crate discovery, and every `parents[N]`
  under `reproducibility/`.

## [0.1.0] - 2026-09-29
### Added

- **Only the CI sync can write to the GitHub mirror.** A `guard-public-push`
  pre-push hook (`scripts/guard_public_push.py`) refuses any push to a
  github.com remote whose tree holds a path outside the publish include list,
  so no branch can reach the mirror around `scripts/publish_sync.py`. The
  benchmark-host helper (`scripts/remote_bench.sh`) now pushes to GitLab only
  and fails loudly instead of silently trying the mirror first, and the
  "Fast iteration on GitHub" lane (a direct branch push to the mirror) is gone
  from the contributor docs, replaced by a server-side ruleset checklist for
  the mirror repository.
- **Zenodo and release metadata.** `.zenodo.json` for the GitHub integration,
  a `releasing.md` contributor checklist for the first archival release, and a
  meta-test that keeps `pyproject.toml`, `CITATION.cff`, `codemeta.json` and
  `.zenodo.json` agreeing on version, licence, author ORCID and repository.
- **A guard against shipped tests reading stripped paths.** A meta-test scans
  every test that ships to the public mirror for path literals matching a
  publish exclusion, the failure class behind a red mirror CI run. It exempts
  its own scanner self-tests, which feed it excluded literals on purpose.
- **A `robust` benchmark category.** Iteratively reweighted least squares on
  outlier-contaminated spectra, six cases, all JAX-eligible.
- **Credibility-ladder rung 3 closed.** Significant digits are measured against
  NIST StRD certified values rather than asserted, and an uncertainty budget
  splits error into numerical, model-form and input terms.
- **Surrogate oracles** — metamorphic relations that must hold where no
  reference answer exists, for the cases certified values cannot reach.
- **Analytic Jacobians are checked across every kernel** in multiple regimes,
  rather than trusted.
- **Three new model kernels** wired end to end: `rational_cubic`,
  `generalised_logistic` and `exp_over_linear`.
- **All 22 NIST StRD data modules carry a documented `Attributes:` section**,
  so the certified values, starting points and degrees of freedom are readable
  without opening the upstream page.
- **Two gallery pages about being wrong** — a converged fit reporting success
  with a negative $r^2$, and a model that is simply misspecified while every
  scalar score improves.
- **FAIR tooling for the published evidence** (`uv run poe fair`): a whole-tree
  sha256 manifest that also reconciles the per-subtree manifests and every
  RO-Crate digest against the files themselves, a provenance registry for
  vendored third-party data, and an RO-Crate 1.1 describing the tree.

### Changed

- **README for the first public release.** A light/dark hero image (absolute
  `raw.githubusercontent.com` URLs, since the README is also the PyPI
  description), a new *Installation* section (`pip install spectrafit-core` /
  `uv add spectrafit-core`, with the source build as the alternative), status
  "first public release" instead of "public sneak preview" (also in the docs
  site announce banner; both rrt patterns in `pyproject.toml` follow), and a
  *Contributing* section that welcomes issues
  and pull requests on GitHub and names the MPCDF GitLab as the second, synced
  home. The mirror notice and two bits of internal jargon are gone.
- **Renovate replaces Dependabot, including the GitLab CI image.**
  `.github/renovate.json` covers cargo, npm, `uv.lock`, GitHub Actions (kept
  SHA-pinned), the image's base and `ARG *_VERSION` pins (annotated in
  `Dockerfile.ci`), the ShellCheck and cargo-llvm-cov pins in CI, weekly lock
  file maintenance and OSV/GitHub security alerts; related pins are grouped
  (pyo3 + rust-numpy, Playwright, cargo-llvm-cov). A new `docker-pins` check
  verifies the image's SHA-256-pinned downloads, so a version bump without its
  digest is red on the PR, not on GitLab after the backport. Update PRs skip
  the Claude review only when the bot opened them from this repository.
- **One Claude review per PR.** The code-review plugin job is gone: it saw the
  traffic-light comment as "Claude has already reviewed this PR", stopped and
  still billed the run (and was red for a denied `WebFetch`). The
  traffic-light review stays the only one, and it no longer re-posts an
  inline "must fix" comment that is already on the PR at the same line.
- **Compact review comment.** A findings table (light, linked file:line,
  a one-line title) replaces the wall of text; each finding's problem and
  "do" sit in a collapsible HTML `<details>` (open for must, closed
  otherwise), and Claude is asked for a <=10-word title and at most three
  sentences per finding.
- **The GitLab -> GitHub sync refuses to lose work.** `publish_sync.py` now
  skips a stale pipeline (GitHub already synced from a newer GitLab commit;
  syncing would roll GitHub back) and refuses, listing the commits, while
  GitHub `main` has native commits after the sync boundary that are not on
  GitLab yet (the sync would revert them and move the boundary past them, so
  `backport:github` would never find them). The sync PR is opened as a draft,
  so it cannot be squash-merged by hand or auto-merge. The sync jobs run with
  `GIT_DEPTH: "0"`; the guard runs only when a sync would
  actually happen, so an up-to-date pipeline never reports REFUSED, and a git
  failure inside it is reported as `FAILED` instead of a traceback. The mirror
  guide documents the working rulesets, the
  review gate and where cross-platform changes should start.
- **The code-review plugin finishes its run.** Its reviewer subagents ran in
  the background and were still running when the headless session ended
  (4 turns, nothing posted); `CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1` keeps
  them in the foreground. `Skill` is allowed (it was denied), and the plugin
  job no longer runs (and bills) on the GitLab sync PR.
- **PRs that change the review workflow get a red light.** Claude cannot run
  on them (the action only runs the default branch's workflow), so they were
  passing unreviewed; they now need a maintainer's `/claude-override`.
- **The review gate status is actually set.** GitHub rejects 4-byte Unicode
  in commit-status descriptions (HTTP 422), so every red/orange/yellow/green
  status with an emoji failed and the gate stayed "pending". Status texts now
  read RED/ORANGE/YELLOW/GREEN; the PR comment keeps the emoji.
- **Readable review comments.** Findings are numbered sections with a link to
  the exact file line at the reviewed commit, the problem and a separate
  **Do:**; Claude is asked for Markdown code formatting; a count table heads
  the comment; "what was checked" folds into a list; and a collapsible
  "Prompt for Claude Code" carries every must/should item ready to paste.
- **Built wheels are installed and tested before any tag.** The wheel build
  moved into the reusable `build-wheels.yml`, called by `release.yml` and by
  the new `wheel-smoke.yml`, which runs on PRs and `main` pushes touching the
  wheel. It installs each manylinux wheel in a bare `python:3.13-slim` /
  `python:3.14-slim` container and each macOS/Windows wheel in a fresh
  environment outside the checkout, checks that the universal2 wheel carries
  both architectures, and runs the README quick start -- the first install of
  a built wheel no longer happens on TestPyPI after a tag.
- **Claude review report with a traffic light, required and overridable.** A
  second review job (Sonnet only) writes one sticky PR comment -- summary,
  must / should / don't, what was checked -- and sets the commit status
  `claude-review-gate`: red with any "must" finding (blocks the merge once the
  status is a required check), orange with "should" findings, yellow with
  only minor "could" findings, green otherwise.
  "Must" findings also become inline comments. A maintainer overrides a red
  gate with `/claude-override <reason>`; sync and Dependabot PRs get a green
  "skipped" gate, external authors a red one until overridden. The
  code-review plugin runs on Sonnet too (its "opus" agents are remapped).
- **The Claude review actually reviews and posts, and says so.** The workflow
  now passes `--comment` (without it the `code-review` plugin stops before
  posting) and allows the plugin's full tool list plus the subagent tool it
  launches its reviewers with; before, the first subagent launch was denied
  and the run ended green after 3 turns with nothing posted. A new
  `Report review outcome` step writes turns, cost, denied tools and the
  result to the job summary and fails the job on any permission denial.
- **Every backport MR gets a pipeline, and the job says which.** After opening
  the MR, `backport_from_github.py --open-mr` reads the MR's `head_pipeline`
  for up to 60 s and logs its id and URL; only if GitLab attached none does it
  start exactly one (`POST /merge_requests/:iid/pipelines`), and a failure to
  do so exits non-zero. The branch push itself never gets a pipeline: the
  `workflow:rules` skip branch pipelines once an MR is open, by design.
- **The GitLab CI image is rebuilt every week.** A pipeline schedule with
  `CI_IMAGE_REBUILD=true` runs `build:ci-image` alone -- the shared rule
  anchors and every job with its own `main`/schedule rules skip that
  pipeline -- so base-image security patches reach the runners even when
  `Dockerfile.ci` is unchanged. The image job no longer repeats the tool
  versions as `--build-arg` copies; `Dockerfile.ci`'s ARG defaults are the
  single source.
- **Web toolchain on React 19 and TypeScript 7.** The dashboard (`web/`) and the
  root tooling package move to React 19, the TypeScript 7 native compiler for
  `npm run typecheck`, Vitest 5, `@vitejs/plugin-react` 6, KaTeX 0.18 (which
  ships its own types, so `@types/katex` is gone) and current Vite, Biome,
  Playwright and Testing Library releases. `openapi-typescript` still needs the
  TypeScript JavaScript API, so the plain `typescript` package stays on 5.9 for
  contract codegen. `npm audit` reports no vulnerabilities in either lockfile.
- **Cancelled CI runs actually stop.** Workflow steps and the
  `coverage-atlas-fused` job used `if: always()`, which also runs on cancel, so
  a run superseded by a newer push kept going and held the
  `ci-${{ github.ref }}` concurrency group: the new run's required `lint`
  check sat at "waiting for status". They now use `!cancelled()`.
- **Wheels and CI cover every promised platform.** Linux wheels build in
  manylinux_2_28 (manylinux2014's cmake 2.8 / gfortran 4.8 could not build
  netlib LAPACK), every platform builds CPython 3.13 and 3.14 wheels, and
  `verify-testpypi` installs them on Linux, macOS and Windows for both. A new
  `test-matrix` CI job runs the full suite on Linux/3.14 and the binding tests
  plus the README quick start on macOS and Windows for 3.13 and 3.14. The
  Claude review workflow may now post its review (`claude_args
  --allowedTools`); before, it ran, was billed and posted nothing.
- **PyO3 0.29 and rust-numpy 0.29; Python 3.14 support.** The extension
  moves from PyO3/numpy 0.22 to 0.29, which builds and imports on CPython
  3.14 as well as 3.13 (PyO3 0.22 refused 3.14 as newer than its maximum
  supported version). The Python API and the JSON boundary are unchanged;
  `pyproject.toml` now lists the 3.14 classifier.
- **Windows builds without LAPACK.** `spectrafit-varpro` keeps Accelerate on
  macOS and netlib LAPACK on Linux, but uses varpro's pure-Rust nalgebra
  backend on Windows, where `netlib-src` would need a Fortran compiler.
- **Python dev and docs tooling bumped.** ty 0.0.84, ruff 0.16.9, zensical
  0.0.65, mkdocstrings-python 2.0.9 and repo-release-tools 1.18.0, with the
  pre-commit hook revs moved in step; minor bumps of hypothesis, maturin,
  pydantic, numpy, matplotlib, typer, uvicorn and jax. The two cross-pipeline
  CI artifact fetches are now declared for `rrt doctor`'s new check.
- **Docs name the project SpectraFit-Core in prose.** The architecture page
  used the package spelling `spectrafit-core` as the project name.
- **Shorter README benchmark section.** The benchmark overview and the
  contract paragraph are a short list now; content and links unchanged.
- **GitHub Actions bumped to their current majors, still SHA-pinned.**
  `checkout` v4→v7, `setup-python` v5→v7, `setup-uv` v4→v10, `cache` v4→v6,
  `upload-/download-artifact` v4→v7/v8, `setup-node` v4→v7, `github-script`
  v7→v9, `configure-pages` v5→v6, `upload-pages-artifact` v3→v5 (now pinned
  with `include-hidden-files: true` to keep its pre-v4 "include everything"
  behaviour), `deploy-pages` v4→v5, `softprops/action-gh-release` v2→v3, and
  `anchore/sbom-action`/`pypa/gh-action-pypi-publish`/`anthropics/claude-code-action`
  to their latest same-major commit. `dtolnay/rust-toolchain@stable` and
  `taiki-e/install-action` (pinned in lockstep with `Dockerfile.ci`'s
  `LLVM_COV_VERSION`, per its own comment) are unchanged by design.

- **GitHub contributor PRs are squash-merged.** The mirror allows squash
  merges only (repository setting and the `main` ruleset), so each PR is one
  commit on `main`, authored by the PR author with other committers as
  `Co-authored-by:` trailers; `backport:github` cherry-picks that commit
  unchanged. The anonymous sync still lands by deploy-key fast-forward
  (`docs/contributor-guide/github-mirror-workflow.md`).

- **The GitHub mirror sync is anonymous one way and keeps history the other.**
  GitLab -> GitHub: each sync lands as one commit authored *and* committed by
  `spectrafit-core-sync[bot]`, the bot account of a dedicated GitHub App (so
  GitHub shows a bot, never a person), with the fixed subject `sync: gitlab main`, a fixed
  body and the `GitLab-Commit:` trailer as the only GitLab-derived content. It
  no longer lands by GitHub squash auto-merge (which re-authors the commit to
  the token's owner and sets the committer to GitHub): `scripts/publish_sync.py`
  waits for the ruleset's required checks on the sync PR and fast-forwards
  `main` to the exact checked commit through a deploy-key SSH remote, the
  mirror's only push identity; a moved `main` is refused, never forced.
  GitHub -> GitLab: `scripts/backport_from_github.py` expands a merge-commit PR
  into its individual commits (original author, date and message, `-x`)
  instead of one `-m 1` commit attributed to whoever merged, and opens the
  GitLab MR with `squash: false`.

- **The GitHub mirror keeps its history.** GitLab `main` now reaches GitHub
  as one squashed pull request per change (`scripts/publish_sync.py`): a single
  commit whose tree is the filtered GitLab tree, parented on GitHub `main`,
  carrying a `GitLab-Commit:` trailer, merged by squash auto-merge once CI is
  green. The history-rewriting orphan snapshot survives only as the manual
  `publish:github:reset` job. The reverse direction is automated too: a
  scheduled `backport:github` job cherry-picks GitHub-native commits (Dependabot,
  outside pull requests) onto a branch and opens a GitLab merge request,
  skipping anything already carried over.
- **BREAKING: `FitOptions.eta` must be `< 0.25`** (was `< 1.0`). Values at or
  above the new bound never produced a usable trust-region step.
- **IRLS warm-starts each outer pass** and converges on its own weight sequence.
- **`fit`/`fit_fast` raise `ValueError`** when datasets disagree on `n_dims`,
  instead of failing later and less legibly.
- **`spectrafit-solver::fit` is the only site that sets faer's global thread
  configuration**, so a library caller's threading is no longer silently
  overridden from several places.
- **The evidence tree moved to `reproducibility/`** and third-party measured
  data is vendored under its own licence, recorded per asset in
  `reproducibility/assets.toml`.

### Deprecated

- Two public surfaces are deprecated but **still ship in 0.1.0**; neither is
  removed by this version.

### Fixed

- **The weekly CI-image rebuild actually runs.** GitLab drops a pipeline whose
  only jobs sit in `.pre`/`.post` as empty, and on the schedule every job but
  `build:ci-image` (a `.pre` job) is `when: never` -- so the schedule answered
  "201 Created" and never started a pipeline. A new `test:ci-image` job in the
  `test` stage runs only on the rebuild, after the build, on the fresh image:
  the default `before_script` checks every baked tool and the job prints their
  versions. A meta test pins the job outside `.pre`/`.post`.
- **Both mirror directions work against a private GitHub repository.**
  `backport:github` sends `GITHUB_TOKEN` as a second `http.extraheader`
  scoped to `https://github.com/` (`GIT_CONFIG_COUNT=2`, one header per host),
  and `publish:github` / `publish:github:fast` authenticate their fetches too;
  previously only pushes carried a token, so every fetch of a private mirror
  failed.

- **`tests/meta/test_publish_sync.py`'s fast-forward tests no longer depend on
  the ambient `init.defaultBranch`.** Its bare-remote `git init` and its
  `_race_remote_main` clone didn't pin `-b main`, so under a non-`main`
  default (git <2.28's built-in "master", or any global override) the race
  helper's `git push origin main` failed outright. Both call sites now pin
  `-b main`, matching the pattern already used in
  `test_backport_from_github_script.py`.

- **The PyO3 binding crate is held to a 75% line floor on both CIs again.**
  GitHub's gate read 41.7% because llvm-cov counted three instrumented copies
  of `lib.rs`, only one of which ever ran: `cargo test` now excludes the
  test-less `spectrafit-core` crate, and the instrumented pytest step no longer
  lets `uv` rebuild the extension. GitLab had dropped the floor in June; its
  `rust-cov` job now runs the binding tests against the instrumented build and
  enforces it. New binding tests cover the zero-copy numpy path, sigma
  weighting, ragged and empty inputs and overflow guards, taking the measured
  binding coverage from 68% to 93%.
- **The RO-Crate no longer drifts on every commit.** `datePublished` was read
  from `git log`, so a crate generated before its own commit could never match
  a rebuild after it (and shallow clones broke it outright). It now comes from
  `CITATION.cff`'s `date-released`, falling back to a pinned date; the two
  nested crates also name their author with an ORCID.
- **Packaging metadata uses the PEP 639 licence form** (`license = "MIT"` plus
  `license-files`), with classifiers for the platforms, interpreter and typing
  the project actually supports and a `Documentation` URL. The maturin floor
  rises to 1.9, the first release with full PEP 639 support.

- **`fit_arrays`/`fit_arrays_numpy` mapped a Rust panic to an uncatchable
  `PanicException`**; solver-invoking entry points now raise a catchable
  `ValueError`.
- **VarPro reported permuted standard errors** — `fill_parameter_stderr`
  associated each error with the wrong parameter.
- **Floating-point values crossing the PyO3 boundary could round to a different
  value** than the one computed.
- **`gradient_norm` and the last `gradient_norm_history` entry mixed two
  different quantities.**
- **The rat43 NIST StRD fixture certified the wrong degrees of freedom.**
- **Three published model formulas were wrong**, including `log_normal`'s
  docstring.
- **Documentation claims the code does not support**, and counts across `docs/`
  that had drifted with nothing guarding them.

## [0.1.0b1] - 2026-06-23

> Prepared, not released — see the release-status note at the top of this file.
> No `0.1.0b1` tag exists.

### Changed
- Promoted to **beta** (`Development Status :: 4 - Beta`). Intended as a
  non-public, GitLab/GWDG-only reproducible **source** release
  (clone + `uv run maturin develop`); no PyPI/wheel publish, no DOI. The
  version bump and metadata landed in-tree on this date; the tag was never
  cut.

### Fixed
- **Lean wheel (Option A packaging).** Removed the `spc-bench` `[project.scripts]`
  console script (it ImportError'd on a clean install because its deps live in
  the `[benchmark]` extra) and repointed every caller — the `poe` tasks and the
  GitLab CI jobs — to `python -m benchmark.cli` / `uv run poe benchmark`. Scoped
  maturin to `python-packages = ["spectrafit_core"]`.
- **Benchmark gate integrity.** The accuracy axis now fails on a non-finite
  `|Δr²|` (previously `NaN > threshold` silently passed and the value was coerced
  to `0.0`); the primary GitLab pipeline now enforces `python -m benchmark.cli
  gate` on push.

## [0.1.0a1] - 2026-06-13

> Prepared, not released — see the release-status note at the top of this file.
> No `0.1.0a1` tag exists.

### Added
- MIT `LICENSE` file; `CITATION.cff` (CFF 1.2.0); `CONTRIBUTING.md`,
  `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1), `SECURITY.md`.
- `LIMITATIONS.md` disclosing the benchmark's self-audit gaps (W2c κ(J),
  NIST 4-of-27 subset, χ²-floor convergence proxy, JAX-no-σ).
- `pyproject` `authors`, `[project.urls]`, and PyPI classifiers (alpha).
- Research-grade `README.md` intro with status, citation, and license sections.

### Changed
- Markdown documentation consolidated (129 → 91 tracked files).
- `rrt` `repo-root-required-files` contract extended to enforce the new
  governance/legal files.

### Added — 2026-06-08 / 2026-06-09
- **`spc-bench` CLI surface gained four subcommands.** `forensics [--run ID]`
  renders matplotlib PNGs of {observed spectrum, per-backend fit, residuals}
  for every `regression_case_ids` entry of a run; `sweep --tiers 1,2,5,10`
  runs the bench at multiple `--reps` budgets and emits a budget-vs-signal
  table; `trend [--field --last N]` reads `.spectrafit_reports/index.json`
  and prints ASCII sparklines plus a table of the four gate axes across
  history; `pin-baseline` / `show-baseline` / `clear-baseline` manage
  `.spectrafit_reports/perf_baseline.json`.
- **`BenchReport.manifest: ManifestSignals | None`** (`SCHEMA_VERSION` 1.1 →
  1.2). Surfaces the four gate-axis numbers — `geomeanSpeedupVsBaseline`,
  `maxAbsDeltaR2`, `spectrafitWinRate`, `regressions` — plus optional
  `PinnedBaseline` on the typed contract so the web `GateBadge` renders real
  values instead of pointing users at the CLI. Additive minor; Pydantic
  defaults keep every 1.1 payload on disk valid.
- **IRLS robust-loss selection from Python.** `FitOptions(solver="irls:huber"
  | "irls:bisquare" | "irls:biweight" | "irls:cauchy")` reaches the underlying
  `WeightFn` variant via the colon-split parser in `dispatch.rs:108-110`. New
  `tests/test_irls_weights.py` pins each variant.
- **Trust-region power-user knobs.** Three new `Option<f64>` fields on
  `FitOptions` — `delta0`, `max_delta`, `eta` — reach `TrustRegionConfig` in
  `dispatch.rs` for the `dogleg` / `newton-cg` solvers. `None` keeps the
  library default; `Some(v)` overrides. New `tests/test_tr_knobs.py` proves
  the knobs reach the TR core (an impossible `eta=1.5` forces
  `NoImprovement`).
- **Cycle methodology codified** at `docs/methodology.md` (cycle pattern,
  fan-out playbook, verification loop, which-skill-when matrix, sprint
  cadence, anti-patterns). `CLAUDE.md` Synopsis links to it.
- **Rust binding audit** at `docs/reference/rust/binding-audit.md` enforced by a
  `scripts/audit_bindings.py` CI guard — fails the pipeline when a new
  `#[pymodule]` registration or `Solver::` variant lands without a doc entry.
- **Runnable examples** at
  `docs/examples/{fitting,shared_params,multi_dataset,3d_fitting}.md`.

### Changed — 2026-06-08 / 2026-06-09
- **CI redundant-loading elimination (Cycle 30, four commits).** GitLab
  base image switched from `python:3.13-slim` to the public Docker Hub
  `nikolaik/python-nodejs:python3.13-nodejs22-bookworm` (Python 3.13 +
  Node 22 + uv baked in — no own-registry maintenance per user
  constraint). `CARGO_HOME` + `RUSTUP_HOME` moved under
  `$CI_PROJECT_DIR` so rustup + cargo-llvm-cov persist via the
  project-tree cache. `cargo install cargo-llvm-cov --locked` replaced
  with the prebuilt tarball from `taiki-e/cargo-llvm-cov/releases/v0.8.7`
  (GitLab) and `taiki-e/install-action@v2` (GitHub). Apt build-deps
  install gated on a job-level `NEEDS_BUILD_DEPS=1` variable —
  cmake/gfortran/lapack/openblas now installs only in the 3 jobs that
  actually compile `netlib-src` (lint:rust, test:python, test:rust);
  the other 8 jobs skip the ~1.5 min apt cost. The step-summary step
  refactored from four `uv run coverage report` shell-outs to one
  `coverage json` + four `jq` reads. Expected savings: GitLab ~40–55
  min/pipeline (image swap + cache + apt gating); GitHub ~2.5–3.5
  min/pipeline.
- **GateBadge redesign (`cupertino-council` skill).** Vertical accent edge,
  four equal-weight number cells, "All clear" / "Investigate N case(s)"
  subtitle (grepable tag survives in `data-gate-status`), informational 6 s
  breath on the status dot (pulses only when PASS AND perf ratio ≥ 95 % of
  pinned), 60×14 SVG sparkline under the geomean cell when a pin exists.
- **Suite distributions trio redesign (council + data fix).** `panels.tsx`
  `suiteSpeedRows` and `suiteAccRows` no longer use `?? 1` / `?? 0` defaults
  for missing backend metrics — the previous behaviour faked 85 jax samples
  per violin. Per-backend `n=N` annotations surface via the existing `annot`
  slot; partial-surface backends get a dimmed row label via a new `dim?:
  boolean` field on `DistRow`. Layout overridden to `1fr 1fr 2fr` so the
  scatter (the thesis) is the centrepiece.
- **scipy-ls trio** (`scipy-ls-lm` / `scipy-ls-trf` / `scipy-ls-dogbox`)
  rejoins the benchmark backend roster (3 → 6 oracle). `SOLVER_META`
  extended; `synth.py` perturb/base_ms extended; tests relaxed to subset
  assertions.

### Fixed — 2026-06-08 / 2026-06-09
- **Engine regression policy** (`engine.py:run_suite`) excludes oracle
  failures on `optfn` cases, mirroring the accuracy-axis policy. Without
  this, 9 of 11 regressions on `2026-06-06_run_012` were oracle
  multimodal-trap noise the accuracy axis already accepted.
- **Off-domain runaway guard r²-escape**
  (`crates/spectrafit-solver/src/postfit.rs`). CX-017 reached r² = 0.96236
  but was mislabelled `success=false` because `amplitude = 2.55e3` was
  outside the data envelope — for area-normalised peak models the amplitude
  is an integrated area, not a peak height. Guard now skips above `r² ≥
  0.5`.
- **Soft-failure r²-quality upgrade** in `apply_postfit_guards`. OF-005
  reached r² = 0.9921 but reported `no_improvement_possible`; the upgrade
  promotes `success=false → true` when termination is soft AND r² ≥ 0.9.
  Numerical errors stay failures regardless.
- **`graph.py` coverage** raised from 69.8 % to 82.6 % by exercising
  `GlobalFitGraph.fit_all_slices`; per-module CI floor lifted from 65 → 80.
- **GitLab CI hardening.** `.gitlab/00-defaults.yml` `before_script` now
  fail-fasts when build tools are missing post-apt-install — surfaces the
  cause in 20 lines instead of 200 lines of cargo trace.

### Fixed
- **CI / pre-commit governance:** repaired a long-red pre-commit suite — corrected
  validator script paths after the `.github/skills` → `.claude/skills` move, removed
  two obsolete validators (`validate-scenarios` YAML, `validate-model-stub` `ModelKernel`)
  that checked a superseded architecture, updated `pre-merge-dag.sh` allowed-deps for the
  per-method solver-crate split, dropped the uninstalled `mypy` hook (superseded by `ty`),
  and scoped the `ty` / docstring checks to project sources (not `.claude/` tooling).
- **Type checking:** cleared all `ty` errors across `python/` and `tests/` — widened
  `MeasurementData.x` to match its 1-D→2-D runtime promoter, typed `Parameter` bound
  validators and the graph eval `params` (`Mapping[str, object]`, no bare `Any`).
- **Solver:** order-safe VarPro routing (filter `amplitude` by name, not positional
  `.skip(1)` over a HashMap) and point-major n-D `x` layout in the DE/global path.
- **Graph:** reject duplicate node IDs and out-of-range `dataset_index` instead of panicking.
- **PyO3 boundary:** removed the dead `ExpressionNotImplemented` error variant, corrected
  the `_core.pyi` exception docs, and made `evaluate` reject multi-dataset / n-D input.
- **Tests:** removed a stale `xfail` masking the (landed) 2-D fit path and enabled
  `xfail_strict`; added a `ModelType` ↔ Rust parity entry for the new kernels.

### Added
- **`poe report_html` pipeline:** build the Rust extension → run the benchmark → bundle a
  single, self-contained, deployable `report.html` (JS/CSS inlined via
  `vite-plugin-singlefile`, the report inlined as `window.__BENCH__`) that opens offline with
  no server. Stored at `.spectrafit_reports/benchmark/<run>/report.html`. `data.loadReport()`
  prefers the inlined data when present, else fetches `/api/report` as before.
- **Benchmark web UI — greenfield rebuild** on the frozen JSON contract: a Vite + React
  app with 5 views — **Overview** (new default hero: all-backend head-to-head with
  co-winner ties on metric equality, suite distributions, initial→best parameter recovery
  ±σ, error-vs-runtime, and the 2-D map + time-resolved series as sections) / Dashboard /
  Report / Cockpit / Export. Category-grouped sidebar navigation. The data binding has no
  silent `?? PRIMARY` fallback and enumerates backends via `solversOf(F)` (no hardcoded
  backend ids — enforced by a source-scan test). A `vitest` suite
  (`web/src/__tests__/*`) replaces the ad-hoc `web/scripts/*.mjs` smokes; `npm run smoke`
  now runs vitest.
- **2-D fitting as a real subject:** the benchmark `_multidim()` now fits the 2-D map with
  spectrafit's native `gaussian2d` kernel (`source=spectrafit-core`), replacing the prior
  scipy oracle.
- **Time-resolved series:** a real `GlobalFitGraph` joint multi-dataset fit
  (`_time_resolved()`) — peak centers/widths shared across all time slices, per-slice
  amplitudes free (recovered kinetics).
- **Contract:** `TimeResolved` / `TimeSlice` / `PeakTrace` shapes and
  `Featured.{time_resolved, guess_params}` (initial-guess values for the recovery table).
- **Ground-truth invariants:** `tests/test_bench_invariants.py` (Tier-1 fast + Tier-2
  `slow`) — every suite category is deep-dived, the analyzed set is multiple + unique,
  per-case plots are distinct, all floats finite, and optfn carries spectrafit + lmfit but
  not jax.
- New model kernels: `tauc`, `cauchy_dispersion`, `kww` (+ catalog drift-guard test).
- Project-scoped MCP servers (`context7`, `github`) in `.mcp.json`.
