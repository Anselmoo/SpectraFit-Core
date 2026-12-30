# Changelog

All notable changes to `spectrafit-core` will be documented in this file.

This project follows repository release policy enforced by `repo-release-tools`.

> **Release status — `0.1.0` is the first release.** Tag `v0.1.0` is the first
> version published to PyPI, as a GitHub release archived on Zenodo; its date
> is 2026-09-29. Before it, `v0.1.0rc1` was a
> release candidate with the same content, published to TestPyPI only as a
> GitHub pre-release. The `[0.1.0b1]` and `[0.1.0a1]` sections below record the
> dates on which those version bumps were *prepared in-tree*; neither was ever
> cut as a release, so neither date is a release date. `0.1.1` is a patch
> release of the repository's reproducibility material; its compiled library is
> built from the same sources as `0.1.0`. `0.1.2` adds the benchmark harness's JAX
> compile budget; the compiled library is unchanged again. `0.1.3` changes the
> compiled library: the meaning of `success` and the bound handling of the LM
> solvers, the tied-parameter finite-difference step and the true
> Voigt profile.
>
> **Scope note.** `[0.1.0]` below collects everything since the `0.1.0b1` bump
> and summarises the development log by theme rather than reproducing it entry
> by entry.

## [Unreleased]
### Changed

- **Pull requests on GitHub are reviewed by [PR Review Gate](https://github.com/Anselmoo/pr-review-gate).** It reviews once when a pull request is ready and signs in without
  a stored key. `REVIEW.md` holds the rules for the reviewer. The status `review-gate` replaces `claude-review-gate` and is not a required check.

## [0.2.0-alpha.2] - 2026-12-30
### Added

- **A warning for a dataset that no node describes.** In a joint fit where every node has a `dataset_index`, a dataset without a node is
  compared with a curve of 0. The result now says so with the warning `dataset_without_model`, which names the datasets by their index. 0.2.0a1 cannot
  read a stored result that carries this warning. The engine opens an envelope with a result of 0.2.0a1; `WireEnvelope` in Python takes only
  the schema of its own version, as before, and refuses it. A result stored without an envelope can be read as it is.

- **The licences of the libraries inside the diagram script of the documentation.** `mermaid.LICENSE` now holds the texts of all 73 packages in the vendored
  mermaid, taken from the npm packages of exactly these versions by `scripts/bundled_licenses.py`. A vendored file without a licence, or with the list of another script,
  now fails `scripts/check_vendored_assets.py` instead of giving a warning.
- **The licences in the benchmark report.** The single-file `report.html` carries the licence texts of React, d3, KaTeX, Observable Plot and its fonts at its end. The
  build stops when one is missing.
- **A release needs the full pipeline.** An urgent repair can reach GitHub before the pipeline on GitLab has ended. A tag on such a commit now stops
  before anything is built, until that pipeline has passed. The release guide has a section on it.
- **A changed file that is public already needs no new approval.** It passes when the check for private content finds nothing in it. The owner still approves a file that
  becomes public for the first time, and a changed file for which the check has an exception that no longer holds. What the check cannot recognise, such as an unpublished result in prose or
  the text in a picture, is no longer looked at in a changed file.
- **The review of the published files is a page.** `scripts/publish_approval.py review` writes one HTML file and opens it: the decisions come first with the
  place marked, then the changed files by topic. `approve COMMIT` renews the exceptions that were shown there too.
- **The packages are compared with the commit in every pull request that changes them.** This ran only at a tag, so a difference that the comparison
  did not know stopped the release. The packages also carry the time of the commit now, and the engine is compiled once from the sdist.

### Fixed

- **`r_squared` of constant data has a meaning.** If every `y` had the same value, it compared rounding errors and could be 1 for a wrong curve or about
  $-10^{29}$. It is now 1 when the curve meets the data within the `tolerance` of the fit and 0 otherwise; data of zeros are met only by a curve that is exactly 0. A fit whose peak vanished on such data
  is `degenerate_fit` for every value of the data but 0, if the position or the width of the peak was free. The distance is the root mean square of the
  residuals relative to the data, never more than $10^{-6}$, however loose the `tolerance`. The values of all other data are unchanged.
- **The documentation judges a benchmark only if it was made with the version shown.** The pages of 0.2.0a1 said "Accuracy check failed", because they
  held a run of 0.1.3 against the known failures of 0.2.0a1. The run also passes its results for NIST StRD and the error bars on now.
- **The end of a benchmark run names known failures apart from regressions.** It called both "backend regressions", also when the gate counted none.

## [0.2.0-alpha.1] - 2026-12-29
### Added

- **The home page says in one line what the package is written in**: "Runs in Rust · Used from Python".
- **A note on the origin of the pictures** on the home page of the documentation: which were rendered with OpenAI Codex and which scripts draw.
- **Eight picture tiles on the home page**, each for a common task, such as separating overlapping lines, dealing with outliers or reading the result.
- **A moving picture above the tables of the functions.** One line changes slowly between seven curves that the library computes; each name leads to its table. It can be stopped,
  and stands still for readers who ask their system for less motion.
- **Drawn spectra in the head of every documentation page but the home page and in the foot of every page**, which stand on one ground without
  lines between them, a gradient behind the icons of the overview pages, and four drawings on *Why SpectraFit-Core*. The home page names the SoftwareX article with its DOI.
- **"Choosing a solver" starts with four cases to pick from.** One plot of simulated data for each switches between the start, `"auto"` and the solver that suits
  the case; it works with the keyboard and without JavaScript. A table says what each solver takes, and a test holds it to the engine. *Solver selection* is now *What the
  numbers of a fit mean*: it begins with the meaning of `reduced_chi2`, `stderr`, AIC and R² and with what they mean for each noise model, and a simulation shows how often a standard error
  covers the truth. The formulas follow, and the inside of the solver stands at the end. A script draws the figures from fits.
- **Limitations** says how often a fit from start centres in the wrong place ends in a wrong curve with `success=True`, and that `varpro` can raise
  `SpecError` where another solver returns a failed result. The cost of an operator on a `float32` axis is the same number everywhere, about 1.6 times.
- **The quickstart loads a file, fits it and plots the result.** A test runs the example and compares what it prints.
- **The function catalogue has its own tab next to "Home" and a button on the home page.** Its address is unchanged. A search without a hit
  shows a picture and a hint instead of an empty page, and *Log-normal* stands among the asymmetric peaks.
- **Thirteen icons for the how-to pages and two pictures**, for a search without a result and for a benchmark that has not run.
- **The version on the home page and in the banner comes from the package.** `docs/_render_status.py` writes both; for a pre-release they also
  name the stable version.
- **A fit that did not end at a minimum says why it has no standard errors.** Each free parameter that is not on a bound and not held by a
  relation has the new `stderr_reason` `"not_stationary"`; it was `None`. `FitResult.explain()` says it in a sentence, also when
  every free parameter is on a bound, and names the first three parameters that a warning calls unidentified or poorly determined. No number changes, and `schema_version` stays; a development build that
  does not know the value refuses such a stored result.
- **The pages say that 0.2.0a1 is an alpha and how to install it by its exact version.** A plain `pip install spectrafit-core` still gives 0.1.3. A test
  holds these sentences to the version of the package; the release tool no longer writes them, because it knows neither the spelling of `pip` nor the stable version.
- **The reference of the benchmark's default tolerances names 0.2.0a1.** Its values are unchanged.
- **The tests of memory limits measure the memory of their own process.** On Linux `ru_maxrss` of a new process begins with the peak of the one
  that starts it, so after a large test the growth read as 0 and two of the three passed whatever the call took. All read `VmHWM` now; the limits are unchanged.
- **A test holds `kind`, `node` and `param` of a `BatchItemError`** for a tied parameter that ends outside its `min` or `max`.
- **A test finds references to the private tracker in published files**: numbers and addresses of issues and merge requests and the ids of findings, requirements, decisions and tasks. A
  short list names the few that may stay.
- **`evaluate`, `evaluate_components`, `FitGraph.eval` and `FitGraph.eval_components` take `dataset`**, the number of the dataset whose curve is meant.
  The nodes of other datasets do not count; among the components they are 0. The help said that several datasets can be given,
  but exactly one can.
- **`BatchItemError` has `kind`, `node` and `param`**, those of the error that the single fit raises; each can be `None`. Its message counts the
  dataset as `index` does; it said `dataset 0` for every spectrum. The failed rows of `_core.fit_arrays_batch` have the same three keys.
- **`GlobalFitGraph.fit` and `GlobalFitGraph.fit_all_slices` take `threads`** and pass it to every fit they make, as `fit` takes it.
- **`evaluate`, `evaluate_components` and the two methods of `FitGraph` take `result.parameters` as it is.** Until now the values had to be
  taken out one by one.
- **Pages on errors and on fits from many starts.** *Handling errors* says what to catch, where a `ValidationError` names its place and
  what `EngineError` and `InternalError` mean; *Multi-start fit* has an example of `fit_multistart`. The reference lists every exception
  class with its kinds. The quickstart shows the curve on a finer grid and how to save and load a result, and the page on joint fits the curve of one dataset. A test runs the blocks of these pages.
  It also names the error that `varpro` can raise in a fit without bounds.
- **The CI job for the feature `ode` also runs `test_fit.py`**, whose fit of `kinetic_ode` every other job skips. A test requires the
  script of that job to run every test file that asks the bindings for the feature, and to name only files that exist. A change to such a
  file alone starts the job.
- **The tests that only one CI job runs leave a JUnit report, kept for 30 days.** On GitLab, `test:rust:ode` reports the Rust and the
  Python tests of the feature `ode`, and `test:rust` those of `spectrafit-types` with the feature `schema`. Before, their outcome stood only in
  the job log. `scripts/check_ode_crate.sh` writes its reports where cargo-nextest is installed and runs the same tests with
  `cargo test` elsewhere. A test fails when a report or its path in a job is missing.
- **A test requires a comment starting with `// SAFETY:` directly above every `unsafe` in the crates.** Only the method signatures of the
  two allocators in the tests are exempt. The scan reads the files as text, so it also covers code that only macOS compiles.
- **A test compares every parameter and standard error of the NIST table with the recorded one.** Each may be better by any amount and
  at most one digit worse. Linux x86-64 and macOS arm64 have a table each.
- **The JUnit report keeps the largest relative differences of the recorded `varpro` fits**, for chi-square, values and standard errors.
- **The test of the terminations no longer accepts `cancelled` from a solver called from Python.** Only a Rust caller can cancel a run.
- **A test compares `web/openapi.snapshot.json` with the live OpenAPI document**, with numeric limits, which the generated TypeScript
  types do not carry.
- **The test of refused identifiers reads the message itself.** It has to hold the id in quotes, for `target_node` and `target_param`
  too; before, the input that pydantic prints beside the message was enough.
- **A test compares the release that the warning of `by_name()` names for its removal** with the one in this file.
- **Every test with recorded bits says whether it compared them.** On a processor other than that of the recording it compares only
  values. A Rust test then writes a line to standard error, which `cargo test` shows without `--nocapture`; in Python the values and
  the bits have a test each, and the one of the bits is skipped with the reason.
- **Four tests notice faults they let through before.** The Tougaard background has to go through the Fourier transform, the derivative of a
  tie with a square root is checked at every point of the curve, the generator of the derived reference values must not write before its check has
  passed, and the time limit of the threaded alignment test counts for all threads together.
- **The test that derived quantities are computed once per fit** now uses a fit of at least 30 iterations; before, it had about 10.
- **A test lets items of a batch panic.** Each is an error at its own place, and the other items have the bits of a single fit.
- **A test compiles programs that use `check_jvp` and `check_graph_jvp`** with the feature `testing`, where they build, and without it,
  where the import has to fail.
- **More derivatives are compared with formulas far from zero and for narrow curves.** `true_voigt`, `pseudo_voigt`, `arctan_step`,
  `erfc_step`, `exp_gaussian`, `gaussian2d`, `gaussian2d_corr`, `gaussian_nd` and `kinetic_species`, at position 7100 with widths
  1 and 0.01 and at position 0 with width 1e-4, to 1e-6 of the largest entry of a column.
  The parity tests already compare `gaussian` and `lorentzian` there; the header of the new tests says so.
- **The check of operator derivatives in random directions runs with every test run of `spectrafit-graph`.** Before, it needed the
  feature `testing`, which no job switched on for it.
- **Mutation tests of the Rust crates on GitLab** (`mutants:*`), by hand in branch and merge request pipelines or by a schedule with
  `MUTATION_TESTS=true`, never otherwise. One run covers one crate, or an even part of a large one, on up to six jobs. Surviving mutants
  do not fail the pipeline, a broken run does. The page on the CI pipeline says how to start a run and what the counts mean.
  In a pipeline that also sets `CI_IMAGE_REBUILD` or `CREDENTIAL_CHECK` no mutation job runs; a test holds that.
  A schedule on a tag has no mutation job, and a run whose `mutants:start` failed ends with an error and does not take another crate.
- **The tests of the hooks no longer let uv sync the environment**, so they do not change the installed extension while other tests run.
- **The tests of the mutation scripts take the exit status of either `timeout`**, that of GNU and that of Ubuntu 26.04. Those of
  `run_mutants_shard.sh` are skipped on macOS, which has none.
- **`scripts/mutants_summary.py` counts the mutation tests of a Rust crate**: killed, survived, timeout and no tests (the mutant does not
  compile), and tells survivors from a broken run. `scripts/mutants_plan.py` chooses the crate and its shards,
  `scripts/run_mutants_shard.sh` runs one shard, and `scripts/install_cargo_mutants.sh` builds a pinned cargo-mutants.
  A shard that tested another number of mutants than planned, or mutants of another shard, makes the run broken.
  `scripts/mutants_plan.py turns` lists the parts of every crate and the turns of the schedule.
- **`benchmark/block_arrow_speed.py` times a joint fit in blocks against as many independent fits.** With `SPECTRAFIT_PROFILE=1` the engine
  now also prints the time of a whole call without the JSON around it, which the script reads. The script checks for less than twice the
  time for 200 datasets of 1000 points on 8 or more cores.
- **`FitOptions(jacobian_mode="block_arrow")` fits many datasets with parameters of their own.** In a joint fit in which each free parameter
  belongs to one dataset or to all, the rows of a dataset are formed with the columns that act on it, and a step solves for the
  parameters of one dataset after the other. The result is that of the dense fit to rounding, and the same bits on any number of
  threads. Any other graph is refused with the new kind `block_arrow_unsupported`.
- **`benchmark/chunked_speed.py` times a chunked fit against a dense one.** It records the CPU, both times and the peak memory of both
  processes, and compares the fitted values. The script checks for a third of the time with a million points on 8 or more cores.
- **`FitOptions(jacobian_mode="chunked")` fits data whose Jacobian does not fit into memory.** The rows of 4096 points are formed at a
  time and only sums and triangular factors of the size of the parameters are kept. Use it with `fit_fast`: `fit` also lists the curve
  of every node at all points, which can need as much memory as was saved. The result is that of the dense fit to rounding where the data
  determine the parameters, and the same bits on any number of threads. For `lm`, `trf` and `auto` with up to 40 free parameters and nodes that belong to all
  datasets. Everything else is refused, with the new kinds `chunked_unsupported_scoped` and `chunked_unsupported_svd` among others.
- **The Levenberg-Marquardt driver can run without a Jacobian.** With `StepKind::NormalBlocks` a problem supplies `J^T J`, `J^T r` and the
  column norms (`TrustRegionProblem::normal_equations`), in one piece or as an arrow of blocks (`ArrowMatrix`), and the step comes
  from a block Cholesky elimination. Python reaches it through `jacobian_mode`; the other ways to form a step give the same bits as before.
- **A recording of five fits of several datasets**, with shared and own nodes, bounds, ties, `sigma` and a noise scale per dataset. A
  test compares the whole result with it bit for bit.
- **A run can be cancelled between two steps**: `cancel()` of `LmRun` and `RadiusRun` (Rust) ends it at the last accepted point,
  and the result says `termination="cancelled"` with `success=False`. No function of the Python package does so yet.
- **`FitResult.iterations`: what each step did.** One `IterationRecord` per accepted step of `lm`, `trf`, `geodesic`, and of
  `auto`, `irls` and `global` where they use them: `cost`, `gradient_norm`, `step_norm`, `lambda`, `rho` and
  `rejected_trials`. It is left out of the JSON when empty. No fitted number moves.
- **A Levenberg-Marquardt run can be saved**: `LmRun::state` is the run as data (`LmState`, with serde), and `resume` goes on
  from it with the bits of the run without a break. Rust only.
- **A recording of the iterative solvers**: `state_machine_parity` compares 1245 runs of `lm`, `trf`, `geodesic`, `auto`,
  `dogleg` and `newton-cg` with it bit for bit, among them graphs with bounds, ties, masks and small budgets and a problem
  for every stop reason.
- **`scripts/bench_fd_threads.py`** times the finite-difference Jacobian of ten peaks with five ties on 1, 2, 4 and 8 threads and
  writes the medians as JSON. No measurement is part of the repository.
- **A recording of the finite-difference Jacobian.** The Jacobian of ten peaks with five ties, and a whole fit with
  `jacobian="finite_difference"`, are pinned bit for bit and compared on 1, 2 and 8 threads.
- **Fits of data with correlated noise.** `MeasurementData(x=x, y=y, noise=BandedNoise(...))` minimises `r^T S^-1 r` with the
  covariance matrix `S` of the noise, for data that were interpolated or come from a detector that spreads its counts. The standard errors
  are then right: for a peak interpolated half a step off, one standard error of the width covers the truth in 69 % of 1000
  simulated spectra, and in 53 % when the points are taken as independent. `lm`, `lm-legacy`, `trf`, `geodesic`, `dogleg`, `newton-cg` and `nnls`
  take such data and `auto` runs `trf`; `varpro`, `irls` and `global` refuse them, as do leverages, counts and `fit_batch(align=...)`. Masks,
  several datasets, ties, bounds, relations, bands and multi-start fits work. A bandwidth of 0 gives the result of `sigma` bit for bit.
  A matrix that is not positive definite, or too close to a singular one as after smoothing, is refused.
  `describe(has_noise=True)` answers for such data. The options of the global search do not change what
  `global` refuses, and the docs name the cut of the smoothing in their example.
- **Result fields for correlated noise.** `noise_model="banded"` says that chi2 is `r^T S^-1 r` with the covariance matrix `S` of
  the noise. `FitResult.bandwidth` and `FitResult.kappa_lower_bound`, a lower bound of the condition number of the
  correlation matrix, are set for such a fit and left out of the JSON of every other. The warning `noise_ill_conditioned` and the
  error kinds `noise_missing`, `not_positive_definite` and `ill_conditioned` are new.
- **The engine can factorise a banded covariance matrix and whiten residuals with it.** The Cholesky factor of `N` points and
  a bandwidth `b` costs `N b (b + 1) / 2` multiply-adds, and agrees with the dense one of `faer` to 1e-13. The condition
  number is estimated for the correlation matrix, so that points of different precision do not count as a problem.
- **`MeasurementData.noise` and `BandedNoise` on the wire.** The covariance matrix of noise that is correlated between
  neighbouring points can be given by its diagonals, in place of `sigma`; a dataset with both is refused
  (`noise_and_sigma_exclusive`), as is a diagonal of a wrong length (`noise_length_mismatch`). Data that use the field are written
  as `"0.2"`, and data without it byte for byte as before.
- **`benchmark/search_speed.py`** times a generation of the global search on 1, 2 and 8 threads and writes the result as JSON. The
  engine reports the time of the search with `SPECTRAFIT_PROFILE=1`.
- **A global search can list the minima it found.** With `FitOptions(de_refine_top_k=3)` `FitResult.minima` holds up to three
  distinct minima (`SearchMinimum`: the free parameters and chi2), the result first. Two peaks that can exchange their names have one for
  each naming. Two ends count as one minimum when no parameter differs by more than a tenth of its standard error. Up to 12 the
  fit itself is the same as without the option. The register of the numerical methods has the rule.
- **A global search can start from given points.** `FitOptions(de_init=rows)` takes the first population as an array with one
  row per candidate and one value per free parameter, in the order of `covariance_param_order`, in place of a random one. The
  rows are used as they are. Fewer than 4 rows, rows of the wrong length, and values that are not finite or outside the bounds of their
  parameter are refused, and so are graphs with relations and every other solver.
- **The global search can evaluate a whole generation in parallel.** `FitOptions(solver="global", de_update="generational")` draws all
  trials of a generation from the population before it, evaluates them on all threads and compares them once. The result
  is the same bit for bit with any number of threads. The default stays the search that replaces a candidate at once, and
  its numbers do not change. Every other solver refuses the option.
- **The result names its global search.** `FitResult.global_algorithm` is `"de/rand/1/bin"`, or
  `"de/rand/1/bin;generational"` with the new option; `FitResult.rng` names the generator as before.
- **A graph can limit the gap or the ratio of two parameters.** `FitGraph(relations=[Relation.ordered("a.center", "b.center")])`
  gives two peaks fixed names, and `Relation.ratio(...)` holds a ratio between limits. Every step of a fit keeps the limits and the
  bounds of both parameters. Results, `params_history`, `describe`, `bands` and derived quantities speak of the
  parameters of the graph; `FitResult.relations` has the value, the standard error and the active limit of each relation, and the warning
  `relation_active` names those on their limit. `varpro` and `nnls` refuse such a graph and `auto` takes `trf`.
  The end point is also tested where limits meet, with the noise and the weights of the fit, and the fit starts again from a
  lower point. Where that does not help, the result has `success=False` and `not_stationary_within_relations`.
- **A test holds every draw of a sampler to the limits of a graph.** An ensemble that takes `Relation.holds` as its prior stays
  within a gap and a ratio, and an order removes the exchange of two equal peaks.
- **Relations that cannot be kept are refused before any evaluation**, with the kinds `unknown_relation_parameter`,
  `relation_cycle` and `invalid_relation`: contradictory and circular orders, unknown names, and limits that no solver could keep
  together with the bounds of the parameters.
- **`FitGraph.relations` and `FitResult.relations` on the wire.** A graph that uses the field is written as `"0.2"`. Both are
  left out when unused, so requests without relations are written and answered byte for byte as before.
- **The documentation says how relations work.** The parameter model has a section on limits, active relations and starts.
- **The documentation names the limits of relations.** Three common inputs that are refused with their way out, the advice to start
  ordered centres apart, and what `leverage` adds up to when a relation is on its limit.
- **Counts can be fitted by their Poisson likelihood.** `FitOptions(objective="poisson")` minimises the deviance of the counts
  instead of a sum of squares, for `lm`, `lm-legacy`, `trf`, `geodesic`, `dogleg`, `newton-cg` and `auto`; the other
  solvers refuse it. Least squares with the root of the counts as error gives areas that are 25 % too small at 5 counts per
  bin and 8 % at 20; here the error of the mean area is below 1 %. At
  1 count per bin the intervals of an area hold in 64 % of the cases instead of 68 %. The result has `noise_model="poisson"`: `chi2` is the
  deviance and the covariance the inverse Fisher information. `sigma`, `ridge`, `noise_scale="per_dataset"` and values
  that are no counts are refused (`not_a_count`), and so is a curve that stays below 0 (`curve_not_positive`). Requests
  without the option are written and answered byte for byte as before.
- **The documentation says when to fit counts by their likelihood.** The page on the solver has a section on counts with the
  bias of both ways, and says what each statistic of such a result means; the limitations name the reduced chi2 at a few counts.
- **A global search over two datasets is compared with an independent weighted sum.** One peak belongs to one dataset, a tie
  crosses the datasets and every point has its error; the result has the chi2 of `lm` to 1e-12.
- **The NIST audit records how well the standard errors agree.** `NistParam` has the optional fields `stderr_certified`
  and `stderr_lre`, the digits that agree with NIST's certified standard deviation, for every parameter of the 22
  datasets. A test holds 21 datasets to at least four digits; Lanczos1 is excluded with its reason. No fitted value moves.
- **`stubtest` compares `_core.pyi` with the compiled extension.** `poe stubtest` runs it, `poe lint_ci` calls it, and CI runs it
  where the extension is built, with an empty allowlist (job `lint:stubtest`). The stub now states `__all__`. mypy 2.5.0 is a pinned
  development dependency for this check only; no wheel needs it.
- **The `true_voigt` profile is checked in its wings against mpmath.** The value at 10, 30 and 100 widths from the centre and
  the derivatives over ±50 widths agree to 1e-11 of the entry itself. An error of 1e-6 of the
  peak, about that of the rational approximation used up to 0.1.2, fails the same checks.
- **A seeded global search is proven equal on 1, 2 and 8 threads.** Three Gaussians with nine free parameters and three seeds
  give the same parameters, chi2 and number of generations bit for bit, from Rust and through `threads=` in Python.
- **Confidence and prediction bands of a fitted curve.** `bands(graph, result, x, level=0.95)` gives the curve at any points with
  its standard error, from the covariance and the exact derivatives through ties and shared parameters, and the edges of
  both bands. The quantile is that of the t distribution where the noise level was estimated and of the normal one
  where the data had `sigma`; `quantile=` chooses. The prediction band takes the estimated noise level, that of `dataset`
  where each has its own, or `sigma=`. A result without a covariance, with a parameter that has no variance, or
  with one on its bound raises `SpecError` with the new kind `no_covariance`. So does one whose noise level is unknown: a fit
  without `sigma` to no more points than free parameters.
  A `dataset` that the result does not show is refused. A result of `fit_fast` has no noise levels per dataset, so
  it gives no prediction band for them without `sigma=`. A band holds at each point by itself.
  The extension has the function as `_core.bands`, which takes and returns JSON.
- **The leverage of every point and the weighted Jacobian, on request.** `FitOptions(return_leverage=True)` gives
  `FitResult.leverage`, the diagonal of the hat matrix, from which Cook's distance follows; it adds up to the number of free
  parameters. `FitOptions(return_jacobian=True)` gives `FitResult.jacobian`, the derivatives of the curve over the noise
  level, ties included. Both are off by default, and options and results without them are written as before.
  `fit_batch(compact=True)` keeps them. A Jacobian above 2^24 bytes raises the new `PayloadTooLargeError`, a `SpecError`
  with `bytes` and `limit`, before the fit, and `describe` names it. A masked point has the leverage 0. Leverages of a fit with
  `ridge` are refused.
- **CI builds the workspace without a Fortran compiler or CMake** (job `build:no-fortran`), and fails when the machine has
  either. The page on the CI pipeline describes it beside the check of the dependency tree.
- **A page on the dependency policy** in the contributor guide: the oldest compiler, lowest versions, what may enter the
  crate tree, and the supported Python versions.
- **`deny.toml` states the policy for the Rust dependencies**, and a CI job (`lint:rust-deny`) checks it: no security
  advisory, permissive licences only, crates from crates.io only, and `thiserror` 1 only through named crates.
- **CI checks the oldest supported compiler** (job `lint:rust-msrv`): the workspace builds with the `rust-version` of
  `Cargo.toml`.
- **VarPro fits are compared across platforms** to a relative $10^{-12}$ in $\chi^2$, parameters and standard errors,
  against numbers recorded on Linux and checked with SciPy (`tests/parity/fixtures/varpro_golden.json`).
- **A CI job builds a wheel for the free-threaded CPython 3.14** (`build:wheel-cp314t`). It may fail.
- **CI installs the abi3 wheel into fresh environments of CPython 3.13 and 3.14** and runs `tests/parity` against each
  (job `test:wheel-abi3`, `scripts/test_abi3_wheel.sh`). A test keeps the classifiers equal to these versions.
  The script installs a CPython version that the machine does not have.
- **`scripts/bench_batch_scaling.py` measures how a batch scales with the threads**, for the native call and for
  `fit_batch`, and fails when the results differ between thread counts.
- **Fits from eight Python threads are compared with serial fits**, with a time limit, and a `bench` test measures the
  speed-up of four threads. Tests marked `bench` are left out of the default run.
- **A Linux test holds the thread count of the process.** Importing `spectrafit_core` and fitting with `threads=1` leave it as it was.
- **A page on threads and processes** in the contributor guide: processes times threads should not exceed the cores, and
  what a forked child can and cannot do.
- **A test keeps the type stub of the extension strict.** Every function in `_core.pyi` is annotated in full and no name is typed `Any`.
- **Baselines without a model of the peaks: `spectrafit_core.baselines.baseline`.** Seven methods: `Asls`, `Airpls` and
  `Arpls` (a smooth curve by penalised least squares), `Modpoly` (a polynomial of degree 100 at most), `Snip`, `RollingBall` and
  `Morphological` (windows). The result says how many fits were made and why they ended. The code is our own, after the papers; a few
  conventions the papers leave open follow pybaselines. The
  tests compare it with pybaselines 1.2.1 on 50 spectra, which is a dependency of the tests only. The equations of the smooth
  curves are solved with about 32 digits, so a large `lam` gives the right curve, or an `EngineError` where even that is not enough.
- **Two functions of the compiled extension: `_core.deglitch_batch` and `_core.baseline`.** They take NumPy arrays and settings as
  JSON and return JSON; the two modules above are their typed interface.
- **A check of what a built wheel requires.** `scripts/check_wheel_requirements.py` fails for a wheel that asks for anything but
  NumPy and pydantic outside of an extra, or for a program that only the tests use. The jobs that build release wheels run it.
- **Glitches of many spectra in one call: `spectrafit_core.deglitch.deglitch_batch`.** It flags the points that lie far off
  the median of their neighbours, with a window in units of the axis and a noise floor of the whole spectrum. The spectra
  may differ in length, their axes may be uneven or descend, and points can be excluded. A spectrum that cannot be
  searched has a typed error at its place, and a NumPy array with masked points is refused. The flags
  are the same to the last bit at any number of threads. The tests compare it with a NumPy version on 300 spectra with many windows and thresholds.
- **`benchmark/deglitch_speed.py` times `deglitch_batch` against NumPy.** Both search the same spectra in one run, the flags are
  compared first, and the record names the CPU and its cores. A run inside a virtual machine has no target.
- **The wire format has a JSON Schema and a hash.** `crates/spectrafit-types/schema/` holds the schema of the graph, the
  data, the options and the result, generated from the code that reads them, and one SHA-256 for each.
  `capabilities()` gives the hashes as `schema_hashes`. CI fails when a Rust type and its file differ, and
  when a Pydantic model and its Rust type do.
  In a result the schema allows `null` where the engine writes it for a number that is not finite, also in the curves.
- **A stored request can name the schema it was written by.** `WireEnvelope.seal(model)` puts a graph, data, options or a
  result in an envelope with the hash of its schema, and every `_core` function that takes a graph, data or options as JSON
  reads that form too. A wrong envelope raises `SpecError` before the graph is compiled, with one of the new kinds
  `invalid_envelope`, `unsupported_wire_major`, `unknown_schema_hash` and `unmigratable_schema`. `capabilities()` gives the
  supported `wire_major`. A payload without an envelope is read and written as before.
  A `wire_major` that is no integer, such as 1.0, is refused with a message that says so.
  `WireEnvelope` refuses the same: `magic` and `wire_major` are required, and 1.0 or `true` is no version.
  In Python, `WireEnvelope` reads the schemas of its own version only. The hashes come from the engine when the first
  envelope is made; the package still imports without it.
- **A page on wire compatibility** says which payloads stay readable and what a change of the format needs.
- **A measured curve as a model: the type `reference`.** `reference(id, table=ReferenceTable(x, y), amplitude=...,
  shift=...)` scales and moves a curve given by points, interpolated as by `scipy.interpolate.PchipInterpolator`. A
  point outside the table raises `OutOfTableError`, a `SpecError` with the index of the first such point, unless the
  table has `extrapolate=True`. A graph with a table is written with `schema_version` `"0.2"`; every other graph is written
  as before. The translation to lmfit refuses the type, since lmfit has no such lineshape.
- **A fit does not leave the table of a `reference`.** A step that takes a point outside is rejected, so a shift
  moves only as far as the table reaches beyond the data, and beyond the places a convolution reads for them. A fit stopped there reports `success=False` with a message
  that starts with `out_of_table` and names the node, also one that shares its shift with others. `varpro` cannot reject a step and stops at the first one outside, so `auto` runs `trf`
  for such a graph.
- **Backgrounds that are linear in every coefficient: the types `chebyshev` and `bspline`.** `chebyshev(id, order=10,
  x_min=..., x_max=...)` is a Chebyshev series on a fixed domain, `bspline(id, knots=[...])` a cubic spline with fixed
  knots, equal to `numpy.polynomial.Chebyshev` and `scipy.interpolate.BSpline`. Every coefficient is a linear column of
  `varpro`. A domain or knots out of order raise `SpecError`, and so does a free or tied one of them.
- **A polynomial surface in two coordinates: the type `poly2d`.** `poly2d(id, c_0_0=..., x_min=..., ...)` is the
  general surface of total order 3 in Chebyshev polynomials on a fixed rectangle. The page of the models has the change
  of the coefficients from a surface in powers.
- **A decay behind an instrument response: the type `irf_exp`.** `irf_exp(id, amplitude, center, sigma, tau)` is an
  exponential decay convolved with a Gaussian in closed form, right to twelve digits for widths from a thousandth to a
  hundred lifetimes. `sigma` 0 gives the bare decay, with its full height at `center` and 0 before it.
- **A ridge on the linear parameters: `FitOptions(ridge=...)`.** `varpro` minimises $\chi^2 + \lambda \sum_j c_j^2$, off
  by default, and `auto` takes `varpro` with it. The result names the weight in the new field `regularisation`, and has no
  standard errors and no covariance. Every other solver refuses it, and options and results without it are written as before.
- **`varpro` fits datasets that share their nonlinear parameters.** Nodes with a `dataset_index` and shared or equal
  centres, widths and rates are projected dataset by dataset, for example a time-resolved map with a spectrum per species.
  Such a graph was refused before. Other ties, and a free height for all datasets beside a node of one,
  still are; `auto` chooses as before.
- **First-order kinetics of several species: the type `kinetic_species`.** The names of its rates state the scheme:
  `k_0_1` is a step between two species, `k_1` one out of the scheme. The populations are convolved with a Gaussian
  instrument response and right to twelve digits for rates twelve orders apart. Rates that give no sum of real decays are
  refused with the new error kind `kinetic_not_diagonalisable` of `SpecError`, which `describe` lists too. A fit that meets
  such rates on its way rejects the step and tries a shorter one; `varpro`, and `auto` where it takes `varpro`, use the
  solver for bounded problems for that. Where the best fit lies at such rates, the fit ends beside them, usually with
  `success=False`. Without a response the curve has its full height at time zero, so data may start there.
- **Reactions of any order between species: the type `kinetic_ode`.** The names of its rate constants state the
  reactions, `k_0_0_to_1` for two of species 0 that give species 1. The rate equations are solved numerically, once for
  all points of a curve and once for a Jacobian, whose columns come from the variational equations. The solver is in no
  wheel: a fit without the cargo feature `ode` raises a `SpecError` of the new kind `feature_not_built` that says how to build
  it. Equations without a solution at the start are the new kind `ode_not_solved`, and a step to such ones is rejected.
  Only `global`, which looks for starts of its own, goes on from there. `describe` solves nothing and does not list them.
  `varpro`, `nnls` and `jacobian="finite_difference"` refuse the node, and `auto` takes `trf`. For steps of one species it agrees
  with `kinetic_species` within $10^{-7}$, also at time zero, where the curve has its full height. A `broaden` operator
  counts a point on such a jump by half, also one beside it by rounding, so its error stays of second order in the step where the points are
  equally spaced.
- **`FitResult.ode_solves` states the solver and the tolerances** (`rtol`, `atol`) of every `kinetic_ode` node. The JSON of
  every other fit is unchanged.
- **`benchmark/ode_speed.py`** times a fit and a Jacobian of `kinetic_ode` against `kinetic_species` on the same data and
  writes both as JSON, with the machine and the tolerances.
- **The profile line of a fit counts its Jacobian columns from finite differences**, as `fd_columns`, when
  `SPECTRAFIT_PROFILE=1` is set.
- **A test of `pci_approx` under a Gaussian resolution.** 30 noisy lines, convolved by a quadrature outside of the
  engine, are fitted with the operator `broaden` at a known width and give every parameter back within three standard
  errors.
- **Solver `nnls`.** It solves a fit that is linear in every free parameter exactly and within its bounds; with
  `min=0` on weights that is non-negative least squares, equal to `scipy.optimize.nnls`. A graph with another free
  parameter, a tie that is not linear, or an answer outside the bounds of a tied parameter raises `SpecError`.
  The matrix that measures the end point of every solver holds it too, with six linear problems for all of them.
- **Linear combination fit.** `spectrafit_core.lcf.fit_lcf` fits the weights of measured references to a spectrum,
  none negative and with the sum one, with fixed, shared or free shifts. `weight_errors` gives the errors of the
  weights with those at 0 left out, and none for the tied weight when two references cannot be told apart.
  `varpro` takes no tied weight and says so; use it with `sum_to_one=False`.
- **Alignment to a reference.** `spectrafit_core.align.align` fits the shift of a spectrum against a measured reference,
  with its standard error; `align_batch` does it for many spectra in one call. The start is the shift with the
  smallest weighted residual sum of the reference with its factor and a constant. `fit_batch` has the keyword `align` for the same start
  in a graph of your own, also where the shift or the amplitude of the reference is a shared parameter of the graph. It looks at the
  reference and the `constant` nodes only, so another node as large as the reference can lead it to a wrong shift without a warning.
  Points with a large `sigma`, masked points and gaps do not mislead the start, and a fixed height, a fixed constant and
  the bounds of both count in it. The search takes well under a second for a spectrum of 20,000 points and a reference of
  500,000. When a range of shifts is too long for the finest structure of the reference, the fit is an error that
  says so; bounds on the shift, or `max_shift`, make it short enough. A few points with a `sigma` far below that of the others,
  which make the right minimum much narrower than a step of the search, do not hide it; when they leave too many shifts possible, the
  fit is an error that advises a mask on the other points. At most 8192 such
  places are followed, and from 137 points in use on fewer: about 1.1 million divided by the number of points. A spectrum of a
  few points then takes about 0.3 s at most, not 2 s, but some that were aligned before are refused. A jump between two neighbouring points of
  the reference is searched in steps as short as it needs, unless the range is too long for them;
  the steps are then up to half the distance of the points of the reference.
- **Multi-start is compared with `scipy.optimize.least_squares` from the same starts**, on data with three minima:
  each row must be the minimum SciPy finds from that start.
- **The first step of `lm`, `geodesic`, `dogleg` and `newton-cg` is compared with numpy and SciPy**, through fits
  limited to one accepted step.
- **Closed forms for the steps of `dogleg` and `newton-cg`** that end on the boundary of the trust region, on every
  part of their paths, and for those that end inside it.
- **The scaling factors of `trf` near bounds are checked against their formula**, in both places that compute them and
  in the first step of a fit, together with two fits that reach the data only with them.
  A strict expected failure records that `dogleg` often ends with `budget_exhausted` on data without any noise, although its values
  are right.
- **Exact references for one Levenberg-Marquardt step.** The damped step at a given `λ`, by Cholesky and by singular
  values, and the second-order term of the geodesic step are compared with exact fractions. One test
  records a limit of `StepFactor::solve_rhs` that no solver meets: with fewer rows than columns, the path by singular
  values drops the part of a right-hand side outside the row space of the Jacobian.
- **`scripts/bench_ladder.py --convolution`** times a fit with a convolution against the fit without it, at 10 000
  points by default, and writes the medians, their ratio and the machine as JSON. It is run by hand on an idle machine.
- **Confidence intervals from the profile of chi2** in `spectrafit_solver`: `profile_interval` holds one free parameter
  at trial values, fits the others, and returns where chi2 has risen by the limit of the level. It takes the variance
  and the distribution of `stderr`, so for a linear model the ends are `value ± t · stderr`; otherwise they follow the
  curvature of the model. An end can be a bound, or missing. It is not part of the Python API.
- **Quantiles of the t, F and chi-square distributions** in `spectrafit_solver`: `t_ppf`, `f_ppf` and `chi2_ppf`, for
  any positive number of degrees of freedom. They agree with mpmath to a relative 1e-12 from 1 to 10 000 degrees of
  freedom and need no new dependency. They are not part of the Python API.
- **Convolutions and active backgrounds: `FitGraph.operators`.** An `Operator` acts on the summed curve of nodes.
  `kind="broaden"` convolves it with a Gaussian, Lorentzian, Voigt or tabulated kernel, `"shirley"` and `"tougaard"`
  add the background that follows from it; their parameters are fitted with all others, with exact derivatives. The step
  and the reach of a kernel are fixed from the data at the start of a fit, so masked points change nothing elsewhere,
  and each dataset is treated on its own. Kernels of more than 64 points go through a Fourier transform (new dependency
  `realfft`). The new `FitResult.operators` says how each operator was evaluated. `varpro` refuses such a graph and `auto`
  takes another solver. The table of a `reference` must cover what the kernel reads beyond the data; a point that needs
  more raises `OutOfTableError`. New error kinds are `invalid_operator` and `non_uniform_grid`. A graph with operators is
  written with `schema_version` 0.2. Graphs without operators give the same bytes as before. An evaluation takes the
  step, the default window and the range of the integrals from the `x` it is given, not from the data of a fit: for a part
  of a fitted curve, evaluate the whole range and cut the result. A `window` shorter than the step of the data is refused,
  and so is a kernel table with a value that is not finite, by the name of the operator.
- **Limits for the operators of a graph.** A chain holds at most 32 operators, the model reads a curve in at most 1024 ways,
  and all operators together read at most 32 times the values that the graph has at its data points (16 times for points beside an
  equal grid), or 262,144 if that is more, and never more than 400 million on one dataset with the values of the kernels of all datasets. At that last barrier one Jacobian can need up to about 40 GB. A chain or ways beyond the limit are refused when the graph is built
  (`ValidationError`), too many values by the fit or the evaluation (`SpecError` of kind `invalid_operator`), with the
  name of the operator. Before, a graph of a few kB could run for a very long time, use up the memory or end the process by a stack
  overflow. Many lines can still have a kernel and a background each, and every graph within the limits gives the same
  bytes as before. The components of a graph with many backgrounds on the same curves share them, which is faster, and so
  is the check that a `reference` table reaches as far as the operators read it.
  `LIMITATIONS.md` says when an operator is slow all the same: on an axis that is uneven by more than 1/256 of a step.
  One fit also takes at most 1,048,576 pairs of an operator and a dataset; more are refused as `invalid_operator`. Before, 2100 operators
  on 6000 datasets of two points ended the process at 8 GB of memory.
- **A batch of large fits needs less memory.** `fit_batch` and `fit_multistart` run fits whose operators keep very
  many values on fewer threads, so that together they keep at most 268,435,456. 16 spectra of 1000 points, each with 300 lines
  broadened by a kernel of 15,000 steps to each side, ran out of memory at a limit of 8 GB on 16 threads and now need 3.6 GB.
  The small fits of a batch run on all threads as before, and the results are the same.
- **Operators are fast on an axis that is almost even.** An axis stored as `float32` or written with a few decimals is not
  even to the last digit, and every point had a sum of its own. If all points lie within 1/256 of a step of the even grid through the ends, also after a shift such as `x - 285`, they now share two even grids, moved by the smallest and the largest
  offset, and each takes its value between the two. A fit of five lines with a Voigt broadening and a `shirley`
  background on 1000 points takes 0.02 s instead of 13 s. The values, the Jacobian and the components change by less than 1 % of
  what the offsets of the points from the even grid change, for lines with five points or more per full width. An axis that is even, or uneven by
  more than 1/256 of a step, gives the same bytes as before. `LIMITATIONS.md` names the fits that are sensitive to it. The new `Model::breaks` in the Rust crate names the
  places where a kernel jumps or has a kink, which no interpolation crosses.
- **Tests of convolution and background fits.** The convolution is compared with `scipy.signal.fftconvolve`. Fits of
  simulated spectra recover the Lorentzian width behind a known resolution, and the width of a peak on its Shirley
  background with a standard error that covers the truth as often as it says.
  Fits on almost even points are compared with the sum for every point on Linux and macOS: the same verdict, and values within
  a thousandth of a standard error.
- **Shared parameters: `FitGraph.parameters` and `ModelNodeSpec.shared`.** A parameter that several nodes use is
  written once in the graph, and each node names it: `shared={"sigma": "width"}`. The fit has one value, one Jacobian
  column and one standard error for it, and `FitResult.parameters` holds it once, under its name; the new
  `FitResult.shared_parameters` lists its places. Before, it took one tie per further node. The numbers are those of
  such ties. `varpro` takes a shared parameter that it does not solve for linearly, such as a centre or a width, and refuses
  a shared height; `auto` takes another solver for either. A wrong use is refused with the new
  kinds `unknown_shared_parameter` and `invalid_shared_parameter`. A graph with shared parameters is written with
  `schema_version` 0.2; every other graph and result is written as before. An evaluation without the value of a shared
  parameter names that parameter. The lmfit export under `reproducibility/interop` refuses such a graph.
- **`FitGraph.to_canonical_json()`** writes a graph in one fixed form, whatever the order of its nodes and ties, for
  comparing, storing and hashing. No fit uses that order.
- **Recorded graphs to the last bit.** `tests/parity/test_recorded_graphs.py` also compares the histories, the start
  curve, the components and the message of the thirteen recorded graphs, by a digest, on the processor that recorded
  them. Before, only the other fields were compared.
- **Timing scripts under `benchmark/`.** `gil_scaling.py`, `multistart_speed.py` and `batch_speed.py` time fits on
  Python threads, native multi-start and native batch against single fits, and write the CPU model, core counts and
  timings as JSON. They are run by hand on an idle machine. A run with a hand-set thread count, a problem smaller than
  the one a target is stated for, or a process restricted to fewer CPUs than the machine has cores reports no target.
- **Malformed requests against the panic boundary.** A Hypothesis test sends requests to the fit and evaluate entry
  points with every solver and searches each answer for a Rust panic, also in the error of a batch item or a
  multi-start row.
- **Golden fits across platforms.** `tests/parity/test_cross_platform_golden.py` compares fits with values recorded
  on Linux (chi2 to a relative 1e-10, parameters to 1e-3 standard errors), the macOS test jobs run it, and both
  architecture pages name it.
- **`describe(graph, dataset_sizes, ...)` says what a fit would do, without data.** It returns the solver that runs
  (`auto` resolved) and the reason, how the Jacobian is computed, `free_order`, `dof`, `n_dims` and the noise model.
  The fit takes its solver from the same routine. For a graph given as a dictionary or JSON text it lists all
  mistakes at once, by node, instead of raising the first. A call without a dataset is such a mistake too. As in a
  fit, a `dataset_index` must be that of a dataset, also with a single one. A fit can still refuse for a reason that shows
  only while it runs, such as too few spare points of a dataset for a noise level of its own. No result of a fit changes.
- **The benchmark has an acceptance policy beside the solvers' verdict.** Every fit and every case of a run carries
  `acceptedByPolicy`, the verdict of the policy `r2_floor` (success, or r² of at least 0.9), and `gate` prints the
  cases whose status it changes. `gate --acceptance r2_floor` judges by it; the default is unchanged.
- **`FitResult.diagnostics_unavailable` names the statistics a result does not have.** After a numerical error `chi2`,
  `reduced_chi2`, `aic` and the others are NaN, and `null` in JSON. The new list names them, so a reader of the JSON
  need not guess whether a `null` is meant. It is derived from the values and left out of the JSON when it is empty.
- **`FitOptions(budget=Budget(max_iter=..., max_nfev=...))` limits the work of a whole fit.** `max_iter` counts
  accepted steps, as `n_iter` does, and `max_nfev` evaluations of the model over the data, as `n_func_evals` does. The
  passes of `irls`, the repetitions for estimated noise levels, the refinements of `global` and the restart of an
  under-resolved peak share the budget. A fit that uses it up ends with `termination="budget_exhausted"` and
  `success=False`. `global` refuses a `max_nfev` that does not pay for two populations. With a budget, `varpro` without
  bounds runs the solver it uses with bounds. Options without a budget are written, and fits without one run, as
  before; options with one are written with `schema_version` `"0.2"`.
- **Quantities of your own: `FitGraph.derived`.** A graph can name expressions to calculate from the fitted
  parameters, `FitGraph(nodes=..., derived={"ratio": "a.amplitude / b.amplitude"})`. The result holds value and
  standard error under the same name in `FitResult.derived`, from the full covariance and the exact derivatives,
  through ties and through other quantities. An unknown name (`unknown_derived_name`) and a cycle (`derived_cycle`)
  are refused before any model is evaluated. A graph with such quantities is written with `schema_version` 0.2, also
  when they are set on an existing graph; every other graph is written as before. `describe` lists the
  mistakes in them, and they do not change the solver it names.
- **`FitResult.numerical_rank` and the key `rank_deficient`.** The number of free parameters, or combinations of
  them, that the data determine: the rank of the Jacobian with columns of unit length, where a singular value of at
  most $2^{10} k \varepsilon$ times the largest one counts as zero. A parameter on a bound counts as determined. When
  the rank is below the number of free parameters, `message` ends with
  `; rank_deficient (numerical rank 2 of 3 free parameters)`; `success` and `termination` do not change.
  Code that compares the whole message should compare the text before the first `;`.
- **The test of finite differences for a rate near 0 calculates its limits.** They follow from the step rule and the
  rounding of the residuals. One of the limits set by hand was tighter than the rule can hold on every platform.
- **Tests of the statistics after a fit.** Height, area and FWHM and their derivatives are compared with 50-digit values
  through `fit`, the covariance of `varpro` is checked for symmetry and against its standard errors, the global
  search against the weighted sum of `lm`, and the values of tied parameters against their expressions. The new
  scenario `benchmark/scenarios/cov_2000x80.json` (80 free parameters, 2000 points) times the covariance; run
  `tests/unit/spectrafit_core/test_postfit_profile.py` as a script with `SPECTRAFIT_PROFILE=1`.
  The covariance is also checked against a closed form at 17 condition numbers up to the limit of the rank.
  A fit that ended on a numerical error is checked to have no `rank_deficient` in its message.
- **Square roots and powers in ties.** The expression of a tie can contain `sqrt(...)` and a power `x ^ p`, also
  written `x ** p`, with a number as its exponent: `b.sigma = sqrt(a.sigma^2 + 0.25)`. Powers bind as in Python. The
  derivatives are exact, for the Jacobian and for the standard error of the tied parameter. Where the expression has
  no real value (the root of a negative number, a negative number to a fractional power, zero to a negative power) the
  tie fails as a division by zero does: at the start as a specification error, during the fit by refusing the step.
  A fit that comes to rest where the derivative of a root is infinite, at `sqrt(0)`, ends with `success = false`.
  The shipped `graph.schema.json` describes the grammar.
- **Timing of `true_voigt`.** `cargo bench -p spectrafit-models --bench voigt_true_eval` gives the time per point, and
  `scripts/bench_true_voigt_fit.py` compares a fit of four peaks between two builds.
- **The Faddeeva function is checked over its whole grid from Python too.** The test compares `true_voigt` and its
  position derivative with 50-digit values on 40 widths times 50 positions.
- **`spectrafit_core.eigen`: eigenvalues and spectra of a Hermitian matrix with derivatives.** `eigh` returns the levels,
  the clusters of close levels and the derivative of each cluster's sum; `line_spectrum` a sum of Lorentzian or
  Gaussian lines at the levels with its derivatives. A single level of a cluster has no derivative, so there is none
  in the result. The compiled module gains `_core.eigh`, a JSON function. A reference page explains the choice of
  `EighOptions.cluster_tau_rel` with a table of errors.
- **Rust: eigen-decomposition of a Hermitian matrix with derivatives.** `spectrafit_models::eigh` gives the levels and
  vectors, and derivatives only for what is differentiable where levels meet: the sum over a cluster of close levels,
  and a spectrum over all levels. The derivatives agree with 50-digit values to 1e-12 at degenerate levels. The
  bound for a cluster, `EighConfig::cluster_tau_rel`, is part of the result. The bits depend
  neither on faer's global setting nor on the number of threads. `cargo bench -p spectrafit-models --bench eigh` times it.
- **A register of the numerical methods.** `scripts/method_register.toml` lists for each method its reference, the
  code, the test against an independent answer and the licences; where no such test exists, the entry says so.
  `scripts/check_method_register.py` fails when a source file, a solver or a robust weight function has no entry, or
  when an entry names something that does not exist.
  It also refuses a test or a function that some builds leave out, be it by a condition on a module around it, a
  pytest fixture named as a test, and code loaded by `include!` or `#[path]`.
  It does not notice a new method inside of a file that already has an entry, nor a function replaced by another one
  of the same name.
  The entries of the damped step, the second-order correction, the scaling at bounds, `dogleg`, `newton-cg` and
  multi-start name the tests against exact fractions, closed forms and SciPy as their independent answer.
  The post-collision line, the two convolved decays and the recurrence behind the exponentially modified Gaussians have
  entries of their own.
  Shared parameters, the canonical form and the kept graph structures are named as code without a numerical method.
  The entries of the decay behind an instrument response and of the kinetics of several species state the error their
  tests allow, and that of the scaling at bounds no longer lists the defect with `Parameter.scale`, which is repaired.
- **`spectrafit-ode`, a Rust crate for stiff ODE systems.** It solves `dy/dt = f(t, y, p)` with the variable-order BDF
  method of the [`diffsol`](https://crates.io/crates/diffsol) crate and returns the derivatives of the solution by every parameter
  and by the initial state, from the variational equations. It is checked against the closed form of a second-order
  reaction and against a table for Robertson's problem on which three SciPy programs agree. `spectrafit-core` links it only with the
  new cargo feature `ode`. The feature is off in every wheel, so nothing changes for Python users who install
  one; the model type `kinetic_ode` uses the solver. The CI jobs and hooks that build the whole workspace leave the crate out, and one job tests it, also from Python: it builds the bindings with the feature and runs the tests that every other build skips.
  The error of a derivative is controlled on the scale `max(|p|, 1)` of its parameter, so parameters close to zero have right
  derivatives; `OdeOptions::parameter_scales` takes other scales, which are needed where the usual size is far above 1.
  The sdist holds its source, because Cargo reads the manifest of an optional crate too.
- **`FitResult.residual_variance`.** For a fit without `sigma` it holds the variance of the noise estimated from the
  residuals, `rss / (N - p)` for `N` used points and `p` free parameters. Its root is the residual standard deviation
  of the [NIST/SEMATECH e-Handbook, 4.4.3.1](https://www.itl.nist.gov/div898/handbook/pmd/section4/pmd431.htm).
  `reduced_chi2` keeps the same number, but its name suggests a comparison with 1, which only makes sense with given
  errors. The field is `None` when any dataset has `sigma`, when no point is left over (`N <= p`) and in older results.
  With `noise_scale="per_dataset"` it is the pooled value over all datasets.
- **`varpro` reports the covariance matrix.** `FitResult.covariance` of a `solver="varpro"` fit, and of an `auto`
  fit that uses it, was always `None`. It now holds the matrix the standard errors come from, in the order of
  `covariance_param_order` and with the rules of the other solvers for parameters on a bound and parameters the data
  do not determine; at the same minimum it agrees with that of `lm`. Height, area and FWHM of such a fit therefore
  have standard errors too, where they had `stderr_reason="no_covariance"`. Values, `chi2`, the standard errors of
  the parameters, `success` and warnings are unchanged. The message of `parameter_poorly_determined` still names no
  correlated parameter for `varpro`.
- **`check_graph_jvp` for Rust tests of a whole graph.** `spectrafit-graph` gains the cargo feature `testing`, which exports a
  check of the Jacobian over the free parameters, ties included, against a central difference.
- **Development versions on TestPyPI.** `.github/workflows/testpypi-dev.yml`, started by hand on `main`, builds the
  wheels of one mirrored commit as `0.2.0.dev<UTC commit time>`, checks version, source commit and binary, and uploads them to
  TestPyPI only. The base version is `[tool.spectrafit] next_version` in `pyproject.toml`; `scripts/dev_wheel_build.sh`
  reads the same key, so its versions now start with `0.2.0` instead of `0.1.4`.
- **Tests for what `success` means.** A matrix of every solver name on 56 problems checks each success for
  stationarity without using the solver's own report, a probe of 180 starts per solver covers the peak width that
  runs to zero, and the four benchmark cases that fail at their best $\chi^2$ have independent reference
  minima. The known violations are listed by name; the lists can only shrink.
- **A check against new panicking calls in the Rust crates.** `scripts/check_no_new_unwrap.py`, a pre-commit
  hook and part of the Rust lint job, fails when code outside of tests under `crates/*/src` calls `unwrap`, `expect`, `unwrap_err` or `expect_err`.
  There is no such call today. One that cannot fail may stay with a comment `// unwrap-ok: <reason>`.
- **A noise level for each dataset without `sigma`.** With `FitOptions(noise_scale="per_dataset")` a fit of
  several datasets without `sigma` estimates one noise level for each of them instead of one for all, and weights each dataset by
  it. Values and standard errors of shared parameters then do not depend on the units of a dataset. The default is
  `"common"`, which changes nothing. `dataset_slices` reports for each dataset the estimated level
  (`noise_scale`), its spare points (`redundancy`) and its residual sum of squares (`rss`). `noise_model` is then
  `"scale_per_dataset"`. With `irls` the levels are robust scales, see "`irls` weighs each residual against its own noise".
- **Warning `noise_scale_uncertain`.** A fit that estimates a noise level per dataset names the parameters whose
  standard errors rest on fewer than 10 spare points of a dataset, or on given `sigma` that are far too small (a
  `reduced_chi2` above 4). This is a new value of `ResultWarning.kind`.
- **Warning `parameter_poorly_determined`.** Every solver now names a free parameter off its bounds whose
  standard error is finite but larger than the parameter's own size. The size of a position is the width of
  its feature, and that of a width or shape the length the model states for it. A height, an offset, a slope or
  another coefficient the curve is linear in is measured against the range of the data the node sees, masked
  points left out, and never against its value, so a background of 0 that is known precisely is not
  named. The message gives the ratio per parameter. The warning does not affect `success`, the standard error stays
  reported, and no other number of a result changes. Some tied fits no longer get `parameter_unidentified`, as the
  entry on their exact derivatives below says; where a parameter is still poorly determined, this warning names it. The intercept of a line is
  named when `x = 0` is far from the data. This is a new value of `ResultWarning.kind`: code that
  handles each kind by name has to add it.
- **`ResultWarning.parameters`: the parameters a warning names.** Every kind lists them as keys of
  `FitResult.parameters`, such as `a.center`, in the order of its message. The field is a tuple, empty by default and for
  `dof_clamped`, and results stored without it still load. The messages of the existing kinds are unchanged.
- **Rust: `Model::linear_reach` is required.** A kernel states which parameters its curve is linear in and how
  far the curve changes per unit of each. `ResultWarningSpec` has the new field `parameters`.
- **A record of the NIST agreement per dataset.** `tests/audit/golden/nist_sigfigs.json` holds the smallest
  number of significant figures each of the 22 NIST StRD datasets reaches, rounded down to one decimal, for
  Linux x86-64 and macOS arm64, and a test fails when a dataset falls below its record.
- **`polynomial2`: a quadratic background in coefficient form.** The model is
  `c0 + c1 (x - x0) + c2 (x - x0)^2`, with an analytic Jacobian for all four parameters. It is linear in
  `c0`, `c1` and `c2`, so all three keep a finite standard error when the curvature is 0, where the vertex of `quadratic` is not
  determined. `x0` is a constant you give, best the middle of the axis; it has no default. The Python
  factory `polynomial2` fixes it, and every fit refuses a free or tied `x0` with a `SpecError` of kind
  `invalid_option` that names the node and the parameter; the lmfit translator refuses them too. `auto`
  can solve graphs with this background by variable projection, as with `constant` and `linear`.
  `quadratic` is unchanged.
- **Docs: batch fits and numerical determinism.** A reference page for `fit_batch` covers its outcomes, errors
  and threads. It says that a graph that cannot be fitted raises once for the whole call, which a test now
  pins, as it does that a non-finite value at a masked point is refused with its dataset, field and index. The architecture pages now state which results repeat bit for bit and how closely platforms
  should agree.
- **Damping option in the Levenberg-Marquardt driver.** `StrategyConfig.damping` in
  `spectrafit-levenberg-marquardt` selects the damping matrix of the step: the per-column Moré scaling
  (the default, unchanged), one isotropic scalar (the largest root-mean-square Jacobian column norm seen so
  far), or the Moré scaling floored at a fraction of that scalar (an `RmsFraction` in `[0, 1]`; its
  constructor rejects anything else, NaN included, with `DampingError`, since a larger fraction stopped a
  Rosenbrock fit beside its start with `Ftol`, or ended it without an accepted step). No solver string selects the isotropic
  variants: they keep a weak peak beside a strong one in its basin, but a fit of the same data in other
  units, or of parameters eight decades apart, then stops early. `trf` and `lm` still damp alike and take
  the same steps when no parameter has two finite bounds; tests now pin that, also for steps taken
  within distance 1 of a one-sided lower or upper bound, and a new test fits a
  Cauchy dispersion curve whose parameters span eight decades with every LM-family solver.
- **`threads` for single fits and `_core.warmup()`.** `fit` and `fit_fast` take a
  keyword `threads` (`None` by default), as `fit_batch` and `fit_multistart`
  already did, and pass it to `_core.fit_arrays` / `_core.fit_arrays_numpy`.
  `threads=1` runs the fit on the calling thread and starts no worker;
  `threads=0` (or less) raises `SpecificationError` naming `threads`. Results
  are bitwise the same at any count: every parallel site is an
  order-preserving element-wise map. `_core.warmup()` builds the default pool
  ahead of the first fit and returns `{"threads": n}`; the schema-parity
  test pins it in the `_core` capability set.

- **GitHub App tokens for the mirror jobs.** `publish:github*` and
  `backport:github` use a one-hour token of a GitHub App
  (`scripts/github_app_token.py`) with the permissions that job needs.
- **Credential expiry watch.** The scheduled `credentials:expiry` job
  (`scripts/credential_expiry.py`) warns before a credential expires.
- **Publish hold for the GitHub mirror.** While `PUBLISH_HOLD.md` exists at the
  repository root, nothing reaches the mirror (`scripts/publish_hold.py`).

- `spectrafit_core.testing.check_jvp(model_type, params, x, *, n_directions=10, seed=0, rtol=1e-6, atol=None)` checks a built-in kernel's declared Jacobian against a Richardson-extrapolated central difference along seeded random directions and returns a typed `JvpReport`. It ships in every wheel (engine entry point `_core.check_jvp`, JSON in and out, strict options, at most 10 000 directions, GIL released). Every built-in kernel passes at a typical point.

- The success-implies-stationary regression on the measured EELS Fe L2,3 spectrum now covers every solver string: lm, trf, geodesic, lm-legacy, dogleg, newton-cg, irls (all three weights), varpro, auto and global. Each success is checked against the engine's stationarity record and an independent bound-aware Gauss-Newton measure (1e-6); irls is measured against its robust estimating equations. No case is exempt: the `irls` successes it used to list as known failures are now refused (see the `irls` entry under Fixed).

- **Stationarity record checked against closed-form values.** Tests on a straight-line fit show that `stationarity.gn_decrease_rel` equals the analytic Gauss-Newton projection at a point short of the minimum, is zero at the exact least-squares minimum, and leaves out a parameter held on its bound.

- **VarPro agrees with LM on 256 generated problems.** A property test fits one to three Gaussians on a free constant or linear background, unweighted and with sigma, with `solver="varpro"` and `solver="lm"`: every parameter agrees to 1e-8 relative (absolute below 1) and the minimised objective to 1e-10 relative.

- **`check_jvp` Jacobian test kit.** `spectrafit-models` gains a `testing` cargo feature exporting
  `spectrafit_models::testing::check_jvp`. It compares a kernel's declared Jacobian with a
  Richardson-extrapolated central difference along seeded random directions (10 by default,
  `rtol = 1e-6`), with a step taken from the kernel's own lengths (see "Exact derivatives for every
  kernel" below), and reports each failing point and direction together with the reference's own error
  estimate. It adds no dependency.

- **Near-singular covariances and the `covariance_ill_conditioned` result warning.** `parameter_unidentified` now also fires when a covariance exists but the column-equilibrated Gram matrix of the weighted Jacobian has a direction with eigenvalue at most p*eps*lambda_max (for example two identical peaks fitted with VarPro, whose finite standard errors were far too small, or raw polynomial terms on an offset axis), and its message reads "not determined by the data at working precision". A fit whose covariance cannot be computed without such a direction (data near the overflow limit without sigma, a `numerical_error` stop) now carries the new `covariance_ill_conditioned` warning instead. A result carries at most one of the two kinds. Values, chi2, success, standard errors and covariances are unchanged.
- **`parameter_unidentified` result warning.** On every solver, a fit where a
  free parameter off its bounds has no finite standard error now names the
  parameters the data do not determine (a collapsed peak, a clipped shape
  parameter, collinear components). Before, such fits could report
  `success=true` silently. Values, chi2, success and standard errors are
  unchanged.
- **Parameters on a bound.** A free parameter that ends on `min` or `max` is reported with `at_bound`
  (`"lower"`/`"upper"`), `stderr=None` and `stderr_reason="at_bound"`, and the result carries a
  `parameter_at_bound` warning. The covariance and the other standard errors are conditional on the bound (held
  parameter's rows and columns zero), derived quantities that depend on it are withheld with reason `at_bound`, and
  dof/AIC/BIC still count it. Applies to every solver; fits inside their box are unchanged.
- **Bounds with `solver="varpro"`.** Explicit variable projection now fits finite bounds on amplitudes, background
  coefficients and shape parameters: bounded-variable least squares (Stark and Parker 1995) for the linear
  coefficients, the faer Levenberg-Marquardt core with projection onto the box for the shape parameters, on the exact
  Golub-Pereyra Jacobian. Every result lies inside the box, a binding bound is met exactly, and `tolerance` /
  `max_iterations`, the iteration counts and the cost trajectory now apply on this path. Unbounded fits are unchanged.
- **Results echo the request mask.** A fit whose mask leaves out at least one
  point returns that mask in `FitResult.mask` (flat over the datasets, `False`
  for a dataset without a mask) and in each `DatasetSlice.mask`, on every solver
  path and in `fit_fast`, `fit_batch` and `fit_multistart`. A reloaded result is
  therefore checked exactly: `null` only at masked points. The `mask` argument of
  `result_from_json` is optional and must equal the echo when given. Unmasked and
  all-`False` results are byte-identical to before.
- **Masked fits with a model that is not defined at a masked x.** A masked fit
  now succeeds whenever the fit with those points deleted succeeds, with
  identical scalars and parameters (e.g. `power_law_offset` with the points
  `x + offset <= 0` masked). The per-point arrays keep every point; at a masked
  point where the model is not finite they hold NaN (`null` in JSON). A
  non-finite value at a used point is still refused. On the array entry points,
  a `sigma` or `mask` of the wrong length is now a `SpecificationError` that
  names the dataset; a `sigma` longer than `y` is refused instead of truncated.
- **Data-point mask and input checks.** `MeasurementData.mask` (`True` = left out)
  works with every solver and entry point; a masked fit equals the fit of the
  deleted data bit for bit, the per-point arrays keep all points, and
  `n_points` / `n_points_used` are reported. Input is checked before fitting: a
  typed `SpecificationError` names dataset, index and field for non-finite values
  (also at masked points), wrong `sigma` or `mask` lengths and `sigma <= 0` at a
  used point; `nonfinite="mask"` is reserved. A new `warnings` list reports
  `dof_clamped`. Unmasked requests with valid data are bit-identical to before.
- **Seed and random-number record; multi-start fit.** `FitOptions.seed` seeds the
  global solver (default 42, as before); the result's new `rng` record gives the
  algorithm (`lcg64_mmix_v1`), seed, number of draws and whether the seed was
  defaulted. New `spectrafit_core.multistart.fit_multistart` (and
  `_core.fit_multistart_arrays`) runs one fit per start point in one native call,
  parallel over starts; each row is bit-identical to the single fit from that
  start at any thread count. Seedless global fits are bit-identical to before.
- **Typed termination and stationarity record.** Fit results carry `termination`,
  the solver's stop reason as one of eight typed keys (`converged_gtol`,
  `converged_ftol`, `converged_xtol`, `residuals_zero`, `budget_exhausted`,
  `not_converged`, `numerical_error`, `no_improvement`), on every solver path, and
  `stationarity`, the Gauss-Newton stationarity test of the end point as evaluated
  for `success` (measure, tolerance, zero-residual flag, verdict). Python: `Stationarity` and `FitResult.termination`. `message`, `success`
  and every existing number are unchanged.
- **Derived peak quantities with uncertainties.** Fit results carry a new
  optional `derived` map (`<node>.height`, `<node>.area`, `<node>.fwhm`) for
  gaussian, lorentzian, pseudo_voigt and true_voigt nodes, each a value and a
  delta-method standard error from the returned covariance. The FWHM is exact
  (a bracketed root for pseudo_voigt and true_voigt), not an approximation.
  When the standard error is withheld (null), `stderr_reason` says why, the
  first that applies: `fit_failed` (the fit reported `success=false`; the
  values are kept), `no_covariance`, `tied_dependency`, `near_fold`,
  `no_free_dependency` or `non_finite_variance`. `near_fold` means a free
  width or shape parameter lies at, beyond or within 2.5 of its own standard
  errors of a fold point of the kernel (`sigma = 0`, pseudo-Voigt
  `fraction = 0` or `1`, true-Voigt `gamma = 0`), where the delta method does
  not hold; 2.5 is a declared test level, fixed in the engine and not an
  option. Every area and FWHM with a free fold parameter also reports the
  nearest fold point (`fold`) and the signed distance to it in that
  parameter's standard errors (`fold_distance_se`), whether its standard
  error is kept or withheld, and the result records the margin it was
  withheld with in `derived_fold_margin_se`. Python: `DerivedQuantity`,
  `FitResult.derived` and `FitResult.derived_fold_margin_se`. Results
  without peak nodes serialise unchanged; existing fields are bit-identical.
  Checked against an mpmath reference table and a Monte Carlo test of the
  standard errors.
- **Deterministic key order in fit results.** The parameter and component maps
  of the fit result and of model nodes are ordered maps, so the serialised result
  of a request is one byte string across runs, threads and batch pool sizes. New
  tests check the map types, 200 repeated serial and threaded calls, batch pool
  sizes 1, 2 and 8, and that no parallel iterator chain performs a reduction.
  The numbers are unchanged; the result pins pass as recorded.
- **Fit result pins.** `crates/spectrafit-solver/tests/result_pins.rs` pins every
  field of the serialised result for 19 requests (all LM-family solvers, varpro,
  auto, irls, global, single and multi-dataset, tied, guard and no-covariance
  cases), with floats compared as bits on the recording CPU and the structure,
  key set and `schema_version` compared everywhere. Tests only.
- **The GIL is released during fits and evaluations.** The
  `_core` entry points `fit`, `fit_arrays`, `fit_arrays_numpy`, `evaluate`,
  `evaluate_components` and `fit_arrays_batch` run the solve with the GIL
  released, so other Python threads keep running. A `ThreadPoolExecutor` over
  `_core.fit_arrays` scales (200 small fits: 3.3x at 4 threads, 6.3x at 8, on
  a 10-core M1 Pro). The public `spectrafit_core.fit` scales much less
  (about 1.7x measured), because its Pydantic validation of inputs and of the
  result still holds the GIL. Results are unchanged bit for bit. New
  `_core.capabilities()` returns `{"releases_gil": true}`; callers probe it
  instead of comparing versions.

- **Native batch fit.** `spectrafit_core.batch.fit_batch(graph,
  datasets, options, *, threads=None)` fits every spectrum independently with
  the same graph in one native call (Rust `spectrafit_solver::fit_batch`,
  binding `_core.fit_arrays_batch`). It is not the joint fit of
  `fit(graph, [A, B, C])`. Spectra may differ in length; outcomes keep input
  order; each equals the single `fit` call bit for bit at any thread count. A
  spectrum whose fit fails, panics, or whose result does not validate yields a
  `BatchItemError` at its index while the others are kept; invalid arguments
  raise `SpecificationError`. Inner fits run serially (the batch parallelises
  over spectra only), and `compact=True` drops `residuals`, `init_fit`,
  `components` and `dataset_slices` from each result, keeping every other
  field bit for bit. The speed-up target
  (>= 0.8 x cores over a Python loop) is not met: 1000 x 1000-point spectra ran
  about 1.7-3.7x faster end to end, bounded by the Python validation of full
  results.
- **`scripts/measure_quick_wall_time.py`.** It measures the wall time of the quick benchmark, records it with the
  machine it was taken on, and compares a later run with this record (limit 1.05). Without a record, or on another
  machine, it says so and does not compare.
- **The bits of `gaussian2d` are pinned.** A digest of its values on a 100 x 100 grid, recorded before a second 2-D
  Gaussian was added, is compared on the recording processor, and the sum of the values everywhere.
- **Kernel for lines after post-collision interaction.** `spectrafit_models::pci::PciApprox` is a Lorentzian of area
  `amplitude` with an asymmetry $S$, finite for $|S|$ up to 1000. Values and derivatives agree with 50-digit ones to
  $10^{-14}$ and $10^{-12}$.
- **Kernels of two convolved exponential decays.** `spectrafit_models::exp_conv_exp` holds the peak of area
  `amplitude` and its integral. Rates that are equal or differ by $10^{-9}$ of their size lose no digits: values agree
  with 50-digit ones to $10^{-14}$, derivatives to $10^{-12}$. Negative rates, for a curve that grows, follow the same
  formula to the same digits.
- **Kernels of the exponentially-modified Gaussian with its tail to low $x$, and of its integral.**
  `spectrafit_models::exp_gaussian_forms` keeps its digits for tails from 100 times longer to 100 times shorter than the
  Gaussian: values agree with 50-digit ones to $10^{-13}$, derivatives to $10^{-12}$.
- **Kernels for a Hill curve, a shifted logarithm, a sine wave and a 2-D Gaussian with correlated axes.** The new
  modules `hill`, `logarithmic`, `sinusoid` and `gaussian2d_corr` of `spectrafit-models` have exact derivatives. The
  logarithm is NaN outside its domain, and so is the 2-D peak for a correlation of 1 or more.
- **A new model type states whether the check for unresolved lines applies to it.** The list of widths in
  `spectrafit-solver` names every type, so a peak can no longer be left out by mistake. No result changes.
- **Nine new model types.** `pci_approx`, `exp_conv_exp`, `exp_gaussian_left`, `exp_conv_exp_step`,
  `exp_gaussian_step`, `hill`, `logarithmic`, `sinusoid` and `gaussian2d_corr`, each with a factory in
  `spectrafit_core.compose`, an exact Jacobian and a reference table of 50-digit values. A graph with one of them is
  still written as schema version `0.1`; an older release refuses the type. The factory of `gaussian2d_corr` bounds the
  correlation `rho` to $\pm(1 - 10^{-6})$ on each side without a bound of its own, unless it has an expression.
- **Benchmark cases for the new line shapes.** A category `kinetics` with seven cases, one of them an `irf_exp`, stands at the end of the catalogue,
  which now has 167. The first 160 cases are the same as before.
- **The reference tables of the new line shapes are also checked from Python**, with their areas, volumes, limits and
  domains.
- **Tests hold the docstrings of `hill`, `logarithmic` and `sinusoid` to their rules**, and show that a fit of a sine
  wave finds the frequency from a near start and another minimum from a far one.
- **The slope of a Hill curve at a vanishing steepness is compared with its closed form**, not with a difference of its
  own.
- **A test for the width derivative of `pci_approx` 1e8 widths from the line**, where a strong asymmetry still shows.
- **`gaussian2d_corr` refuses a start value of `rho` outside its domain** with a message that names it. The fit ended in
  an unrelated validation error before.
- **More tests and notes for the new line shapes.** Tests hold the derivatives of `hill` close to `x_half` and the
  restart of an unresolved `pci_approx` or `exp_gaussian_left`; the notes on `sinusoid` name the sign of `omega`.
- **`THIRD_PARTY_NOTICES`** holds the notices of the ported Faddeeva Package and of every crate of `Cargo.lock` that a
  wheel links, among them MINPACK, on which `lm-legacy` and `varpro` rest. The wheel and the sdist carry it beside
  `LICENSE`. `scripts/third_party_notices.py` writes it. CI fails when it is not up to date or
  lacks, without a stated reason, a copyright holder that a source names. Rust's standard library has a section for the version of Rust that
  builds the wheels, and `build-wheels.yml` now builds with that fixed version. `license` in the package metadata
  names all licences in the wheel; the project's own code stays MIT.
- **A test for the ties that `varpro` follows.** A width equal to another one gives the values of `lm`; a tied width with
  any other expression is refused by its name. The architecture pages and the `varpro` example still described the
  older limits (finite differences for every tie, no bounds and no ties in `varpro`) and are corrected.
- **`scripts/check_export.py` looks for private content in a commit, a folder, a wheel or an sdist before it goes out**: credentials,
  internal hosts, private references, home paths, session links, logs by name and by content, and author or date in pictures, PDFs and
  notebooks. It names the kind, file and line, never the text. It refuses what it cannot look into, such as a packed file or a submodule. The private words are in a file that is not published; without it the check stops.
- **Every published file is on a list of approved files.** A test fails when a file is missing from it;
  `python3 scripts/publish_exclusions.py --update-list` adds it as new.
- **The check of an export finds more**: secrets without quotes in configuration files and scripts, tokens in a URL or a header, more names of
  logs and credentials, logs with the time anywhere in a JSON line, output of pytest and cargo, and text in UTF-16 or UTF-32 without a mark. An
  exception gives the exact number of findings in a file, and any other number is a finding. A commit always needs the list of approved files.
- **An approval holds for the content that was looked at.** The list of published files has the SHA-256 of each approved file; a file
  with another content stops the sync and is named. An exception of the check has a SHA-256 too, so other content of the same number no
  longer passes. `scripts/publish_approval.py review --diff` shows what is new or changed, and `approve COMMIT` takes the content from
  that commit. An unexpected error of the check is shown without its text.
- **The check of an export knows more forms**: tracebacks and stacks, messages of compilers and linters, output of CI runners, the history
  of git, prompts of more shells, conversations with an assistant, and secrets in XML, on a command line, in a netrc file or a registry login.
- **GitLab looks at the packed files before a release.** The new job `check:sdist` packs the sdist before a merge into `main` and runs `scripts/check_export.py` on it.
  `testpypi:mirror` runs the same check on the wheels and the sdist of a version it fetches from TestPyPI, and copies nothing if there is a finding.
- **`scripts/dist_compare.py` compares a wheel or an sdist with the commit it was built from.** Every file has to be one of the commit or one of a few generated files,
  which it works out again. The compiled part is searched for paths of home folders, servers and private networks. It needs no list of private words.
  The list of components may have a random serial number, which the builds on GitHub write.
- A release stops before PyPI if the GitHub environment `pypi` has no required reviewer.
- The job summary of a release run lists the SHA-256 value of each package file.

### Changed

- **The home page shows whether the results are right, and no speed.** Its strip gives the verdict of the last benchmark run on four checks: certified values of
  NIST, the fits of lmfit, the error bars, and new failures. It links to the known ones. Speed, gate, run and case ids are on *Performance*, where accuracy now comes first.
- **Small fits take longer than in 0.1.3.** A fit that took less than 0.5 ms now takes about twice as long, 0.2 to 0.3 ms more. Longer fits
  lose less: above 2 ms the time is nearly the same on average. Small fits are slower mainly because every fit now does more work, and part
  of it grows with the size of the fit; the stricter default tolerance of 1e-12 (was 1e-8) costs time mainly in long fits. Measured with cases of the benchmark on Linux, one
  thread, in two separate measurements.
- **The pages workflow takes finished files from runs of `main` only**, never from a run of a pull request, and fetches the coverage page by its
  name. A test holds that. The benchmark that the workflow starts when there is none yet is now found.
- **The notice of Zensical is in `THIRD_PARTY_NOTICES`**: the documentation uses parts of its templates and its rules for diagrams.
- **The test of the error bars draws 400 times instead of 50.** With 50 draws one case seemed to have an error bar that is too small, which was
  chance: lmfit gave the same share there. The exception for it is gone.
- **Corrected texts**: the page on errors names the solver that raises when it finds no minimum, the limitations name three more differences that
  can favour this package in its own benchmark, and `kernel_jacobian` lists all ten kernels that it refuses.
- **The font IBM Plex Sans is the unmodified file of its publisher**, in the documentation and in the benchmark report. It was a copy converted here.
- **Every link to the page on the numbers of a fit uses its new title.**
- ***Limitations* has a section on standard errors**: when a fit has none, and how far they are too small for two peaks close together,
  with the conditions of the simulation.
- **The page on the GitHub mirror says how a pull request lands**, and leaves out how the maintainers run the mirror. The pages write
  small and large numbers as powers of ten; a test holds them to it. The picture of the home page stands on the ground of the page, among
  formulas of the package.
  Browsers that darken light pages on their own leave the documentation as it is.
  The formulas of `line_spectrum` tell the line shape from its value as a function of the level, so the sign of the derivative is clear.
  *Python: eigen-decomposition* says that a very large common offset of the energies makes the derivative wrong, and how to avoid it.
- **The home page, *Performance* and *Why SpectraFit-Core* show the check of the reported error bars**, and their gate fails when that check fails.
  *Benchmark engine* and *Limitations* describe the seven checks that decide the gate and what the share of the error bars does not show.
- ***Why SpectraFit-Core* is a third as long.** The rules of the benchmark gate, the parity and the derivatives of the kernels stand in
  *Benchmark engine*, which now says which checks decide the exit code of `gate`, that `robust` is left out of the accuracy rule as `optfn` is,
  and that `kinetic_ode` integrates its derivatives.
- **The page "Model catalog & roadmap" is gone.** What the benchmark contains is on *Benchmark engine*, and the old address leads to the function catalogue.
- **The benchmark report no longer counts known failures as regressions**, as the gate already did. `regressions` and `gate_state` in `manifest.json` follow;
  `regression_case_ids` still names every failed case, and the header of the report names the known ones.
  The audit tests of the gate count the same way, and `narrate` names the known failures apart.
- **The performance page also shows the median and the fastest SciPy setting**, and the documentation of the default branch shows the run of its own pipeline.
  *Limitations* and *Why* point there and mark the figures of the recorded run of August 2026 as such.
- **The sites no longer publish the unused web bundle at `/web/`**, whose address leads to the benchmark report now, nor the scripts that generate the pages.
- **The benchmark checks the standard errors with noise of its own for every fit.** Until now the same four noise series served all cases, so the
  share of values within one standard error moved with the seed: with ten other seeds it lay between 66.7 % and 76.7 %. Each case with noise is
  now fitted 16 times, and the interval of the share is formed over fits, because the values of one fit belong together. Cases without noise are left
  out: their standard errors are only rounding. The report states how many cases were left out and how many fits gave no standard error, by reason. The limits
  are unchanged. With ten seeds not used before, the share lies between 67.3 % and 69.3 %, and all ten pass. No fit result changes.
- **The descriptions in `.claude/settings.json` say what each hook does**, without the labels of old work packages. No setting changes.
- **The index of the agent skills says which tools in it are private to the maintainers**, and what to do without them.
- **Contributor guide for AI sessions.** `CLAUDE.md` asks for an independent check of a changed number, and for a finding to be
  reproduced before anyone acts on it.
- **The checks of the Python and Rust boundary, the crate order, the API contract and the directory tree are in `scripts/checks/`.** They were
  among the hooks for agent sessions, although the commit hooks and the CI run them. Their names and what they refuse are unchanged.
- **Working notes left the repository**: the reports of the consistency checks, older plans and an unused release script. Comments and messages
  give the reason and no longer the number of a run or an issue; a test refuses such numbers, also over two lines.
  A known failure of the speed gate is printed with what is known about it.
- **A fit that fails with `no_improvement_possible` names a tied parameter that had no value at a step it tried.** This holds for one or more of
  the steps tried since the last accepted one, which need not be the only reason for the end. The message goes on with
  `; tie_not_evaluable (at least one trial step was rejected: the tie of 'b.sigma' cannot be evaluated: its value is infinite)`, from every solver
  that takes such a tie and every way to fit. Tests also hold the fits of this kind that end with `tie_evaluation_failed`. `lm-legacy` keeps its own message. Values, errors, `success` and `termination` stay as they were.
- **The speed gate on GitLab takes the median of three timed fits** per case and backend; it timed each fit once. The floor and the pinned
  baseline stay as they were. A test holds the number of fits. It removes the scatter of single fits, not that between two runners.
- **The GitHub workflow that runs the pre-commit hooks installs uv with the action `setup-uv`**, pinned by commit as in the other
  workflows, and no longer with a script from the network. A test holds that for every workflow.
- **The kernels of a graph share the plan of a Fourier transform per length** and no longer hold one each. Every value has the same bits as before.
  Fits with 600 to 2000 long kernels took 8 to 22 % less memory. With one operator on 60 or 200 datasets it was between 1 % less and
  10 % more.
- **Comments, documentation and test names give the reason itself** where they named an entry of a private tracker, a plan or a review that a
  public reader cannot open. Some test files have new names. Descriptions of four entries of the benchmark API lost such a label; no field, type or
  version of the API changed.
- **A fit refuses a dataset without points**, alone or beside others, with a `SpecError` of the new kind `empty_data`. Alone it gave a result with
  `termination="residuals_zero"` and $r^2 = 1$, or an error of kind `eval` with `varpro` and `auto`. In a joint fit it was accepted
  without a warning. In a batch it is the error of its own row only. A fit of no dataset at all, `fit(graph, [])`, raises a `SpecError` of kind
  `shape_mismatch`, as `describe` does.
- **A fit refuses a `dataset_index` that is out of range with one dataset too**, also in `fit_batch`, where each fit has one dataset. The index was
  ignored there. `global` raises the same `SpecError` as the other solvers and no `EngineError`. In `GlobalFitGraph.fit_all_slices` every
  node still acts on each slice, whatever its index, with the same solver and numbers as before. New refusals there are a graph without nodes, a dataset without points,
  a tied parameter that ends outside its limits, described below, and, in the fit of the shared nodes to all data, an index out of range with one
  dataset too. The warning
  `parameter_poorly_determined` can name more parameters there, those of nodes with an index above 0.
- **A fit refuses a graph without nodes** with the new kind `empty_graph`; it was a success without parameters. Such a graph can
  still be built, evaluated and written.
- **`describe` lists these three problems** with the kinds of the fit.
- **The docs state limits that a user meets.** A global search can miss a lower minimum;
  a joint fit can lose a dataset with a background of its own and still succeed; heights that start far too low can end in a wrong minimum; a width can come back
  negative; `true_voigt` takes the absolute value of `gamma`; `pseudo_voigt` cuts `fraction` to 0 to 1 and `voigt` does not. The page on
  choosing a solver imports `fit_multistart`, and the printed output of the quickstart, the README and two gallery pages is that of the present code.
- **`solver="global"` refines the start values too and keeps that fit where it is better.** The search does not look
  at the start and could stop with two peaks merged, as a success: of 640 simulated searches 277 ended with a larger chi2 than a successful `lm` fit from
  that start, now none does. The start is refined as `lm` would, within the limits of the request, and that fit is the result where its chi2 is lower and it is a success, also with a
  parameter on a limit, or where the search has no success of its own and the fit from the start is one without a warning that a parameter is undetermined. One case is left out: a local fit that leaves a parameter undetermined
  (`parameter_unidentified`, `covariance_ill_conditioned`) does not replace a success of the search without a warning, so `global` can still end above such a fit. **Results of `global` change** in
  278 of the 640, all to a smaller chi2; the other 362
  are the same bit for bit. The random numbers and the generations are the same, and so is the result on any number of threads and for both values of
  `de_update`. It costs one more local fit, about 15 evaluations from a good start and some hundred from a poor one. With `max_nfev` the start gets a share
  of the evaluations for the refinements, and none when fewer than 200 are left for them. A start that cannot be fitted is left
  out. `init_fit` is the curve at the start values when the fit from there is the result. The choice does not look at the limits of a tied parameter: where
  the best fit breaks one the search is refused, also if another of its candidates keeps it.
- **A joint fit whose curve describes nothing in one of its datasets is no success any more.** The checks of a success read all points together, so a
  dataset that is fitted well, or one in large units, hid another one whose peak was lost. Each dataset is now judged on its own: where the
  curve is no better than a constant and the residuals are no noise, `success` is `False` and the message is
  `lost_dataset (dataset 1: r2=...)`. No fitted number changes. A dataset whose values are all the same, such as a blank spectrum, holds no peak
  and is never a lost one, and what a peak leaves in imitating a level, up to about 3 % of it, is no loss either. A weak line lost on a level
  is not taken for such a remainder, also where a constant that is held fixed runs a little beside that level. A dataset whose numbers are more than about $10^{13}$
  times smaller than those of another is not judged unless `sigma` gives each its precision. In 1320 simulated joint fits with noise and without a lost dataset, with weak peaks, flat datasets, series
  in which some spectra lack the line, and sizes, units and noise of very different size, no verdict changed. Of 417 successes that had lost
  a dataset without a background of its own, 378 fail now; 24 of the others had 14 points in it, where the check needs about 20, and in 15 a peak common to all datasets
  had moved to another one. **With a background of its own a lost dataset mostly still counts as a success**, as it does when it is fitted alone: the peak mostly ends as a dip
  beside its line, and the curve is better than a constant. In 300 fits with a constant 223 of 236 such successes stay, and in 600 with a line
  all 488. Look at the residuals of each dataset there, and give the height of a peak a minimum of 0 where it cannot be negative: none of the 167 lost fits
  with a constant is a success then, and 161 of the 359 with a line. A dataset that has only heights and levels of its own is not judged, since these end at
  their best values. A flat dataset with a peak of its own can be taken for a lost one if its noise is correlated and the data do not say so
  with `noise=BandedNoise(...)`: up to 7 of 100 such fits, none with independent noise. Points count there with the weights of the fit, so those
  with large errors do not hide a peak that precise ones show.
- **`min` and `max` of a tied parameter are checked.** They were ignored by every solver but `nnls`: a width tied to
  another one could end at 0.78 with a maximum of 0.6, as a success and without a word. A fit that would succeed with a tied parameter
  outside its limits is now refused with a `SpecError` of kind `unsupported_by_solver` that names the parameter, its value and the limit.
  Only the end point counts, so a fit may start outside or pass through values outside, and one that ends inside has the same bits as before.
  A fit that failed for another reason keeps its result, with `; tied_outside_limits (...)` in the message. This
  holds for all solvers, joint fits, each spectrum of a batch and each start of a multi-start fit. The message of `nnls` is now the same.
  An interval from the profile of chi2 is refused too when one of its trial fits breaks such a limit.
  A value may lie beyond a limit by its rounding, `1e-13` of the size of the terms of the tie. The terms with held parameters count too, so a
  rest of `1 - a - b - c` that is 0 up to rounding does not break a minimum of 0.
- **The docs say how far the bands of a small dataset beside a large one are too narrow**, when each has a noise level of its own and the small one
  determines the curve, and show how to take the quantile of the dataset itself. They name the noise of the simulated
  datasets, and that few but precise points turn the advice round. The page on the NIST datasets names the version its table was made with, and what the
  present code reaches on Lanczos1. No number moves.
- **A call uses at most 1024 threads.** More `threads`, or a larger `RAYON_NUM_THREADS`, raise a `SpecError` of kind `invalid_option`
  before a thread is started. Until now such a number started threads until the operating system refused. On a machine with more
  cores the default is 1024. The error of the Python functions for fewer than one thread now has this kind too, not `specification`.
- **The page on choosing a solver says that the matrix library reserves address space for each thread** on x86 processors. The size follows
  from the processor cache: 67 MB on one test machine, 1 GB on another. It also says what to do where `ulimit -v` limits it.
- **The page on choosing a solver shows `jacobian_mode="chunked"` and `"block_arrow"` with `fit_fast`**, since `fit` saves little or
  no memory with them, and gives the measured peaks. A test runs both printed examples against the dense fit. `benchmark/block_arrow_speed.py`
  has no target on fewer than 8 cores. The refusals of relations, operators, correlated noise and `kinetic_ode` nodes beside the option
  and the limits that count the points have tests of their own. No number moves.
- **The architecture pages name the chunk of rows as a unit of parallel work**, and the tests of the chunked fit also cover maps with
  masked points, batches and multi-start fits.
- **Test**: the pinned results of the solvers list `iterations` among the keys added since; every pinned entry stays as it was.
- **The iterative solvers run as a state with steps**: `init`, `step`, `terminate` and `postprocess` in
  `spectrafit-levenberg-marquardt` and `spectrafit-trust-region`; `minimize` and `minimize_tr` call them in a loop. No
  number moves: `state_machine_parity` compares the runs with a recording of the former loops, bit for bit on
  the kind of processor that made it.
- **The architecture pages name the work that runs in parallel**, with its limits: blocks of points, columns of the
  finite-difference Jacobian, batch items, starts and candidates. They called it point-wise and showed a loop that is
  not in the code. A test compares the section with the sources. Batch
  items, alignments and starts share one rule for the threads of fits that keep very many values.
- **The finite-difference Jacobian evaluates its columns on several threads.** With `jacobian="finite_difference"` the residuals
  beside the point are computed for one parameter per thread, in a pool of `threads` workers, for problems large
  enough to pay for it. The Jacobian and the fit are the same bit for bit on any number of threads.
- **The reference of `SearchMinimum` names `fit_multistart` without a link**, since that function has no page there.
- **The guide to the solvers describes the options of the global search**, and the register of the numerical methods names a
  comparison of the search with a model written in NumPy.
- **The checks of the options of the global search stand in a module of their own**, so the source of the search itself builds no text.
- **The global search has its steps in separate functions**: drawing a trial, evaluating candidates and the loop over the
  generations. Its results are the same bit for bit.
- **The shipped `graph.schema.json` states the limits of the operators.** Its description had not been written again with the
  model; no field or rule of the schema changes.
- **The release files are stored before other programs run beside them.** The job that merges the wheels uploads them first and then
  checks them with programs it fetches; a failed check still stops the release.
- **The macOS job of the GitHub CI runs the tests of the exponential backend.** It only compiled that code before.
- **The cost of a global search takes no memory per call, with any kernel.** `gaussian`, `double_exponential` and
  `saturating_exponential` calculate their exponentials in pieces of 256 points on the stack, and `kinetic_species` keeps the
  memory of its decomposition per thread. No bit of a curve, a Jacobian or a fit moves on Linux; on macOS the CI runs a test
  that compares the pieces with the whole slice. `kinetic_ode` and graphs with operators still take memory.
- **Every requirement in `Cargo.toml` names the lowest version that is built.** A CI job (`lint:rust-lowest`) builds the
  workspace with exactly these versions.
- **One wheel per platform for CPython 3.13 and later.** The extension is built for the stable ABI (`cp313-abi3`), and
  releases hold five wheels: Linux x86_64 and aarch64 (`manylinux_2_28`), macOS arm64 and x86_64 and Windows. No
  `universal2` wheel and no wheel of its own for 3.14 is built. No result changes. In a checkout with an earlier build,
  remove `python/spectrafit_core/_core.cpython-*`: Python imports that file before the new `_core.abi3.so`.
  The wheel smoke test reads the architecture of both macOS wheels.
- **`irls` weighs each residual against its own noise.** One robust scale of all residuals, in the units of `y`, used to
  decide which points are outliers, also when every dataset had `sigma`. The result then depended on the units of a dataset, and
  with noise that differs between points or datasets the noisier points counted as outliers.
  - With `sigma` on every dataset the scale is that of the residuals over `sigma`. A constant `sigma` on one dataset, or the
    same one on all, gives the result as before, up to the rounding at which a fit stops: at most 3e-7 of a standard error in 1197
    fits of a peak, and 5e-6 when a fitted constant background is 3000 times its standard error. A change of the units of `y` already
    caused shifts of this size before. Where `sigma` varies, values moved by 0.12 to
    0.31 standard errors in the median of 150 random fits per case and by up to 13 with outliers. The errors follow from the weights by the same formula.
  - With `sigma` on some datasets only, each of the others gets a robust noise level of its own, as with the other
    solvers; it was 1 in the units of `y`. `noise_model` is `"partial_sigma_scaled"`, no longer
    `"partial_sigma"`, and `chi2`, `aic` and `bic` follow it. With `noise_scale="per_dataset"`, which `irls` refused, this holds without any `sigma`.
    The errors come from the covariance of an M-estimator with several noise levels, in which a rejected point has no say
    whatever `sigma` it states.
  - Without `sigma` the default result is the same to the last byte.

  Multiplying one dataset and its `sigma` by a factor now leaves shared parameters and their errors alone. In a simulation of
  4000 spectra per case with 200 points per dataset, clean or with 5 % outliers on both sides, intervals of two standard errors hold the
  true value in 92.7 to 96.7 % of the fits (95.4 % nominal). With more outliers the errors are too small where `sigma` is given, see
  `LIMITATIONS.md`.

  A fit whose levels do not settle ends with `success=False` and a message that starts with `noise_scale_not_settled`. A dataset
  without `sigma` with fewer than 2 spare points raises `SpecError` with `too_few_spare_points`. One where the
  fit goes through more than half of the points raises it with `exact_fit` or, when its residuals are 0 to the last digit, ends with
  `success=False`, no standard errors and a message that starts with `noise_scale_not_computable`.
  The page on solvers has the formulas of the robust noise levels and their covariance, `LIMITATIONS.md` says when the errors are too
  small and when outliers shift the result, and the register of methods has an entry for the scales.
- **Inside the solver crate:** the rule that every covariance comes from one function now names the `irls` fit with several noise
  levels too.
- **Inside the solver crate:** a reweighting pass of `irls` is handed the noise levels it runs at, the Jacobian at the end
  point is formed apart from the covariance, and the start scale, the limits and the warnings of the loop over noise
  levels can be used by a second loop. This restructuring alone changes no result: 2925 test requests over all solvers gave
  the same bytes before and after it.
- **`exp_gaussian` uses the same `erfcx` as the other kernels**, the port of the Faddeeva Package. The second one, with
  coefficients whose licence terms are not stated at their source, is removed. Curves move by at most 1e-15 of their height, and
  their largest error grows from 6.2e-16 to 7.3e-16. A successful fit moved by less than 1e-6 of a standard error in the
  requests compared; one with parameters that the data do not determine can move further.
- **`true_voigt` is evaluated about two to five times faster per point.** What is the same for all points of a peak is
  calculated once, and the value and the derivatives share one pass. The method and its accuracy are the same: the
  Faddeeva function behind it and its derivative still agree with 50-digit values within 1e-12. The derivative of the
  profile over `sigma` is less accurate, about 1e-9 of its largest value, as before. Results move in the last digits,
  also those of a `broaden` operator with a Voigt kernel. A fit of data that the model does not describe can stop at a slightly
  different point, by less than 1e-4 of a standard error in the requests compared, and one that runs out of its budget can end
  elsewhere on its path.
- **The documentation of `GlobalFitGraph.fit_all_slices` says what the method leaves out.** Its first stage fits the
  shared nodes without the nodes of the single datasets, so the shared values can be biased, and the standard errors of
  the second stage treat them as exact. It does not use `shared_local_params`. The joint `fit` has none of these
  limits. The method itself is unchanged.
- **The engine keeps the compiled structure of up to 32 graphs.** Fits whose graphs differ only in values, bounds,
  scales and in what varies build kernels, parameter names and the plan of the ties once; a batch, a multi-start or a
  joint fit compiles once. Everything that depends on numbers is worked out for each fit, and no result changes.
- **`GlobalFitGraph` has one parameter per `shared_local_params` entry, under a new key.** The assembled graph has a
  shared parameter instead of one tie per further dataset, and `FitResult.parameters` holds it once, as `p_sigma` for
  `sigma` of the node `p`; before, it was there per dataset as `p_s0.sigma`, `p_s1.sigma` and so on. The fitted
  numbers are the same. `result.by_name()` gives the old keys, with a `DeprecationWarning`; it goes with
  release 2.0.0. In it, `stderr_method`, `stderr_reason` and `at_bound` of the further datasets are those of the shared
  parameter, not those of a tie. A shared local parameter may now have an `expr` of its own; before, such a graph was
  refused as tied twice.
- **The Rust function `spectrafit_graph::jacobian` follows ties.** Its columns are the whole derivative, with the part
  that reaches a node through a tie. Before, it left that part out, so its numbers change for graphs with ties. Fits
  and the Python package never used it. It refuses a tie that has no value or no finite derivative at the given values;
  its documentation now says so.
- **A test holds the start of the nine parity scenarios to an older recording.** Residuals and Jacobian at the start
  values equal, bit for bit on the recording processor, those of the older commit named in the recording. Whole
  fits are held to the later recording only.
- **Tests for the sorted result maps and for multi-start values.** The maps of results and nodes are checked to be
  `BTreeMap`s, and multi-start rows are compared with the Gaussian at their start values.
- **`FitOptions.max_iterations` is deprecated.** It limits evaluations, not iterations, and each pass of a fit gets it
  anew. It keeps working with the same results; a value other than the default 200 gives a `DeprecationWarning`. Use
  `budget`.
- **`condition_number` comes from the Jacobian itself.** It is still $\kappa(J)^2$, but calculated from the singular
  values of $J$ and no longer from the product $J^\top J$, whose rounding hides it: two Lorentzians 0.003 full
  widths apart gave a value 11 % off, and now one that is right to better than 1e-6. Well-conditioned fits change in the last digits, and so
  do the ten condition numbers in the golden of the benchmark's default mode, by at most 4.1e-14 of their value. The
  field is `None` where $J$ is rank-deficient at working precision; for such a fit it used to hold a number made of rounding
  errors, about 1e16. It is also `None`, at full `numerical_rank`, where the columns of $J$ differ in size by a
  factor of about 1e14: far-apart units, or a peak that has run away. No fitted value, standard error, `success` or
  `termination` changes. `FitResult.explain()` calls a rank-deficient fit ill-conditioned from its `numerical_rank`; at
  full rank without a condition number it names the parameters of the warnings instead, if there are any. The
  benchmark reports 1e16, its upper limit, where the condition number is beyond working precision, so
  `ill_conditioned` stays true there.
- **`FitOptions(jacobian="finite_difference")` takes its step from the width of the curve.** The step was
  `sqrt(eps) * max(|value|, 1)`, which is 1 % of the width for a peak of width 0.01 at position 7100, and too long at 0
  when the width is far below 1. It is now `sqrt(eps)` times the length over which the curve changes with the
  parameter, as each kernel states it, also through ties and with any `Parameter.scale`. The default,
  `"analytic"`, is unchanged bit for bit. What moves in the forced mode, over the 22 NIST problems, 160 benchmark cases and 80 fits near
  and far from 0: NIST Hahn1, which used to end in a wrong minimum, now reaches the certified values; a peak of width
  0.0001 at 0 moves by up to 2e-4 standard errors, its standard errors by 6e-5; a tied pair of width 0.01 at 7100 by
  2e-5 and 1.5e-4. These fits now agree with the exact derivatives to about 1e-7. The Rust function
  `spectrafit_types::fd_step` and `FdScheme` are replaced by `spectrafit_models::forward_step`.
- **Cite the SoftwareX article.** The article describing SpectraFit-Core is
  published: A. W. Hahn, *SoftwareX* 37 (2027) 103310,
  doi:10.1016/j.softx.2026.103310. `CITATION.cff` gives it as
  `preferred-citation`, so GitHub's "Cite this repository" button returns the
  article; the software entry and its Zenodo concept DOI stay for citing a
  specific release. The README and the documentation home page cite the article
  with a BibTeX entry, `codemeta.json` records it as `referencePublication`,
  and `.zenodo.json` links it with `isDescribedBy` from the next release on.
- **Updated dependencies that had security fixes.** serde_json 1.0.157, and for development only Pillow 13, filelock 4.3,
  virtualenv 21.14, certifi 2026.10.18, Vite 8.3.7 and happy-dom 21. The dependencies of the published Python package
  are unchanged.
- **@types/node 26.6.12** for the type check of the dashboard.
- **@vitejs/plugin-react 6.4.0** in the build of the dashboard.
- **React 19.3.1** and its types 19.3.4 in the dashboard.
- **Vitest 5.1.2** for the tests of the dashboard.
- **Biome 2.6.12** for the lint of the dashboard. The rules and their levels are as before.
- **KaTeX 0.19.1** for the formulas of the dashboard.
- **msw 3.0.13** in the development packages of the dashboard. It needs Node.js 22.12 or later.
- **thiserror 2** for the error types of the Rust crates. varpro and, on macOS, the CPU query of faer still bring
  version 1. No fitted number moved.
- **PyO3 and rust-numpy 0.30** for the bindings. No fitted number moved, and Rust 1.87 is still enough.
  An array of the wrong type or shape is still a `TypeError`, whose text now names what was given and what is needed.
- **The update bot waits where an update cannot work yet**: nalgebra 0.35 and diffsol 0.15 until levenberg-marquardt
  and varpro accept them, and TypeScript 7 beside openapi-typescript. It finds updates of setup-uv again in every
  workflow, and moves cargo-llvm-cov in the workflow only together with the CI image.
- **The crates of `Cargo.lock` at their newest versions that build with Rust 1.87.** pest stays at 2.9.2, since later
  versions bring five more crates; a test keeps it so. Later updates of the lock prefer versions that Rust 1.87 can
  build (Cargo's resolver 3). No fitted number moved.
- **All packages of the dashboard at their newest versions in the ranges of `package.json`**, with the type check on
  TypeScript 7.1. `npm audit` reports nothing.
- **The locked Python packages are at their newest versions**, among them NumPy 2.5.5, SciPy 1.18.1, Pydantic 2.14 and
  FastAPI 0.168, with ruff 0.17 and ty 1.5 for the checks. zensical, its Markdown packages and
  repo-release-tools stay where they were. The requirements of the published package are unchanged.
- **The jax backend of the benchmark is locked at jax 0.12.2.** Its reference figures change in the last digits: at most
  3e-15 relative in the fit statistics and 1e-8 in a parameter. Fits of the package itself do not use jax.
- **The update bot no longer proposes a newer Python for development.** Development and the checks stay on 3.13, the
  oldest supported version. In one local run the package also built on
  Python 3.15 and passed all but one of its unit, parity and integration tests; that
  one failed on 3.13 too and is repaired. The regular checks do not cover 3.15.
- **Coverage is measured with cargo-llvm-cov 0.9.4**, in the GitLab image and on GitHub. Version 0.9.3 and later know
  the build folder layout of Cargo 1.100.
- **The GitLab image builds with Rust 1.100.1**, before 1.96.0. The oldest supported Rust stays 1.87.
- **The browser tests use Playwright 1.66.1**, with the matching system libraries in the GitLab image.
- **New brand mark in the docs and the dashboard.** The favicon, the touch icon, the wordmarks and the social card
  now show one drawing in the core blue: a sum curve over its two single lines. Up to 32 pixels only the sum
  curve is shown. A gear at the lower right marks SpectraFit-Core as the engine.
- **CI checks that no BLAS or LAPACK crate is in the dependency tree**, for Linux and for macOS.
- **The reference table of the Faddeeva function is denser.** It now also covers a logarithmic
  grid of 2000 points.
- **Tied fits no longer copy the parameter map at every step.** Ties are evaluated and differentiated in reused buffers. If all
  ties of a graph are linear in the free parameters, their derivatives are calculated once and not at each step. In fits
  with ties, the global search no longer builds a name for every parameter at every evaluation. A test counts the allocations with
  an allocator that is compiled for tests only. No result changes.
- **`varpro` names the tied parameter it refuses.** The `SpecError` for a request with ties now says which parameter is tied
  (`'b.sigma' is tied`) and carries it as `node` and `param`. The kind stays `unsupported_by_solver`.
- **BREAKING: a fit result carries `schema_version` `"0.2"`.** `0.1.3` wrote `chi2` as the unweighted residual sum
  of squares also when `sigma` was given; since then it is the weighted sum, still under `"0.1"`. The version now says
  so on every result of every solver and entry point; a reader that pins it has to accept `"0.2"`. No number, error,
  flag or message of a fit changes; the field `residual_variance` is new (see Added). Reading a stored result
  (`FitResult.model_validate`, `model_validate_json`, `result_from_json`):
  - `"0.2"`, and `"0.1"` with `noise_model` (development builds): read as is.
  - `"0.1"` without `noise_model`, or `chi2` with neither `schema_version` nor `noise_model`: read with its values
    unchanged and a `UserWarning` that names the older meaning; it stays `"0.1"` when it is written again.
    `aic` and `bic` of `varpro`, and of `auto` where it chose `varpro`, are on another scale there.
  - any other version: refused with an error that names the supported versions, in Rust too. Python says the same
    for a version that is not a string.

  The second case also covers a result built in Python code: `FitResult(chi2=1.0)` warns and is marked `"0.1"`. Give it
  `schema_version="0.2"` or a `noise_model`, for example in tests that turn warnings into errors.

  Graphs, measurements and options are read as `"0.1"` or `"0.2"` with the same result, and are still written as
  `"0.1"`. The converter from a graph to lmfit under `reproducibility/interop` reads both versions too.

  What to do: accept `"0.2"` where you check the version of a result. Fit the data of an old `"0.1"` result without
  `noise_model` again if you need its statistics. Use `residual_variance` in place of `reduced_chi2` for a fit without
  `sigma`; it is not a number to compare with 1. The solver selection page of the documentation
  gives every formula, the differences from lmfit and SciPy, and the sources.
- **Release wheels name their source commit.** The commit is compiled into the binary (`core_sha`) and written as the
  project URL `Source-Commit`, as in development wheels. A release tag on a commit without this information is refused.
- **No Windows wheel of its own for CPython 3.15 is built.** 0.1.3 shipped one that was not intended.
- **A fit that stops because only rounding is left to gain says so.** Close to the minimum, the last steps can lower the
  cost by less than its rounding, and whether one of them still counts as a decrease is chance. If none did, `lm`, `trf`,
  `geodesic`, `auto`, `irls` and `global` ended with `no_improvement_possible`, at the default tolerance in a few percent of fits,
  and in other fits on another platform. They now end with `converged_at_floor` (`message` and
  `termination`) when the cost could fall by at most 16 units of its rounding from there, as judged by the Jacobian of
  the fit; with `jacobian="finite_difference"` the true figure can be larger, and where the model is strongly curved or a
  parameter is held at a bound, a lower cost can still exist further away. `no_improvement_possible` is
  left for a fit that stops where a lower cost is still possible, or that met a point where the model is not finite.
  Parameters, standard errors, `success` and the number of evaluations are unchanged. `varpro` with a bound
  reports the same, see the entry on a minimum it has reached.
- **No standard errors and no covariance away from a minimum.** A fit whose end point is not stationary
  (`result.stationarity.stationary` is `False`) now reports `stderr=None` for every parameter and
  `covariance=None`. Such a fit already had `success=False`, but could still show errors, and for two identical
  peaks that stayed together whether it did changed with the last digit of the data and with the operating system. Tied
  parameters and derived quantities have no error there either. This includes fits that `max_iterations`
  stopped on the way: fit again from the returned values to get errors. With an active bound, `dogleg`,
  `newton-cg` and `lm-legacy` usually report no errors, except when the fit starts at the minimum; use `lm` or
  `trf` there.
  Values, statistics, `success`, `termination` and warnings are unchanged, and no fit with `success=True` loses its errors.
  "Not stationary" is the verdict of the engine. A fit with `success=True` and the warning `parameter_unidentified` can
  still end away from a minimum and then shows standard errors, also for parameters the warning does not name; see
  "Solver results" in `LIMITATIONS.md`.
  Where there is no covariance, `fold` and `fold_distance_se` of a derived quantity are `None` as well.
- **With `sigma`, `chi2`, `reduced_chi2`, `aic` and `bic` are the weighted statistics.** They used to be
  computed from the unweighted residuals even when measurement errors were given. With `sigma` on every
  dataset, `chi2` is now `sum(((y_fit - y) / sigma)^2)`, `reduced_chi2` is `chi2 / dof`, `aic` is
  `chi2 + 2 k` and `bic` is `chi2 + k ln n`, for `k` free parameters and `n` used points; the `chi2` of each
  dataset slice follows the same rule, so the slices add up to the total. For a constant `sigma = c` this
  divides `chi2` and `reduced_chi2` by `c^2`. `aic` and `bic` change their scale: before they held
  `n ln(rss / n)` (`rss` for `varpro`) in place of `chi2`, so do not compare them with stored ones. Every
  solver now gives the same numbers for the same parameters and errors, and `irls` uses your `sigma`, never
  its robust weights. Read the new field `rss` where you need the old `chi2`: it is the residual sum of
  squares `sum((y_fit - y)^2)` with and without `sigma`. The new field `noise_model` says what the
  statistics assume: `"known_sigma"` (`sigma` on every dataset), `"scale_from_residuals"` (on none),
  `"partial_sigma_scaled"` (on some, see the next entry), `"scale_per_dataset"` (on none, with
  `noise_scale="per_dataset"`). `"partial_sigma"` stands only in results that unreleased development builds stored. `fit`, `fit_fast` and `fit_multistart` tell the
  engine which datasets have no `sigma` through the new keyword `has_sigma` of `_core.fit_arrays`,
  `fit_arrays_numpy` and `fit_multistart_arrays`, as `fit_arrays_batch` already took it. Without `sigma` every number is unchanged bit for
  bit, except `aic` and `bic` of `varpro` (below), and with it on every dataset parameters, standard errors, covariance, `r_squared`, `success` and `termination` are
  unchanged. Results stored without the two fields still load; their `rss` is their `chi2`.
- **Datasets without `sigma` beside datasets with one get a noise level of their own.** They used to be
  weighted with `sigma = 1` in the unit of `y`, so the result depended on that unit. The level is now
  estimated from their own residuals, `sqrt(rss / redundancy)`, by repeating the fit until it settles. `noise_model` is then
  `"partial_sigma_scaled"`. `chi2` and
  `reduced_chi2` describe the datasets with `sigma`, and `aic` and `bic` add `n ln(rss / n)` for each of the others, so
  compare fits by `aic` and not by `chi2`; nor does such a `chi2` compare with that of a fit with `sigma` on every
  dataset. Parameters, standard errors and statistics of such fits change: in a
  comparison of 4860 requests before and after this change alone all 359 results of `lm`, `trf` and `varpro` with `sigma` on the first of two datasets
  moved, and no other. With an assumed `sigma` of 2 % of the standard deviation of `y`, 347 of them report success (343 before: 10 gained, 6
  lost), and the standard errors are 0.34 times the old ones in the median. In a simulation of two spectra with a common peak
  position the 68 % interval of that position holds the true value in 69 % of 500 draws, with the second spectrum in either
  of two units. Before it did in 69 % of them in one unit and in 0.4 % in a unit 1000 times smaller.
  Two requests that used to be fitted are refused with a `SpecError`: one that leaves a dataset without `sigma` fewer than
  2 spare points (`too_few_spare_points`), and one that reproduces such a dataset exactly (`exact_fit`), as
  with noise-free test data. A fit whose levels do not settle (after 500 repetitions, 60 that bring them no closer, or 20 times the evaluations of a single fit in all, with every solver), or cannot be computed
  because the squared residuals overflow, reports no success, no standard errors and no covariance, and a message that starts with
  `noise_scale_not_settled` or `noise_scale_not_computable`. With fewer than 12 points in a dataset the levels can, rarely, settle at the less likely of two solutions, and with a `tolerance` looser than 1e-9 they may not settle. Give `sigma` where you know it; fits with `sigma` on every dataset, fits of one dataset, and fits without any
  `sigma` are unchanged by this.
- **`varpro` is faster on large data.** Its derivatives no longer allocate memory for every point. A fit of 20,000 points
  took 15 to 30 % less time, with the same result.
- **Without `sigma`, `varpro` reports `aic` and `bic` on the same scale as every other solver.** Its deviance
  was `rss` itself; it is now `n ln(rss / n)`, so `aic` is `n ln(rss / n) + 2 k` and `bic` is
  `n ln(rss / n) + k ln n`, with the linear parameters counted in `k` as before. This also holds when `auto`
  picks `varpro`, and with `sigma` on some datasets only. Do not compare the new values with stored ones. One
  function now computes the statistics of every solver. In a comparison of 4860 requests (NIST and benchmark
  cases, ten solvers, with and without `sigma`) these two numbers moved in all 259 `varpro` results without
  `sigma` on every dataset, and nothing else moved in any result.
- **The engine refuses graphs that are semantically wrong instead of fitting them.** These inputs used to be
  fitted, some with `success=True`, and now raise a `SpecError` that names the node and the parameter:
  a parameter the model does not have (`unknown_parameter`; this includes an extra parameter that only served
  as a named number in a tie, whose value belongs in the expression), a tie that sets a parameter or node that does
  not exist (`unknown_tie_target`), a `scale` that is zero, negative, NaN or infinite (`invalid_scale`), and
  a NaN or infinite value (`non_finite_value`). Every fit entry point, `evaluate` and
  `CompiledGraph::compile` use one set of rules, `spectrafit_graph::validate`, which returns the problems in
  a fixed order; callers see the first. `_core.validate_graph` returns the list, up to about 1 MiB of text and
  with cycles that share no tie.
  Some errors that existed before changed: a tie whose expression refers to a missing parameter is
  `unknown_tie_reference` and names that reference (before: `tie_evaluation_failed`, naming the target); an
  expression that does not parse is `invalid_expression` (before: `eval`); a `cycle` error lists the keys
  along the cycle. Problems of the graph are now reported before those of the data or the solver name, and
  `fit_arrays_batch` raises them once for the whole call instead of as one error per spectrum.
  `evaluate` and `evaluate_components` now also refuse crossed bounds, which only fits refused before. A free
  `x0` of `polynomial2` is refused by fits only. The new rules run after the old ones, so a misnamed parameter
  is still reported as the missing one first.
  A start outside its bounds is still accepted and projected onto them.
  A node id, parameter name or tie target may have at most 1000 characters (`invalid_identifier`); a graph
  with a longer one is not checked further, so its other problems are not listed.
  A tie expression may have at most 2000 tokens (a sum of 500 parameters) and 100 nested parentheses or
  signs; a longer or deeper one used to crash the process. Long sums and products are now worked through in a loop,
  with unchanged results. Bounds with no finite value between them are
  refused; `min=+inf` used to be sent to the engine as no bound at all.
- **`FitGraph` accepts and refuses the same graphs as the engine.** It now refuses at construction, with a
  `ValidationError` that names the node and the parameter: a parameter the model does not have, a tie on or to a
  parameter that does not exist (before: only a missing node), two ties on one parameter, an expression that does
  not parse, a NaN bound, a value that is not finite and a `scale` that is not positive and finite. `Parameter`
  itself refuses the last three. A cycle is now one between parameters and its path is in the message, so two
  nodes may refer to each other through different parameters. A `value` outside its bounds is accepted and
  projected onto them by the fit. A missing parameter and a free or tied `x0` of `polynomial2` are still refused by the
  engine only, when a fit is asked for. Building a graph with ties loads the compiled extension, whose parser
  checks the expressions. `graph.schema.json` is unchanged.
- **No thread pool at import.** Importing `spectrafit_core._core` no longer
  builds Rayon's global pool (one thread per core in every importing process).
  Parallel work runs in the engine's own pools, built on first use, cached per
  size and named `spectrafit-0`, `spectrafit-1`, and so on; the extension
  never builds Rayon's global pool. The default size is still
  `RAYON_NUM_THREADS` when set, else the machine's available parallelism.
  Batch and multi-start workers, previously `spectrafit-batch-<n>` and
  `spectrafit-multistart-<n>`, share these names and pools. With `threads=1`,
  batch and multi-start fits and the refinement stage of `solver="global"` run
  on the calling thread instead of a one-worker pool.

- Source documentation states what the code does.
- **Tied parameters report a standard error.** A parameter set by a tie (`expr_edges` or
  `Parameter.expr`) had `stderr=None` after a successful fit. It now carries the delta-method
  standard error through the exact gradient of its tie over the free parameters,
  `stderr² = gᵀ C g` with the returned covariance (cross terms included, chained through
  other ties), and the new result field `stderr_method="delta_method_analytic"` (a key of
  `ParameterResult` on both the Rust and the Python side). An identity
  tie reports its source's standard error bit for bit; `k * a.p` reports `|k|` times it.
  A tied parameter's `stderr` is `None` (and `stderr_method` absent) only with a reason in
  `stderr_reason`: `tied_no_free_dependency` when the tie depends on no free parameter (a
  constant), `tied_source_without_stderr` without a covariance or when a source is on a
  bound or has no standard error (fix the source), and `tied_non_finite_variance` when
  evaluating the tie fails or the variance is not finite. A tie that cannot be evaluated
  reports `tied_non_finite_variance` before any other reason. A tied parameter with a
  standard error has no `stderr_reason`. Free parameters have no `stderr_method`. Derived quantities that depend on a tied parameter still report
  `stderr_reason="tied_dependency"`. The default-mode benchmark golden pins the new value for
  TI-001's tied `p1.sigma`.
- The benchmark gate lists OF-008 as a known failure: at the benchmark seed the global solver ends in a
  basin without a finite minimum and reports success=False instead of a degenerate success. The self-perf
  baseline is re-pinned to the first run on one Rayon thread (7.30x vs lmfit over 160 cases; was 12.36x over
  139 cases with a thread per core).
- The first-order stopping test of the Levenberg-Marquardt and trust-region solvers (lm, trf, geodesic,
  dogleg, newton-cg, and the LM passes of irls, global and bounded varpro) is the scale-free MINPACK test
  max_i |v_i (J^T r)_i| / (||J_i|| ||r||) <= gtol, as in scipy least_squares(method='lm'). A fit of the same data
  in other units now gives the same result; before, data in small units (y ~ 1e-8) stopped at the start point.
- The default FitOptions.tolerance is 1e-12 (was 1e-8), used for ftol, xtol and gtol alike. At default
  settings every NIST StRD problem of the audit set except Lanczos1 now reaches parameter and RSS LRE 6 and
  standard-error LRE 4 on lm, trf and auto; the median fit time over those problems rises by about 10 to 20 %.
  The differential-evolution stall test of global stays at its former default of 1e-8 under the default
  options (an explicit tolerance of exactly 1e-12 is read as the default); any other positive tolerance passes
  through as before. lm-legacy with tolerance <= 0 now runs at 1e-12 (was the crate's 1.49e-8).
- The Newton-CG inner tolerance is relative to the residual norm, min(0.5, sqrt(||g|| / ||r||)).

- Every fit result now reports `n_points` (all points, masked ones included)
  and `n_points_used` (the points the fit used), and every dataset slice
  reports `n_points_used`, whether or not the request masks a point, on
  every solver and entry point (single fit, array paths, batch, multi-start).
  Previously they were set only for masked requests. `dof` is
  `max(n_points_used − n_free, 1)`. The wire stays additive at schema "0.1":
  results stored without the counts still load, with `None`. The `mask` echo
  is still set only when the request masks at least one point.

- `solver="global"` without a `seed` no longer uses the fixed seed 42: it draws a seed from operating-system entropy (on every wheel platform), so two unseeded fits differ. The result's `rng` record holds the seed, and `FitOptions(seed=result.rng.seed)` replays the fit bit for bit. Pass `seed=42` to keep the previous numbers exactly. `RngRecord.seed_defaulted` is renamed `seed_drawn`: `True` when the seed was drawn, `False` when the options gave it. With `solver="global"` and no seed, every batch item and multi-start row draws and records its own seed. The benchmark backend runs global cases with `seed=42`.

- The result pins and the default-mode benchmark golden were re-recorded: standard errors and covariances moved
  at rounding (at most 1.7e-14 and 5.7e-14 relative). The result pins now also cover `termination`,
  `stationarity`, `derived` and `warnings`.

- **`solver="global"` prefers a clean converged refinement, and the tie margin no longer grows with the signal-to-noise ratio.** Of the LM refinements of the best differential-evolution candidates, the fit returns the one with the lowest objective among those that converged (`success`, which requires a stationary end point) and carry no `parameter_at_bound`, `parameter_unidentified` or `covariance_ill_conditioned` warning; only when no refinement is clean does it return the lowest objective overall, as before. A converged but degenerate fit, such as a peak collapsed onto a width bound, is therefore no longer preferred to a lower point. Refinements within a tie margin keep the better-ranked candidate; the margin is now `1e-6` of the objective plus a rounding term (`64 ε` times the zero-model objective), instead of a share of the zero-model objective, which at small σ could hide a genuinely lower minimum.

- **No LAPACK, BLAS or Fortran toolchain in the build.** The `varpro` dependency no longer enables a LAPACK backend (netlib built from source on Linux, Accelerate on macOS). The core only ever called varpro's pure-Rust SVD solver, so VarPro results are unchanged bit for bit. Building from source no longer needs gfortran, CMake or LAPACK/OpenBLAS headers, ten crates leave `Cargo.lock`, and a test keeps them out. The reproducibility checksums record the corrected architecture-figure script.

- **Typed exceptions from the engine.** Errors raised by `spectrafit_core._core` are now the classes
  of `spectrafit_core.exceptions` instead of a plain `ValueError`:
  - `SpecError` for an invalid graph, option, array or data. It is a `ValueError`;
    `SpecificationError` is the same class.
  - `ParseError` for malformed JSON. It is a `SpecError` and adds `line` and `column`.
  - `EngineError` when the engine cannot produce a result for a valid request. It is **not** a
    `ValueError`.
  - `InternalError` for a caught Rust panic. It is a `RuntimeError`, **not** a `ValueError`: a panic
    is a bug in spectrafit-core, not an invalid input, so an `except ValueError` written for bad input
    no longer catches it. Its message keeps the `internal error (Rust panic): <panic text>` start and
    now ends with where to report the bug.

  Every instance has `kind`, `node` and `param` attributes, for example
  `("missing_parameter", "g1", "amplitude")`, so callers no longer parse messages. Message texts are
  unchanged, except that a panic's message gains the bug-report sentence. Not reaching the optimum
  is still a result with `success=false`, not an exception.


- **Per-test JUnit reports in CI.** `test:python:pytest` writes
  `reports/junit-python.xml` (xunit1, so the testcase `file` attribute rebuilds the
  pytest node id) and keeps it with the coverage files for 30 days, so the JUnit can
  be read back per commit; the pytest step of `test:python:rust-cov` uploads
  `junit-pytest.xml`. `scripts/dev_wheel_build.sh --upload` skips a version that is
  already in the registry only after downloading that wheel and finding
  `Source-Commit` for HEAD in its METADATA; otherwise it exits 1. `test:rust` runs under
  cargo-nextest 0.9.152 (pinned and sha256-verified by
  `scripts/install_cargo_nextest.sh`, profile `ci` in `.gitlab/nextest.toml`)
  and uploads one JUnit test case per Rust test, kept 30 days. Doctests still run through
  `cargo test --doc`. The installer cleans up its temporary directory
  without tripping `set -u` after a successful install. Pipeline rules are unchanged.
- **Every push to `develop` runs the Python test suite.** `test:python:pytest` and the
  extension build it tests now run in every `develop` pipeline, not only in merge request,
  tag and `main` pipelines, so each `develop` commit keeps its own JUnit report
  (`reports/junit-python.xml`). `dev-wheel:publish` needs that job: the development wheel
  of a `develop` commit is uploaded only after its Python test suite passed.
- **Benchmark gate summary in the documentation.** The homepage proof strip
  and the performance page recompute the default gate verdict with the
  known-failure list of `benchmark_gate` (`oracles.known_failures`) and show
  the listed cases that regress in the run separately (the performance page
  with their failure class); the timing figures are labelled as CI-runner
  measurements when the docs are built in CI. The performance page notes
  that the interactive report (report.html) still counts these cases as
  regressions. The README links the reproducibility archive (concept DOI
  10.5281/zenodo.23171640).
- **A fit graph's JSON can be executed by lmfit, and its JSON Schema ships with
  the package.** `reproducibility/interop/graph_to_lmfit.py` reads a
  `FitGraph.model_dump_json()` file without importing SpectraFit-Core and
  builds the same model in lmfit, every expression edge an lmfit `expr`; 20
  kernels map onto `lmfit.lineshapes`, the other 17 and any construct outside
  the expression grammar raise with their name. `fe_l23_lmfit.py` fits the
  Fe L2,3 EELS constrained model from one graph file with both libraries; at
  both endpoints the lmfit model agrees with the engine's `evaluate` to 2e-16.
  `python/spectrafit_core/graph.schema.json` is written by
  `scripts/export_graph_schema.py` (`--check` exits 1 when the file is stale)
  and checked by a staleness test. Unbounded `min`/`max` are `null` in the
  schema, so graphs with open bounds validate against it.
- **An option to force finite-difference Jacobians.**
  `FitOptions(jacobian="finite_difference")` (Rust `FitOptionsSpec.jacobian`,
  default `"analytic"`) replaces every kernel's Jacobian with the forward
  difference of the weighted residual vector in every Levenberg-Marquardt-family
  solver path (`lm`, `lm-legacy`, `trf`, `geodesic`, `dogleg`, `newton-cg`, the
  inner fits of `irls` and the refinement of `global`) and in the post-fit
  covariance. `varpro` rejects it and `auto` does not route to VarPro while it is
  set. The benchmark runs it as the opt-in backend `spectrafit_fd`
  (`--backends spectrafit,spectrafit_fd,...`), which splits the measured speed-up
  into the share of the analytic Jacobians and the rest. Payloads without the
  field deserialize as before, and the default path is unchanged.
- **Benchmark at a common stopping tolerance.** `python -m oracles.cli run
  --tolerance-mode common` hands every backend the same setting,
  ftol = xtol = gtol = 1e-8, passed to each stopping test its library has
  (spectrafit-core `FitOptions.tolerance`, lmfit `leastsq`, scipy
  `least_squares`, optimistix `LevenbergMarquardt` rtol/atol), and records it in
  `tolerances.json` next to the results. Tests a library does not have keep
  their defaults (optimistix has no gradient test; differential evolution on the
  optimization-function cases keeps its own stop). The default,
  `--tolerance-mode default`, makes exactly the library calls it made before; a
  golden generated from the previous code pins it bit for bit. The defaults of
  every backend and what `common` passes are tabled in the contributor guide.
  At the pinned versions only lmfit's thresholds differ between the modes
  (ftol and xtol 1.5e-8 -> 1e-8, and its gradient test switched on).
- **Recordings that show whether a rebuild of the evaluation moves a number.** Every kernel through every evaluation
  path, nine fits with each solver and thirteen graphs of schema `0.1` with their results are stored, and the tests
  compare them bit for bit on the recording processor. They say nothing about correctness, which the closed forms
  and reference tables check. The condition numbers of eleven graphs were recorded again after their calculation
  changed; no other recorded value moved. No code of the library changes.
- **One table of test points for all kernels.** Each kernel has a typical and a degenerate case in
  `spectrafit_models::testing`, read by the check along random directions and by the check of single derivatives.
  Cases that fail for a known reason are listed with a link to their issue, and a test asserts that they still fail;
  the list is empty.
- **`spectrafit_graph::testing` exists** with the feature `testing`, next to
  `spectrafit_models::testing`. `check_graph_jvp` can still be imported from the root of the crate. CI now runs the
  documentation examples of the graph crate with this feature.
- **One function builds every kernel.** `spectrafit_models::kernel` takes the model type and `KernelArgs`, and its
  match names every type, so a type without a kernel does not compile; `model_from_str` calls it. A kernel now has
  to say where its derivative comes from (`derivative_rule`), which the Jacobian API reports, and cannot leave it
  out. Compile-fail tests hold all three. No result changes.
- **The kernels say which parameters `varpro` may solve for.** The two lists of model names in `spectrafit-varpro`
  are gone; a kernel names its linear parameters itself (`varpro_columns`), and one node may contribute several
  columns that depend on its shape. The same kernels are offered as before, and no result changes.
- **The solver finds free and tied parameters by their position**, which the compiled graph now keeps, and no longer
  takes the key `"node.param"` apart. The errors for malformed keys, which no request could reach, are gone from
  `SolverError`. No result changes.
- **A fixed parameter costs no derivative.** The kernels compute the partial derivatives a fit asks for and skip the
  others, and a node of one dataset is evaluated at the points of this dataset only. The graph evaluates its nodes
  through one closed type, `spectrafit_models::primitive::Primitive`, whose evaluation can return an error
  (`Model::check`), for kernels that are not defined everywhere. `Model::jacobian_into` takes `Partials` in place of
  a slice. No result changes, to the last bit.
- **The choice of the partial derivatives is made once per block of points**, not at every point, so that a fit
  without a fixed parameter takes the time it took before the choice existed.
- **The check that every kernel has one derivative** passes over the kernels of the compile-fail tests, which are
  incomplete on purpose.
- **The logs of the agent hooks are no longer in the repository.** `.claude/audit/` keeps its README and its two scripts; the
  hooks still write the logs there on each machine, and git ignores them, as it does every `*.local.*` file.
- **The sync to GitHub checks its finished commit before it sends anything**, with `scripts/check_export.py`: content, file names,
  message, author and committer, and that each file is approved. The manual reset and a dry run make the same check. A single
  finding, or a missing private file of the check, stops the run.
- **A poe task that needs the benchmark host or the primary repository says so and stops.** Outside, it ends with one sentence and
  exit code 1; before, it ended in an error of ssh or git, or could wait for a password.
- **The tests of the sync to GitHub cannot reach the network**, also when the script under test is broken: git may use local paths only, and
  every connection raises an error.
- **Work that was done on GitHub comes back as a draft merge request into `develop`.** It went into `main`. The job never merges; a weekly
  schedule can start it. A new job in the merge request of `develop` into `main` is red as long as a commit made on GitHub is missing on
  `develop`. `scripts/backport_from_github.py --check REF` asks the same by hand. The script no longer knows the address of a GitLab server: it takes
  `--mr-host` or `CI_SERVER_URL`.
- **The upload of development versions to TestPyPI starts by itself on each new state of the public `main`.** A state that did not come from GitLab ends
  green and builds nothing. The versions are `0.2.0a1.dev<UTC commit time>`; the base is the new key `next_prerelease` in `[tool.spectrafit]`, and
  the run refuses a base that is not later than every release tag. The files are built once. Their SHA-256 values are compared before the upload and with what
  TestPyPI holds afterwards. A second run of the same version is green when the files are equal and red when they are not. The wheels of `develop` keep their
  version `0.2.0.dev<UTC commit time>`.
- **A pre-release such as `0.2.0a1` goes to PyPI too**, after the approval of a maintainer in the environment `pypi`. Until now it ended on TestPyPI. The files of
  a release are built once and taken by their number afterwards; their SHA-256 values are compared before and after both uploads. The package is
  fetched from one index alone, never from two at once. The run refuses a tag that is not on `main` or has another version than the source, and
  a check of its own keeps every development version away from PyPI. The GitHub release comes after PyPI for every version.
- **The version may be an alpha again, but only of the announced series.** `0.2.0-alpha.1` passes the checks of the version, any other alpha is still refused.
  Tests bump a copy of the version files to it and run the checks of the tag, the changelog and the citation files there.
- **A release is tagged on GitLab first and then on GitHub.** `scripts/release_check.py mirror` finds the commit of the mirror that gets the same tag; it only reads.
  The guide for a release is written anew in the order of the steps, and a test runs its commands against two local repositories.
- **Nothing is uploaded to TestPyPI or PyPI before the comparison with the commit.** Both workflows have the job `compare`, and GitLab runs it on the wheel of every push to
  `develop` and on the sdist. The Windows wheel is built with the line endings of the commit, and every wheel with the `maturin` of `uv.lock`.
- A release uploads only for the push of a tag. A start by hand builds and compares the packages and
  ends there, also on a tag.
- A release stops if its tag no longer names the commit that was built, or if PyPI has got another file
  of the version since the check before the approval.
- The upload of development versions refuses a `next_prerelease` that leaves out a number, such as
  `0.2.0a3` directly after `0.2.0a1`.
- The schedule that brings work from GitHub back to GitLab runs on `develop` only.
- The release guide names both variables of the job that copies a public version to GitLab, the rule
  for the release tags on GitHub, the branch of the version bump, and what the switch of the sync
  does not stop.
- The comparison of the packages with the commit also refuses bytes between, before and behind the files
  of an archive, a source distribution without all its source files, an empty compiled part and an empty
  list of components. It does not show the name of a file that is not in the commit.
- The release guide sets the first tag only after the commit has reached GitHub, and asks for a green
  start of `release.yml` by hand before the first release and after a change of the build.

### Fixed

- **The tests pass on Windows and under Rust 1.101.** One test took a module that Windows does not have. Another expected six nearly collinear fits to fail, but rounding
  decides on every system whether they reach the minimum or stop in a flat valley beside it; it now asks for a status that fits the end. No number of the package changes.
- **The coverage job on GitHub runs its Python tests in parallel** and has 90 minutes instead of 60.
- **An urgent repair can reach the checks on GitHub before the full pipeline has ended.** The manual job for changes of the workflows takes other files too, if it
  is started with the full SHA of the commit. All later checks stay.
- **Wrong or misleading places in the documentation.** Forming $J^T J$ costs $N p^2$, not $p^2$, and `trf` is no cheaper than `dogleg` there; `newton-cg`
  is no remedy for bad conditioning. A negative width gives the same curve for some functions only. `varpro` takes bounds and equal shape parameters. The areas at
  low counts are too small with the square root of the counts as `sigma`, not with every least-squares fit. The win rate of the benchmark measures mostly speed. `log_normal` is a peak, not
  the normalised distribution. *Known limitations* names two more: `r_squared` of constant data and a dataset without a model.
- **The diagrams of the documentation can be read in the dark scheme**, and the one of the crates shows the dependencies that the manifests declare. A test compares the two.
- **The documentation says correctly when `auto` picks `trf`**: with a bound on any free parameter, amplitudes included. It also no longer calls spectrafit-core the
  fastest on functions with many minima, or recommends the post-collision line close to the threshold.
- **The documentation no longer shows new pages with an old style sheet.** A browser that had kept `extra.css` drew the curves of the function
  catalogue as black shapes. `scripts/version_site_assets.py` adds the hash of the content to the address of every style sheet, script and
  image after the build. The curves also carry their own colours, so they stay readable without any style sheet.
- **A long axis label of the catalogue takes two lines**, so it no longer leaves the screen of a phone, and the label of the width stays
  readable on top of the curve.
- **The README says what the benchmark compares with**: lmfit, SciPy, JAX where it is installed, and certified values of NIST StRD. Its text on the
  regression gate links to the page that describes each check.
- **The pages say what the code does in more places**: when `"auto"` takes `"varpro"`, that `"global"` can find a peak outside the range it searches and applies ties
  during the search, that a parameter with two ties raises a `ValidationError`, which warning comes with start heights that are far too low, and that the regression gate
  checks the reported error bars.
- **The tests of a moved release tag pass where git signs every tag.** They turn the signing off for themselves.
- **`FitResult.explain()` no longer judges a fit without `sigma` by its reduced χ².** Without `sigma` that number is a variance in the unit of `y` squared, so the
  same good fit was called "overfitting" or "a poor fit", depending on the unit. The sentence now says that there is no verdict, also for a stored result of an
  earlier version, whose reduced χ² was unweighted even with `sigma`. With `sigma` nothing changes, and no number changes. The report of the benchmark no longer
  calls a reduced χ² near 1 the target and draws no line there, because it does not divide by the noise.
- **The regression gate of the benchmark stops when the run's own statistics fail.** The run's checks of the standard errors and of the speed-up over the
  cases were evaluated and then dropped: a run that failed one of them printed "passed" and ended with exit code 0. They now appear in the text and in
  `--json` and fail the gate. A check without evidence is named as not checked. A solver that gives hardly any standard error fails. Evidence that cannot be read, or that contradicts itself, ends with exit code 2; it was
  taken for missing without a word.
- **The audit of a benchmark run counts a test only if it ran on the commit of that run and after its end.** Five of its checks rest on tests of the repository. They read
  pytest's list of failed tests: an old list without the test counted as passed even when the test had never run, and after a run without any failure there was no list,
  so nothing counted. The test session now leaves a record of its own, and `python -m oracles.cli audit` audits the newest run again after the tests. On GitLab the
  benchmark job does both, and a failing audit test fails it. A run now records when it ended and whether files differed from its commit; a run on changed files gets no credit. Without the benchmark package a test session runs as before and leaves no record.
- **The benchmark report no longer says "pass" beside a failed check.** Its header shows the worst state, names each failed check with its number and says to which
  rung the run is verified.
- **The descriptions of the worktree sweep say what it does**: it removes merged worktrees without open work and names a worktree whose folder is missing. It
  no longer forgets one.
- **The developer guide gives the right numbers**: 12 crates, and 27 checked pairs of a Rust and a Python structure.
- **The hook that guards the certified NIST data refuses an edit where the data is**, in `python/oracles/nist_strd/`. It watched a folder that no
  longer exists. The copy for the Rust tests is guarded too. A test tries every file of the data.
- **The sweep at the start of an agent session no longer removes a worktree with unsaved files in it.** It removed each worktree whose branch
  is in `main` with force, also a new one without a commit. Both stay now and are named in one line, and so does one with files hidden
  from git or with another worktree inside. Ignored files do not count.
  A worktree whose disk is away is no longer forgotten.
- **The comparison of a package with its commit no longer takes machine code for a path.** The bytes of a call in the Linux wheel read as `/U\`, and
  `scripts/dist_compare.py` refused the wheel as if it held the path of a home folder. For `/u/`, its shortest pattern, four more characters of a path have to follow now.
- **The check of the packages before an upload uses the versions of `twine` and `packaging` that the upload itself uses.** It took the newest
  ones, which can accept metadata that the upload then refuses, after the tag is set. A test ties both to the pinned upload action.
  Warnings of `twine` stop the build as well.
- **A commit whose committer address contains a second line or a hash is not taken for a sync of the mirror.** Three scripts read the address
  and the trailer from one text; they are separated by a character now that no address can hold.
- **`GlobalFitGraph` refuses more than 1,048,576 copies of its local nodes** in `to_fit_graph` and `fit`, with a `SpecError` of kind
  `invalid_option` that names the largest `n_slices`. A short request with a large `n_slices` used up all memory and ended the process. No
  joint fit of that size would end in a useful time.
- **The translation of a graph to lmfit refuses what it cannot read with a `TranslationError`:** an expression with more than
  2000 tokens or 100 open parentheses and signs, as the engine does; one with too many terms for lmfit, and a graph of more than about a thousand
  nodes; JSON nested too deeply; and an integer too large for a float. Most of these ended in a `RecursionError`, an
  `OverflowError` or a plain `ValueError`. Some expressions beyond these limits were translated before; the engine and `FitGraph` refuse them. The
  value `true` for `scale` is refused as well, as by the engine.
- **`scripts/third_party_notices.py` treats the sources of the crates as untrusted.** A file that is a link to a place outside its crate is
  refused; its content could get into `THIRD_PARTY_NOTICES`. What a crate says is printed without control characters and without the signs that a
  CI runner takes for a command. A comment line with thousands of blanks no longer takes seconds to minutes.
- **The baselines from sliding windows name pybaselines** (BSD-3-Clause, Donald Erb) for the two conventions that they take from it, as the smooth
  baselines did already.
- **`evaluate` no longer adds the nodes of different datasets.** For a graph with a `dataset_index`, such as that of a joint fit, it returned the sum
  over the nodes of all datasets, which is the curve of none. Without `dataset` such a graph now raises a `SpecError` of kind
  `invalid_option`. For any other graph every value is the same to the last bit.
- **More messages of the engine name what to change:** the largest index that a `dataset_index` can have (it said `0..2` for two datasets), the form of a
  reference in a tie (`node.param`), and the node and the model that `varpro` cannot take, with solvers that can.
- **A misspelt name in `shared_local_params` is refused** when the `GlobalFitGraph` is built: a name that no local node has, a key that is no local
  node, and a name in its list that this node does not have. Such a name was ignored, and the parameter was not shared. A name of a flat list
  that only some local nodes have stays allowed.
- **`FitOptions` equal themselves after a round trip through JSON.** Options with a newer field, such as `budget`, are written with a higher
  `schema_version` than they hold and did not equal the ones read back. The JSON is as before.
- **Error messages name the cause and what to change:** `fit(graph, x, y)` in place of `MeasurementData(x=..., y=...)`, now a `SpecError` of kind
  `invalid_option`; a tie on a parameter without a start value; a baseline method given by its name, now a `SpecError` and no
  `AttributeError`; a node id used twice; the index of a value that is not finite; the shape of an `x` that is no list, also when it is NaN; the name of a wrong value given to `evaluate`. `FitResult.explain`
  says what to try after `max_iterations` and `numerical_error`; the keys in `message` are as before.
- **A forked process can use the engine.** After a fit or an evaluation, a child made by `os.fork` or by `multiprocessing`
  with `fork` waited for ever in its first call, because it had the thread pool of its parent without the threads. The same
  could happen when another thread of the parent was in a call at the moment of the fork. The child now starts with thread
  pools and caches of its own. When other threads fit while the process forks, make one fit before starting them.
- **Forked processes draw different seeds.** Children forked from the same process drew the same seed for a `global` fit without one, so their
  random searches were copies of each other. With a `seed` nothing changes.
- **Two memory tests no longer depend on the processor cache.** The matrix library gives every thread a buffer of twice the
  last cache, which the tests of the fits in chunks and in blocks took for a part of the Jacobian. Their limits are unchanged.
- **`poe contract_regen` runs where `sh` is not bash.** It uses `pipefail`, which dash refuses.
- **Linux development wheels no longer crash in every fit.** A defect of the Rust compiler 1.98.0, repaired in 1.98.1, could make a wheel
  end the Python process in `fit`, `evaluate` and `describe`. `scripts/dev_wheel_build.sh` now builds with Rust 1.100.1. Do not build the package
  from source with Rust 1.98.0.
- **The wheel jobs of this repository run a wheel before they upload it.** The checks only imported a wheel and read the commit in it, which a wheel that
  crashes in every fit passes too. They now also run an evaluation, a description and three fits, on Linux, Windows and macOS
  (there on arm64 only).
- **A mask with bytes other than 0 and 1.** NumPy lets a `bool` array hold any byte, as after `uint8_array.view(bool)`. The
  array entry points read such a byte as a Rust `bool`, which is undefined; it now means `True`, as in NumPy.
- **An extreme number names its cause.** A `ridge` above 1e300 is refused; it ended in an unrelated error before.
- **The test of a changed data file works on a copy.** It changed the tracked file for a moment, and a test of the
  checksums that ran at the same time could fail.
- **A result with a value that is not finite can be read again.** The Rust types refused the `null` that the engine writes
  into `best_fit`, `residuals`, `init_fit` and `components` where the model is not defined; they read it as NaN now, as
  `FitResult` did already. In `gradient_norm_history` both refused it, so a fit that failed on a gradient
  beyond the range of a float raised a validation error; it returns the failed result now.
- **`irls` returns the failed result where the model is not defined at a point it uses.** With more than 20 points it could raise
  an `InternalError` instead, depending on the order of the points. It now ends with `success=False` and
  `numerical_error`, as `lm` does.
- **`varpro` no longer reports a failure at a minimum it has reached.** With a bound, a budget, a tie, nodes of single
  datasets or a ridge, a few fits in a hundred ended with `success=False` and `no_improvement_possible`, although the end
  point was stationary by the test in the result: rounding hid the last decrease. The verdict now follows the same rule as
  for `lm` and `trf`, and the message is `converged_at_floor` where the cost can fall by rounding only. No value and no
  standard error changes.
- **A fit that missed the only peak in the data no longer reports success because $r^2$ rounds to 0.** For data around 0, or with a
  free constant beside the peak, a height that has fallen to 0 leaves $r^2$ at 0 up to rounding. The fit was refused where
  that rounding fell below 0 and accepted where it did not, which was the usual case for `varpro`. It is now `success=False` with
  the message `degenerate_fit (...)` on either side of 0, up to $r^2 = 10^{-6}$. `irls` no longer starts its
  next pass from such a fit but from the start of the request, and then often finds the peak. A height of 0 stays a success where only heights and other linear
  parameters move, now also with a shape that is tied to held parameters, and `nnls` accepts such a shape. So it does
  the width of a kernel in `operators` that is tied to a held value, and it refuses an answer in which that width lies
  outside its own bounds.
- **A fit that explains nothing is refused as well when its peak is flat at every sample.** The width can run to zero
  between two samples, or the position can leave the data, while the height looks right. Such a fit reported
  `success=True` at $r^2 = 0$ with a warning, also from starts several samples wide. It is now `success=False` with the
  message `degenerate_fit (..., peak adds nothing at the samples)`, for a free or a held height. No fitted value changes.
- **A right fit of constant data is no longer refused for the rounding of $r^2$.** A curve that agrees with the data to
  rounding is not called degenerate any more.
- **`Parameter.scale` no longer changes how close to a bound a fit believes it is.** With a scale other than 1 and two
  finite bounds, the distance to the bound was taken in the wrong unit. `trf` and `auto` then took about three times as many
  steps, and these two, `lm`, `geodesic`, `dogleg`, `newton-cg` and `irls` could stop at the start with
  `success=False`. Such a fit now takes the path of the same fit without a scale. Fits without a scale, or without two finite
  bounds on the scaled parameter, give the same numbers as before.
- **The page of the models says how to start a free `sigma` of `irf_exp` and `kinetic_species`.** It needs a start and a
  minimum above 0: at exactly 0 it does not move, and the fit can report success with a wrong lifetime. A test now holds
  the derivatives of a broadened decay to its closed form where time zero lies on a data point.
- **The documentation of `doniach_sunjic` named the wrong side of its tail.** The heavier tail lies at low `x`; a
  test now pins that. No number changes.
- **`dataset_sizes` whose sum overflows is refused.** The array entry points of `_core` added the sizes without a
  check, so sizes that wrap around to the number of points reached an allocation and raised `InternalError` (a panic).
  They now raise `SpecError` with `kind == "shape_mismatch"`.
- **A peak of fixed position and width on data without a peak no longer fails by rounding.** For data around zero its
  best amplitude is 0 and $r^2$ is 0. It came out a little below 0, -2e-16 to -4e-14, and the fit then ended with
  `success=False` and `degenerate_fit`, depending on the platform and the number of points. Where the
  model is linear in every free and tied parameter and no noise level is estimated per dataset, the guard now asks for
  an $r^2$ below -1e-6, the accuracy to which an end point counts as stationary. In every other fit the guard is
  unchanged: a collapsed peak with any $r^2$ below 0 is refused, since the fit may have missed a peak. A robust fit
  (`irls`) that is accepted now can also end at slightly other values.
- **A fit that starts where the model reacts to nothing is no longer a success.** A peak that starts far outside
  the data has no gradient, so every solver stopped at once on its convergence test or because no step helped, and
  reported `success=True` with the start values. Such a fit now ends with `termination="not_converged"`,
  `success=False` and a message that starts with `flat_region`, without standard errors and covariance. The rule
  applies when no free parameter, changed by its own size, moves the residuals by more than their rounding error; it
  does not depend on units. For a parameter held at a bound, whose own size can be tiny, it takes at least the size of
  the data. A start that is the optimum, a fit without any residual and a fit in which only some
  parameters are blind keep their verdict. Parameter values and statistics do not change. A start just inside that limit
  is not caught: with noise-free data up to 4, a peak of width 0.9 that starts at 10.6 to 11.8 can still come back
  unchanged with `success=True` and a negative r². If every free parameter starts on a bound, this can happen
  further out, seen up to a centre of 17.5.
- **The Rust overview page and `ARCHITECTURE.md` name 12 crates everywhere,** and the commands of the page leave out the optional ODE crate.
- **The array functions no longer end the process on empty data with an absurd `n_dims`.** `fit_arrays`,
  `fit_arrays_numpy`, `fit_arrays_batch` and `fit_multistart_arrays` reserved memory for every coordinate even without
  a point. Results do not change.
- **Data that do not fit the model are refused before the fit.** Points with another number of coordinates than the
  models read, such as 2-D data with a `gaussian` or 1-D data with a `gaussian2d`, now raise `SpecError`,
  `kind="dimensionality_mismatch"`, with the dataset, the node and both numbers. This holds for every solver and
  every fit function; `fit_batch` and `fit_multistart` raise once for the whole call. Before, most solvers returned
  a result with `numerical_error`, `irls` raised an `InternalError`, `global` an `EngineError`, and `varpro`, also
  when `auto` chose it, fitted a 1-D model to the first coordinate alone. A graph that mixes models of different dimensions gets
  this error from `global` and `varpro` as well, and from `fit_batch` and `fit_multistart` once for the whole call.
- **`evaluate` and `evaluate_components` refuse a model of several coordinates.** They take 1-D data only. For a
  `gaussian2d` they read neighbouring `x` values as one point and returned half as many values as points. They now
  raise `SpecError`, `kind="dimensionality_mismatch"`.
- **`_core.fit` refuses `x` and `y` of different lengths.** It raises `SpecError`, `kind="shape_mismatch"`, with the
  dataset and both lengths. Before, `lm` and `trf` returned a result with `numerical_error`, `irls` raised an
  `InternalError`, and `varpro` ignored surplus `y` values and could report success. `x` holds one row per point:
  1-D data given as a single row, `[[x0, x1, ...]]`, are one point and are refused too, although most solvers fitted
  them as intended. `MeasurementData` always refused unequal lengths and writes the right form, so `fit` and
  `fit_fast` are not affected.
- **A misspelled `irls` is an unknown solver.** Every name that began with `irls` was accepted: `irlsfoo` ran Huber
  weights and `irlsfoo:cauchy` Cauchy weights. Only `irls`, `irls:huber`, `irls:bisquare` (or `irls:biweight`) and
  `irls:cauchy` are accepted now; anything else raises `SpecError`, `kind="unrecognised_solver"`, or
  `kind="invalid_option"` for an unknown weight function after `irls:`. `fit_batch` and `fit_multistart` report
  either as the error of every row, as before.
- **`fit_batch` checks the graph inside the panic guard.** A panic in that check would have reached Python as a
  `PanicException`, which `except Exception` does not catch.
- **The publish filter reads file names as they are.** `scripts/publish_sync.py`, `scripts/publish_remove_excluded.py`
  and `scripts/fast_lane_gate.py` listed paths without `-z`, so git printed a name with a non-ASCII character, a quote
  or a tab quoted and escaped, and a private file of that name would have stayed in the published tree. No such file was
  tracked. Both publishing scripts now also read the result again and refuse when a private path is left in it. A
  private file with a name such as `*.md` no longer removes published files with it, and the fast lane notices a
  published file that is moved to a private folder.
- **The contributor guides describe only what a public reader can use.** `CLAUDE.md` and two skills say that working
  artifacts are kept outside the repository, without naming the places.
- **The benchmark golden names its source file relative to the repository.** `gen_tolerance_default_golden.py` wrote the
  absolute path of the recording machine into the fixture. The recorded numbers are unchanged.
- **A tie whose value is not finite is refused like one that divides by zero.** Examples are `a.sigma / 1e-320`, which
  is infinite, and `1e308 * 1e308 * 0`, which is not a number. Every fit, `evaluate` and `evaluate_components` now raise
  `SpecError`, `kind="tie_evaluation_failed"`, with the tie and the cause, e.g. `the tie of 'b.sigma' cannot be
  evaluated: its value is infinite at the initial values`. `fit_batch` reports it per item and `fit_multistart` per
  start. Before, the engine returned `null` for the tied value, at times with `success = true`, so `fit` raised a
  pydantic `ValidationError`; `global` raised that or an `EngineError`, and `evaluate` returned a curve.
  Only the value of the whole expression counts: zero and very small numbers are allowed, and `1 / (1e308 * 1e308)` is
  still 0. During a fit, a step to a point where a tie is not finite is rejected, so a returned tied value is always
  finite. A tie without a division that overflows at every trial near the accepted point can end a fit with
  `no_improvement_possible` or with `tie_evaluation_failed`; the message names the tie in both. Fits whose ties are finite at every point tried are unchanged by this bit for bit, apart from values next to the
  largest number, which the next entry describes. In Rust, `TiedPlan::apply` fails for such a value, and
  the tie has no entry in `TiedPlan::gradients`.
- **Solvers that use `Parameter.scale` return finite parameter values only.** Such a solver starts at
  `value / scale * scale`, which can differ from `value` in the last digit.
  - If this start is infinite, as for 1e200 with scale 1e-200, the fit raises `SpecError`, `kind="invalid_scale"`.
    Before, the fit usually failed, and a value could be `null`. `global` does not start from the given value: it raises
    this error only if it finds no finite start of its own, and an `EngineError` if its search finds no usable point at
    all. With bounds near the largest number its search can reach an infinite value, which raises
    `kind="non_finite_value"`.
  - If a tie fails only at this start, the fit raises the `tie_evaluation_failed` error above. Before, the result could
    hold `null`. Going back to an accepted point can no longer make a tie fail or a value infinite.
  - If a later pass of `irls` cannot start for this reason, the values of the pass before it are returned with
    `success = false` and a `tie_evaluation_failed` message, or `invalid_scale` for an infinite start. With `noise_scale="per_dataset"` the pass is repeated from
    the given start; if that fails too, or no evaluations are left, the last result is returned as not settled and its
    message names the tie.
  - If `global` cannot start from any point its search found, the error says `at the values the global search ended
    with` instead of `at the initial values`.
  - If a narrow line is fitted again from a larger width and that fit cannot start, the first fit is kept.
  - `lm-legacy` rejects a step to an infinite free value, which a large scale allows, and a numerical error after a
    step with a failing tie now leaves the last accepted values instead of that step.
  - A start on a bound close to the largest number, such as 1.79e308 with scale 3, stays on the bound. Before, the
    result could hold `null` for it. This also holds where there is no bound on the other side: with a tie, or after a
    rejected step, the value was moved to the largest number.
  - Apart from ties that fail, the path of a fit changes only where a value, or its mirror image behind a bound,
    exceeds the largest number. An `lm-legacy` fit with scale 1e308 can therefore end elsewhere than before.
- **Tests with recorded numbers also run on macOS.** They compared bit patterns recorded on Linux on x86-64, which
  other platforms do not repeat, since their exponential function rounds differently. They stay exact there. Elsewhere
  they compare the steps, the fitted parameters and the cost to limits that follow from rounding, and the reason for
  stopping and the counters exactly; one robust fit may take 3 to 8 evaluations, because rounding decides about its
  last trial steps. New tests check on every platform, bit for bit, that bounds which never become active change nothing.
  One recorded fit of four peaks ends with a width near 0, where rounding decides how many trial steps are
  refused. Off Linux on x86-64 its test accepts 12 to 22 evaluations; the end point is compared as before.
- **`dogleg` and `newton-cg` no longer run for ever from a huge start.** With a start whose residuals are about 1e154,
  the square of the gradient overflows and the first trust radius was infinite. Where no step could be computed
  there, the solver shrank the infinite radius without end and the call did not return. Such a fit now ends with the message
  `numerical_error` and `success=False`, and the number of attempts without an accepted step is limited. A
  fit that starts from a finite radius gives the same numbers as before.
- **Fits with tied parameters use exact derivatives.** Any graph with a tie (`expr_edges`, `Parameter.expr`,
  `shared_local_params` of `GlobalFitGraph`) used to take a forward difference of the whole model, with a step taken
  from the value of each parameter. At position 7100 its position columns were off by up to 0.008 % at width 1 and
  0.8 % at width 0.01. The Jacobian now uses the kernels' derivatives and the exact chain rule through every tie,
  chains of ties and ties across datasets included, and agrees with the closed form to 1e-9,
  with any `Parameter.scale`.
  What moves, over 1800 random tied fits at positions 0, 700 and 7100 with widths 1, 0.1 and 0.01 (largest change
  with `lm`; `trf`, `geodesic`, `dogleg`, `newton-cg` and `irls` are alike):

  | position, width | values, in standard errors | standard errors, relative |
  |---|---|---|
  | 0, 1 | 4e-7 | 1e-7 |
  | 700, 0.1 | 2e-4 | 2e-4 |
  | 7100, 1 | 2e-4 | 2e-4 |
  | 7100, 0.01 | 2e-2 | 1e-2 |

  No fit that succeeded fails now. Seven more succeed with these six solvers, all at 7100 with width 0.01. A fit takes
  about 20 % less time, a global fit of six datasets about half the time, and far from 0 it needs about half the
  model evaluations. The cost of these derivatives grows with the total length of the tie expressions, not with its
  square, and the memory of the Jacobian does not grow with the number of points times the number of ties.
  In the one tied case of the default-mode benchmark
  parameters moved by up to 1.3e-10 relative, standard errors by up to 3.4e-9. `lm-legacy` used to leave the ties out of its Jacobian: 69 of the 1800 fits succeeded, now
  all do, within 2e-4 standard errors of `lm`.
  The uncertainties of tied fits now follow the rules of untied ones. Nearly collinear peaks with a tied width keep
  their (large) standard errors where `parameter_unidentified` was reported before, and the warning names fewer
  parameters that the data do determine. `condition_number` of a tied fit with unequal `sigma` is now that of the
  unweighted Jacobian, as documented and as for untied fits. A tie without a derivative at the accepted point (no
  value one step away on either side, or an overflowing derivative) still ends the fit with `numerical_error` and
  `tie_evaluation_failed`, and `lm-legacy` now reports it the same way.
  Fits without ties are unchanged bit for bit. `FitOptions(jacobian="finite_difference")` is unchanged, with the
  error above.

- **Exact derivatives for every kernel.** Eleven kernels computed their derivatives with a finite difference:
  `moffat`, `students_t`, `pearson7`, `split_gaussian`, `split_pearson7`, `log_normal`, `breit_wigner`,
  `asym_ir`, `harmonic_ir`, `tauc` and `kww`. Its step came from the value of the parameter, so it
  was too large for a narrow peak far from 0 and collapsed for a parameter at 0. The position
  derivative of a Moffat was off by up to 0.8 % of its maximum at position 7100 with width 0.01, and by 1.4 % at
  position 0 with width 1. These kernels now use closed forms, checked against 50-digit derivatives to 1e-12.
  Results of fits with them move: in the 16 benchmark cases concerned, parameters by at most
  1.2e-7 of their standard error and standard errors by at most 4.4e-8 relative with `lm`, `trf` and `auto`; with the other solvers by at most 4.4e-7
  and 3.8e-7. Moffat, Student-t
  and Pearson VII peaks of width 0.01 at position 7100 move by at most 0.0035 standard errors and
  their standard errors by at most 0.4 %. No fit of either set gained or lost its success.
  `parameter_unidentified` now holds these kernels to the tighter limits of an exact Jacobian.
  All other kernels keep their derivatives bit for bit, except that `solver="varpro"` now uses the
  same rounding as the other solvers for `lorentzian`, `voigt` and `pseudo_voigt` (below 4e-15 relative;
  in 60 test fits the parameters move by at most 6.2e-7 standard errors).
  From poor starts the path to the minimum can change: of 1980 such fits with the eleven kernels, 6 now
  succeed that did not, none is lost, and one `tauc` fit with `geodesic` ends at a 1 % higher chi-square.
- **`check_jvp` takes its step from the width of the curve.** Every kernel states one length per
  parameter over which its curve changes. The old step, taken from the parameter values, made the check
  reject a correct Moffat at position 7100 with width 0.01. The check now passes there and rejects a position derivative that
  is off by 0.1 %. The random directions are scaled with the lengths, the report has a new field
  `feature_scales` with them, and the default `atol` is `1e-10` instead of `1e-12` times the largest value,
  which is the rounding of the reference.
- **`kernel_jacobian` accepts 44 of the 54 kernels** instead of 10. Refused are `gaussian2d`, `gaussian2d_corr`,
  `gaussian_nd` and `poly2d`, whose points have several coordinates, `reference`, `chebyshev`, `bspline`, `kinetic_species`
  and `kinetic_ode`, whose form a node of a graph states, and `exp_gaussian`, whose derivative misses the bound of 1e-12
  for a narrow peak far from 0 (2.4e-11 at position 7100 with width 0.01). The error for a refused kernel names
  the reason instead of listing the accepted ones.
- **Rust: `Model::jacobian_into` and `Model::feature_scales` are required.** Neither has a default, and no
  kernel overrides `Model::jacobian`. `Model::analytic_jacobian` is gone, since every kernel is exact.
  `spectrafit_models::finite_difference` serves a kernel without a formula.
- **A graph error keeps its type with `solver="varpro"` and `"auto"`.** A missing parameter used to arrive as
  kind `eval`, without node and parameter, when the graph was solved by variable projection. It is now
  `missing_parameter` and names both, as with every other solver.
- **`solver="geodesic"` stays inside its evaluation budget.** A fit may use at most
  `max_iterations * (n_free + 1)` residual evaluations. The extra evaluation that geodesic acceleration
  makes before a step did not check this limit, so a fit that ran out of budget could use more, for
  example 3 of 2 or 13 of 12 (`FitResult.n_func_evals`). When only one evaluation is left, the fit now takes
  a plain Levenberg-Marquardt step with it. Only `geodesic` fits that reach the end of their budget
  change: they use at most the budget and can end at different values, better or worse, and a fit that
  converged only thanks to the extra evaluation can now report `budget_exhausted`. A fit that ends below its
  budget is bit-identical. In Rust,
  `spectrafit_levenberg_marquardt::minimize` with `max_nfev = 1` now stops after the start for every strategy,
  where it used to try one step; no Python fit changes by this.
- **`success=True` from the `irls` solvers now means a stationary point of the robust problem.** Robust
  fits that used to report success may now report failure. The reweighting loop stopped after 20 passes
  (now 100, see the next entry) whether or not the weights had settled, and it kept the success of the last pass, which had been
  checked with the weights that pass was solved with. The check now uses the weights recomputed from the
  returned residuals, with the same tolerance (1e-6) and the same rules as for every other solver. If the
  loop stops at its cap before the weights settle, the end point of the pass before the last must pass
  too, or one more pass from the returned point must end stationary as well. So a fit that only just
  reached the tolerance passes, and a loop that alternates between a stationary and a non-stationary end
  point is refused, whichever it stops on. The extra pass decides the verdict only: parameters,
  standard errors and counters stay those of the last pass. It does not prove that further passes
  would leave the parameters in place.
  `stationarity` reports this measurement; if either of the two end points is refused, it reports the
  refused one with the larger measure, unless the extra pass accepted the fit. `termination` and `message` still describe the last pass, so a
  refused fit can read `converged_ftol`. A last pass that ran out of its evaluation
  budget, or that is not stationary at the weights it was solved with (rare), is still refused, as
  before; `stationarity.stationary` can read `True` then.
  Fitted values, standard errors and covariance do not change,
  but a refused fit gets no standard errors for its derived quantities (`fit_failed`),
  and is not restarted by the check for under-resolved peaks, which runs on successes only. On 504 fits
  of a measured spectrum with `irls`, `irls:bisquare` and `irls:cauchy`, 497 reported success before, 173
  of them at points that were not stationary; now 324 do, none of them at such a point. Huber fits of
  low-count spectra, where most channels are 0, are refused often: the robust scale vanishes there, the
  weights become tiny, and the loop stops while the parameters are still moving. The movement left is
  mostly small: with more passes, the parameters of such simulated fits that were refused moved by 0.07
  standard deviations in the median, and by more than 0.5 in 6.6 % of them. Well-started fits are hardly
  affected: all 360 fits of 120 simulated spectra (one to three peaks, with Gaussian noise, outliers or
  counting noise) still succeed, and so do five of six fits of the measured spectrum from its default
  start.
- **`irls` fits may reweight up to 100 times instead of 20.** The loop still stops as soon as the weights
  settle, so fits that settled within 20 passes return the same values. On the 504 fits above, 493 are now
  stationary successes instead of 324, none is lost and none is non-stationary, for about twice the work
  in total. The values move in 334 of the 504 fits, exactly those that had not settled after 20 passes:
  the loop now carries on from where it used to stop. Typically the move is small: the parameter that
  moves most in a fit moves by 0.3 % in the median. No fit that was a success before moves by more than 2
  standard errors: the 154 of them that move do so by at most 1.9 %, and by 0.02 standard errors in the
  median (two by more than 1, at most 1.9). The other 180 were refused before. In 65 of these some
  parameter ends outside its old error, by more than 2 of the standard errors reported then; 60 of the 65
  now converge and 5 are still refused. Such a fit reaches another arrangement of overlapping peaks, which
  a standard error does not describe. In 33 of the 180 a parameter moves by more than 25 %, in 5 of them
  from 0 to a finite peak height; the robust loss is lower at the new end point in all 33, and 30 of them
  now converge. All 360 well-started simulated fits succeed as before, in the same time; two change, by at
  most 2e-5 relative. Standard errors of low-count fits that are far too small get rarer: 10 of 27 000
  simulated low-count fits, all Huber, instead of 111 (110 Huber, one Cauchy). The evaluation budget of
  `max_iterations` still applies to each pass, so a fit that never settles can cost up to five times as
  much as before.
- **A fit that runs out of evaluations at a stationary point keeps the standard errors of its derived
  quantities.** Height, area and FWHM used to lose them with reason `fit_failed`, although the parameters
  kept theirs. The fit still reports `success=False` with `termination="budget_exhausted"`, so code that
  reads a derived `stderr` as a sign of success has to check `success`. The release needs a stationary end
  point that the off-domain, degenerate-fit, finiteness and resolution checks accept. `irls` fits are
  excluded, because their weights may still be moving, and so is a result of the restart that widens an
  under-resolved peak. Other reasons, such as `no_covariance`, `at_bound` or `near_fold`, apply as for a
  converged fit.
  `crates/spectrafit-solver/tests/derived_budget_stop.rs` and
  `tests/regression/test_derived_stderr_at_budget_stop.py` pin both sides of the rule.
- **A fit that converges with a parameter held on a bound now stops as converged.** The first-order
  (`gtol`) test of the Levenberg-Marquardt driver counted the gradient of a parameter held on a one-sided
  bound, which points out of the box and stays large at a constrained optimum, so the test could not
  fire there; when the step that reached the optimum was too large for the `ftol` test, every later trial
  was rejected and the driver ended in `NoImprovement`. This gap existed before the bound rule below. The
  test now uses the projected gradient: a parameter on a bound with its gradient pointing out of the box
  is left out, one whose gradient points into the box still counts. The global solver's check whether
  the search box holds a parameter on its edge now uses the driver's relative at-bound tolerance instead
  of exact equality; the reported value is not moved.
- **A weak bounded component no longer falls into its bound on the first step.** With a weak shoulder
  (height 3) beside a strong peak (height 100), the first Levenberg-Marquardt step could drive the
  shoulder height below 0; the projection put it exactly on 0 and `lm`, `trf`, `auto` and `geodesic`
  ended in a false minimum reported as a success. A step that would carry a parameter past a finite
  bound now covers only 35 % of its distance to that bound; a step that stays inside the box is taken
  as it is. A parameter cut back on 5 consecutive steps takes one full step, and a step that would end
  within a rounding distance of the bound (relative to how far that parameter has been from it) ends
  exactly on it. A step that was cut back does not count for the `ftol` and `xtol` stopping tests, so a
  small parameter beside a large one is no longer stopped short of its bound. A cut only shortens a step
  that the plain projection onto the box would also have made acceptable: before a cut step is tried, the
  projected step is evaluated, and if the projection would be rejected the step is rejected and the
  damping raised, as before. Each cut step costs one more function evaluation,
  counted against the evaluation budget: neither evaluation starts once the budget is spent. A model
  that cannot be evaluated at the projected point ends the fit with `numerical_error`, as it does
  without the rule; residuals that are not finite there reject the step, also as without the rule,
  and a step it rejects is still tested for the `converged_at_floor` stop. A parameter already on the
  bound its step leaves the box through is not cut, nor is a cut step that would end exactly on the
  bound: such a step is the projected step, taken without the extra evaluation, and it counts for the
  `ftol` and `xtol` tests. A cut step whose model reduction is not positive
  is not evaluated, so a fit that runs out of its evaluation budget can now end on an accepted step
  where it used to end on a trial rejected at an expression tie; its `max_iterations` message then
  names no tie. The test of a budget stop that names the tie therefore uses a fit whose every trial
  is rejected at the tie (`a.sigma * k.c / k.c` with `k.c` pulled onto its bound at 0), which ends the
  same with and without the rule.
  On the bounded models of the EELS stationarity check, 56 fresh starts under the three IRLS
  solvers, the share of fits that report success at a non-stationary point is 111 of 336 (0.33),
  against 153 of 336 (0.46) before the rule. Both figures predate the stricter `irls` success above;
  with it they are 0 and 1 of 336. A test of the solver crate (`irls_boundary_rule_tests.rs`)
  fits 28 of those starts twice, with the rule on and off and 20 reweighting passes each, and requires the
  success rate with the rule to lie at least 0.05 above the rate without it (114 against 87 of 168).
  The coverage runs skip this test, because it is over four times as slow there.
  The NIST StRD fixture of the solver's regression test now carries NIST's certified standard errors,
  and `tests/nist_strd_record.rs` records the certified figures of every cell, for the value and for
  the standard errors (projected onto NIST's parameters), over repeated runs. A manual CI job,
  `nist:record`, runs it on a checkout of a given develop commit. The projection of the standard errors onto
  NIST's parameters is tested against standard errors computed directly in NIST's parameters, and
  the two cells whose develop figures lie just above the 6-figure gate are named in the test, so a
  failure there reads as a cell that crossed the gate. The regression test's floors are now per platform
  (linux-x86_64, macos-arm64), from develop's figures recorded on each: develop's figures minus the
  measured run-to-run spread (at least 0.1, at most 0.5), never below 6 figures for the value or 4
  for the standard error where develop reaches them. A platform without a recorded column fails in
  CI and falls back to develop minus 3 figures locally, with a warning.
  The stationarity check of `success=True` lists three fewer IRLS starts as expected failures: two
  now end at stationary points, and one no longer reports success. The gallery page on failed fits
  starts its reported case from
  `amplitude=0.02, center=3.5, sigma=0.1`: from the old start the first step projected the width onto
  its bound with the peak outside the data, a model of exactly 0 that the cut now steps past. The
  page now says that this outcome depends on the start, because the collapsing peak lands on a single
  noise sample whose height sets the ratio to max |y|.
  On the 22 NIST StRD problems from both starts under `lm`, `trf`, `auto`, `geodesic` and `lm-legacy`
  (220 fits), every fit ends at the same parameters as before the rule, MGH17 from its first start
  included, and with the same termination; the number of function evaluations differs in one fit
  (Eckerle4, first start, `geodesic`: 57 → 56). `crates/spectrafit-solver/tests/nist_strd_regression.rs`
  pins the certified figures of every fit per platform, as described above. Without a finite bound every iterate is
  unchanged. This is a fix for bounded problems only: a weak component without bounds
  can still leave its basin. `tests/weak_shoulder_basin.rs` checks the 28 recorded noisy replicates
  under `lm`, `trf`, `auto` and `geodesic`, and (`--ignored`) 200 fresh replicates from new seeds
  (written by `scripts/generate_weak_shoulder_fresh.py`), each also from a ten times larger start
  height, under the same four solvers. A fit leaves the basin when its chi2 exceeds that of the true
  curve by more than 1, its shoulder height ends on 0, or its shoulder centre ends more than two true
  widths from the true centre. 112/112 and 1600/1600 fits stay in the basin, against 91/112 and
  1596/1600 before. A third set of 200 replicates (seed 20261212, command in the test's
  documentation) has no exit under any solver, against 1 before. The median number of function
  evaluations over the weak-shoulder fits (the recorded, fresh and third replicate sets, from both start
  heights, under the four solvers: 3424 fits) stays at 8; the mean rises from 9.28 to 9.38, and 23 of
  the 3424 fits take more than 1.5 times as many evaluations (at most 6.1 times).
  Known limitation: with the shoulder height started at 0.1 or 0.01 times its recorded start,
  next to its bound, the same 200 fresh replicates still leave the basin, though less often than
  before: 100 → 58 and 174 → 159 exits for `lm`, `trf` and `auto`, 126 → 82 and 173 → 160 for
  `geodesic`; the height ends on 0 in 34 → 7 and 45 → 22 fits (`geodesic` 45 → 7 and 45 → 19). An
  ignored test pins these counts.
  Accepted cost exceptions: where a parameter starts far from an optimum on its bound, the fit used to
  land on the bound with a single projected step and now takes the 5 cut steps and the release first,
  each cut step with the extra evaluation of the projected step.
  With `r = (x0 - b0, x1 - b1)` and `x0 >= 0`:
  - bounds `b = (-1e-3, 1e6)`, start `(1e-3, 1e6)`: `lm` 2 → 12, `trf` 2 → 12, `geodesic` 3 → 18
    function evaluations;
  - `b = (-1e-3, 1e6)`, start `(10, 0)`: `geodesic` 7 → 20 (`lm` and `trf` 5 → 13); here the old fit
    stopped short (`x1 = 999999.9999999986`, cost 5.0000000000098e-7) and the new one reaches the
    bound and `x1 = 1e6` (cost 5e-7);
  - `b = (-5, 3)`, start `(400, -4)`: `geodesic` 5 → 18 (`lm` and `trf` 4 → 12); here too the old fit
    stopped short (`x1 = 2.9999999997411146`) and the new one reaches `x1 = 3`.
  Every one of these fits ends exactly on the bound; a test pins the counts exactly.
- **A bounded fit that stalls at the rounding floor now stops as converged, with its own termination
  kind.** When a parameter sits on a finite bound and the step that put it there solved the rest of
  the problem to the rounding of the cost, every later trial was rejected and the Levenberg-Marquardt
  driver ended in `no_improvement_possible`. A rejected trial whose predicted decrease is below the
  rounding of the cost now ends such a fit as `converged_at_floor` (termination kind
  `converged_at_floor`, a success), provided the first-order measure (the projected gradient's scaled
  cosine) is within 10 times `gtol`, capped at 1e-2 unless `gtol` itself is larger, so a loose
  tolerance cannot make a stall at a wrong model count as converged. This early stop applies to bounded fits
  with a parameter on a bound only, and every other fit keeps its iterates. Fits without an active bound can end as
  `converged_at_floor` too, after their search: see "A fit that stops because only rounding is left to gain says so". A stall far from stationarity, such
  as one caused by a wrong Jacobian, still ends in `no_improvement_possible`. The Python `Termination`
  type of `FitResult.termination` includes the new value.
- **The development wheel is checked where it can be installed.** The dev-wheel
  job built the `manylinux_2_28` wheel in the manylinux2014 maturin image
  (glibc 2.17), where uv refuses to install it, so the import check of the built
  binary failed whenever a wheel had to be published. The work is now two jobs:
  `dev-wheel:build` builds in the pinned image (`scripts/dev_wheel_build.sh
  --build-only`, no registry access) and `dev-wheel:publish` installs that wheel
  in a uv image pinned by digest (glibc 2.41), checks that its binary reports HEAD as
  `core_sha`, and only then uploads (`--from-artifact --upload`). The wheel keeps
  its `manylinux_2_28` tag. A version already in the registry is skipped before
  the wheel is looked for.
- **The wire is strict on both sides.** The six input structs (graph, node, parameter,
  `expr_edge`, measurement, options) refuse unknown fields in Rust as they already did in
  Pydantic: `_core` raises `ParseError` naming the field (for example `bogus_field`) instead
  of ignoring it, also inside a list of measurements. `schema_version` must be one of
  `SUPPORTED_SCHEMA_VERSIONS` (`"0.1"`, `"0.2"`): `"0.3"` or `""` is refused before anything is
  compiled with `SpecError`, `kind="unsupported_schema_version"`, by `_core` and by
  `spectrafit_solver::fit`, and by `FitGraph`, `GlobalFitGraph`, `MeasurementData`,
  `FitOptions` and `ComposeBuilder` with a `ValidationError`; an omitted optional
  `schema_version` (measurement, options) is still accepted. `_core` reads every
  `schema_version` of a call before it parses any payload strictly, so a `"0.3"` payload that also carries fields
  this version lacks is refused for its version, not with `ParseError` for its first unknown
  field; the measurement payload is read without storing its `x` and `y` arrays. In
  Rust, `spectrafit_types::peek_schema_version` and `peek_measurement_schema_versions`
  do this check on JSON text. Through `_core` and
  `spectrafit_solver::fit`, a graph that would also fail to compile (for example with a node
  id `a.b`) is refused for its version first. The checks of a request keep one relative order on
  every entry point: `schema_version`, then identifiers, then bounds. Rust
  `spectrafit_solver::fit`, `fit_multistart` and `fit_batch` run the three before anything
  else, so a node id `a-b` that also has crossed bounds is reported as `invalid_identifier`
  (all three reported `invalid_bounds`), and `fit_multistart` now refuses an unsupported
  `schema_version` before the bounds as well. `_core` checks the identifiers right after
  the versions, when it decodes the graph; its own parse, layout and array checks may still
  come before the bounds, and `evaluate`/`evaluate_components` check no bounds. The identifier check is public
  as `spectrafit_graph::check_identifiers`, the one implementation `CompiledGraph::compile`
  also runs. `fit_batch` checks the versions before each item's fit: an unsupported dataset
  version names the dataset by its index in the batch (`measurement 2` for the third, where
  it said `measurement 0`), and an unsupported graph or options version is the error of
  every item. `ModelNodeSpec` and `ExprEdge`
  apply the identifier rule of the Rust engine (`^[A-Za-z_][A-Za-z0-9_]*$`) to node ids,
  parameter names and tie targets. What these classes serialise is unchanged and accepted.
  Each of the six structs is read from a JSON object only: serde's derive also read a struct
  from an array by field position (`["0.1", []]` as a graph), which carries no field names
  and so passed `deny_unknown_fields`; such an array is now a `ParseError`, at the top
  level and nested (a node, parameter or edge given as an array). A list of measurements
  stays accepted; each element must be an object.
  The inherent `T::deserialize` that `#[serde(remote = "Self")]` leaves on each of the six
  structs still reads the array form, so the workspace `clippy.toml` disallows calling it by
  path; `serde_json::from_*` and `<T as Deserialize>::deserialize` are unaffected.
- **Identifiers are checked instead of panicking.** A node id such as `a.b` made
  `CompiledGraph::compile` panic in the free-column layout, which split the free key
  `"a.b.amplitude"` at its first dot; through `_core` this surfaced as `InternalError`.
  Node ids, parameter names and `expr_edge` targets must now match
  `^[A-Za-z_][A-Za-z0-9_]*$`, the identifier rule of the tie-expression grammar. Anything
  else (`a.b`, `a-b`, `1a`, `a b`, `""`, non-ASCII letters) is refused before compilation
  with `SpecError`, `kind="invalid_identifier"`, naming the identifier and its node (and
  parameter, where there is one). The free-column layout is now built from indices, never
  by parsing keys. Graphs whose identifiers follow the rule are unchanged. In
  `CompiledGraph::compile` the identifier check runs before the duplicate node id check, so
  a graph with both faults is refused with `invalid_identifier`. With that panic gone, the
  panic-boundary tests take their Rust panic from the test-only cargo feature
  `panic-probe` (armed by `SPECTRAFIT_CORE_PANIC_PROBE`), which only the CI test builds
  enable and no wheel build does. `test:python:pytest` keeps that build of `_core` across its
  `uv sync`, which otherwise rebuilt the package from source without the feature, and `build:ext:dev`
  builds it with `--release`, since the whole suite now runs on it.
- Benchmark calibration and coverage now count one pull per independent parameter. A parameter tied to
  another by an expression (a shared width, fraction or centre offset in the tied-parameter cases) is a copy
  of its source, so its pull is no longer pooled into the `sigma_calibration` test, the W2b coverage
  recomputation or the pull view, for any backend. The audit sidecar `true_params` leaves the tied parameter
  out as well; parameter-recovery and accuracy metrics still use the full truth.
- **A tie that cannot be evaluated is reported instead of ignored.** A tie (an `expr_edges` entry or a
  `Parameter.expr`) that divided by zero or referenced a parameter that does not exist raised nothing: the
  tied parameter kept its value from an earlier point, and a fit could report success with a tied value that
  is not its expression. A tie that fails at the initial values of a fit (free parameters projected onto
  their bounds) is now rejected before any solver runs with `SpecError`, `kind="tie_evaluation_failed"`,
  `node` and `param` naming the target, and a message with the target key and the cause, e.g. `the tie of
  'b.sigma' cannot be evaluated: expr division by zero at the initial values`; `fit_batch` reports it per
  item and `fit_multistart` per start. During a fit, a trial point at which a tie fails costs infinity and
  is rejected like any infeasible trial, on every solver (the LM family, the inner fits of `irls`, and the
  search and refinement of `global`). The termination states why a fit ended: a budget spent while the last trial was
  rejected at a tie keeps `termination = "budget_exhausted"` with the message `max_iterations (the last trial
  was rejected: the tie of '<target>' cannot be evaluated: <cause>)`; a fit left without an evaluable step
  (the step collapsed with the trials near the accepted point failing, or the tie having no derivative there) ends with `termination = "numerical_error"` and the message `tie_evaluation_failed:
  the tie of '<target>' cannot be evaluated: <cause>; no evaluable step remained`; both have
  `success = false`. `lm-legacy`, which tests convergence after a rejected step too, no longer reports
  `converged` there. The geodesic curvature probe is not counted as a trial. Every solver reports its last
  accepted point, so every tied value is its expression at the reported values; only `lm-legacy` can report a rejected
  trial with finite values when it stops with a numerical error. `evaluate` and `evaluate_components` now apply the
  ties as `fit` does (a tied parameter takes its expression's value, whatever value was passed for it) and
  raise the same `SpecError`, ending `at the given values`. `irls` no longer reads a pass with non-finite
  weights as converged: it stops on that pass and reports it failed. Fits whose ties evaluate are unchanged.
- VarPro's linear least-squares solves (a fit without nonlinear parameters, the bounded variable
  projection's BVLS and its Golub-Pereyra Jacobian) use a stable SVD (faer's thin SVD) instead of
  nalgebra's. On a nearly rank-deficient design matrix whose entries differed from the correctly rounded
  values by one ulp, as one platform's `exp` produces, the previous decomposition was off by 7e-2 in
  max norm and the fitted total by about 1e-3 relative; both now agree with LAPACK to rounding.
- A peak whose width has no positive lower bound can no longer shrink onto one cluster of near-duplicate
  abscissae (merged scans, repeated reads), or between two samples, and be reported as a success.
  After a successful fit, every node whose fitted curve is significant only on samples spanning less than
  half the spacing to the next sample (or, for a peak, is zero on every sample while its centre lies inside
  the data) is unresolved. The fit restarts once from the request's start values with that node's widths
  raised to twice the local spacing; the restart is kept when it is resolved and its chi2 is not higher,
  otherwise the result is reported with `success = false` and an `unresolved_line` message. Only 1-D
  datasets are checked; masked points are left out.
- A NaN gradient component can no longer pass the gtol test and stop a fit as converged.
- The stationarity gate no longer drops a real direction of decrease when one large parameter sets the scale
  of the Jacobian: columns are equilibrated before the rank decision, so a fit that can still lower its cost
  along a near-undetermined direction is not reported as success (seen on a global fit whose two edge steps
  ran apart to amplitudes of +-2.2e7). A non-finite column effect now makes the gate fail rather than read
  as stationary.

- **Rank cut on the singular values.** The covariance step calls a direction of the column-equilibrated weighted
  Jacobian null only when its singular value is at most 2^10*p*eps times the largest (it was the squared rule
  s_i^2 <= p*eps*s_max^2 of the normal equations, which an SVD does not need). Nearly collinear but resolvable
  parameters now keep their standard errors (equal to an exact covariance to about kappa*eps) instead of being
  withheld and named `parameter_unidentified`: for example raw polynomial backgrounds on an offset axis (a cubic on
  7080-7180 eV, condition number 2e8), raw quadratics on narrow windows, or two peaks a small fraction of a width
  apart. Such a parameter is still named when its standard error exceeds 2^26 times its magnitude. Forced
  finite-difference Jacobians keep the squared rule, which matches their
  own accuracy, so exact twins are still named there. Exactly collinear components, dead peaks and every result
  with a condition number above about 1/(2^10*p*eps) are reported as before; values, chi2 and success never change.

- **`irls` without `sigma` reports standard errors in data units.** The covariance of an `irls` fit without
  `sigma` was that of its last weighted least-squares pass with the robust weights read as the noise, so every
  standard error assumed a noise of 1 in data units: 0.54 where `lm` gives 0.011 on the same data, the same at
  every data scale, and on data at or below about 1e-8 every parameter of a successful fit was named
  `parameter_unidentified`. It is now Huber's covariance of an M-estimator,
  K^2 s^2 [sum psi(u)^2/(n - p)] / [sum psi'(u)/n]^2 (J^T J)^-1 with the MAD scale s, u = r/s and the
  unweighted Jacobian (Huber 1981, sec. 7.6; Street, Carroll and Ruppert 1988). When every residual lies where
  psi(u) = u it equals the standard errors of `lm`; the standard errors scale with the data; on a Gaussian with
  9 % gross outliers the mean standard error is 0.95 to 1.15 times the spread over 400 noise draws, where it was
  about 100 times too large. When the fit is exact (more than half of the points on the model, the exact-fit
  property of Rousseeuw and Leroy 1987), the covariance and every standard error are withheld with
  `covariance_ill_conditioned` and an exact-fit message. The fit counts as exact when its MAD scale is at most
  1e-12 times the spread of the data (max y - min y), as for background-free counts or noise-free data, or at
  most 1e-6 times the root mean square of its residuals, as for low-count spectra fitted with a free
  background, where the fit pulls the background to 0. Both tests are free of the scale and offset of the
  data; data fitted exactly (all residuals 0) are withheld. Known limit: the reweighting can stop (at its pass cap or
  weight tolerance) before the robust scale collapses, and such near-exact fits are still released with
  standard errors far below the true spread; with Huber weights at about 0.2 background counts per channel this
  is about 6 % of such fits (0.4 % of the low-count fits measured), and it is not specific to count data. Without `sigma` the floor of the robust scale is now 1e-12 times the spread of the data, so neither
  an offset nor a common factor of the data changes the weights, the standard errors or the decision to
  withhold them. Fits with `sigma` are unchanged; values, chi2 and `success` are unchanged on every solver.

- **Crossed bounds are a typed error instead of a panic.** A parameter whose `min` exceeds its `max`, or whose `min` or `max` is NaN, sent through `_core.fit`, `fit_arrays`, `fit_arrays_numpy`, `fit_arrays_batch` or `fit_multistart_arrays`, reached a solver: a free parameter raised `InternalError` (a Rust panic) on every solver but `varpro`, `fit_arrays_batch` and `fit_multistart_arrays` returned an error string per row, and a crossed fixed or tied parameter was fitted without complaint. It is now rejected before any solver runs with `SpecError`, `kind="invalid_bounds"`, naming the node and parameter: `invalid bounds of 'p.center': min (2.0) must not exceed max (1.0)`. The rule is that of `Parameter`: equal bounds are allowed, and fixed and tied parameters are checked too. `fit_arrays_batch` and `fit_multistart_arrays` reject the whole call. In Rust, `spectrafit_solver::check_bounds` is the check that `fit` and `fit_multistart` run, and `fit_batch` returns the error for every item. A start outside its bounds is still projected onto them, not rejected. Requests whose bounds are ordered, and those that went through `Parameter`, are unchanged.

- **Covariance and standard errors from an SVD of the Jacobian, not the normal equations.** The
  covariance was the Cholesky inverse of the Gram matrix `J^T J`, which squares the condition number. Standard
  errors lost about one digit per decade of the column-equilibrated condition number: 3 to 8 correct digits at
  1e8 to 1e13. They went missing for data near the limits of double precision. Now one thin SVD of the
  column-equilibrated weighted Jacobian, after a Householder QR, gives the covariance, every standard error and
  the identifiability warning, on every solver including `varpro`. Well-conditioned fits change at rounding only
  (at most 1.3e-12 relative below a condition number of 1e5). Ill-conditioned ones gain 5 to 8 digits against an
  exact reference. Data scaled to 1e154 or 1e-155 without `sigma` keep every standard error, where they had none
  and a `covariance_ill_conditioned` warning. `condition_number` is unchanged. Values, chi2 and `success` are
  unchanged.
- **A peak outside the data is named, and the others keep their standard errors.** `parameter_unidentified`
  also names a parameter whose finite standard error exceeds 2^26 times the largest of the magnitudes of its
  value, its start and its `scale` (1 when unset), so a centre that ends at the origin is not named. A peak whose
  tail barely reaches the data now gets huge, finite standard errors and this warning, and the other parameters
  keep theirs. Before, the result had no standard errors and named every parameter `covariance_ill_conditioned`,
  or reported standard errors of up to 1e151 without a warning. `irls` without `sigma` reports standard errors
  for unit noise, so on data of order 1e-8 or below the rule names its parameters; that scaling is a separate fix.
- **Rank-deficient fits report a covariance on the identifiable subspace.** When the column-equilibrated
  Jacobian has a direction whose squared singular value is at most `p*eps` times the largest, or a column that is
  exactly zero, the covariance is the pseudo-inverse with those null directions dropped. A parameter whose share
  in a null direction exceeds rounding level, or whose column is zero, has no standard error, its covariance row
  and column are `null`, and it is named by `parameter_unidentified`. Rounding level is 2^-42 for an analytic
  Jacobian and 2^-26 for a forced finite-difference one. Every other parameter keeps its standard error, which is the variance of an estimable
  parameter up to rounding; for example, the live peak next to a dead one keeps its errors. Without `sigma` the
  residual variance is RSS/(n - rank): null directions and zero columns do not use up a degree of freedom. Before,
  the Cholesky inverse could succeed with numbers off by orders of magnitude (two identical peaks fitted with
  `varpro` reported amplitude errors 2e8 times too small), or the whole covariance was dropped. Derived quantities
  that depend on such a parameter report `non_finite_variance`. A covariance entry beyond the range of a float is
  also `null`; convert with `np.asarray(result.covariance, dtype=float)`.
- **`covariance_ill_conditioned` means a numerical failure only:** a non-finite Jacobian at the solution, a
  `numerical_error` stop (it now names every free parameter), or, without `sigma`, a chi2 that is not finite.

- **`solver="global"` no longer panics when a one-sided bound lies beyond the data.** A finite `min` above the data-aware search range of its parameter, or a `max` below it, with the other side open (for example a centre with `min=6` on data with x ≤ 5, or a width with `max=1e-7`), inverted the differential-evolution search box, and the fit raised `InternalError`. The request bound now wins: the search box starts at that bound and spans the width of the data-aware range on the open side. Every other search box, and so every other result, is unchanged.

- **`solver="global"` no longer stops its refinements on the edge of its internal search box.** The differential-evolution search samples a parameter the request leaves unbounded inside a data-aware box (centres in the observed x-range, widths up to the x-span, amplitudes from 0). Each LM refinement of a best candidate still starts inside that box; one that ends with a parameter held on such an edge now continues from there within the request's own bounds, and the clean result, or else the lower one, is kept. Fits whose minimum lies just outside the box (a peak centred beyond the data edge, a width wider than the data) now converge there and report success; before, they ended on the box edge, not stationary. Refinements that never reach a box edge are unchanged. A request that leaves amplitudes unbounded can now converge to a local minimum with a negative amplitude, which the box used to exclude.

- **`solver="global"` searches the objective it refines and refines more than one candidate.** The differential-evolution stage now minimises the weighted objective of the LM refinement: per-point sigma, tied parameters recomputed from each candidate, and dataset-scoped nodes evaluated on their own dataset only. Before, it minimised the unweighted sum of squares of the unscoped model with tied targets at their placeholder values, so weighted, tied and multi-dataset fits started the refinement from the optimum of a different problem. The refinement now starts LM from each of the 12 best candidates of the final population and returns the result with the lowest objective (the best-ranked one unless another is lower by more than rounding); before, only the best-ranked candidate was refined, which often missed the minimum when the population still spanned several basins. On two peaks with a shared width, 35 of 41 seeds found the fit in the previous release, 19 of 41 with the corrected objective and one refinement, and 41 of 41 now. The search, its stop, its random draws and `n_de_generations` are unchanged for unweighted single-dataset fits without ties, but global results can change wherever another candidate refines to a lower minimum. The search no longer builds a parameter map per candidate on graphs without ties.

- a fit that stops on a non-finite model reports `chi2`, `reduced_chi2`, `r_squared`, `aic`, `bic` and the
  per-slice `chi2` as `null` (NaN in Python) instead of 0.0, records no non-finite cost in its histories, and loads as
  a `FitResult` (`success=False`); the `FitResult.chi2` docstring states the rule. Before, it carried `cost_history=[null]` and could not be loaded.
- `lm`, `trf`, `geodesic`, `dogleg`, `newton-cg`, `lm-legacy` and `irls` start from the start projected onto
  `[min, max]` when a start lies outside its bounds (as lmfit does). Before, they could stop after 0 iterations with
  `no_improvement_possible` and report a reflected start. A start inside the box gives bit-identical results.
- `solver="varpro"` and `"auto"` no longer hang when a start makes the model NaN at a data point (e.g. a
  Gaussian at `sigma = 0` centred on a point), in single fits and in multistart. The fit ends at once with
  `termination="numerical_error"` and `success=False`. A non-finite VarPro start that used to raise
  `VarPro solve failed: Numerical(...)` now returns that result too.
- **`solver="global"` reports only the bounds of the request.** Its data-derived search box stays internal. `min`/`max`,
  `at_bound`, the `parameter_at_bound` warning, the covariance held at a bound and the stationarity gate use the
  request's bounds. A parameter on a search-box edge is neither flagged nor held, so a fit with a collapsed peak reports no
  covariance; where the objective still decreases out of the box, the fit reports `success=false`. Fully bounded requests
  and every other solver are unchanged.
- **Bounds on the variable-projection path.** `solver="auto"` now fits every graph with a finite bound on any free
  parameter (amplitudes and background coefficients included) with `trf`; before, a bounded amplitude or background
  coefficient was routed to VarPro, which ignored the bound and could report a point outside the box as a success.
  The post-fit gate now treats a point outside the parameter box as never stationary (`success = false`), for every
  solver.
- **Variable projection with a `constant` or `linear` background.** `solver="varpro"` and `"auto"` now return the
  same parameters, chi2 and dof as `"lm"` on such graphs; before, the background came back scaled by a
  start-dependent factor (or stayed at zero from a zero start) and dof counted one parameter too many per background.
  Fixed (`vary=False`) background parameters and fixed amplitudes are reported unchanged, graphs with only linear
  unknowns are solved directly, and varpro results carry the `stationarity` record, whose verdict now also decides
  `success` as on the LM path. A fixed amplitude with a free shape parameter is refused by `"varpro"` (typed error)
  and fitted with LM by `"auto"`.
  VarPro results with a free constant or linear background from 0.1.3 and earlier are unreliable; fit them again.
- **The manual reset of the public copy sends the state of the commit only.** It took changes of the working tree that were not
  committed; now it compares its files with those of the commit and stops if they differ.
- **The GitLab job `pages` runs on the default branch only.** A schedule or a pipeline started by hand on another branch replaced the published site
  with the state of that branch. A schedule with `BACKPORT_GITHUB=true` now starts the backport and no other job.
- A commit made on GitHub whose text quotes a `GitLab-Commit:` line is no longer taken for a sync, so
  it is brought back to GitLab and the next sync cannot revert it.
- The upload of development versions, the release and the search for the commit to tag take a
  `GitLab-Commit:` line only from the committer of the sync, not from a quoted text.
- The source address in a public package is always one on github.com; no variable of the repository changes it.
- A commit that a merge brought to GitHub is never left out of the backport as a sync.

## [0.1.3] - 2026-11-16

### Added

- **An option to force finite-difference Jacobians.**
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
  package.** `reproducibility/interop/graph_to_lmfit.py` reads a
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
- **`TrustRegionProblem::bounds()`.** The Rust trust-region problem
  contract gains a defaulted accessor that returns the box per free parameter
  in the solver's working units, or `None` when nothing is bounded; `LmProblem`
  implements it as the physical bounds divided by `Parameter.scale`.

### Changed

- **`success` means a convergence stop at a verified stationary end point.**
  The LM-family solvers (`lm`, `lm-legacy`, `trf`, `geodesic`,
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
- **`benchmark_gate` reads a shrink-only known-failure list.**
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

- **Bounds in the faer LM solvers: projected step with an active set.**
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
- **Tied-parameter Jacobian no longer collapses at zero.** The
  forward-difference step for expression-tied fits was `1e-7·max(|θ|, 1e-7)`,
  i.e. `1e-14` at θ = 0. It is now `√ε·max(|θ'|, 1)` in scaled units, so
  `Parameter.scale` sets the floor; bound intervals narrower than the step are
  handled explicitly.
- **The true Voigt profile is evaluated at full double precision.**
  `true_voigt` uses a full-precision Faddeeva function in place of the
  Hui–Armstrong–Wray approximation; the function and its derivative agree with
  a 50-digit reference to 1e-12.
- **Documentation of `success`, bound handling and `solver="trf"`.**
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
  and pull requests on GitHub and names the GitLab of the institute as the second, synced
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
- **CI redundant-loading elimination (four commits).** GitLab
  base image switched from `python:3.13-slim` to the public Docker Hub
  `nikolaik/python-nodejs:python3.13-nodejs22-bookworm` (Python 3.13 +
  Node 22 + uv baked in — no registry of our own to maintain). `CARGO_HOME` + `RUSTUP_HOME` moved under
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
- **GateBadge redesign.** Vertical accent edge,
  four equal-weight number cells, "All clear" / "Investigate N case(s)"
  subtitle (grepable tag survives in `data-gate-status`), informational 6 s
  breath on the status dot (pulses only when PASS AND perf ratio ≥ 95 % of
  pinned), 60×14 SVG sparkline under the geomean cell when a pin exists.
- **Suite distributions trio redesign (layout + data fix).** `panels.tsx`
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
