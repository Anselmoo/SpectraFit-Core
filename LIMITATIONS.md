# Limitations

`spectrafit-core` 0.2.0a2 is an **alpha** for testing; the stable version is 0.1.3. This page lists what
can go wrong in a fit without a clear error, and where the published benchmark numbers stop. The dashboard shows
the limits of the benchmark next to its results.

## Results of a fit

### Success and warnings

- **`success=True` does not mean the fit is good: a negative $r^2$ can still
  report success.** A fit is refused as `degenerate_fit` when a peak has collapsed: its height,
  or its curve at every sample, is below 1 % of the data, and $r^2$ is at most $10^{-6}$. A fit that
  converged to something worse than a flat line, but whose peak stays above that 1 % at a sample, keeps
  `success=True` and the ordinary message `converged_ftol`. The check is narrow on purpose: a rule
  "$r^2 < 0$ means failure" would refuse good fits of data whose baseline the model was never asked to
  describe. So read `r_squared`, `warnings` and the fitted parameters alongside `success`. A worked case that
  converges at $r^2 = -0.53$ and still reports `success=True`, with the warning
  `parameter_poorly_determined`, is in
  [When a Fit Fails](tutorials/gallery/failed_fit.md).

- **A fit of several peaks that found some of them can report success.** A peak
  whose height has fallen to 0 no longer reacts to its position and width, so the
  solver cannot tell whether it is superfluous or was missed. If the other peaks,
  or a sloped background, explain a part of the data, the fit stays a success and
  carries the warning `parameter_unidentified` for the position and the width. With
  a free line beside a single peak and starts away from it, `varpro` and
  `irls:huber` ended so in 400 of 400 fits each. A single peak that settled on a ripple of the data beside the
  clear one can be a success as well, with `irls` also without a warning. Look at
  the fitted heights and at the residuals, and start each peak near its visible
  maximum.
- **A held peak behind a free kernel is not checked for being flat.** If every parameter of the peak is fixed and only
  the width of its `broaden` kernel is free, a fit that explains nothing can report success, with the warning
  `parameter_poorly_determined`. In a probe with a held line narrower than the sample spacing and in the wrong place this
  happened in at most 5 of 320 fits per solver.

- **`success=True` can come with a warning that the fit is not a minimum in every parameter.** In the test matrix
  of 19 solver names and 62 problems, 23 of 957 successful fits end where a Gauss-Newton step still
  predicts a relative decrease of $\chi^2$ above $10^{-6}$. All 23 carry the warning `parameter_unidentified`, because
  the model no longer reacts to a parameter there; 13 of them are BoxBOD from its first start. Treat a successful fit
  with that warning as not finished, and not only in the parameters it names: the values and standard errors of the
  others can be wrong too, and nothing marks them. From the first BoxBOD start `lm` ends at a residual sum of squares of
  9771.5; the minimum has 1168.0. The warning names the rate only, while the amplitude is reported as
  $172.5 \pm 22.1$ instead of $213.8 \pm 12.4$. `result.stationarity.stationary` is `True` there as well, because the
  engine's check cannot see a parameter that no longer acts on the model. Fit again from other start values, or bound
  the named parameters: with an upper bound of 10 on the rate, the same start reaches the minimum.
- **For constant data `r_squared` is 1 or 0, with nothing between.** It is 1 only when the curve meets the data within the `tolerance` of the fit:
  the root mean square of the residuals, relative to the data, is at most `tolerance`, and never more than $10^{-6}$. Data of zeros are met only by a curve
  that is exactly 0. Look at the residuals of such data.

### Standard errors

- **A fit that the engine finds not to end at a minimum has no standard errors at all.** Its check can miss a parameter that no longer
  acts on the model (see above). This happens most often when the data do not
  determine one component: its shape runs towards 0 or infinity and the fit stops on the way. It then has `success=False`,
  and the well determined parameters of the other peaks have no standard error either; `result.explain()` says so. If the
  fit does end at a minimum, the warnings name the parameters that the data do not determine, and the others keep their
  standard errors. Remove that component, fix one of its parameters or set a bound, and fit again.
- **Two peaks closer than about one width ($\sigma$): the standard errors are often far too small, and often there is no
  warning.** The fit can give almost all of the intensity to one peak and let the other follow the noise, with
  `success=True`. We simulated two Gaussians of equal width, heights 5.1 and 4.1, with 200 fits for each distance and each of
  three settings: noise of 0.032 with 25 points per width, twice that noise, and half the points. At distances of 0.45 and
  0.6 widths, 36 to 42 % of the parameters lay within one standard error of the true value, at 0.8 it was 52 to 56 % and at
  1.0 62 to 66 %; 68 % is expected. Among the fits without a warning it was 12 to 24 % at 0.45 and 0.6, and 43 to 55 % at
  0.8. More noise moves the limit outwards: at 1.0 widths it was 58 % with four times the noise and 49 % with eight times.
  Compare with a fit of one peak before you trust two.

### Outliers

- **Many outliers make the standard errors of `irls` too small when `sigma` is given.** The errors take the `sigma` as the noise,
  but the outliers widen the scatter of the fitted values. In a simulation of peaks with 200 points per dataset and 20 %
  outliers on both sides, intervals of two standard errors held the true value in 83 to 87 % of 4000 fits with the Huber
  weight. With `sigma` on every dataset it was 91 % for `irls:cauchy` and 95 % for `irls:bisquare`, and with `sigma` on one of
  two datasets 87 % for both. With 5 % outliers it was 93 to 96 %. Fits without `sigma` are not affected.
  The Huber weight never rejects a point fully. An outlier whose `sigma` is stated ten times too small then keeps a say: with
  one such point among 200 the intervals for the parameters of that dataset held the true value in 79 to 88 % of 8000 fits, with four in 55 to 69 %. With
  `irls:bisquare` and `irls:cauchy` they held it in 94 to 97 %.
- **Outliers on one side shift the result of `irls`, and no standard error shows it.** With 5 % of the points raised by ten
  times the noise, the Huber weight moved a parameter by up to 0.9 of its scatter, `irls:cauchy` by up to 0.5 and
  `irls:bisquare` by less than 0.1; with 20 % it was 2.7, 2.1 and 0.1. Use `irls:bisquare` for spikes that all point the same way.
### Start values and bounds

- **A peak that starts just out of sight of the data can come back almost unchanged with `success=True`.** Far outside, where no
  parameter moves the model by more than rounding, a fit ends as `not_converged` or `degenerate_fit`. Closer to the data the
  model reacts by a hair, too little for a step to help. In a probe with a peak of width 0.9 and data that end at $x = 4$,
  `lm`, `trf` and `geodesic` reported such a success for start centres up to 10.5, and up to 13.5 when every free
  parameter started on a bound. With `irls:huber` it happened up to 16.5. In a closer look at `lm` each of these fits
  had $r^2 < 0$ and a warning that names the parameter. Start a peak inside the data.
- **A peak width can still run to zero.** This happens from a start that is far too narrow, and also from a start of
  the right width in the wrong place. The line then sits on one or two samples, or in the noise, instead of on the
  peak. If it falls between two samples and nothing else explains the data, the fit is refused as `degenerate_fit` or
  `unresolved_line`. In a probe of 180 starts for each of 10 solvers, at most 41 of 1800 fits
  ended there with `success=True`, each with a warning that names the parameter; none ended there without a warning.
  Start a width at or above the sample spacing and the centre near the visible maximum.
- **A width can come back negative, without a warning.** A peak such as `gaussian` depends on the square of `sigma`, so
  $-\sigma$ gives the same curve. The area, the full width at half maximum and the standard errors are right, and the absolute value is the width.
  In a probe 32 of 200 fits from different starts ended there. Set `sigma_min=0` to rule it out.
  For other functions, such as `fano`, `true_voigt` and `doniach_sunjic`, a negative width gives a different curve.
- **Start heights that are far too low can lead to a wrong minimum.** When several heights start about a thousand times
  too low, `lm` and `trf` can end there with `success=True` and a low `r_squared`, mostly with the warning
  `parameter_unidentified` and sometimes without one. Start each height near that of the data.
- **Peaks that start in the wrong place often lead to a wrong curve with `success=True`.** We simulated 300 spectra with three peaks
  on a background, and drew the start centres at random over the whole axis. With bounds on every peak, `lm` and `auto` ended in a wrong minimum
  with `success=True` in about 80 % of the fits, nearly always with a warning. Without bounds it was 75 % with `lm` and 68 % with `auto`, and more than
  two thirds of these fits had no warning. About a third of the wrong fits had an `r_squared` above 0.8. Look at the curve, start each peak near its
  visible maximum, or use `solver="global"` with bounds and several values of `seed`.
- **`varpro` can raise an error where another solver returns a failed result.** If it runs out of evaluations, `fit` raises `SpecError` with
  "VarPro solve failed: LostPatience", also when `auto` chose it. That happened in 40 of the 300 fits without bounds above, and a larger `max_iterations`
  did not help in the eight cases we tried. Take better start values, or name `solver="trf"`.
- **A global search can miss the lowest minimum.** `solver="global"` refines the best of a random population and your own
  start. A lower minimum can still be missed with `success=True`. Repeat the search with other values of `seed` and compare.
- **A fit can report failure at the best $\chi^2$ of its basin.** Four benchmark cases with skewed lines
  (CX-014, CX-015, CX-017, CX-020) stop while a shape parameter still creeps towards its bound or towards infinity. A fifth
  case, OF-008, fails with `solver="global"`: the basin that the search reaches from the seed of the benchmark has no
  finite minimum.
- **A skew on its bound can hide a lower $\chi^2$ inside the box.** At $\gamma = 0$ a skewed Gaussian feels its skew only in
  third order, so at a bound of 0 or $10^{-6}$ the gradient cannot tell that $\chi^2$ falls again further inside. In 3000 `lm`
  fits of symmetric peaks with noise, 40 successes had the skew on its bound; 3 of them had a $\chi^2$ inside the box that was
  0.3 to 1 % lower. If the skew itself matters, compare with a fit that starts at a skew of about 1.

### Counts

- **At a few counts per bin the statistics of a Poisson fit are only approximate.** The deviance of a bin with 1
  count expected has a mean of 1.15, and below 0.3 counts one that falls towards 0. With `objective="poisson"` compare
  `reduced_chi2` with 1 only from about 5 counts per bin on. The standard errors rest on many counts too: for a peak 20 channels wide with 1 count
  at its maximum on a background of 0.2, the area of 1000 simulated spectra was within one standard error of the truth in 64 % of
  the fits instead of 68 %, within two in 93 % instead of 95 %, and 4 % too large on average. With 5 counts on a background of 1 the
  intervals held as often as they say.

### Joint fits of several datasets

- **A joint fit can lose the peak of one dataset and still report success.** When a dataset has a background of its own, a lost peak mostly
  ends as a broad dip or tail beside it, and that curve is better than a constant. In a probe with a
  constant as the background all 200 lost peaks counted as a success. With a minimum of 0 for the height none of 189 did, and
  without a background of its own none of 138. The check that names a `lost_dataset` also does not judge a dataset with fewer than about 20 points, a peak that is
  only one or two samples wide, a peak whose position and width are shared with other datasets, or numbers that are about $10^{13}$ times
  smaller than those of another dataset. Look at $r^2$ and the residuals of each dataset, as in
  [Check every dataset](tutorials/gallery/multi_dataset.md#check-every-dataset).
- **A flat dataset with correlated noise can be taken for a lost one.** The check reads neighbouring residuals that agree as a
  missed peak. In a probe with a flat dataset and a peak of its own, noise averaged over 3 points made 20 of 300 fits fail as `lost_dataset`, and noise averaged
  over 6 points 27 of 300. With independent noise none of 300 failed. State the correlation with `noise=BandedNoise(...)` if you know it.
- **The bands of a small dataset beside a large one are too narrow.** `bands` takes the degrees of freedom of the whole fit. For a
  dataset that shares no parameter with the others, a 95 % band beside one of 400 points holds in 81 % of the cases with 2 spare points and in 94 %
  with 18. [What the numbers of a fit mean](explanation/solver-selection.md) shows how to take the quantile of the dataset itself.
- **A dataset that no node describes still counts.** It is compared with a curve of 0, and the fit can report success. The result
  warns `dataset_without_model`. Without `sigma` its points widen the standard errors of all the others: in one example 70 times. Leave
  the dataset out, or give it a node.

### Time and memory

- **Small fits take longer than in 0.1.3.** A fit that took less than 0.5 ms with 0.1.3 takes about twice as long with 0.2.0a1, 0.2 to
  0.3 ms more. From 0.5 to 2 ms two measurements on Linux gave 1.1 and 1.4 times, above 2 ms 1.0 and 1.1 times. Single cases range
  from half the time to 6.5 times; the longest are two cases whose data do not determine every parameter. If you run very many small
  fits, measure with your own data before you change the version.
- **An operator on an axis that is uneven by more than 1/256 of a step is slow.** `broaden`, `shirley` and `tougaard`
  take steps that differ by up to $5 \cdot 10^{-4}$ of their mean. They are fast on an even axis, and on one whose
  points all lie within 1/256 of a step of the even grid through its ends, such as an axis stored as `float32`: there a fit takes about 1.6
  times as long as on the even axis (0.006 s for three lines with a Voigt broadening and a `shirley` background on 400
  points, 0.02 s for five lines on 1000 points). On any other axis every point is computed for itself, at a cost that
  grows with the square of the number of points: 1.6 s for the
  three lines and 13 s for the five. That holds for an axis whose step drifts, so that
  its middle lies beside that grid. `FitResult.operators` then has the path `"pointwise"`. `max_nfev`
  and `Budget` count evaluations and do not shorten this. If the shift of the points does not matter, give an even
  axis: `np.linspace(x[0], x[-1], x.size)`. On an axis close to even, too, an evaluation goes point by point when the start
  of `tauc`, `hill` or `kww` with a power below 2 lies on a point (for `hill` and `kww` that is any axis with a point
  at 0), or when many points of a `reference` table with a free shift do. Where the points lie nearly 1/256 of a
  step beside the even grid, fits with a free onset that no operator smooths can end differently from those with a sum
  for every point: 42 of 3900 simulated fits did. Such fits are as sensitive to a change of `y` by a millionth.
- **A small request can still take long, so a service needs limits of its own.** The limits on operators hold for each
  fit by itself, and there is no limit of time. With one line, ten points and a kernel of 32,000 steps to each side, a fit with
  `solver="global"` took 8 s from a request of 1 kB. With `FitOptions(solver="global", budget=Budget(max_nfev=200))` it ended after
  0.5 s. Unlike a limit of time, a budget stops after a number of evaluations that does not depend on the speed of the
  machine; for `global`, set `seed` as well to repeat a result. If you fit what others send, set a budget and `threads`, and run
  the fits in a process whose time and memory are limited from outside. Memory also grows with the size of the data times the
  number of parameters, and every fit that runs at the same time needs memory of its own. A batch or a multi-start fit also keeps
  the results of all its fits: with a million pairs of an operator and a dataset, one result is 96 MB of JSON, and 16 starts ran
  out of memory at a limit of 8 GB.
### Reference spectra

- **A linear combination fit with free shifts can end in a local minimum.** `lcf.fit_lcf(shift="free")` starts every shift at
  `start_shift`. In 5 of 60 simulated spectra with true shifts up to 0.6 it ended in a wrong minimum with `success=True`, twice
  without a warning. Set `max_shift` to the largest shift that is possible in the experiment, or align the spectra
  first.
- **An alignment can end at a wrong shift with `success=True`** in these cases.
    - The table is extrapolated. Outside a measured reference the curve then follows the noise of its last points, and a
      shift far from the right one can fit best, also with `max_shift`. Leave `extrapolate` off and set `max_shift`.
    - Other nodes of a similar size stand beside the reference in `fit_batch(..., align=...)`. The search for the start
      sees the reference and the `constant` nodes only, no line, slope, background or second reference. Give the shift
      narrow bounds, or a start value of your own without `align`.
    - The spectrum is the reference turned upside down. The search looks for a factor above 0 whenever the bounds allow
      one. Use an upper bound of 0 or a fixed negative `amplitude`, or change the sign of the reference; with `align` and
      `align_batch` only the last is possible.
    - A few points have a `sigma` far smaller than the others. For references with a few features, 32,000 simulated spectra had no
      wrong start up to a ratio of $10^4$. At $10^5$ and $10^6$ up to 3 of 3200 missed the best $\chi^2$ by more than 4, at
      $10^7$ a quarter or more did, nearly all within 0.02 of the right shift. With 40 lines of nearly the same height on an unevenly
      spaced axis, a ratio of 100 to 1000 is enough: 25 of 1080 ended one line beside the right one, without a warning.
    - The reference has a jump, and the table is so long that the search takes a longer step. It can then pass the
      right shift.

## Status

- **The interfaces can still change.** The Python functions, the functions of the compiled extension and the format of the benchmark
  report are not stable before version 1.0. Saved inputs and results are safer: the formats 0.1 and 0.2 stay
  readable, and an unknown one is refused with an error. See [Wire compatibility](reference/wire-compatibility.md).
- **`kinetic_ode` is in no ready-made package.** It needs a solver that the wheels leave out. A fit without it raises a
  `SpecError` of the kind `feature_not_built`. Build the package from source with the feature `ode`, or take
  `kinetic_species` when every reaction is a step of one species.

## Benchmark and verification

- **Jacobian conditioning (W2c) passes for the subject; lmfit/JAX are a disclosed
  oracle gap.** $\kappa(J)$ is verified for spectrafit (the subject under test): the W2c
  wire reads `pass` when the audit sidecar shows a finite condition number for every
  subject entry. lmfit and JAX do not expose a Jacobian condition number, so for
  those oracles $\kappa(J)$ is reported `n/a` — a disclosed per-backend limitation that is
  non-capping (it neither fails the wire nor caps the credibility rung). With no
  audit sidecar the wire is `skipped`, not `gap`. (A genuine `gap` arises only if the
  *subject* stops exposing $\kappa$.)
- **NIST StRD validation is a subset, and the shipped ledger is narrower than
  the current code.** Two numbers have to be kept apart here.

    *At the current commit*, `oracles.audit.nist._RECIPES` implements **22 of the
    27** NIST StRD nonlinear-regression datasets, each with a fixture in
    `python/oracles/nist_strd/` — Gauss1/2/3, Lanczos1/2/3, BoxBOD, Misra1a,
    Misra1b, MGH17, Bennett5, MGH09, Eckerle4, Roszman1, DanWood, Kirby2, Hahn1,
    Thurber, Rat42, Rat43, Chwirut1 and Chwirut2. Five StRD problems (ENSO,
    MGH10, Misra1c, Misra1d, Nelson) have not been checked.

    *The shipped benchmark run's trust ledger* is older and narrower: its W8
    (`nist_certified_validation`) entry records `n_datasets: 10` with a minimum
    agreement of 6.4984 significant figures against a 4.0 threshold. The
    22-dataset figures above are recomputed at the current commit and are not yet
    baked into a shipped ledger. Neither number should be quoted as the other.

    The rung-5 external-validation unlock rests on **every** dataset in
    `_RECIPES` converging: `run_nist_validation` is a strict `all()` with no
    exclusion in the production path, so a regression in any one of them —
    including the two NIST-"Higher"-difficulty entries, Bennett5 and MGH09 —
    caps the rung exactly like any other dataset failure. (`tests/audit/`
    tracks a narrower optional-dataset subset for its own assertion; that
    exclusion is local to the test and never reaches the W8 wire.) Broader
    coverage is planned.

    *Provenance:* the 22 implemented datasets are the `_RECIPES` roster in
    `python/oracles/audit/nist.py`, out of `NIST_STRD_TOTAL = 27`; the five
    that are not implemented are listed, with their data, in
    `reproducibility/nist_unimplemented/datasets.json`. Their agreement is in
    `reproducibility/figures/nist_table2.json`.

- **The speedup and the accuracy figure rest on different cases.** The accuracy figure leaves out the functions with many minima (`optfn`)
  and the robust fits, because there the solvers need not end at the same minimum. The speedup counts every case, and it is higher with
  `optfn` than without.
- **A speedup depends on the version and on the machine.** The [Performance](performance/index.md) page has the figures of the latest run
  and names its cases and its machine; use those. The recorded run of August 2026, with an earlier version, 151 cases, 50 repetitions and another
  machine, gave 16.4x against lmfit as a geometric mean, and 15.1x without `optfn`. The two runs are not comparable.
  *Provenance:* `reproducibility/ladder/` (`rung_050`).
- **lmfit is a slow reference, so a speedup against lmfit is the most favourable one.** Over the whole suite the three `scipy-ls-*` settings
  are faster than lmfit. On the `optfn` cases they are faster than spectrafit-core too: 78.5x, 96.6x and 115.2x against lmfit in the recorded
  run, against 28.3x for spectrafit-core. They make a single local fit there, while spectrafit-core and lmfit search the whole range. The
  "regressions" count is not a measure of accuracy; it only counts fits that did not converge, without the known failures.
  *Provenance:* the per-backend means are in `reproducibility/ladder/` (`rung_050`).
- **The timers are asymmetric, and both directions were measured.** On a
  10-case stratified sample, lmfit's covariance step is a median 12.6% of its
  own timed solve, so the speedup over lmfit is inflated by roughly that much.
  In the opposite direction, SciPy's standard-error step falls outside its
  timer and would add a median 4.4% if counted, so the speedup over SciPy is
  conservative by roughly that much. *Provenance:* both figures are measured
  and recorded in `reproducibility/figures/se_timer_bias.json`, produced
  by `reproducibility/figures/measure_se_timer_bias.py`.
- **Three more differences can favour spectrafit-core in the speedup.** We have not measured by how much.
  lmfit and SciPy get our Python formulas, and in the cases with a skewed Gaussian, an exponentially modified Gaussian or an error-function step
  these call `erf` or `erfc` point by point, although SciPy has a faster version for whole arrays. SciPy gets bounds (its `lm` a penalty in their place) on heights,
  positions and some shape parameters, and lmfit on those shape parameters, that spectrafit-core does not get. And spectrafit-core uses its
  exact derivatives, while lmfit and SciPy estimate theirs with extra evaluations of the model, as they do by default.
  *Provenance:* `python/oracles/models.py` and `python/oracles/backends/`.
- **Stopping tolerances are not normalised across backends.** spectrafit's
  default is $10^{-12}$ for all three tests, with a scale-free gradient test (the
  MINPACK cosine); the other backends keep their libraries' defaults (lmfit's
  MINPACK $1.49 \times 10^{-8}$, scipy and the JAX adapter $10^{-8}$), looser tolerances that stop
  sooner. The recorded ladder run predates the $10^{-12}$ default: there every
  default was $10^{-8}$ except lmfit's $1.49 \times 10^{-8}$. This compares configurations as
  they ship, not algorithms under a common stopping rule, so no reported ratio
  is tolerance-matched; `--tolerance-mode common` passes $10^{-8}$ to every test
  a backend has.
  *Provenance:* the per-backend `stopping` block (including lmfit's $1.49 \times 10^{-8}$)
  is recorded in `reproducibility/ladder/ladder.json` under
  `config.solvers`.
- **JAX timings reflect a partly cold compile cache.** JAX ran on CPU with no
  GPU result claimed, and its compiled-executable cache is deliberately
  bounded, which removes a cross-case compile-reuse advantage no other backend
  had. That is a fairness choice rather than a handicap, but it is a choice,
  and JAX timings should be read with it in mind. *Provenance:*
  `config.solvers.jax.runtime` in `reproducibility/ladder/ladder.json`
  records `device: "cpu:0"` and `compile_budget: 64`.
- **The NIST agreement figures are at the shipped tolerance, not the best one.**
  The certified-value audit runs every solver at $10^{-12}$, the tolerance the
  shipped audit itself uses. A rerun at $10^{-15}$ also ships, and it raises
  spectrafit-core's own significant-figure agreement on 17 of the 22 datasets
  without lowering it on any (the comparators fall on some) — so the shipped
  choice is not the most favourable one available to this project. See [NIST validation](explanation/nist-validation.md) for the method
  and for both tolerance runs. *Provenance:* the two runs are
  `reproducibility/figures/nist_table2.json` ($10^{-12}$, shipped) and
  `reproducibility/figures/nist_table2_tol1e15.json` ($10^{-15}$, the
  favourable rerun).
- **The last significant figures of the NIST table depend on the machine.**
  The same release, with the same lmfit, SciPy and NumPy versions, gives
  different last digits on different hosts: between macOS arm64 and Linux
  x86-64, spectrafit-core's own agreement on Misra1b differs by 2.3 significant
  figures at $10^{-12}$ (still above 8), and lmfit and SciPy move as well; between two
  x86-64 Linux CPUs, spectrafit-core's columns were bit-identical while lmfit
  and SciPy moved by up to 1.6 figures. No claim in this project depends on a
  digit at that level, but the per-dataset ranking of the four solvers can:
  where two of them differ only in the last digits, which one is "most accurate"
  changes from host to host. The table therefore records the host that produced
  it, and v0.1.0's table, which did not, is kept beside it for comparison.
  *Provenance:* the `versions` and `host` blocks of
  `reproducibility/figures/nist_table2.json`; the earlier macOS table in
  `reproducibility/figures/comparison/macos-arm64/`.
- **JAX reports no parameter uncertainties.** The JAX backend returns no
  per-parameter $\sigma$ (a `None` sentinel); uncertainty-coverage metrics are computed
  only where a backend supplies $\sigma$.
- **The check of the error bars is an average over many fits.** In the run of 28 December 2026, 69.2 % of the fitted values
  lay within one reported error bar of the true value, where 68.3 % are expected. The 97.5 % interval of that share, 68.0 to 70.4 %, has to
  lie between 65.3 and 71.3 %, or the benchmark gate fails. An average can hide a wrong error bar in a small part of the cases, and errors
  that cancel between cases. The model is always the right one there and the noise is Gaussian. 82 of the 2352 fits
  did not succeed and gave no error bar; they are not part of the share. A run of 27 December 2026 had failed with 63.6 %. That check also
  counted cases without noise and used the same few noise series for all cases, so the two shares cannot be compared.
  The [Performance](performance/index.md) page shows the result of the latest run.
- **The rung itself is not a single inferential hypothesis test.** The rung is
  an ASME V&V completeness checklist, not a statistical test of the headline
  trust claim. Today's inferential tests — accuracy-parity equivalence (TOST,
  FDR-controlled; per-case), bootstrap winner-stability (per-case), $\sigma$-calibration
  coverage (W10, a CI-inclusion TOST), and speed-significance (W11, a bootstrap
  CI on the geomean speedup of the best other backend in each case) — each scope a specific claim; none of them make the
  rung itself a single unified hypothesis test of "is this report trustworthy."
