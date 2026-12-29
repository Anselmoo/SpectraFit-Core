---
icon: core/choosing-a-solver
description: Pick the case that is most like your data and see in one plot which solver fits it. A table and a section for each solver follow.
tags:
  - VarPro
  - Solvers
---

# Choosing a solver

A fit starts from your guess and changes the parameters until the curve lies on the data. The solver is the method
that does this. Pick the case that is most like yours. The buttons above the plot show what each choice does to the same data.

--8<-- "docs/includes/example-solver-choice.generated.txt"

- **Not sure? Take `"auto"`**, look at the curve, and come back if it misses something.
- **`success=True` does not prove that the curve is right.** It says that the solver could not improve it from where it was.
- **Name the solver in `FitOptions`.** Without it, `fit` uses `"lm"`. From good start values both find the same curve. If the heights start about a
  thousand times too low, `"lm"` often misses the peaks and `"auto"` finds them, as long as you set no bounds or ties ([Start values](#start-values)).

??? example "The code behind the plots"

    ```python
    --8<-- "docs/examples/solver-choice/example.py"
    ```

## If your data are counts, or were smoothed { #noise }

These two cases need another setting, and the solver can stay `"auto"`. The [table](#what-each-solver-takes) names the solvers that refuse them.

**Counts, some channels with only a few.** Set `FitOptions(solver="auto", objective="poisson")`. Pass the raw counts without `sigma`, and give the
background `min=0`. With the square root of the counts as `sigma` the peaks come out too small:

--8<-- "docs/includes/example-count-noise.generated.txt"

More on this in [Counts](../explanation/solver-selection.md#counts).

**Interpolated or smoothed data, or a detector that spreads its counts.** Neighbouring points then share noise, and the
standard errors come out too small. Give the covariance matrix of the noise as `MeasurementData(noise=BandedNoise(...))` in place of `sigma`:
see [Correlated noise](../explanation/solver-selection.md#correlated-noise).

## What each solver takes { #what-each-solver-takes }

Every solver takes bounds and `sigma`. They differ here:

| Solver | Tied parameters | Counts: `objective="poisson"` | Shared noise: `BandedNoise` | Less memory: `jacobian_mode="chunked"` |
| --- | --- | --- | --- | --- |
| `"auto"`, `"lm"`, `"trf"` | yes | yes | yes | yes |
| `"geodesic"`, `"dogleg"`, `"newton-cg"`, `"lm-legacy"` | yes | yes | yes | no |
| `"varpro"` | only two equal shape parameters | no | no | no |
| `"nnls"` | only linear ones | no | yes | no |
| `"global"` | yes | no | no | no |
| `"irls"`, `"irls:bisquare"`, `"irls:cauchy"` | yes | no | no | no |

A "no" is an error and never a silent change to another solver. `"varpro"` has [a few more limits](#varpro), such as a peak with a fixed
height and a free width. To see before a fit which solver runs, [ask `describe`](#asking-before-the-data-exist).

## Start values

A local solver goes downhill from the start you give, so start each peak near its visible maximum, with a height near that
of the data. When several heights start about a thousand times too low, such as 4 for a peak of 5000 counts, `"lm"` and `"trf"` can end in a wrong minimum with
`success=True` and a low `r_squared`, mostly with the warning `parameter_unidentified` and sometimes without one. `"auto"` does not need start heights
when it takes `"varpro"`; [`describe`](#asking-before-the-data-exist) says whether it does. To try many starts in one call, use
[`fit_multistart`](../reference/multistart.md).

## Decision guide

Each solver in detail, the usual ones first.

### `"auto"`: the first choice { #auto }

`"auto"` looks at the model and not at the data:

- **`"varpro"`** if the curve is a sum of heights times shapes, as with `gaussian`, `lorentzian` or `pseudo_voigt`, every
  node belongs to all datasets, nothing is tied, related or convolved, and no free parameter has a finite `min` or `max`,
  heights and backgrounds included. A [`ridge`](#varpro) always leads to `"varpro"`.
- **`"trf"`** otherwise, for example with a `true_voigt` or with counts. Apart from a `ridge`, a fit with any bound therefore runs on `"trf"`, which keeps every free parameter inside its box. A fit that ends with a
  [tied parameter](../explanation/parameter-model.md#bounds-of-a-tied-parameter) outside its bounds raises `SpecError`.

It never notices outliers or several minima. Name `"global"` or an `"irls"` solver yourself where the data call for it.
Which of `"varpro"` and `"trf"` is faster depends on the problem, so time both on your own data if speed matters.

### `"nnls"`: only the heights are unknown { #linear }

The curve has to be linear in everything that is free: weights of known curves, heights of peaks with fixed shapes, a `constant` or `linear` background. `"nnls"`
solves the bounded linear least-squares problem exactly, in one step and independent of the start.

- With `min=0` on the weights it is non-negative least squares[^lawson-hanson-1995], and a
  weight that does not help ends at exactly 0. It has no standard error then, and the errors of the others hold with that weight kept at 0
  ([a parameter that ends on a bound](../explanation/parameter-model.md#a-parameter-that-ends-on-a-bound)).
- It keeps to the bounds you state: a parameter without `min` may go negative.
- A tie works if it is linear, for example a last weight of `1 - a.amplitude - b.amplitude`. If the answer violates a bound of the tied parameter
  itself, the fit raises `SpecError`, as with [every solver](../explanation/parameter-model.md#bounds-of-a-tied-parameter).
- A free or tied parameter in which the curve is not linear, such as a `shift` or a `sigma`, is refused, and so are relations.

### `"irls"`: some points are far off { #outliers }

Rather than tightening bounds or removing points by hand, give points far from the curve less weight:

| Solver | Weights | For |
| --- | --- | --- |
| `"irls"` | Huber | a few mild outliers |
| `"irls:bisquare"` | Tukey bisquare | more than about 5 to 10 % bad points |
| `"irls:cauchy"` | Cauchy | very heavy tails or extreme outliers |

Datasets with different noise or units need `sigma`, or
`FitOptions(noise_scale="per_dataset")`, so that each is judged by [its own noise
level](../explanation/solver-selection.md#a-noise-level-per-dataset).

`success=True` means here that the end point is stationary for the robust problem, at the weights its own residuals give, except where the fit also
warns `parameter_unidentified` (see [Limitations](../limitations.md)). The reweighting stops
when the weights settle, at the latest after 100 passes. A fit whose weights still move by then can report
`success=False` next to a `converged_ftol` message, with the reason in
`result.stationarity`. Its parameters are those of the last pass.

### `"global"`: you do not know where the peaks are { #global }

Differential evolution searches the whole parameter space, and `"lm"` refines the best candidates. Your start values are
refined too, and the better fit is the result, also when it ends on a bound of yours. It is slower than every local
solver, so take it only when a local one would plausibly end in the wrong place.

- **Give bounds**, since they keep the search where the answer can be. On a side you leave open the search stays in a box derived from the
  data, for a centre the observed x-range. The refinement can [leave that box](../explanation/parameter-model.md#bounds-of-the-search-box), so the
  result can lie outside your data. Only your own bounds limit it.
- **Compare several runs.** A minimum can still be missed, with `success=True`: see [Comparing with a local fit](#comparing-with-a-local-fit).
- **Steer the search** with the three options in [Tuning the global search](#tuning-the-global-search).

### `"lm"` and `"trf"`: the general local solvers { #lm-and-trf }

**`"lm"`** is the Levenberg-Marquardt method[^levenberg-1944][^marquardt-1963]. It takes normal equations up to 40 free
parameters and a singular value decomposition above.

**`"trf"`** is the same method, with steps scaled by the distance to the bounds[^coleman-li-1996]. The scaling acts only on parameters with two finite
bounds, such as a centre held in a window or a mixing fraction in [0, 1]. With one-sided bounds only, `"trf"` takes the same steps as `"lm"`.

Both project trial points onto the bounds and hold a parameter there while its descent direction points out of the box. The scaling changes the path, so on a fit with
several minima the two can end in different ones; which ends lower depends on the problem and the start. `"trf"` is not a
trust-region-reflective method.

### `"varpro"`: heights solved at each step { #varpro }

Variable projection[^golub-pereyra-1973] solves the heights and backgrounds exactly at each step and searches only the
shape parameters, such as `center` and `sigma`. It needs no start heights. Name it yourself in one case above all:

**Many datasets with the same rates, centres or widths and heights of their own**, such as a map of decays, one per
wavelength. Give every dataset its nodes with a `dataset_index` and share the nonlinear
parameters through `FitGraph.parameters`. Each dataset is then projected on its own, so a step solves one small
linear problem per dataset, however many heights there are in all. The result, with its standard errors, is that of the
LM family. A free height or background that belongs to all datasets at once does not fit into this
and is refused. `"auto"` still takes `"trf"` for such a graph.

??? info "What it refuses, and how it handles bounds"

    - A tie is refused unless it sets two shape parameters equal. So is a peak whose `amplitude` is fixed while its `center` or
      `sigma` is free, and a graph with
      [operators](../reference/models/index.md#operators-convolution-and-active-backgrounds) or relations, and every function that is
      not a height times a shape. `"auto"` fits these with the LM family.
    - A `constant` or `linear` background is solved like the heights: each free parameter is one more linear
      coefficient, and a fixed one stays at its value.
    - With a finite bound on any free parameter the linear coefficients are solved by bounded-variable least
      squares (Stark and Parker 1995), and the shape parameters by the
      Levenberg-Marquardt core with projection onto the bounds, on the exact
      Golub-Pereyra Jacobian. Every result lies inside the box, and `tolerance` and
      `max_iterations` apply as for `"lm"`. `"auto"` still sends a bounded fit to `"trf"`.
    - A `kinetic_species` takes the same path, with or without bounds, since it can
      reject a step to rates that have no solution. A `kinetic_ode` is refused, since every step of the
      projection would solve its equations anew; `"auto"` takes `"trf"` for it.
    - Without bounds it computes the projected Jacobian by Kaufman's approximation[^kaufman-1975] and not the full one of
      Golub and Pereyra, following O'Leary and Rust[^oleary-rust-2013], as the `varpro` crate implements it. For a survey see
      Golub and Pereyra (2003)[^golub-pereyra-2003].

??? info "Two rates that are almost the same: `ridge`"

    If two rates are so close that the data hardly tell their species apart, the heights grow large with opposite signs.
    `FitOptions(solver="varpro", ridge=...)` adds the penalty $\lambda \sum_j c_j^2$ over all heights and backgrounds to
    the $\chi^2$ that is minimised. It is off unless you set it, because it pulls every height towards zero. The result says so in
    `result.regularisation` and gives no standard errors, since the data do not tell that bias. `"auto"` then takes `"varpro"`, and any other solver
    refuses a `ridge`.

### Four special solvers { #special-solvers }

**`"geodesic"`: many overlapping peaks, and the fit is slow or stalls.** Levenberg-Marquardt with geodesic acceleration[^transtrum-sethna-2012]
adds a second-order correction, meant for surfaces on which many combinations of parameters fit almost equally well.

**`"dogleg"`: a mildly nonlinear model with few parameters.** Powell's method[^powell-1970] goes between the Gauss-Newton and the
steepest-descent step within a trust radius. Avoid it with very many parameters or many active bounds. It forms
`JᵀJ`, which costs `O(N_residuals * N_params^2)`, and factors it in `O(N_params^3)`. `"lm"` and `"trf"` do the same up to 40 free parameters and take an SVD of `J` above
that, so they are no cheaper; `"newton-cg"` avoids both steps. Dogleg handles a
bound only by reflecting the trial point back into the box, while `"lm"` and `"trf"` hold a parameter at an active bound.

**`"newton-cg"`** (aliases `"steihaug"`, `"newton_cg"`)**: so many parameters that forming `JᵀJ` is the slow part.** Truncated conjugate
gradients[^steihaug-1983][^toint-1981] compute `J` but never form `JᵀJ`. Each step of the inner loop costs
`O(N_residuals * N_params)`, against `O(N_residuals * N_params^2)` to form `JᵀJ` and
`O(N_params^3)` to factor it. It gains only while the inner loop needs far fewer steps than there are
parameters. An ill-conditioned problem needs more of them, so this method is no remedy for bad conditioning. On a small
problem the inner loop is pure overhead against the direct solve of `"lm"` or `"dogleg"`.

**`"lm-legacy"`: a cross-check.** The earlier Levenberg-Marquardt implementation, on nalgebra. It is slower than `"lm"` and
exists so that results can be compared with an independent implementation.

## Comparing with a local fit

`"global"` refines the best of a random population and your own start values. A lower minimum can still be missed, and
`success=True` says only that the fit ended in a minimum. It can end above `"lm"` from your start only where that fit leaves a parameter
undetermined, or where `max_nfev` leaves no evaluations for the start. Run `"global"` with a few seeds, `"lm"` as well, and keep the lowest:

```python
from spectrafit_core import FitOptions, fit

runs = [fit(graph, data, FitOptions(solver="lm"))]
runs += [fit(graph, data, FitOptions(solver="global", seed=seed)) for seed in range(5)]
best = min((run for run in runs if run.success), key=lambda run: run.aic)
```

## Tuning the global search

These options belong to `"global"` alone; every other solver refuses them, `"auto"` included.

- **`de_update="generational"`** evaluates all candidates of a generation in parallel. By default a better
  trial replaces its candidate at once and later trials build on it, so the candidates have to wait for one
  another. The parallel search pays when one evaluation of the model takes long: many points, or an
  expensive kernel. The two take different ways for the same `seed`, but each gives the same bits with
  any number of `threads`. `result.global_algorithm` names the one that ran.
- **`de_init=rows`** replaces the random first population by your own: at least 4 rows, one value for each free
  parameter in the order of `describe(...).free_order`. Give rows that differ in every parameter, since
  the search moves only along differences between them. For comparison, a random population has
  15 rows for each parameter. A graph with relations is refused.
- **`de_refine_top_k=3`** lists up to three distinct minima in `result.minima`, the result itself first. Two peaks
  with the same bounds have a minimum for each way to name them, with the same $\chi^2$. The list also shows a
  second explanation of the data that is nearly as good. To get the standard errors of each, fit from them:

```python
from spectrafit_core import FitOptions, fit
from spectrafit_core.multistart import fit_multistart

result = fit(graph, data, FitOptions(solver="global", seed=1, de_refine_top_k=3))
starts = [[row.parameters[key] for key in result.covariance_param_order] for row in result.minima]
full = fit_multistart(graph, starts, data)
```

`full.rows` has one outcome for each start: see [Multi-start fit](../reference/multistart.md).

A minimum missing from the list may still exist: only the 12 best candidates and your start are refined, or
`de_refine_top_k` candidates if that is more. An order between the peaks
([relations](../explanation/parameter-model.md)) removes the exchanged namings altogether.

## Tuning trust-region behavior

For `"dogleg"` and `"newton-cg"`, three additional `FitOptions` fields tune
the trust-region mechanics directly. Each is a power-user knob for
research/debugging on ill-conditioned problems — leave all three `None`
unless you have a specific reason to override the library defaults.

### `delta0` — initial trust-region radius

`None` (the default) derives the starting radius from the initial
scaled-gradient norm, which tracks the problem's own scale instead of an
arbitrary constant. Set this explicitly only if you already know a good
starting radius for your problem (e.g. from a prior fit of similar data)
and want to skip the derivation.

### `max_delta` — hard upper bound on the radius

Default 1000. The trust radius never grows past this value, no matter how
well steps are being accepted. Lower it if early iterations are taking
wildly oversized, wasted steps on a well-behaved problem; raise it only if
you've confirmed the default is truncating radius growth on a problem that
would otherwise converge faster.

### `eta` — step-acceptance threshold

Default $10^{-4}$. A proposed step is accepted when the ratio of actual to
predicted cost reduction exceeds `eta`. Lower values accept smaller
improvements faster but less robustly (more accepted steps that barely
help); higher values are stricter and more conservative.

Must be in `[0, 0.25)`. The trust-region radius only shrinks when that ratio
is below `0.25`, so an `eta` at or above `0.25` would open a band in which a
step is rejected without shrinking the radius — the solver could then spin
at an unchanged radius until it exhausts its evaluation budget instead of
failing cleanly. `eta >= 0.25` is rejected with an error on both the Python
and JSON/Rust entry points.

!!! tip "When to touch these at all"

    Almost never. They exist for two situations: (1) diagnosing why a fit on a
    genuinely ill-conditioned or sloppy problem converges slowly or stalls, and
    (2) matching a specific published trust-region configuration for a
    reproducibility comparison. Changing them on a well-conditioned problem is
    unlikely to help and can mask a modeling issue that a solver switch (see the
    [decision guide](#decision-guide) above) would actually fix.

## Asking before the data exist

`describe` says what a fit would do from the graph, the options and the number
of points, without data and without evaluating a model:

```python
from spectrafit_core import FitGraph, FitOptions, describe, gaussian

graph = FitGraph(nodes=[gaussian("peak", amplitude=1.0, center=0.0, sigma=1.0)])
plan = describe(graph, [200], options=FitOptions(solver="auto"))
plan.solver, plan.solver_reason  # the solver "auto" takes, and why
plan.free_order, plan.dof  # as in the result of the fit
```

The engine asks the same routine for a fit, so the solver named here is the one
that runs. A request with an entry in `plan.problems` cannot be fitted. The
reverse is not promised: a fit can still refuse for a reason that shows only in
the data or while it runs, such as values that are not finite or, with a noise
level per dataset, a dataset with fewer than 2 spare points. Give the graph as a dictionary or as JSON text to get every
mistake in it at once, in `plan.problems`, instead of an error for the first.

## Limiting the work of a fit

`FitOptions(budget=Budget(max_iter=..., max_nfev=...))` limits a whole call:
`max_iter` the accepted steps, `max_nfev` the evaluations of the model over the
data. A fit that needs more ends with `termination="budget_exhausted"` and
`success=False`, at the best point it has:

```python
from spectrafit_core import Budget, FitOptions

options = FitOptions(solver="trf", budget=Budget(max_iter=50, max_nfev=500))
```

Test `termination`. The `message` of such a fit reads `max_iterations`, whichever of the two limits ended it.

The passes of `"irls"`, the repetitions for estimated noise levels and the
refinements of `"global"` share the one budget. `max_iterations` still works
but is deprecated: despite its name it limits evaluations, to
`max_iterations` × (number of free parameters + 1), and separately
for each pass.

## Forcing a finite-difference Jacobian

`FitOptions(jacobian="finite_difference")` replaces every kernel's Jacobian with
the forward difference of the weighted residual vector: one extra residual
evaluation per free parameter. MINPACK `lmdif` (and so lmfit's `leastsq`) uses
the same forward difference with its own step, `sqrt(epsfcn) * |theta|`. The
default, `"analytic"`, uses each kernel's own Jacobian, and the exact chain rule
through ties.

The step is `sqrt(eps)` times the length over which the curve changes with the
parameter: the width for a position or a width, the parameter's own size for a
rate or an exponent, and at least the range of the data for a height or
another parameter the curve is linear in. A narrow peak has the same step at
position 7100 as at 0, and its columns are good to about $10^{-7}$. Three cases are less
exact. A position that a tie moves is rounded after the step: at position 7100 and
width 0.01 its column is good to about $10^{-5}$. A small peak on a large
background, or a rate near 0, changes the curve by little more than its rounding.
Such a step is taken once more, up to 8000 times as long. A height near 0 that feeds a
nonlinear tie has only its own size as a length.

The option exists to measure how much of the solver's speed comes from the
analytic Jacobians: the benchmark runs it as the opt-in backend
`spectrafit_fd` (`--backends spectrafit,spectrafit_fd,lmfit`). It is honoured by
`"lm"`, `"lm-legacy"`, `"trf"`, `"geodesic"`, `"dogleg"`, `"newton-cg"`,
`"irls"` and the refinement step of `"global"`. `"varpro"` differentiates its
basis functions itself and rejects the option, and so does `"nnls"`; `"auto"` does not route to VarPro
while it is set. There is no reason to set it for an ordinary fit.

## Fitting more points than memory

A fit holds the Jacobian, 8 bytes for each point and free parameter: 160 MB for a million points and 20 parameters,
and several times that when the standard errors are worked out. With `jacobian_mode="chunked"` it forms the rows
of 4096 points at a time and keeps only sums and triangular factors of the size of the parameters:

```python
result, best_fit = fit_fast(graph, data, FitOptions(jacobian_mode="chunked"))
```

Take `fit_fast` for this and not `fit`. The result of `fit` also lists the residuals, the first curve and the curve of
every node at all points, and with that many points they need as much memory as the Jacobian that was saved. `fit_fast`
leaves them out and returns the fitted curve as an array. For a million points, 20 parameters and seven nodes, the peak
over the memory held before the fit was:

| | `"dense"` | `"chunked"` |
| --- | --- | --- |
| `fit` | 1070 MB | 1071 MB |
| `fit_fast` | 1070 MB | 271 MB |

Fewer points save less, since the buffers of the threads stay the same: with 300,000 points and 15 parameters `"chunked"`
needed about half the memory of `"dense"`.

!!! note "Address space on x86 processors"

    The matrix library reserves a work buffer for each thread that multiplies large matrices. Its size follows from the
    cache of the processor and not from the data: 67 MB on one of our test machines and 1 GB on another, with every
    `jacobian_mode`. The operating system provides memory only for the part that is written, so the buffer raises the
    address space of the process (`VIRT` in `top`) far more than the memory in use (`RES`). Where the address space
    itself is limited, for example by `ulimit -v`, leave room for one buffer per thread or set a lower `threads`.

- The steps come from $J^\mathsf{T} J$ and $J^\mathsf{T} r$, added up over the chunks. The standard errors, the rank and the
  test of a stationary end point come from a QR factorisation of the chunks, since $J^\mathsf{T} J$ alone would lose half
  of the digits.
- The result is the same bit for bit on any number of threads, and agrees with that of the dense fit to rounding where
  the data determine the parameters. Where rounding decides between two minima the two can end in different ones, as two
  dense fits can whose data differ in the last digit.
- It works for `lm`, `trf` and `auto`, which then takes `trf`, with up to 40 free parameters. Above 40 a dense fit
  takes its steps from the singular values of all rows, and the chunked one raises `SpecError` with the kind
  `chunked_unsupported_svd`.
- Every node has to belong to all datasets. One with a `dataset_index` raises the kind `chunked_unsupported_scoped`.
- What needs all rows at once is refused, for example `return_leverage`, `objective="poisson"` and correlated noise. Nothing
  falls back to the dense fit in silence.

### Many datasets with parameters of their own

In a joint fit of 200 datasets with five parameters each and ten shared ones, almost all of the Jacobian is zero: the
parameters of one dataset do nothing in the others. `jacobian_mode="block_arrow"` uses that:

```python
result, best_fit = fit_fast(graph, datasets, FitOptions(jacobian_mode="block_arrow"))
```

Here too `fit` works, but lists the curve of every node at the points of all datasets and needs far more memory.

- It forms the rows of a dataset with the columns that act there, and a step solves for the parameters of one
  dataset after the other. There is no limit of 40 parameters.
- Each free parameter belongs to a node with a `dataset_index` or to one without, which acts on every dataset. A graph
  with ties, with a parameter that several nodes share, or without a node of one dataset raises the kind
  `block_arrow_unsupported`.
- The options it refuses are those of `"chunked"`, and the result agrees with that of the dense fit as closely.
- The standard errors still need singular values of a matrix with one row and column for each free parameter. With thousands
  of them that can take longer than the fit.

## Next steps

- **See two solvers on the same data** — [VarPro vs. Levenberg-Marquardt](../tutorials/gallery/varpro_vs_lm.md)
  fits the same problem both ways so you can compare the numbers `"auto"`'s
  routing would only show you one side of.
- **Escaping local minima** — [Escaping local minima with the global solver](../tutorials/gallery/global_optimizer.md)
  walks the `"global"` differential-evolution strategy mentioned above in a
  worked example.
- **Understand the statistics a solver's output carries** — [What the numbers of a fit mean](../explanation/solver-selection.md)
  covers what `stderr`/`cov` mean and when they come back `None`.

[^lawson-hanson-1995]: Lawson, C.L. & Hanson, R.J. (1995). *Solving Least Squares Problems*,
    ch. 23. SIAM Classics in Applied Mathematics 15. https://doi.org/10.1137/1.9781611971217
[^coleman-li-1996]: Coleman, T.F. & Li, Y. (1996). "An interior trust region approach for
    nonlinear minimization subject to bounds." *SIAM Journal on Optimization*,
    6(2), 418–445. [10.1137/0806023](https://doi.org/10.1137/0806023).
[^golub-pereyra-1973]: Golub, G. H. & Pereyra, V. (1973). "The Differentiation of
    Pseudo-Inverses and Nonlinear Least Squares Problems Whose Variables
    Separate." *SIAM Journal on Numerical Analysis* 10(2), 413–432.
    [10.1137/0710036](https://doi.org/10.1137/0710036).
[^golub-pereyra-2003]: Golub, G. & Pereyra, V. (2003). "Separable nonlinear least squares: the
    variable projection method and its applications." *Inverse Problems*
    19(2), R1–R26. [10.1088/0266-5611/19/2/201](https://doi.org/10.1088/0266-5611/19/2/201).
[^kaufman-1975]: Kaufman, L. (1975). "A variable projection method for solving separable
    nonlinear least squares problems." *BIT* 15(1), 49–57.
    [10.1007/bf01932995](https://doi.org/10.1007/bf01932995).
[^levenberg-1944]: Levenberg, K. (1944). "A method for the solution of certain non-linear
    problems in least squares." *Quarterly of Applied Mathematics* 2(2),
    164–168. [10.1090/qam/10666](https://doi.org/10.1090/qam/10666).
[^marquardt-1963]: Marquardt, D. W. (1963). "An Algorithm for Least-Squares Estimation of
    Nonlinear Parameters." *Journal of the Society for Industrial and
    Applied Mathematics* 11(2), 431–441.
    [10.1137/0111030](https://doi.org/10.1137/0111030).
[^oleary-rust-2013]: O'Leary, D. P. & Rust, B. W. (2013). "Variable projection for nonlinear
    least squares problems." *Computational Optimization and Applications*
    54(3), 579–593. [10.1007/s10589-012-9492-9](https://doi.org/10.1007/s10589-012-9492-9).
[^powell-1970]: Powell, M.J.D. (1970). "A new algorithm for unconstrained optimization."
    In *Nonlinear Programming* (Rosen, Mangasarian, Ritter, eds.), Academic
    Press, 31–66.
[^steihaug-1983]: Steihaug, T. (1983). "The conjugate gradient method and trust regions in
    large scale optimization." *SIAM Journal on Numerical Analysis*, 20(3),
    626–637. [10.1137/0720042](https://doi.org/10.1137/0720042).
[^toint-1981]: Toint, Ph. L. (1981). "Towards an efficient sparsity exploiting Newton
    method for minimization." In *Sparse Matrices and Their Uses* (Duff, ed.),
    Academic Press, 57–88.
[^transtrum-sethna-2012]: Transtrum, M.K. & Sethna, J.P. (2012). "Geodesic acceleration and the
    small-curvature approximation for nonlinear least squares."
    [arXiv:1207.4999](https://arxiv.org/abs/1207.4999).
    [10.48550/arXiv.1207.4999](https://doi.org/10.48550/arXiv.1207.4999).
