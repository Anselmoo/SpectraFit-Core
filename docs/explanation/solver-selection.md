---
icon: lucide/route
description: What chi2, reduced_chi2, AIC, BIC, R² and the standard errors of a fit say, which of them depend on the errors you give, and how each is computed.
tags:
  - Uncertainty
  - Solvers
  - Rust
---

# What the numbers of a fit mean

A fit reports numbers such as `reduced_chi2`, `aic` and a standard error for each parameter:

| Number | What it tells you | Mind |
| --- | --- | --- |
| `reduced_chi2` | with given errors: how large the residuals are, measured in these errors | without `sigma` it is the variance of the noise, in the units of `y` squared |
| `stderr` | how far the parameter would scatter if you measured again | `None` where the data do not determine it, and on a bound |
| `aic`, `bic` | which of several plausible models fits the same data better; lower is better | only for the same data and the same `noise_model` |
| `r_squared` | the share of the scatter of `y` that the curve explains | a high value does not prove the model; for constant `y` it is 1 when the curve meets the data and 0 otherwise |

They depend on what you told the fit about the noise. The result names the case in `noise_model`:

| What you gave | `noise_model` | `reduced_chi2` near 1 |
| --- | --- | --- |
| nothing | `scale_from_residuals` | means nothing: it is the variance of the noise |
| `sigma` for every dataset | `known_sigma` | is good |
| [counts](#counts) with `objective="poisson"` | `poisson` | is good, from about 5 counts per bin |
| [`BandedNoise`](#correlated-noise), as neighbouring points share noise | `banded` | is good |

Several datasets can also have [a noise level each](#a-noise-level-per-dataset). For which solver to take, see
[Choosing a solver](../how-to/choosing-a-solver.md).

## How far to trust a standard error

--8<-- "docs/includes/example-noise-choice.generated.txt"

??? example "The code of this simulation"

    ```python
    --8<-- "docs/examples/noise-choice/example.py"
    ```

!!! warning "What these statistics assume, and what they are not"

    Every formula on this page is inference about the fit only under the assumption
    that the residuals are independent and normally distributed around the
    model with the stated (or estimated) `sigma` — correlated noise that you do not
    state ([Correlated noise](#correlated-noise)), a wrong baseline,
    non-Gaussian detector statistics, or a misspecified model all break that
    assumption silently; nothing here checks it for you.

    **AIC/BIC compare models fit to the *same* data** (same `N_points`, same
    weighting) among *plausible* candidates — they are not a general "lower is
    always better" score, and not a substitute for checking whether a
    component belongs in the model at all. An information criterion scores
    the optimum a solver actually reached, not
    the model in the abstract, so a bad seed or a solver stuck in a local
    minimum can make a real component look statistically unnecessary. Treat
    AIC/BIC here as an ablation check on a component list you already trust
    from the physics, not as an automatic peak-count selector. The gallery's
    [misspecified-model page](../tutorials/gallery/misspecified_model.md) shows
    the same failure end to end, on data you can download and refit.

    `stderr`/`cov` can be `None` rather than a number when the Jacobian is
    empty, rank-deficient, or otherwise ill-conditioned (typically
    overlapping/redundant peaks, or a parameter that barely moves the model)
    — see [Confidence Intervals](../tutorials/gallery/confidence_intervals.md)
    for what to check before building a confidence interval (CI) from it.

## Post-fit statistics

`chi2`, `reduced_chi2`, `aic` and `bic` depend on whether you gave the
measurement errors. `FitResult.noise_model` says which case a result is:

| `noise_model` | `sigma` given on | $\chi^2$ | deviance $D$ |
| --- | --- | --- | --- |
| `known_sigma` | every dataset | $\sum_i \big((y_i - f(x_i))/\sigma_i\big)^2$ | $\chi^2$ |
| `scale_from_residuals` | no dataset | $\mathrm{rss}$ | $N_{\text{points}} \ln(\mathrm{rss} / N_{\text{points}})$ |
| `partial_sigma_scaled` | some datasets | that of the datasets with `sigma` | $\chi^2 + \sum_u N_u \ln(\mathrm{rss}_u / N_u)$ |
| `scale_per_dataset` | none of several datasets, with `noise_scale="per_dataset"` | $\mathrm{rss}$ | $\sum_u N_u \ln(\mathrm{rss}_u / N_u)$ |
| `poisson` | none, with `objective="poisson"` | $2 \sum_i \big(m_i - y_i + y_i \ln(y_i / m_i)\big)$ | $\chi^2$ |
| `banded` | `noise` on at least one, `sigma` on the others | $r^T \Sigma^{-1} r$ | $\chi^2$ |

$m_i = f(x_i)$ is the curve at a bin with $y_i$ counts ([below](#counts)). $\Sigma$ is the covariance matrix of
the noise and $r$ the residuals ([below](#correlated-noise)). The other sums run over the datasets $u$ without `sigma`, which have a noise level of their
own with `partial_sigma_scaled` and `scale_per_dataset` ([below](#a-noise-level-per-dataset)). The robust weights of
`irls` enter none of these numbers. A stored result can also hold `partial_sigma`: unreleased
development builds wrote it, with `sigma` on some datasets and the statistics of `scale_from_residuals`.

The `sigma` you give are read as absolute errors, and the standard errors, AIC and BIC rely on that.
If you only know relative errors, leave `sigma` out (all points then count equally), or read the
standard errors, AIC and BIC with that in mind.

The residual sum of squares `rss` is reported in every case:

$$
\mathrm{rss} = \sum_i (y_i - f(x_i))^2
$$

!!! note "When a reduced chi-squared near 1 means a good fit"

    Only with `known_sigma` and `banded`, with `partial_sigma_scaled` for the datasets that
    carry `sigma`, and with `poisson` from about 5 counts per bin on. The residuals are then measured in units of your
    errors, and a value near 1 says that they are as large as the errors.
    Without `sigma`, `reduced_chi2` is the residual sum of squares per degree of
    freedom, $\mathrm{rss} / \mathrm{DOF}$, in the units of `y` squared. It estimates
    the variance of the noise and is not to be compared with 1. The same holds with
    `scale_per_dataset`, where `chi2` is `rss` too. When no
    dataset has `sigma`, `residual_variance` holds the same number under a name that says so. See
    [Sigma-Weighted Fitting](../tutorials/gallery/weighted_fitting.md).

!!! note "Which results compare"

    The deviance leaves out constants of the data and of `sigma`, so compare
    AIC and BIC only between results of the same data and the same
    `noise_model`. A noise level that is estimated from the residuals does not count as
    a parameter. Every solver gives the same numbers for the same parameters:
    the robust weights of `irls` stay out of them, and the linear parameters
    that `varpro` projects out count in $N_{\text{free}}$.

**Degrees of freedom (DOF).** $N = N_{\text{points}}$ counts the points the fit used; masked
points are left out. $p = N_{\text{free}}$ counts the free parameters. A fixed or tied parameter
does not count. A parameter that ends on a bound does, and so do the linear parameters that
`varpro` projects out. In a global fit, $N$ is the sum over all datasets and a shared parameter
counts once.

$$
\mathrm{DOF} = \max(N - p,\ 1)
\qquad
\chi^2_{\text{reduced}} = \chi^2 / \mathrm{DOF}
$$

**Residual variance.** Without any `sigma` (`scale_from_residuals`, `scale_per_dataset`), `residual_variance` is
the variance of the noise estimated from the residuals of all used points together:

$$
s^2 = \mathrm{rss} / (N - p)
$$

It has the units of `y` squared. Its root is the residual standard deviation, as
[NIST](https://www.itl.nist.gov/div898/handbook/pmd/section4/pmd431.htm) defines it. The number is the one in
`reduced_chi2`, which stays; the name says what it is. It is `None` for $N \le p$, where nothing is left to
estimate it from, and as soon as one dataset has `sigma`. With `scale_per_dataset` it is a pooled value; the level
of each dataset is `noise_scale` in `dataset_slices`. The standard errors of `irls` use a robust scale instead.

With `partial_sigma_scaled`, where $\chi^2$ covers the datasets with `sigma` only, the divisor is the sum of
the redundancies of these datasets, defined like $r_u$ [below](#a-noise-level-per-dataset), at least 1, in place of the DOF.

$$
\mathrm{AIC} = D + 2 p
\qquad
\mathrm{BIC} = D + p \ln N
$$

$D$ is the deviance from the table above. So with `sigma` on every dataset
$\mathrm{AIC} = \chi^2 + 2p$, and without any `sigma` $\mathrm{AIC} = N \ln(\mathrm{rss}/N) + 2p$. To stay
finite for a perfect fit, the common-level deviance takes $\mathrm{rss}$ as at least $10^{-30}$, and a
level per dataset takes $\mathrm{rss}_u$ as at least the smallest normal floating-point number. AIC and
BIC mean nothing when the model reproduces the data exactly.

$$
R^2 = 1 - \mathrm{rss} \Big/ \sum_i (y_i - \bar{y})^2
$$

For `y` that is constant to rounding, `r_squared` is 1 when the curve meets the data within the `tolerance` of the fit, at most $10^{-6}$ relative to the data, and 0 for every other curve. A statistic that is not finite is `NaN` (`null` in JSON).

### Covariance and standard errors

$J$ is the Jacobian of the model at the end point, and $J_w$ has the rows $J[i,:] / \sigma_i$.
The standard error of parameter $j$ is $\sqrt{\mathrm{cov}[j,j]}$.

| Case | Covariance |
| --- | --- |
| `sigma` on every dataset | $(J_w^T J_w)^{-1}$, not scaled by the reduced $\chi^2$ |
| no `sigma`, one common level | $(J^T J)^{-1}\, \mathrm{rss} / \max(N - h - k,\ 1)$ |
| a level per dataset (`partial_sigma_scaled`, `scale_per_dataset`) | $(J_w^T J_w)^{-1}$, with $s_u$ in place of $\sigma_i$ for the datasets without `sigma`; no further factor |
| counts (`poisson`) | $\big(\sum_i \nabla m_i \nabla m_i^T / m_i\big)^{-1}$, the inverse Fisher information; not scaled |
| correlated noise (`banded`) | $(J^T \Sigma^{-1} J)^{-1}$; not scaled |
| `irls`, `sigma` on every dataset | $(J_w^T J_w)^{-1}$, with the rows also multiplied by $\sqrt{w_i}$, the robust weights of the last pass |
| `irls`, one common level | Huber's robust covariance, see below |
| `irls`, a level per dataset | the same for several sources of noise, see below |

$h$ is the number of parameters on a bound, and $k$ is the numerical rank of the Jacobian of the
others. With full rank, $N - h - k = N - p$, so the factor is $\mathrm{rss} / \mathrm{DOF}$.

For `irls` with one common level, with the unweighted $J$, the robust scale $s$, $u_i = (y_i - f(x_i))/s$
and the weight function $\psi$:

$$
\mathrm{cov} = K^2 s^2\, \frac{\sum_i \psi(u_i)^2 / \max(N - h - k,\ 1)}{\big(\sum_i \psi'(u_i) / N\big)^2}\, (J^T J)^{-1},
\qquad
K = 1 + \frac{k}{N}\, \frac{\mathrm{var}(\psi')}{\mathrm{mean}(\psi')^2}
$$

With a level per dataset the datasets with `sigma` together are one source of noise, and each of the others is one more. For a source $g$ with
$n_g$ points, let $\tau_i$ be the `sigma` of a point or the robust level of its dataset, and
$a_g = \mathrm{mean}(\psi')$ over its points:

$$
\mathrm{cov} = A^{-1} B A^{-1},
\qquad
A = \sum_g a_g \sum_{i \in g} q_i \frac{J_i^T J_i}{\tau_i^2},
\qquad
B = \sum_g \frac{K_g^2 \sum_{i \in g} \psi(u_i)^2}{r_g} \sum_{i \in g} q_i \frac{J_i^T J_i}{\tau_i^2}
$$

$r_g$ is the redundancy of the dataset, and $K_g$ is $K$ with $1 - r_g/n_g$ in place of $k/N$. For the datasets with `sigma`, $n_g$ replaces $r_g$ in
$B$, since their errors are given and not estimated. $q_i$ is 1 in a dataset without `sigma`, and the robust weight of the point over the mean weight of
its source in the others, so that a rejected point with a `sigma` stated far too small does not shrink the errors. For one dataset without `sigma` this is the formula above.

The inverse is computed from a singular value decomposition, never from $J^T J$ itself. Where the
Jacobian is rank-deficient, it is the pseudo-inverse: a parameter the data do not determine has no
standard error, and the result warns `parameter_unidentified` (or `covariance_ill_conditioned`).
A parameter on a bound has no standard error either, and the covariance of the others holds it
fixed. A fit whose end point is not stationary reports no standard errors and no covariance, and its free
parameters have the `stderr_reason` `"not_stationary"` unless they are on a bound or held by a relation.

### As many free parameters as points, or more

For $N \le p$ no point is left over to estimate anything from. The fit does not refuse it:

- The DOF is set to 1, and the result warns `dof_clamped`. `reduced_chi2` then equals `chi2` and has no
  meaning; `residual_variance` is `None`.
- Without `sigma`, the factor of the covariance has no basis. Where $N = p$ and the model reproduces
  the data, the residuals are at round-off level, and so are the standard errors: they do not say
  that the parameters are well known. `irls` withholds them there and warns
  `covariance_ill_conditioned`.
- With `sigma`, the covariance needs no estimate of the noise, and the standard errors of
  parameters that the data determine stay meaningful.
- For $N < p$ some parameters are not determined. They have no standard error and are named in a
  warning.

A level per dataset is refused with `too_few_spare_points` when a dataset has fewer than 2 spare points.

### Counts { #counts }

A detector that counts gives numbers that scatter around the curve $m_i$ with the variance $m_i$.
`FitOptions(objective="poisson")` fits them by the largest Poisson likelihood, which minimises the deviance

$$
D = 2 \sum_i \big(m_i - y_i + y_i \ln(y_i / m_i)\big)
$$

This is Cash's statistic[^cash-1979] $2 \sum_i (m_i - y_i \ln m_i)$ less a constant of the data; an empty bin adds
$2 m_i$. Least squares with $\sigma_i = \sqrt{\max(y_i, 1)}$ is a poor stand-in: a bin that happens
to be low gets a small error and pulls the curve down. For a Gaussian 20 channels wide on a background of 1 count,
2000 simulated spectra of 200 channels give this mean error of the area:

| counts at the maximum | least squares with $\sigma_i = \sqrt{\max(y_i, 1)}$ | `objective="poisson"` |
| --- | --- | --- |
| 5 | −25.5 % | +0.4 ± 0.2 % |
| 20 | −8.3 % | −0.2 ± 0.1 % |
| 100 | −1.8 % | 0.0 ± 0.03 % |

The fit repeats weighted least-squares fits with the variances of the curve before, until the curve moves by less than
$10^{-7}$ standard errors. What the result says is then about the likelihood:

- `chi2` is $D$, and `aic` and `bic` add their penalties to it. `reduced_chi2` is near 1 for a good fit only where the curve has about 5 counts per
  bin or more. `rss` stays the plain sum of squares, and `residual_variance` is `None`.
- The covariance is the inverse Fisher information at the solution. It needs no `sigma` and no scale from the residuals.
- `success` and `stationarity` judge the gradient of $D$, not that of a sum of squares.
- `leverage` and `jacobian` have the rows $\nabla m_i / \sqrt{m_i}$. `bands` takes the normal quantile; a band for new counts
  needs their `sigma`.
- There is no `cost_history`, and the counters are those of all passes together.

The counts have to be what was counted: whole numbers of at least 0. A subtracted background or a division by the
measuring time changes the variance, so such values are refused with the kind `not_a_count`; fit the background as a part of
the model instead. `sigma`, `noise_scale="per_dataset"` and `ridge` are refused as well.

The curve cannot be below 0. A step that leads there is shortened, and a start below 0 is
replaced by the end of a least-squares fit from it. If that is below 0 too, the fit raises `curve_not_positive`. Where
empty bins pull a background towards 0 and beyond, give it `min=0`: it then ends on its bound and the other parameters
keep their standard errors. Without the bound the fit goes on until the curve is 0 at an empty bin. That is a limit and no
maximum of the likelihood, so it gives no standard errors and warns `covariance_ill_conditioned`. The way there is slow, and a few
of these fits stop before its end with `success=False`; more of them do with `"lm-legacy"`, `"geodesic"`, `"dogleg"` and `"newton-cg"`
than with `"lm"` and `"trf"`. Their statistics are finite and those of the curve they stop at.

### Correlated noise { #correlated-noise }

Interpolation onto another grid, smoothing, and a detector that spreads a count over several channels give
neighbouring points a part of the same noise. A fit that takes the points as independent then reports standard errors
that are too small. For a peak interpolated half a step off, one standard error of the width covered the truth in 51 % of
2000 simulated spectra instead of 68 %. With the covariance matrix it was 66 % ([figure](#how-far-to-trust-a-standard-error)).

Give the covariance matrix $\Sigma$ in place of `sigma`, by its diagonals:

```python
import numpy as np
from spectrafit_core import BandedNoise, MeasurementData

# Each new point is the mean of two neighbours of the measured ones, whose error is 0.05.
weights = 0.5 * (np.eye(99, 100) + np.eye(99, 100, 1))
covariance = 0.05**2 * weights @ weights.T
noise = BandedNoise(bandwidth=1, diagonals=[np.diag(covariance, -d) for d in range(2)])
data = MeasurementData(x=weights @ x, y=weights @ y, noise=noise)
```

The fit minimises $r^T \Sigma^{-1} r$ (generalised least squares, Aitken 1936). With the Cholesky factor
$\Sigma = L L^T$ it is an ordinary fit of the whitened residuals $L^{-1} r$ and derivatives $L^{-1} J$, whose noise is
independent. For $N$ points and a bandwidth $b$ the factor takes $N b (b + 1) / 2$ multiply-adds and
each whitened column about $N b$.

- `lm`, `lm-legacy`, `trf`, `geodesic`, `dogleg`, `newton-cg` and `nnls` take such data, and `auto` runs `trf`. `varpro`, `irls` and `global` refuse
  them, as do `return_leverage`, `objective="poisson"` and `fit_batch(align=...)`.
- A bandwidth of 0 is the same as `sigma` with the roots of the variances, with every solver, and the result says `known_sigma`.
  Only `fit_batch(align=...)` refuses it too: give `sigma` there.
- Several datasets have a matrix each and are independent of each other. In a fit with one of them, every other dataset needs `sigma` or
  `noise` too.
- A masked point leaves with its row and column. Points on both sides of a gap keep the covariance they have.
- $\Sigma$ is taken as known, like `sigma`: the standard errors are not scaled by the reduced $\chi^2$.
- `return_jacobian` gives the rows of $L^{-1} J$.

!!! warning "Smoothed data"

    Smoothing takes away noise that $\Sigma^{-1}$ then has to put back. `kappa_lower_bound` says how close the correlation
    matrix is to a singular one, by its condition number. For 100 points interpolated half a step off it is 4000, for a Gaussian
    smoothing with a width of 1 point 5000, and with 2 points already $10^{12}$ (weights cut at 4 widths and normalised again at the ends). Above $10^8$ the result warns
    `noise_ill_conditioned`, above $10^{12}$ the fit is refused. Fit the data as they were before they were
    smoothed. The number is an estimate from below: a few steps of the power method and of the inverse iteration give the
    largest and the smallest eigenvalue, and it can be some per cent too small.

### A noise level per dataset

A dataset without `sigma` in a fit where others carry one needs a noise level, or its points
have no weight that means anything. The fit estimates it from the residuals of that
dataset:

$$
s_u = \sqrt{\mathrm{rss}_u / r_u}, \qquad r_u = N_u - \sum_{i \in u} h_i
$$

$h_i$ is the leverage of point $i$ in the weighted fit, so the redundancy $r_u$ counts the points of the
dataset that are left over after its share of the parameters. A parameter on a bound counts like a
free one, as it does in the degrees of freedom. With a single dataset $s_u^2$ is the
usual $\mathrm{rss} / \mathrm{DOF}$. For a linear model the settled levels are the restricted maximum-likelihood
estimate (H. D. Patterson and R. Thompson, *Biometrika* 58, 545–554, 1971,
[doi:10.1093/biomet/58.3.545](https://doi.org/10.1093/biomet/58.3.545)), for other models to first order. The fit weights the points of $u$ by $1/s_u$ and is repeated until
the levels settle, and the covariance is $(J_w^T J_w)^{-1}$ with $J_w[i,:] = J[i,:] / s_u$ there. Values
and standard errors of shared parameters then do not depend on the units of any dataset.

`irls` estimates a robust level, so that outliers do not raise it:

$$
s_u = \frac{\mathrm{median}\,|r_i|}{0.6745} \sqrt{\frac{N_u}{r_u}}
$$

The leverages in $r_u$ are those without the robust weights. The levels settle together with the
weights. What the weights see is the residual over its level. For datasets with `sigma` it is the residual over
`sigma`, divided by one robust scale of these quotients over all such datasets. That scale decides
only which points count as outliers: the `sigma` remain the noise in the standard errors.

When no dataset carries `sigma`, one common noise level is the default. It is right when the datasets share a unit and an accuracy. Ask for one per
dataset when they do not:

```python
result = fit(graph, datasets, FitOptions(noise_scale="per_dataset"))
for index, piece in enumerate(result.dataset_slices):
    print(index, piece.noise_scale, piece.redundancy, piece.rss)
```

`chi2` and `reduced_chi2` leave these datasets out when others carry `sigma`: at its
estimated level the $\chi^2$ of a dataset is its redundancy, whatever the fit (with `irls` it is larger when there are outliers). Such a `chi2` covers fewer
points than that of a fit where every dataset has `sigma`, and the two do not compare. To compare fits of the same
data, rows of a multi-start fit for example, use `aic`. The level of a dataset enters it at the most likely
value for the fitted parameters, $\mathrm{rss}_u/N_u$, and is not counted as a parameter.

**Few points.**

- The uncertainty of $s_u$ is left out of the standard errors. In simulations with 500 draws
  per case the 68 % intervals covered 59 to 64 % at 3 to 8 spare points and 66 to 68 % from 11 on. Below
  10 the result warns `noise_scale_uncertain`. Below 2 the fit is refused with a `SpecError` of kind
  `too_few_spare_points`: the level can then fall to a few per cent of the truth.
- [`bands`](../reference/python/core-api.md) takes the t quantile with the degrees of freedom of the whole fit, also for a dataset with
  few points beside a large one. Where the few points themselves determine the curve, its bands are then too narrow. For a dataset that shares no parameter with the others, a 95 % band
  beside one of 400 points holds in 81 % of the cases with 2 spare points, 86 % with 3, 88 % with 4, 92 % with 8 and 94 % with 18. Take the
  quantile of the dataset itself there, with its `redundancy` as the degrees of freedom:

    ```python
    from scipy.stats import t

    band = bands(graph, result, x, level=0.95, dataset=1)
    factor = t.ppf(0.975, result.dataset_slices[1].redundancy)
    low, high = band.curve - factor * band.sigma_f, band.curve + factor * band.sigma_f
    ```

    With shared parameters it depends on which dataset determines the curve at a point. In simulated pairs of lines with 400 points of noise 1 and 4 points of noise 3
    over the same range and with a common slope, where the small dataset alone gives the intercept, the band as reported held in 86 % and the one above in 95 %. With slope and intercept in common
    the large dataset determines the line: there the band as reported held in 95 %, and the one above is too wide (99 %). This turns round when the few points are the precise ones: with noise 0.1 in place of 3 they
    determine the common line, and the band as reported held in 83 %.
- A dataset that the model reproduces exactly, as noise-free test data are, has no noise level and is refused
  with the kind `exact_fit`. With `irls`, residuals that are 0 to the last digit end instead with `success=False`, no standard
  errors and a message that starts with `noise_scale_not_computable`. Give such a dataset a `sigma`.

**Given errors that are wrong, and outliers.**

- The `sigma` you give are taken as they are. If they are far too small, their datasets outweigh the others
  and the standard errors are too small: with a `reduced_chi2` of 4 the 68 % interval of a shared parameter
  covered 38 %. Above 4 the result warns `noise_scale_uncertain`.
- Outliers in a dataset with `sigma` make the standard errors of `irls` too small, since they enlarge the scatter but not the
  `sigma`. In a simulation of peaks with 200 points per dataset, intervals of two standard errors held the true value in
  93 to 96 % of 4000 fits with 5 % outliers on both sides, but with 20 % in only 83 to 87 % with the Huber weight, and with `irls:bisquare` in 95 % when every dataset had `sigma` and
  87 % when only one had. Without any `sigma` they held it in 95 %.
- With one common level, the default when no dataset has `sigma`, `irls` takes one robust scale from all residuals in the units of
  `y`. The datasets then need the same units and similar noise, or `noise_scale="per_dataset"`.

**Levels that do not settle.**

- Datasets that contradict each other can have more than one set of levels at which the repetition stops: one of them
  fits well and gets all the weight, or both fit badly. The fit tries its result against one more start from
  your values and keeps the more likely one, which does not prove that there is no better one. In 1000 simulated lines
  through three or four datasets of 5 to 7 points each, 3 ended at a less likely set, and a search found one such case with 8 to 10 points. With 12 points and more none did.
- The fit is repeated at most 500 times, and no longer when 60 repetitions bring the levels no closer to settling. All
  repetitions together get 20 times the evaluation budget of a single fit, where evaluations of the Jacobian count too and a
  `max_iterations` below 200 counts as 200. `varpro` without bounds, except for a `kinetic_species`, has a fixed limit of its own per repetition, and all of
  them together get 20 times that. A multi-start fit applies these limits to every start. Most
  fits need fewer than 10 repetitions; a few points in datasets that contradict each other can need a few hundred. When
  the levels do not settle, the result has `success=False`, a message that starts with
  `noise_scale_not_settled`, no standard errors and no covariance. The same holds, with
  `noise_scale_not_computable`, when the squared residuals of such a dataset are too large for
  a floating-point number; `global` raises an error when that holds for its whole search.
- With a few points in contradicting datasets the levels can come no closer for 60 repetitions and settle later. Such a fit is
  reported as not settled too.
- Keep the default `tolerance`. Each repetition has to end closely enough to the last one; with a `tolerance` of $10^{-5}$ and 10
  points per dataset about one fit in six did not settle in a simulation, with $10^{-7}$ about one in 130, with $10^{-9}$ and below none.
- `n_iter`, the evaluation counts and the histories are those of the last repetition.

See [Multi-Dataset & Multi-Dimensional Fitting](../contributor-guide/architecture.md#multi-dataset-multi-dimensional-fitting).

### Differences from lmfit and SciPy

- With given errors, both scale the covariance by the reduced $\chi^2$ **by default**, so their
  standard errors differ from those here. Set `scale_covar=False` in
  [lmfit](https://lmfit.github.io/lmfit-py/fitting.html) or `absolute_sigma=True` in
  [`scipy.optimize.curve_fit`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.curve_fit.html)
  to read the errors as absolute.
- With weights, [lmfit](https://lmfit.github.io/lmfit-py/fitting.html) computes AIC as
  $N \ln(\chi^2/N) + 2p$, and BIC accordingly. That treats the errors as relative. With `sigma` on
  every dataset, spectrafit-core uses $\chi^2 + 2p$, so the two numbers differ. Without weights they
  agree.

## Result version 0.2 and older results

Every result of the engine carries `schema_version` `"0.2"`. It states that the statistics are the
ones on this page and that `noise_model` names the case.

| Stored result | What you get |
| --- | --- |
| `"0.2"` | read as it is |
| `"0.1"` with `noise_model` (development builds) | read as it is; the meaning is that of this page |
| `"0.1"` without `noise_model`, or `chi2` with neither version nor `noise_model` | the stored values, unchanged, and a `UserWarning`; it stays `"0.1"` when written again |
| any other version, or one that is not a string | refused with a `ValueError` that names the supported versions |

This is how Python reads a stored result. The Rust result type refuses other versions too, but gives no
warning for an old result.

A result stored without `residual_variance` reads it as `None`.

In a result without `noise_model`, `chi2` is the unweighted residual sum of squares even if errors
were given, and `reduced_chi2` is that sum divided by the degrees of freedom. `aic` and `bic` of the
solver `varpro`, and of `auto` where it chose `varpro`, used `rss` in place of the deviance, so they
are on another scale. The file does not record whether errors were given, so the values cannot be
converted. Fit the data again to get the present meaning.

Graphs, measurements and options are read as `"0.1"` or `"0.2"` with the same result, and are still
written as `"0.1"`.

## Inside the solver

`LmProblem<'a>` (`crates/spectrafit-solver/src/lm_problem.rs` — a crate-private
module, so this type is not importable from outside `spectrafit-solver`)
implements `TrustRegionProblem`, which the solvers of this project take, and for `lm-legacy` also
`LeastSquaresProblem<f64, Dyn, Dyn>` from the `levenberg-marquardt`
crate. It borrows the `&'a CompiledGraph` and holds its own copies of the data (`x_concat`/`y_concat`) and
the state of the iteration (`node_param_bufs`, `free_to_node_param`). This is one of several strategy front-ends
`spectrafit-solver` dispatches to — eleven in all (`Solver` in
`crates/spectrafit-solver/src/dispatch.rs`): `lm`/`lm-legacy`/`trf`/`geodesic`/
`dogleg`/`newton-cg`/`irls`/`global` (differential evolution)/`varpro`/`nnls`/`auto`
— LM is the default and `auto` picks VarPro vs. the LM
family from the graph shape.

**Residual:** $r_i = (f(x_i) - y_i) / \sigma_i$

**Jacobian:** $\partial r_i / \partial p_j = (\partial f / \partial p_j) / \sigma_i$

`FitResult.residuals` has the other sign and no division: $y_i - f(x_i)$.

## Sources

- $\chi^2$, degrees of freedom and the reduced $\chi^2$ with known errors: Particle Data Group,
  [Review of Particle Physics 2024, Statistics](https://pdg.lbl.gov/2024/reviews/rpp2024-rev-statistics.pdf).
- $\sqrt{\mathrm{rss}/(N-p)}$, the "residual standard deviation":
  [NIST/SEMATECH e-Handbook, 4.4.3.1](https://www.itl.nist.gov/div898/handbook/pmd/section4/pmd431.htm)
  and the certified values of [NIST StRD Misra1a](https://www.itl.nist.gov/div898/strd/nls/data/misra1a.shtml).
  See also R's [`sigma`](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/sigma.html).
- Counting the noise level as a parameter of AIC (spectrafit-core does not, so compare only fits
  with the same `noise_model`):
  [Akaike information criterion](https://en.wikipedia.org/wiki/Akaike_information_criterion), "Counting parameters".
- Covariance of an M-estimator with one scale: P. J. Huber, *Robust Statistics*, Wiley 1981, ch. 7,
  [doi:10.1002/0471725250](https://doi.org/10.1002/0471725250). The form for several sources of noise is a first-order
  extension derived in this project.
- Limits of the reduced $\chi^2$ for nonlinear models: Andrae, Schulze-Hartung and Melchior,
  [arXiv:1012.3754](https://arxiv.org/abs/1012.3754).

## Next steps

- **See these statistics validated against certified values** — [NIST StRD Validation](nist-validation.md)
  checks the LM solver's output against NIST's certified reference values.
- **Look up the Python-facing result fields** — [Python: core API](../reference/python/core-api.md#result-types)
  documents `FitResult`, the object these formulas actually populate.

[^cash-1979]: Cash, W. (1979). "Parameter estimation in astronomy through application of the likelihood ratio."
    *The Astrophysical Journal*, 228, 939–947. [doi:10.1086/156922](https://doi.org/10.1086/156922)
