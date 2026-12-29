---
icon: lucide/cpu
description: python/oracles/ — the benchmark and cross-verification harness that compares spectrafit against five other backends (lmfit, jax/optimistix, and three scipy-ls configurations) across a deterministic case catalog.
tags:
  - Benchmarking
  - Python
---

# Benchmark engine

!!! note
    This page documents `python/oracles/` — the benchmark and cross-verification
    harness used to develop and audit spectrafit-core. It is **not** part of the
    stable public API described in [Python: core API](../reference/python/core-api.md);
    it may change without notice between releases.

`python/oracles/` compares **spectrafit** (the Rust kernel, the subject under
test) against **five other backends**
(`python/oracles/backends/__init__.py::get_backends`) — **lmfit**,
**jax/optimistix**, and three `scipy.optimize.least_squares` configurations
(`scipy-ls-lm`, `scipy-ls-trf`, `scipy-ls-dogbox`) — across a deterministic
case catalog. On the multimodal `optfn` category, the three `scipy-ls-*`
configurations run *faster* than spectrafit-core itself (see
[Limitations](../limitations.md)); single cases of other categories
can be slower too. It is test infrastructure —
scenarios, synthetic data, oracle math, and a verification & validation (V&V)
harness — imported by the benchmark CLI at run time and by `pytest` at
collection time.

## Key pieces a contributor will touch

- **`oracles.models.MODEL_REGISTRY`** — one `PeakModel` entry per model
  (numpy formula + `spectrafit_type` + param names + jax support flag). This
  is the parity oracle: its `evaluate` function must be numerically identical
  to the Rust kernel, since any formula difference shows up as a $\lvert \Delta r^2 \rvert$ gate
  failure rather than a crash.
- **`oracles.cases`** — `CaseSpec` (a fully concrete, serializable benchmark
  case) and `CaseFamily` (a declarative generator that expands into many
  concrete `CaseSpec`s), organized by `CATEGORY_REGISTRY` (easy / complex /
  scaling / lineshapes / reality / edge / optfn / fixed / tied).
- **`oracles.engine`** — the run itself: `run_suite` (one fit per case per
  backend, feeding the suite-wide regression map) and `run_featured` (a
  deep dive on one case — per-solver fits, real convergence traces, timing
  distributions, a Monte-Carlo noise sweep, a scaling sweep, and the
  covariance correlation matrix). `engine.py` is a thin facade over four
  extracted leaf modules, kept so `from oracles.engine import X` import
  paths still work: `_engine_base` (shared primitives — `_safe_fit`,
  `_finite`, `ProfileContext`), `_engine_multidim` (the N-D and
  multi-spectrum global-fit showcases), `_engine_nested` (the nested-model
  adequacy V&V), and `_engine_profile` (per-backend profile/timing
  assembly).
- **`oracles.bench_contract`** — the frozen `BenchReport` Pydantic contract:
  the single source of truth served at runtime by `oracles.api`'s FastAPI app,
  from which the web dashboard's TypeScript types are generated
  (`openapi-typescript`) — never hand-kept in sync.
- **`oracles.cli`** — the Typer CLI (`python -m oracles.cli run` / `gate`)
  that runs the benchmark and enforces the regression gate (spectrafit must
  not be slower than the baseline solver, and accuracy parity must hold on the
  LM-family cases). The latest results are published at
  [report.html](../report.html).

    !!! note
        The GitHub mirror rebuilds weekly, so it may lag the GitLab pipeline
        by up to seven days.

- **`oracles.migrate`** — the `MIGRATIONS` registry for `BenchReport` schema
  version upgrades (additive minor vs. breaking major).

## What the suite contains

> A test compares the counts and names of this section with the code.

- **45 peak/background kernels** (`MODEL_REGISTRY`): gaussian, lorentzian, pseudo_voigt, voigt,
  fano, constant, linear, quadratic, polynomial2, arctan_step, tanh_step, erfc_step, double_exponential,
  true_voigt, skewed_gaussian, exp_gaussian, doniach_sunjic, log_normal, pearson7, split_gaussian,
  moffat, students_t, split_pearson7, breit_wigner, asym_ir, harmonic_ir, tauc,
  cauchy_dispersion, kww, saturating_exponential, power_saturation, power_law_offset,
  mgh09_rational, rational_cubic, generalised_logistic, exp_over_linear, pci_approx, exp_conv_exp,
  exp_gaussian_left, exp_conv_exp_step, exp_gaussian_step, hill, logarithmic, sinusoid,
  irf_exp. The [function catalogue](../reference/models/index.md) has the formula of each.
- **20 optimization landscapes** (`LANDSCAPE_REGISTRY`), described [below](#optimization-landscapes).
- **Catalog:** 167 diversity-driven cases in eleven categories: easy /
  complex (asymmetric, true-Voigt and Fano blends) / reality / optfn / scaling / edge /
  lineshapes / fixed / tied / robust (IRLS on spectra with outliers) /
  kinetics (convolved decays, their integrals, a decay behind an instrument response, a line after
  post-collision interaction, a Hill curve).

### Optimization landscapes

The category `optfn` fits two Gaussians to a one-dimensional slice of a function with many minima. The two Gaussians cannot follow
such a slice exactly, so $r^2$ there says how good the found minimum is, not whether the function was recovered.

The set follows the survey of Jamil and Yang[^jamil-yang-2013]; the implementations are ported from
[useful-math-functions](https://anselmoo.github.io/useful-math-functions/latest/) (MIT licence, by the same author).

| Origin | Functions |
| --- | --- |
| Primary source known | bohachevsky[^bohachevsky-1986], ackley[^ackley-1987], schwefel[^schwefel-1981], griewank[^griewank-1981], levy[^levy-montalvo-1985], shubert[^shubert-1972], rosenbrock[^rosenbrock-1960], styblinski_tang[^styblinski-tang-1990], salomon[^salomon-1996] |
| Survey only | sphere, sum_squares, trid, perm_beta, drop_wave, egg_holder, cross_in_tray, cosine_mixture, alpine, rastrigin, zirilli |

For the functions of the second row no primary source could be established.
In `cross_in_tray` the argument of `exp` is limited, so that it does not overflow.

## The regression gate

A **regression gate** judges a run as a whole (`oracles.cli gate`;
the thresholds are the defaults in `python/oracles/cli.py`). This section is
the canonical description of its axes; other pages link here.

Seven axes can decide the exit code of the command:

| Axis | When | What it actually measures | Default threshold |
|---|---|---|---|
| `speed` | always | *Aggregate* geometric-mean speedup over the baseline across every case | $\geq 1.0$ |
| `accuracy` | always | Largest $\lvert \Delta r^2 \rvert$ between spectrafit and the baseline on any one case, with the categories `optfn` and `robust` excluded | $\leq 10^{-3}$ |
| `regressions` | always | Cases where *any* supported backend failed to converge, without the [known failures](../performance/index.md); in `optfn` and `robust` only failures of spectrafit-core count. This is a count for the whole suite, not a comparison with the baseline | 0 |
| `known_failures` | when the cases of the run can be read | Listed [known failures](../performance/index.md) that no longer fail, so the list can only shrink | 0 |
| `sigma_calibration` | when the run has the evidence | Share of the fitted values within one standard error of the true value. Every case with noise is fitted 16 times, each time with noise of its own | the 97.5 % interval of the share lies within $68.27\,\% \pm 3$ points |
| `speed_inference` | when the run has the evidence | Bootstrap interval of the geometric-mean speedup over the cases, taking in each case the best backend other than the baseline, which is not always spectrafit | the interval lies above 1 |
| `self_perf` | only when a perf baseline is pinned | spectrafit's current geomean speedup vs its own pinned self-baseline, as a ratio | ratio floor $1 - \text{perf\_tolerance}$ |

A run without the evidence for `sigma_calibration` or `speed_inference`, or without a readable list of its cases for `known_failures`, is not
stopped; the command names the check as "not checked". If fits were made but fewer than 20 values came with a standard error, `sigma_calibration` fails. Evidence that cannot
be read, or that contradicts itself, ends the command with exit code 2. The output also says how many cases without noise were
left out and how many fits gave no standard error, because the share says nothing about those.

The evaluation knows one more check, `model_selection` (BIC recovers the true model order). The command does not load any
evidence for it, so it does not decide the exit code.

Read those axes literally, because their scope matters. The speed axis is
an aggregate, so a single case where spectrafit is slower does not fail
the run. The accuracy axis is a tolerance, so a case with
$\lvert \Delta r^2 \rvert = 5 \times 10^{-4}$ passes cleanly. The gate
sets a floor on the run as a whole; it is not a per-case guarantee.

### NIST StRD and the credibility rung

NIST StRD is a **separate** mechanism, not a gate axis. It is
trust-ledger wire W8, and it governs the report's evidence *rung* — how
far the credibility ladder can be climbed — rather than whether the run
passes or fails.

The shipped ladder's deepest run, at 50 repetitions, reached
**credibility rung 5**
(`reproducibility/ladder/rungs/rung_050/trust.json`, run
`2026-08-16_run_037`). That run audits all **21 registered claims** in the
claim ledger (`oracles.audit.claims.CLAIM_REGISTRY`). A claim counts as
audited only when its backing verification wire passed
(`oracles.audit.claims.audited_count`). The run carries **19 verification
wires** of its own (`W1`, `W2a`–`W2d`, `W3`–`W11`, `S1`–`S5`); of those,
17 passed, 2 were skipped and 0 failed. The two skips are `W5`
render-fidelity, which only runs in continuous integration (CI), and `S3`
doc-owner-truth.

NIST validation in that run covered 10 datasets; the present code checks 22.
The rung is the project's own scale, and no independent group has repeated
the work.

The run `2026-12-28_run_001` of the present code reached rung 5 as well. Its check of the error bars (W10) passed: 69.2 % of the
fitted values lay within one reported error bar of the true value, where 68.3 % are expected. A run of 27 December 2026 had
failed that check with 63.6 % and did not reach rung 5; the check has since been given noise of its own for every fit and
leaves out cases without noise.

NIST alone does not unlock rung 5. `_compute_rung`
(`python/oracles/audit/runner.py`) requires **W8 (NIST StRD) *and* W10
($\sigma$-calibration) *and* W11 (speed inference)** to all pass, on top
of the core ladder already clearing rung 4.

[The self-auditing benchmark](../explanation/self-auditing-benchmark.md) documents the wires, the claims and the rungs.

## Parity and derivatives of the kernels

All **54** Rust kernels registered in the `model_manifest!` macro in
`crates/spectrafit-types/src/types.rs` have a hand-derived Jacobian, none of them by
finite differences. Most are in closed form; `kinetic_ode` integrates its derivatives together with the curve.
Two denominators are in play here, and conflating them would overstate the
result. The Python parity oracle (`oracles.models.MODEL_REGISTRY`)
currently registers **45** of those 54 shapes, and
`tests/parity/test_kernel_parity.py` parameterises over that registry.
Kernel parity is therefore tested for 45 of the 54 kernels, at one parameter
set each, not for "all" of them. For a worked closed-form example, see
`crates/spectrafit-models/src/gaussian.rs`.

A closed form costs no extra model evaluations, where a central difference
needs `2 · N_params` per Jacobian. It is also exact at any position and
any width. A finite difference has to guess its step, and one taken from the
value of a parameter is too long for a narrow peak far from 0: for a Moffat peak
of width 0.01 at position 7100 the derivative was off by up to 0.8 % of its maximum.

Every kernel is checked against a finite difference whose step comes from the
width of its curve, and 44 of the 54 against 50-digit reference derivatives to
$10^{-12}$. A new kernel may start with that finite difference; see
[Adding a Model](../how-to/adding-a-model.md#1-implement-the-rust-kernel).

## Using the harness for another library

The rig in
`python/oracles/` is backend-agnostic by construction: a backend is a
class implementing `is_supported`, `build`, `run` and `extract`, and only
one adapter in the whole harness is specific to spectrafit-core. Anyone
publishing a fitting library can therefore, in principle, add a backend
and obtain the same timings and parameter agreement. The NIST comparison is
separate and would need an adapter of its own.

But no external adopter has done so, and the non-spectroscopic cases in
the suite are synthetic. **Reuse of the harness against another library is
therefore a documented capability rather than a demonstrated one.** Read
it that way until someone outside this project runs it.

## Stopping tolerances (`--tolerance-mode`)

`python -m oracles.cli run --tolerance-mode default` (the default) lets every
backend stop by its own library's tests at their default thresholds.
`--tolerance-mode common` hands every backend the same setting,
ftol = xtol = gtol = $10^{-8}$, passed to each test the library has, and
writes it to `tolerances.json` in the run directory
(`python/oracles/backends/_tolerance.py`):

| backend | default thresholds | what `common` passes |
|---|---|---|
| spectrafit | one `FitOptions.tolerance` for all three tests, $10^{-12}$ (gtol is the MINPACK cosine) | `FitOptions.tolerance` $= 10^{-8}$ |
| lmfit `leastsq` | ftol = xtol = $1.5\times10^{-8}$, gtol = 0 (no gradient test) | `fit_kws` ftol, xtol, gtol $= 10^{-8}$ |
| lmfit differential evolution (optfn) | scipy `tol=0.01`, `atol=0` | nothing (no ftol/xtol/gtol); keeps its stop |
| `scipy-ls-{lm,trf,dogbox}` | ftol = xtol = gtol = $10^{-8}$ | the same three, explicitly |
| jax / optimistix LM | rtol = atol = $10^{-8}$ (set by the adapter); no gradient test | rtol = atol = $10^{-8}$ |

`common` equalises the thresholds, not the definitions: the libraries still
compare different quantities (relative or absolute, raw or scaled parameters,
gradient norm or cosine). Evaluation and step budgets are the same in both
modes.

## Acceptance policy (`--acceptance`)

A case counts as a regression when a backend that supports it reports
`success=False`. A solver can refuse to call a point a minimum although its
curve follows the data, so every fit of a run carries a second verdict,
`acceptedByPolicy`, of the policy `r2_floor`: the solver reports success, or
$r^2 \ge 0.9$. `success` is never changed by it.

`gate` prints the cases whose status the policy changes. By default
(`--acceptance solver`) it still fails on the solvers' own verdict and the
list is information only. With `--acceptance r2_floor` it fails on the policy
instead; the list of known failures belongs to the default and is not used.
Runs written before the verdict existed are refused in that mode.

## Adding a case for an existing model

A single `CaseSpec`/`CaseFamily` entry in `oracles/cases.py` referencing an
existing model registry key. Adding a *new model* is a larger, multi-crate
change — see [Adding a model](../how-to/adding-a-model.md) for the
library-contributor subset (Rust kernel + `ModelTypeStr` wiring), and
[Adding a new benchmark model](#adding-a-new-benchmark-model) below for the
full sequence including this benchmark registry step.

## Adding a new benchmark model

This is the step that comes *after* [Adding a model](../how-to/adding-a-model.md)
has landed the Rust kernel and the `ModelTypeStr`/`ModelType` wiring. It makes
the new shape fittable and benchmarked here in `python/oracles/`.

1. **Register a `PeakModel` in `oracles/models.py`.** Write a numpy
   `evaluate(x, **params) -> y` formula function, then add a `PeakModel(...)`
   entry to the `_BUILTIN_MODELS` tuple: `key`
   (registry/case key), `spectrafit_type` (must be a real `ModelType` member
   name — validated at registration time by
   `PeakModel._spectrafit_type_is_known_member`), `param_names`, `evaluate`,
   and optionally `formula_latex` / `jax_evaluate` / `extra_defaults`. This
   `evaluate` formula *is* the parity oracle: it must be numerically
   identical to the Rust kernel. Add the key to `_WHEEL_PARITY_KEYS` in the same file; then
   `tests/unit/oracles/test_wheel_eval.py` fails if the two differ.
2. **Add a typed component spec in `oracles/cases.py`.** If the new shape is
   a peak that case families should generate, add a `_Component` subclass
   (e.g. the `GaussianSpec` class) with a `Literal["<key>"]` `model`
   discriminator and its own validated fields, then add a `case "<key>":` arm
   to the `match model:` dispatch inside `_peak()` so
   `CaseFamily` generators can place it.
3. **Exercise it in a category.** Add the key to the model list a
   `CaseFamily` iterates — e.g. the `_EASY_MODELS` list for the
   `easy` category — or register a new `CategoryDef` entry in the
   `CATEGORY_REGISTRY` dict if it needs its own category.
   Category `count` is diversity-driven and asserted against the generator
   grid in tests, so update both together.
4. **jax support is optional for each shape.** Write its kernel in
   `oracles/jax_kernels.py` and register it as `jax_evaluate` of the
   `PeakModel` in step 1; `jax_supported` follows from it.
5. **Regenerate the contract if needed.** Adding a model usually doesn't
   change `bench_contract.py`/`contract.py`; if it does, run
   `uv run poe contract_regen`.
6. **Verify.** Run `uv run pytest tests/unit/oracles/test_wheel_eval.py`
   (Rust/numpy parity for the new model) and `uv run poe benchmark_gate`
   (the regression gate must still pass with the new model in the mix).

Worked examples: any existing `_BUILTIN_MODELS` entry in `oracles/models.py`
plus its `_peak()` arm in `cases.py` (e.g. `gaussian`, `fano`, `pearson7`)
shows the full pattern end-to-end.

## Regenerating the contract

After any change to `oracles/bench_contract.py` (or `oracles/contract.py`,
the small shared-leaf module holding `SolverMeta`), regenerate all three
checked-in schema mirrors with `uv run poe contract_regen` — it drives one
live API instance and writes the Python golden, `web/src/openapi.gen.ts`, and
`web/openapi.snapshot.json` in one pass.

## Next steps

- **See these results rendered** — [Web dashboard](web-dashboard.md) covers
  the Vite + React app that fetches `/api/report` and renders the
  `BenchReport` contract this registry and gate produce.
- **Look up the full API surface** — [Python: benchmark harness](../reference/python/benchmark-harness.md)
  documents every public class and function in `oracles.cases` and
  `oracles.models` referenced above.

[^jamil-yang-2013]: Jamil, M. & Yang, X.-S. (2013). "A literature survey of benchmark functions
    for global optimisation problems." *International Journal of Mathematical Modelling and
    Numerical Optimisation* 4(2), 150. https://doi.org/10.1504/ijmmno.2013.055204
[^rosenbrock-1960]: Rosenbrock, H. H. (1960). "An Automatic Method for Finding the Greatest or
    Least Value of a Function." *The Computer Journal* 3(3), 175-184.
    https://doi.org/10.1093/comjnl/3.3.175
[^ackley-1987]: Ackley, D. H. (1987). *A Connectionist Machine for Genetic Hillclimbing.*
    Springer US. https://doi.org/10.1007/978-1-4613-1997-9
[^griewank-1981]: Griewank, A. O. (1981). "Generalized descent for global optimization."
    *Journal of Optimization Theory and Applications* 34(1), 11-39.
    https://doi.org/10.1007/bf00933356
[^schwefel-1981]: Schwefel, H.-P. (1981). *Numerical Optimization of Computer Models.*
    Chichester: Wiley. (German original 1977.)
[^levy-montalvo-1985]: Levy, A. V. & Montalvo, A. (1985). "The Tunneling Algorithm for the
    Global Minimization of Functions." *SIAM Journal on Scientific and Statistical Computing*
    6(1), 15-29. https://doi.org/10.1137/0906002
[^bohachevsky-1986]: Bohachevsky, I. O., Johnson, M. E. & Stein, M. L. (1986). "Generalized
    Simulated Annealing for Function Optimization." *Technometrics* 28(3), 209-217.
    https://doi.org/10.1080/00401706.1986.10488128
[^shubert-1972]: Shubert, B. O. (1972). "A Sequential Method Seeking the Global Maximum of a
    Function." *SIAM Journal on Numerical Analysis* 9(3), 379-388.
    https://doi.org/10.1137/0709036
[^styblinski-tang-1990]: Styblinski, M. A. & Tang, T.-S. (1990). "Experiments in nonconvex
    optimization: Stochastic approximation with function smoothing and simulated annealing."
    *Neural Networks* 3(4), 467-483. https://doi.org/10.1016/0893-6080(90)90029-k
[^salomon-1996]: Salomon, R. (1996). "Re-evaluating genetic algorithm performance under
    coordinate rotation of benchmark functions." *Biosystems* 39(3), 263-278.
    https://doi.org/10.1016/0303-2647(96)01621-8
