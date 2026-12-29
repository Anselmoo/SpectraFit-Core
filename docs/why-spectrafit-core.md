---
icon: lucide/sparkles
description: What the compiled core of spectrafit-core gives you, how accurate and how fast it is today, and where its limits are.
tags:
  - Benchmarking
  - Solvers
  - Rust
---

# Why SpectraFit-Core

lmfit and SciPy's `curve_fit` compose a model and call it in Python, and NumPy does the math. spectrafit-core
moves both steps into a compiled Rust core. Neither way is wrong, and for small problems and quick trials the
Python way is perfectly reasonable. This page says what the compiled core gives you, and where its limits are.

## At a glance

| | lmfit, `curve_fit` | spectrafit-core |
|---|---|---|
| Model | Python objects, `model1 + model2` | A graph, compiled once in Rust |
| Each step of a fit | Calls through Python | One compiled loop |
| Derivatives | Finite differences by default | Exact, without finite differences |
| Solver | You name it, or take the default | You name it, `"lm"` by default; `"auto"` chooses from the structure of the model |
| Several datasets | A loop of your own | Built in, with the right number of degrees of freedom |
| Checked against | lmfit: all 27 certified nonlinear datasets of NIST, in its own tests | 22 of these 27 datasets, and lmfit and SciPy in every full benchmark run (JAX where it is installed) |

## How accurate, how fast { #how-fast-how-accurate }

Accuracy comes first. Every full benchmark run compares the fits with certified values of NIST, with lmfit, and with simulated data
whose true values are known. A case that fails is counted, and [Performance](performance/index.md) names it.

--8<-- "docs/performance/index.md:figures"

The speed is the second question, and one number does not answer it. lmfit is a slow reference: SciPy's `least_squares` alone is faster too, so
the gain over SciPy is smaller (`curve_fit` was not timed). Single cases can be slower, and on functions with many
minima SciPy is faster, because it makes one local fit instead of a search over the whole range. The
[article](https://doi.org/10.1016/j.softx.2026.103310) reports 14.4× over lmfit in geometric mean (version 0.1.3), measured on a machine set up
for benchmarks and with 160 cases; the table is the present version on a CI runner. Part of the difference is the version: small fits
take longer than in 0.1.3, see [Limitations](limitations.md#time-and-memory), which also says what is not verified.

## What the compiled core gives you

<div class="sf-explain" markdown>
<div markdown>

### No way back to Python in each step { #a-compiled-kernel-not-a-python-dispatch-loop }

A solver calls the model many times. In lmfit and `curve_fit` each call runs Python code. Here the model is compiled once into a
[graph](explanation/model-composition-dag.md), and solver and model run together in Rust.

</div>
<div markdown>

![On the left a solver that goes to a model in Python and back in every step. On the right solver and model together inside one box, compiled in Rust.](images/why/loop-light.svg#only-light){ width=640 height=400 loading=lazy }
![On the left a solver that goes to a model in Python and back in every step. On the right solver and model together inside one box, compiled in Rust.](images/why/loop-dark.svg#only-dark){ width=640 height=400 loading=lazy }

</div>
</div>

<div class="sf-explain sf-explain--flip" markdown>
<div markdown>

### Exact derivatives { #analytical-jacobians-not-finite-differences-by-default }

A solver needs to know how the curve changes with each parameter. A finite difference estimates that from two points and has to guess
their distance. All **54** Rust kernels have exact derivatives instead: nothing to guess, and no extra model
evaluations for the derivatives. This also holds for tied parameters. Without bounds the solver `varpro` combines them by an
approximation of Kaufman; with bounds it uses the exact form. Only `kinetic_ode`, which needs a build from source, integrates its
derivatives together with the curve.

The picture exaggerates. The error is usually small, and it grows for narrow peaks far from 0.

</div>
<div markdown>

![A narrow peak. The slope from the formula touches the curve in one point. A dashed line through two points that are far apart has a clearly different slope.](images/why/derivative-light.svg#only-light){ width=640 height=400 loading=lazy }
![A narrow peak. The slope from the formula touches the curve in one point. A dashed line through two points that are far apart has a clearly different slope.](images/why/derivative-dark.svg#only-dark){ width=640 height=400 loading=lazy }

</div>
</div>

<div class="sf-explain" markdown>
<div markdown>

### Several spectra in one fit { #multi-dataset-and-native-n-d-fitting-not-a-hand-rolled-loop }

Spectra of one series can [share a position or a width](tutorials/gallery/multi_dataset.md), and the degrees of freedom are counted
for you. Gaussian peaks can also be fitted to a [map with several axes](tutorials/gallery/3d_fitting.md).

</div>
<div markdown>

![Three spectra with peaks of different height. A dashed line shows that all three have the same position; they also have the same width.](images/why/shared-light.svg#only-light){ width=640 height=400 loading=lazy }
![Three spectra with peaks of different height. A dashed line shows that all three have the same position; they also have the same width.](images/why/shared-dark.svg#only-dark){ width=640 height=400 loading=lazy }

</div>
</div>

<div class="sf-explain sf-explain--flip" markdown>
<div markdown>

### A benchmark that checks the results { #a-benchmark-that-verifies-itself-not-just-asserts }

Every full benchmark run fits its cases with independent libraries too, as far as each library can express them. The run fails when
spectrafit-core is slower than lmfit on average, when the reported error bars do not describe the scatter of the results, when an $r^2$ differs from that of lmfit by more than $10^{-3}$, or when a library does
not converge on a case it supports. Known failures are listed by name.

Functions with many minima and fits with outliers are left out of the $r^2$ rule, and there only a failure of spectrafit-core counts.

</div>
<div markdown>

![The same data go to spectrafit-core and to lmfit and SciPy, and the results are compared.](images/why/check-light.svg#only-light){ width=640 height=400 loading=lazy }
![The same data go to spectrafit-core and to lmfit and SciPy, and the results are compared.](images/why/check-dark.svg#only-dark){ width=640 height=400 loading=lazy }

</div>
</div>

That is a floor for the whole run, not a promise for every single fit, and equal curves do not prove equal parameters.
The result for the error bars stands in the table above. [Benchmark engine](contributor-guide/benchmark-engine.md#the-regression-gate)
has the exact rules, [NIST StRD validation](explanation/nist-validation.md) the comparison with certified values.

<span id="eleven-solver-strategies-with-opt-in-structure-aware-routing"></span><span id="typed-all-the-way-down"></span>**Also built in:** [ten solvers and an automatic choice](how-to/choosing-a-solver.md) behind one option, for example for outliers or many minima, and typed models and
options, so a misspelled option is an error and not a silent default.

## Next steps

- [Installation](getting-started/installation.md)
- [Quickstart](getting-started/quickstart.md): load a file, fit a peak, plot the result
- [Function catalogue](reference/models/index.md): all functions with their curves and code
