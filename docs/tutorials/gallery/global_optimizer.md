---
icon: core/escaping-local-minima
description: A deliberately bad initial guess where the global solver explores broadly before a local solver would just get stuck.
tags:
  - Validation
  - Solvers
---

# Escaping Local Minima with the Global Solver

!!! warning "Synthetic example"
    The fixture below is a single seeded, deliberately bad-start two-peak
    problem, chosen to demonstrate the mechanism — not a sweep proving
    `"global"` always escapes a bad local optimum, at any problem size or
    starting-guess distance.

## Quick example

Initial guesses are poor, or the objective is genuinely multi-modal — two
overlapping peaks with ambiguous or swapped starting positions. `"global"`
(Differential Evolution + LM refinement, per `FitOptions.solver`'s own
docstring) explores the full parameter space before refining locally (its best candidates, and your start values as one more), where
a local solver like `"lm"` stops at the wrong answer.

```python
--8<-- "global_optimizer.py:data"
```

Two well-separated true peaks, but the graph below starts both nodes as
narrow Gaussians (`sigma=0.3`) at `center` 5.0 and 5.5, to the right of
both true peaks where the data hold only noise. A narrow peak there barely
overlaps either true peak, so a local solver gets no gradient information
pointing it toward the correct split.

```python
--8<-- "global_optimizer.py:build_graph"
```

The same bad-start graph is fit by both solvers, timed — `"global"`'s
differential-evolution search is meaningfully slower per call than `"lm"`'s
single local descent.

```python
--8<-- "global_optimizer.py:run_solvers"
```

`lm` stops (`converged_ftol`) in a genuine local minimum: one node widens
into a single broad blob across both true peaks, the other switches itself
off with its amplitude on the `min=0` bound. The end point is stationary, so
`success=True` is the correct report: it means the solver reached *a*
minimum, not the best one. The result's warnings carry the hint (a parameter
at its bound; the switched-off node's `center` and `sigma` not determined by
the data), and `chi2` and `r_squared` of about 0.035 against the data show the wrong
answer. `"global"` recovers the planted solution.

```python
--8<-- "global_optimizer.py:compare"
```

![Bad initial guess: lm's wrong end point vs. global's correct fit](_static/global_optimizer.png)

## Why this works

`solver="global"` first searches the whole range of the parameters with
differential evolution and then refines the best candidates with a local solver.
It therefore does not depend on a start value close to the answer.

## What just happened

1. **Data creation** — two well-separated Gaussian peaks at `center=-3.0`
   and `center=3.0`.

2. **A deliberately bad start** — both graph nodes start as narrow peaks
   (`sigma=0.3`) at `center` 5.0 and 5.5, right of both true peaks.

3. **`"lm"` stops in a local minimum** — one broad blob across both true
   peaks, the other node switched off at `amplitude=0` (`converged_ftol`,
   `success=True` because the end point is stationary, with
   `parameter_at_bound` and `parameter_unidentified` warnings; `r_squared`
   well below the `"global"` run's, asserted numerically). `success` says a
   minimum was reached, not that it is the global one.

4. **`"global"` finds the true two-peak solution** — differential evolution
   explores broadly first (`n_de_generations` reports how many generations
   that took) before LM refines locally, landing on the correct split. The
   script passes `seed=0` so the figure is reproducible.

5. **Measured, not general, timing** — `"global"` took meaningfully longer
   wall-clock time than `"lm"` on this one small demo problem; the gap's
   exact size depends on problem size and hardware, not asserted as a fixed
   ratio.

!!! note "Compare with a local fit"

    `"global"` refines your start values as well, but it can still miss a lower minimum, with
    `success=True`. Run a few seeds, and `"lm"` too, and keep the lowest:
    [Comparing with a local fit](../../how-to/choosing-a-solver.md#comparing-with-a-local-fit).

## See also

- **Related examples**: [`robust_fitting.md`](robust_fitting.md) (outlier
  robustness, a different solver-choice axis), [`bounded_fitting.md`](bounded_fitting.md)
  (active bounds, a third distinct axis).
- **Reference**: [Choosing a Solver](../../how-to/choosing-a-solver.md#decision-guide).
- **API docs**: [`FitOptions`][spectrafit_core.FitOptions], `FitResult.n_de_generations`.
