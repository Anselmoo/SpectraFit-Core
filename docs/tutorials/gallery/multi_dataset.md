---
icon: core/multi-dataset-fitting
description: Two 1-D peaks fitted jointly with one shared line width, and four 2-D maps fitted jointly with a shared peak center and width.
tags:
  - Uncertainty
  - Solvers
---

# Multi-Dataset Joint Fitting

!!! warning "Scope of these examples"
    All examples below are **synthetic and illustrative**:
    each uses a single seeded geometry (one model type, one grid size, one noise level,
    one random seed) chosen to demonstrate the mechanism, not to characterise accuracy
    across problem sizes, model families, or noise regimes. They show that the joint
    solve runs and that a shared parameter has one value within a solve. They are
    not measured data and are not a sweep that proves general accuracy.

You have N related spectra that share one identical model and want to solve
them jointly instead of independently — shared parameters end up
constrained by *all* the data at once, rather than just the one dataset
they happen to sit in.

## 1-D example: local peaks with a shared line width

Two Gaussian peaks are recorded at different positions and amplitudes, but the
instrument's line-broadening function is known to be identical across measurements
(shared `sigma`). We fit both datasets jointly and recover the per-dataset amplitude
and center while the shared `sigma` is constrained by all data.

```python
--8<-- "multi_dataset_1d.py:data"
```

Building N independent `FitGraph`s here would fit each dataset's `sigma`
against only its own points, letting the two widths drift apart even though
the instrument's broadening is physically identical for both. Instead, use
`local_nodes` to replicate one peak per dataset plus `shared_local_params`
to give the replicas one `sigma` before any fitting happens.

```python
--8<-- "multi_dataset_1d.py:build_graph"
```

The payoff of a joint solve over N separate fits: `sigma` is now
constrained by every data point from both datasets at once, not half of
them, so the shared estimate is more precise than either single-dataset fit
could produce on its own.

```python
--8<-- "multi_dataset_1d.py:fit"
```

The two peaks cannot disagree about the width: the graph has one parameter
`pk_sigma`, and the result reports it once. `result.shared_parameters` lists
the nodes that use it.

```python
--8<-- "multi_dataset_1d.py:report"
```

![Two panels of a jointly-fitted 1-D peak sharing one line width](_static/multi_dataset_1d.png)

### What just happened

1. **Local nodes, shared params** — `local_nodes` are replicated once per dataset
   (here: `pk_s0` and `pk_s1`). By default every replica's parameters are
   independent. `shared_local_params=["sigma"]` makes `sigma` one parameter of the
   whole graph that both replicas refer to, so the fit has one free parameter less. The
   result holds it once, as `pk_sigma`. A name that no local node has is refused.

2. **Joint solve** — `graph.fit(datasets)` concatenates the residuals of both
   datasets into one vector and minimizes a single objective. Both datasets
   contribute to `sigma`'s estimate; per-dataset amplitude and center vary freely.

3. **One value, not two equal ones** — `pk_sigma` has one column in the Jacobian,
   one row in the covariance and one standard error, which includes what both
   datasets say about it.

## 2-D multi-spectrum example: four different maps sharing center and width

An illustrative 2-D multi-spectrum case (synthetic, one geometry): N 2-D
`gaussian2d` spectra that differ only in amplitude are fitted jointly. The shared
peak center and widths are constrained by *all four maps at once*; each map
contributes its own amplitude. This demonstrates the mechanism in one
representative seeded instance — not a sweep across geometries or noise levels.

```python
--8<-- "multi_dataset_2d.py:data"
```

Same pattern as the 1-D case, scaled up: four replicas of one `gaussian2d`
node, this time with `shared_local_params` naming all four shape parameters
(`center_x`, `center_y`, `sigma_x`, `sigma_y`) at once, leaving only
`amplitude` free per map.

```python
--8<-- "multi_dataset_2d.py:build_graph"
```

The joint solve now spans 1600 data points across all four maps but only 8
free parameters — the shared shape sees four times the evidence a single
map's fit would.

```python
--8<-- "multi_dataset_2d.py:fit"
```

The report reads the four shared parameters by their names in the graph,
`pk_center_x` and so on.

```python
--8<-- "multi_dataset_2d.py:report"
```

![2x2 grid of jointly-fitted 2-D map line-outs sharing center and width](_static/multi_dataset_2d.png)

### What just happened

1. **Four 2-D spectra** — each is a 20×20 `gaussian2d` map with the same peak
   center and widths but a different amplitude. The true parameters are
   `center_x = −1.0`, `center_y = 1.5`, `sigma_x = 1.2`, `sigma_y = 0.9`.

2. **Shared shape, free amplitude** — `shared_local_params` makes
   `center_x`, `center_y`, `sigma_x`, `sigma_y` common to all four dataset replicas.
   Each replica's `amplitude` remains free.

3. **One joint solve** — the optimizer minimizes a residual vector of length
   4 × 400 = 1600 data points simultaneously, with 4 (shared shape) + 4
   (per-slice amplitudes) = 8 free parameters.

## Why this works

One simultaneous joint solve is strictly better than N independent fits:
shared parameters are constrained by *all* data points at once, giving a
more precise estimate and ensuring consistency.

Typical use cases: temperature-dependent measurements sharing a peak position; a
series of samples sharing a calibrated instrument response; spatial maps sharing
center and width but varying amplitude per location.

!!! warning "`fit_all_slices` is an approximation"

    `GlobalFitGraph.fit_all_slices` works in two stages. It first fits the `global_nodes` to all data
    without the nodes of the single datasets, and then fits each dataset with the shared values
    held. The shared values can therefore be biased, because they take up a part of
    what the local nodes describe, and the standard errors of the second stage leave out the
    uncertainty of the held values and do not show the bias. In a simulation with a constant offset
    of a tenth of the peak height in each dataset, the two-stage offsets were off by 9 to 46 standard
    errors, the joint ones by none. It also ignores `shared_local_params`. If a tied parameter ends
    [outside its bounds](../../explanation/parameter-model.md#bounds-of-a-tied-parameter) in either stage, the whole call raises `SpecError`; the bias
    can cause that where the joint fit succeeds. The joint
    `GlobalFitGraph.fit` has none of these problems; use it wherever you report a value or an error.

## Ties between the local nodes { #ties-between-local-nodes }

A tie between two `local_nodes` cannot be written in the nodes themselves. `center_expr="p.center + 2"` is refused with
`unknown source node: p`, because the graph has the replicas `p_s0` and `p_s1` and no `p`; `p_s0.center` would tie every dataset
to the first. Build the graph with `to_fit_graph()` and add one tie per dataset:

```python
import numpy as np
from spectrafit_core import ExprEdge, FitGraph, GlobalFitGraph, MeasurementData, fit, gaussian

x = np.linspace(-5.0, 5.0, 101)
rng = np.random.default_rng(1)
datasets = [
    MeasurementData(
        x=x,
        y=2.0 * np.exp(-0.5 * (x - center) ** 2)
        + np.exp(-0.5 * (x - center - 2.0) ** 2)
        + rng.normal(0.0, 0.02, x.size),
    )
    for center in (0.0, -1.0)
]

flat = GlobalFitGraph(
    global_nodes=[],
    local_nodes=[
        gaussian("p", amplitude=1.0, center=0.0, sigma=1.0),
        gaussian("q", amplitude=0.5, center=2.0, sigma=1.0),
    ],
    n_slices=2,
).to_fit_graph()
ties = [
    ExprEdge(target_node=f"q_s{i}", target_param="center", expression=f"p_s{i}.center + 2")
    for i in range(2)
]
graph = FitGraph(nodes=flat.nodes, parameters=flat.parameters, expr_edges=ties)
result = fit(graph, datasets)
```

## Check every dataset { #check-every-dataset }

A joint fit can lose one dataset: its peak collapses or runs away while the others are fitted well. If the curve of a dataset is then no better than a
constant, the fit fails and `result.message` names it: `lost_dataset (dataset 1: r2=...)`. A blank
spectrum, whose values are all the same, is never a lost one. This check does not find every case. `success` can still be `True` when

- the dataset has a background of its own: the lost peak mostly ends as a broad dip or tail beside it. A minimum of 0 for the height helps;
- its numbers are smaller than those of another dataset by a factor of about $10^{13}$ or more, as with very different units. Give each dataset its `sigma`;
- it has fewer than about 20 points, or the peak is only one or two samples wide;
- the position and width of the peak are shared with the other datasets.

`result.r_squared` speaks of all points together. So look at the warnings, at the residuals, and at $r^2$ of each dataset, which
the slices do not hold but their residuals give:

```python
for warning in result.warnings:
    print(warning.kind, warning.parameters)
for index, (data, piece) in enumerate(zip(datasets, result.dataset_slices, strict=True)):
    y = np.asarray(data.y)
    r_squared = 1.0 - np.sum(np.square(piece.residuals)) / np.sum((y - y.mean()) ** 2)
    print(index, round(float(r_squared), 4))
```

If one is far lower than the others, fit that dataset alone, or fit all again with `solver="varpro"` or from other start values. A dataset
that no node describes shows here too: it is compared with a curve of 0, and the result warns `dataset_without_model`.

`piece.best_fit` is the curve of a dataset at its points. For another grid name the dataset:

```python
from spectrafit_core import evaluate

grid = np.linspace(-5.0, 5.0, 1001)
curve = evaluate(graph, result.parameters, MeasurementData(x=grid, y=np.zeros_like(grid)), dataset=1)
```

Without `dataset` such a graph is refused, because the sum over the nodes of all datasets is the curve of none.
[`bands`](../../reference/python/core-api.md#bands-of-a-fitted-curve) takes `dataset` too and adds the confidence band:

```python
from spectrafit_core import bands

band = bands(graph, result, grid, dataset=1)
```

**Contrast with `shared_params.md`** (which ties parameters across
*peaks within one spectrum*; this file ties parameters across *datasets*).

## See also

- **Related examples**: [`fitting.md`](fitting.md) (single dataset, single peak),
  [`shared_params.md`](shared_params.md) (per-peak parameter ties within one spectrum),
  [`3d_fitting.md`](3d_fitting.md) (2-D Gaussian maps).
- **API docs**: [`GlobalFitGraph`][spectrafit_core.GlobalFitGraph], [`GlobalFitGraph.fit`][spectrafit_core.GlobalFitGraph.fit], [`GlobalFitGraph.fit_all_slices`][spectrafit_core.GlobalFitGraph.fit_all_slices].
