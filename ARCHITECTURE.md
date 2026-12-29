# ARCHITECTURE — spectrafit-core

## Overview

spectrafit-core is a high-performance numerical fitting framework. The computation
kernel is written in Rust and exposed to Python via pyo3/maturin. The Python
layer provides Pydantic schemas, a DAG composition interface, and an HTML
dashboard for result visualisation.

## Goals

1. Replace lmfit's runtime Python dispatch with compiled Rust model kernels.
2. Replace binary-tree operator-overloaded composition with an explicit DAG IR.
3. Replace per-iteration `asteval` expression evaluation with pre-compiled
   expression trees evaluated in Rust.
4. Provide **analytical Jacobians** for every built-in model type (see the
   `Model` trait below).
5. Support global fits with correct DOF via rayon parallel residual evaluation.

---

## Stack

| Layer             | Technology                              |
|-------------------|-----------------------------------------|
| Kernel language   | Rust 2021 edition                       |
| Solver family     | LM / TRF / geodesic (levenberg-marquardt crate + faer-native trust-region core), dogleg, Newton-CG, VarPro |
| Linear algebra    | nalgebra + faer                         |
| Parallelism       | rayon                                   |
| Python binding    | pyo3 + maturin                          |
| Python schemas    | Pydantic v2                             |
| Python version    | >=3.13                                  |
| Package manager   | uv                                      |
| Offline HTML report | `uv run poe report_html` — bundles `results.json` via the `web/` Vite+React app (`npm run build:html`); no matplotlib/Jinja2 involved |

---

## Directory Layout

```
spectrafit-core/
├── pyproject.toml             # maturin build backend + project metadata
├── Cargo.toml                 # Rust workspace manifest (12 member crates)
├── .python-version            # 3.13
├── ARCHITECTURE.md
│
├── crates/                    # Rust workspace — 12 crates (see crates/README.md)
│   ├── spectrafit-types/      # Serde IR + ModelTypeStr (canonical wire strings via as_str())
│   ├── spectrafit-models/     # Model trait + the full model catalog (see docs/reference/models/index.md), exact Jacobians
│   ├── spectrafit-trust-region/         # faer-native trust-region core (Δ-radius framework)
│   ├── spectrafit-levenberg-marquardt/  # LM / TRF / geodesic on the trust-region core
│   ├── spectrafit-dogleg/     # Powell's dogleg trust-region method on the core
│   ├── spectrafit-newton-cg/  # matrix-free Newton-CG (Steihaug–Toint) on the core
│   ├── spectrafit-ode/        # stiff ODE systems with sensitivities (feature `ode`, not in the wheel)
│   ├── spectrafit-varpro/     # variable-projection (VarPro) solver
│   ├── spectrafit-graph/      # DAG compiler + evaluate / evaluate_components / jacobian (typed, pyo3-free)
│   ├── spectrafit-solver/     # strategy dispatch (lm/lm-legacy/trf/irls/global/varpro/geodesic) + post-fit stats
│   ├── spectrafit-builder/    # typed Rust DSL for FitGraphSpec (+ #[cfg(test)] exhaustiveness gate)
│   └── spectrafit-core/       # cdylib maturin target; pyo3 #[pyfunction]s + #[pymodule] _core
│
├── python/
│   ├── spectrafit_core/
│   │   ├── __init__.py        # Public API re-export
│   │   ├── _core.pyi          # Type stubs for the Rust extension
│   │   ├── parameters.py      # Parameter, ParameterResult
│   │   ├── models.py          # ModelType enum, ModelNodeSpec
│   │   ├── graph.py           # ExprEdge, FitGraph, GlobalFitGraph
│   │   ├── compose.py         # factory functions + fluent ComposeBuilder (not operator overloading)
│   │   ├── evaluate.py        # graph.eval() / eval_components() — no-solver evaluation path
│   │   ├── data.py            # MeasurementData
│   │   ├── options.py         # FitOptions
│   │   ├── result.py          # FitResult, ParameterResult, DatasetSlice
│   │   └── fit.py             # fit() public entry point
│   │
│   └── oracles/                # Benchmark/verification engine — registry-driven, pydantic-first
│                                # (was python/extras/bench/ before the merge — see below)
│
│   # web/  (repo root)        # Vite + React report UI; fetches /api/report; vitest suite
│
├── scripts/                   # CI/release/publish helper scripts (no devboard.py — see Stack table)
│
└── tests/                     # category subdirectories, not flat files:
    ├── unit/                  #   unit/spectrafit_core, unit/oracles, unit/benchmark
    ├── integration/
    ├── parity/                #   spectrafit vs lmfit/scipy cross-checks
    ├── scenario/              #   incl. scenario/nist_strd (NIST StRD certified datasets)
    ├── audit/                 #   trust-ledger / claim-verification tests
    ├── inference/
    ├── meta/                  #   repo-hygiene / CI / packaging tests
    └── conftest.py
```

---

## Data Flow

```
Python
  FitGraph (Pydantic)   MeasurementData     FitOptions
       |                      |                  |
       +---- .model_dump_json() ----------------+
                     |
                JSON strings  (pyo3 call)
                     v
Rust
  serde_json::from_str  ->  FitGraphSpec / MeasurementSpec / FitOptionsSpec
       |
  CompiledGraph::compile(&spec)
       |  topological sort, param binding (free_mask: vary=true AND no expr)
       |
  LmProblem { compiled: &CompiledGraph, datasets: &[MeasurementSpec], params: DVector, ... }
       |
  solver dispatch (lm/trf/geodesic/dogleg/newton-cg/varpro — spectrafit-solver)
       |  iterate: residuals(), jacobian() (exact, also through ties, or FD on request)
       |
  cov, stderr                             # via SVD of the column-equilibrated J_w, see Post-fit statistics
  rss, chi2, reduced_chi2, DOF, AIC, BIC
       |
  FitResultSpec  ->  serde_json::to_string()
                     |  (pyo3 return)
                     v
Python
  FitResult.model_validate_json(result_json)
```

---

## Model Composition — DAG IR

Models are defined as a directed acyclic graph at the Python level, serialised
to JSON, and evaluated entirely in Rust.

### Nodes

Each node is a `ModelNodeSpec`: a typed model instance with named parameters.

```python
class ModelNodeSpec(BaseModel):
    id: str                               # unique within graph
    model_type: ModelType                 # Gaussian | Lorentzian | ...
    parameters: dict[str, Parameter]
    dataset_index: int | None = None      # None = global node; multi-dataset scoping
```

### Edges

Edges encode parameter constraints (ties) across nodes, and **are evaluated in
Rust** — `expr_edges` are parsed into an `Expr`/`TiedPlan` AST
(`spectrafit-graph::expr`) at compile time, then re-applied every solver
iteration by `spectrafit-solver::problem::set_free_and_tied` (shared by both
the nalgebra-LM and faer trust-region front-ends) so each tied target is
recomputed from its expression before the model is evaluated:

```python
class ExprEdge(BaseModel):
    target_node: str
    target_param: str
    expression: str    # e.g. "0.5 * peak1.amplitude"
```

### Aggregation

Default: **sum** of all node outputs at each x point.

### Why not operator overloading (lmfit-style)?

lmfit's `model1 + model2` creates a binary tree evaluated recursively at
Python speed, allocating N temporary NumPy arrays per iteration. Our DAG is
compiled once to a Rust struct; evaluation is a single O(N_nodes * N_x) loop
with no Python round-trips.

---

## Parameter Model

```python
class Parameter(BaseModel):
    value: float                # initial value
    min: float = -inf
    max: float = inf
    vary: bool = True           # False → fixed constant; ignored when expr is set
    expr: str | None = None     # constraint expression; evaluated every solver iteration
    scale: float | None = None  # solver step-size hint; None → |value| or 1.0
```

`name` is the dict key in `ModelNodeSpec.parameters` — not duplicated as a field.

`vary` is **ignored** whenever `expr` is set — the engine always derives the
value from the expression and excludes the parameter from the free set
regardless of `vary`'s value. There is no validator requiring `vary=True`
when `expr` is set; `vary` simply has no effect in that case.

Three binding kinds resolved at compile time (`free_mask = vary AND expr is
None`, `spectrafit-graph::compiler`):

| Kind    | vary  | expr | Behaviour                                    |
|---------|-------|------|-----------------------------------------------|
| Free    | True  | None | Element of the optimisation vector           |
| Fixed   | False | None | Constant; never updated                      |
| Expr    | any   | set  | Derived from expression every iteration (Rust `TiedPlan`) — `vary` is ignored |

Bounds (min, max) are enforced by reflective projection, not clamping: a step
that overshoots a bound is mirrored back into range (`p < lo` → `2*lo - p`,
and symmetrically at `hi`), with an extreme overshoot parked at the violated
bound instead of reflecting past the opposite one. This runs in
`LmProblem::apply_free_params` (`crates/spectrafit-solver/src/lm_problem.rs`),
called from both solver front-ends' `set_params`, not inside `residuals()`.
`lm`, `trf` and `geodesic` project every trial point onto the box before that
call, so the reflection acts only in `lm-legacy`, `dogleg` and `newton-cg`.
`scale` is applied as an internal change-of-variables preconditioning: the
solver works on `theta' = theta / scale` (`LmProblem::scales`,
`apply_free_params`/`scale_columns_rowmajor` in
`crates/spectrafit-solver/src/lm_problem.rs`), not forwarded to any external
`x_scale` field — the `levenberg-marquardt` crate this workspace vendors has
no such field.

---

## Rust Model Kernels

```rust
pub trait Model: Send + Sync {
    /// x is a coordinate slice: len=1 for 1-D models, len>=n_dims() for nD models.
    fn eval(&self, x: &[f64], params: &[f64]) -> f64;
    /// The exact derivative, one entry per parameter. Required: there is no default.
    /// A kernel without a formula calls `finite_difference` with its `feature_scales`.
    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut [f64]);
    /// The same in a new Vec. No kernel overrides it.
    fn jacobian(&self, x: &[f64], params: &[f64]) -> Vec<f64> { /* calls jacobian_into */ }
    /// One length per parameter over which the curve changes: the width for a position
    /// or a width, the parameter's own size for a height or an exponent. Required.
    /// Finite-difference checks take their step from it, and the warning for poorly
    /// determined parameters measures a standard error against it.
    fn feature_scales(&self, params: &[f64]) -> Vec<f64>;
    /// For every parameter the curve is linear in, its change per unit of it: 1 for a height,
    /// the length of `axis` for a slope. `None` for the others. Required. The same warning
    /// measures these parameters against the range of the data.
    fn linear_reach(&self, params: &[f64], axis: &[f64]) -> Vec<Option<f64>>;
    /// Owned Vec<Cow<'static, str>> — not a static slice, so runtime-generated
    /// models (e.g. GaussianND{d}'s indexed center_0..center_{d-1}) can name
    /// their own params without a compile-time-static list.
    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>>;
    fn n_dims(&self) -> usize { 1 }  // override for nD models
}
```

### Built-in models

The catalog has grown well past an initial handful — 34 wire variants as of
this writing. See the [Model Reference](docs/reference/models/index.md) for
the full, authoritative formula table (canonical parameter names, real LaTeX
formulas, one row per model, kept in sync with the Rust kernels and the
Python parity oracles by convention) — **not duplicated here**: an earlier
hand-copied subset of that table lived on this page, in plain-text notation,
and had already drifted (still `A * exp(...)` after the model reference
itself moved to real LaTeX). One table, one place, linked from here instead.

Every model's mixing/weight parameter is named for what it *is* — e.g. the
pseudo-Voigt Lorentzian fraction is always `fraction`, never `eta`/`frac`
(see the [Model Reference](docs/reference/models/index.md)'s naming-history
section).

---

## DAG Graph Engine (Rust)

```rust
struct CompiledGraph {
    nodes:          Vec<NodeEntry>,
    free_keys:      Vec<String>,               // "node_id.param_name", sorted
    node_free_cols: Vec<Vec<(usize, usize)>>,  // per-node (local_param_idx, jac_col)
    tied_plan:      Arc<TiedPlan>,             // dependency-ordered expr_edge plan
    dataset_offsets: Vec<usize>,                // per-dataset point boundaries (global fits)
}

struct NodeEntry {
    id:            String,
    primitive:     Arc<Primitive>,
    param_names:   Arc<[String]>,
    free_mask:     Vec<bool>,           // vary=true AND no expr, per param
    dataset_index: Option<usize>,       // None = global node; Some(i) = dataset-local
}
```

(`ParamBinding`/`CompiledNode` names some earlier drafts of this document used
do not exist in the current compiler — see `crates/spectrafit-graph/src/compiler.rs`.)

`lower` first rewrites shared parameters (`FitGraphSpec::parameters`) as ties to their
first place, so the compiler and the solvers know parameters of nodes and ties only; the
solver crate gives the result the shared names back. The kernels, the parameter names
and the plan of the ties come from a `CompiledGraphCache`, keyed by the `TopologyKey`
of the graph: nodes, models, names and expressions. Values, bounds, scales and `vary` are
not part of the key, and nothing that depends on them, such as `free_keys`, is kept.

### evaluate(&graph, x_vals, free_params)

```
output[i] = 0.0
for each node n in compiled.nodes:
    p = resolve params via n.free_mask / n.param_names
    for each i, coord in x_vals:               // coord = &x_vals[i]  (len D)
        output[i] += n.model.eval(coord, &p)
```

### jacobian(&graph, x_vals, free_params)

```
jac[i][j] = 0.0
for each node n in compiled.nodes:
    p = resolve params
    node_jac = n.model.jacobian(&x_vals[i], &p)  // exact derivative, coord slice
    for each (local_idx, jac_col) in node_free_cols[node_idx]:
        jac[i][jac_col] += node_jac[local_idx]
```

When `tied_plan` is non-empty, ties are re-applied before each evaluation, and
the Jacobian takes one more column per tied parameter from the same kernels.
Each free column then gets the chain rule through every tie it feeds:

```
J_free = J_kernel(free) + sum over ties t of J_kernel(t) * dt/dfree
```

`dt/dfree` is exact (`TiedPlan::gradients`, forward-mode differentiation of the
expression, through chains of ties), and the standard errors of tied parameters
use the same gradients. Dataset scope and sigma apply to a tied column by the
node it belongs to, so a tie may cross datasets.

---

## Solver

`spectrafit-solver::problem::LmProblem<'a>` implements
`LeastSquaresProblem<f64, Dyn, Dyn>` from the `levenberg-marquardt` crate. It
borrows (does not own) `&'a CompiledGraph` and `&'a [MeasurementSpec]`, plus
per-iteration scratch state (`node_param_bufs`, `free_to_node_param`,
cached `x_concat`/`y_concat`). This is one of several strategy front-ends
`spectrafit-solver` dispatches to (`lm`/`lm-legacy`/`trf`/`irls`/`global`
(differential evolution)/`varpro`/`geodesic`) — LM is the default.

Residual:   `r_i = (y_i - f(x_i)) / sigma_i`
Jacobian:   `dr_i/dp_j = -(df/dp_j) / sigma_i`

### Post-fit statistics

`chi2`, `reduced_chi2`, `AIC` and `BIC` depend on whether the measurement
errors are known, which `noise_model` states. It follows from the `sigma` of the
request and from `FitOptions.noise_scale`, not from the solver. The robust weights of `irls` are not
measurement errors and enter none of the numbers below. `rss` and `r_squared`
are unweighted in every case, as are the post-fit guards that read them.

| `noise_model` | `sigma` given on | `chi2` | deviance |
| --- | --- | --- | --- |
| `known_sigma` | every dataset | `sum(((y_i - f(x_i)) / sigma_i)^2)` | `chi2` |
| `scale_from_residuals` | no dataset | `rss` | `N_points * ln(rss / N_points)` |
| `partial_sigma_scaled` | some datasets | that of the datasets with `sigma` | `chi2 + sum_u(N_u * ln(rss_u / N_u))` |
| `scale_per_dataset` | no dataset, on request | `rss` | `sum_u(N_u * ln(rss_u / N_u))` |
| `banded` | `noise` on at least one, `sigma` on the others | `r^T S^-1 r` | `chi2` |

`u` runs over the datasets without `sigma`. In the two rows with a sum each of them has a
noise level of its own, see below. `poisson` is the value of a fit of counts, whose `chi2` is the
deviance of the counts. `partial_sigma` is only read: unreleased development builds wrote it.

**A noise level per dataset with `irls`.** `robust_noise.rs` updates a robust scale
`s_u = median|r| / 0.6745 * sqrt(N_u / r_u)` for each dataset without `sigma` in the reweighting passes, together with the
weights and under the limits described next. The residual of a dataset with `sigma` is divided by its `sigma` and
by one robust scale over all such datasets before it is weighted.

**A noise level per dataset.** `s_u = sqrt(rss_u / r_u)`, with the redundancy
`r_u = N_u - sum(leverages of the points of u)` in the weighted fit. The points of `u` are
weighted by `1 / s_u`, so fit and scales depend on each other: `noise_scale.rs` repeats the
fit until no scale moves by more than 1e-6, from the spread of `y` on, at most
500 times, and gives up earlier when 60 passes bring no smaller change.
Each pass starts from the last solution. One more from the caller's start, at the settled
scales, looks for a solution with a lower deviance, since the first pass weighted by a guess.
The loop runs around any solver in `dispatch.rs` (`fit_core_reporting`). An estimated scale
travels in a `NoiseModel` next to the data and is never written into their `sigma`, so the
statistics, the covariance and the result can tell it from a measurement error. `global`
searches on the deviance, in which the scales are profiled out, and estimates them in each of its
refinements. Whatever ranks fits (that pick, the restart for unresolved lines, the rows of a
multi-start fit by `aic`) uses the deviance: `chi2` at estimated scales is `r_u`, whatever the
fit. The redundancies come from the SVD that also gives the covariance (`covariance.rs`),
and `sum(r_d) = N_points - rank` over all datasets. A parameter on a bound counts in the
leverages, as it does in `DOF`. A dataset with fewer than 2 spare points, or one that
is reproduced exactly, is refused (`too_few_spare_points`, `exact_fit`). Scales that do not settle, or cannot be
computed because the residuals overflow, leave no success, no standard errors and no covariance.

**Correlated noise.** `MeasurementSpec::noise` holds the covariance `S` of the points as a band matrix. `noise.rs` of the solver
crate checks it once per fit over the points that are used, turns one with a bandwidth of 0 into `sigma`, and keeps the
condition number for the result. `BandedFactor` (`crates/spectrafit-types/src/noise.rs`) has `S = L L^T`. The rows of residuals and Jacobian are
divided by the pivots `L_ii` like by a `sigma`, and `Whitening` then takes the correlation out. That happens where a
solver reads them (`lm_problem.rs`), where the statistics and the covariance are formed (`postfit.rs`), at the
corners of relations and in the returned Jacobian. `varpro`, `irls` and `global` refuse such data in `route`.

One function computes all of these for every solver, `FitStatistics::of_fit` in
`crates/spectrafit-types/src/statistics.rs`, from the data, the model at the end
point and `N_free`. `N_free` counts the linear parameters that `varpro` projects
out. A noise level estimated from the residuals is not counted, so AIC and BIC
compare only between fits of the same data with the same `noise_model`.

```
rss           = sum((y_i - f(x_i))^2)
DOF           = max(N_points - N_free, 1)              # N_points: used points, masked ones left out
reduced_chi2  = chi2 / DOF                             # partial_sigma_scaled: chi2 / max(sum of r_d with sigma, 1)
residual_variance = rss / (N_points - N_free)         # without any sigma and N_points > N_free, else null
AIC           = deviance + 2 * N_free
BIC           = deviance + N_free * ln(N_points)
r_squared     = 1 - rss / sum((y_i - y_mean)^2)        # 1 for constant y

cov (sigma on every dataset) = (J_w^T J_w)^{+}         # J_w[i,:] = J[i,:] / sigma_i, not scaled
cov (scale per dataset)      = (J_w^T J_w)^{+}         # J_w[i,:] = J[i,:] / s_u, no further factor
cov (no sigma)               = (J^T J)^{+} * rss / max(N_points - held - rank, 1)
cov (correlated noise)       = (J^T S^-1 J)^{+}        # from L^-1 J, not scaled
cov (irls, sigma everywhere) = (J_w^T J_w)^{+}         # J_w[i,:] = J[i,:] * sqrt(w_i) / sigma_i
cov (irls, one scale)        = Huber's robust covariance
cov (irls, scale per dataset) = A^{+} B A^{+}          # robust_noise.rs, one term per source of noise
stderr[j]     = sqrt(cov[j,j])
```

`N_free` counts neither fixed nor tied parameters; a parameter on a bound counts. The deviance with
one common level takes `rss` as at least 1e-30. Without `sigma`, `reduced_chi2` is the residual sum of
squares per degree of freedom, in the units of `y` squared, and is not to be compared with 1. For
`N_points <= N_free` the DOF is 1, the result warns `dof_clamped`, and without `sigma` the standard
errors have no basis. The given `sigma` are read as absolute errors.
[What the numbers of a fit mean](docs/explanation/solver-selection.md#post-fit-statistics) states each case, the
differences from lmfit and SciPy, and the sources.

Neither inverse is formed from the Gram matrix `J^T J`, which squares the
condition number. `crates/spectrafit-solver/src/covariance.rs` scales each
column of `J_w` to unit 2-norm (`J_w = A D`), takes the thin SVD
`A = U S V^T` and forms `cov = f^2 D^{-1} V S^{-2} V^T D^{-1}` (`f^2 = 1` with
sigma, `rss / (N_points - rank)` without, held parameters counted in the rank). The relative error is about `kappa(A) * eps`
instead of `kappa(A)^2 * eps`, and nothing over- or underflows for data near
the limits of double precision. The same `S` and `V` decide identifiability.
Directions with `s_i <= 2^10 * p * eps * s_max` are null and are dropped, so a
rank-deficient fit gets the covariance on its identifiable subspace (the
pseudo-inverse). The cut is on `s` itself, the level to which the SVD resolves
a singular value; every direction above it is kept, however small, and a
weakly determined parameter is left to the `2^26` size rule below. A
finite-difference Jacobian is accurate to about `sqrt(eps)` only, and there
the cut stays `s_i^2 <= p * eps * s_max^2`. A parameter with an exactly zero column, or with a share
above rounding level in the null directions (`2^-42` for an analytic
Jacobian, with ties or without, `2^-26` for a forced finite-difference one), has no standard error and `NaN`
(`null`) covariance rows and columns. Those parameters, and any with a finite
standard error above `2^26` times `max(|value|, |start|, scale)` (scale 1 when
unset), are reported as `parameter_unidentified`. A free parameter off its bounds
that none of these warnings names, with a standard error larger than its own size, is
reported as `parameter_poorly_determined` (`poorly_determined.rs`): the size is the kernel's
`feature_scales` where the curve is nonlinear in it, and the range of `y` over the kernel's
`linear_reach` where it is linear. A standard error
is the norm of a row of `f D^{-1} V_r S_r^{-1}`, so it is reported even when
its variance is beyond the range of `f64` (that entry is then `NaN`). VarPro takes its standard errors
from the same function at its solution. The condition number in the result
is still `kappa(J^T J)` of the scaled, unweighted Jacobian.

For multi-dataset global fits: `DOF = sum_d(N_d) - N_free_shared`.

See **Multi-Dataset & Multi-Dimensional Fitting** below.

---

## Standalone Evaluation (No Fitting)

The framework is usable without the solver — a first-class path in both
Python and Rust.

### Python

```python
# Evaluate compiled graph at given parameters, no fitting
y_model: np.ndarray = graph.eval(params, data)

# Per-node component outputs
components: dict[str, np.ndarray] = graph.eval_components(params, data)
```

`FitGraph.eval()` serialises graph + params + data to JSON, calls the Rust
`evaluate` pyfunction, and returns a numpy array. No LM solver is invoked.

### Rust public API

The Python-independent, typed API lives in `spectrafit-graph/src/lib.rs` —
`pub fn` taking real Rust values (not JSON strings), usable as an `rlib`
dependency without pyo3:

```rust
pub fn evaluate(
    graph: &FitGraphSpec,
    params_flat: &HashMap<String, f64>,
    x: &[f64],
) -> Result<Vec<f64>, CoreError>;

pub fn evaluate_components(
    graph: &FitGraphSpec,
    params_flat: &HashMap<String, f64>,
    x: &[f64],
) -> Result<HashMap<String, Vec<f64>>, CoreError>;

pub fn jacobian(
    graph: &FitGraphSpec,
    params_flat: &HashMap<String, f64>,
    x: &[f64],
) -> Result<DMatrix<f64>, CoreError>;
```

Separately, `crates/spectrafit-core/src/lib.rs` (the pyo3 `cdylib`) has its
own **private**, JSON-string-based `evaluate`/`evaluate_components` functions
decorated `#[pyfunction]` — these wrap the typed API above for the Python FFI
boundary and are not themselves `pub`/rlib-consumable.

---

## Multi-Dataset & Multi-Dimensional Fitting

### Multi-dimensional independent variables

The `Model` trait accepts `x: &[f64]` — a coordinate slice of length `D`.
For standard 1-D models `D = 1`; callers pass `&[x_i]`. nD models override
`n_dims()` and expect e.g. `&[x_i, t_i]` for a 2-D energy/temperature surface.

On the Python side `MeasurementData.x` is a numpy array of shape `(N,)` for
1-D or `(N, D)` for nD. Serialised to JSON as a flat `list[list[float]]`
(each inner list is one coordinate vector); 1-D is `[[x0], [x1], ...]`.

```python
class MeasurementData(BaseModel):
    x: list[list[float]]        # shape (N, D); D=1 for 1-D data
    y: list[float]              # shape (N,)
    sigma: list[float] | None   # shape (N,) or None → uniform weight
    label: str | None = None    # optional dataset identifier
    mask: list[bool] | None = None  # shape (N,); True leaves the point out
    nonfinite: Literal["error", "mask"] = "error"  # only "error" supported
```

### Multi-dataset global fitting

`fit()` accepts a single dataset or a list of datasets. All datasets share the
same `FitGraph` (and therefore the same free parameters). Residuals from all
datasets are concatenated before the LM solver sees them.

```python
# single dataset
result = fit(graph, data, options)

# global fit over multiple datasets
result = fit(graph, [data_A, data_B, data_C], options)
```

On the Rust side `LmProblem` borrows `&[MeasurementSpec]` (concatenated into
`x_concat`/`y_concat` once at construction), and

```
DOF = sum_d(N_d) - N_free_shared
```

The `FitResult` is the same schema regardless of whether one or many datasets
were used; `best_fit` and `residuals` are the concatenated arrays in dataset
order.

### Parallel work (Rayon)

Rayon shares out the units below over the pool of the call, which has `threads` workers. Every
unit writes its own part of the output, so the number of threads changes no number of a result. Only the
chunks of a fit with `jacobian_mode` are summed, on the calling thread and in the order of the points.

| Unit | Source | Runs in parallel |
|---|---|---|
| block of points | `spectrafit-graph/src/executor.rs` | curves, residuals, and the Jacobian of a graph with ties, with `dataset_index` or with several coordinates, from 512 points per thread and 1500000 operations on; blocks of 256 points, in the Jacobian with ties as many as fit into 512 kB |
| point with a lattice of its own | `spectrafit-graph/src/operators/pass.rs` | curves with operators on an axis that no lattice fits, by the same rule |
| chunk of rows | `spectrafit-solver/src/row_blocks.rs` | with `jacobian_mode="chunked"` or `"block_arrow"`: 4096 points, or what is left of a dataset, reduced to a matrix of the size of the parameters |
| finite-difference column | `spectrafit-solver/src/finite_difference.rs` | with `jacobian="finite_difference"`, from 65536 evaluations of one model function at one point on (points x nodes x free parameters) |
| batch item | `spectrafit-solver/src/batch.rs` | `fit_batch`, one spectrum each, also with an alignment; fits whose operators keep very many values on fewer threads |
| start | `spectrafit-solver/src/batch.rs` | `fit_multistart`, by the same rule |
| candidate | `spectrafit-solver/src/global.rs` | `solver="global"`: the first population, the generations of `de_update="generational"`, the refinements |
| spectrum | `spectrafit-core/src/lib.rs` | `deglitch` of several spectra, and writing the results of a batch |

A dataset of a joint fit is no unit of its own, except that with `jacobian_mode="block_arrow"` no chunk reaches over two. The exact Jacobian of a graph with one coordinate, without ties and without
`dataset_index`, is computed on one thread, whatever its size. Inside a batch item, a
start or a candidate everything else stays on one thread.

---

## FitResult

```python
class ParameterResult(BaseModel):
    name: str
    value: float
    min: float
    max: float
    vary: bool
    expr: str | None
    stderr: float | None        # None if fit did not converge

class DatasetSlice(BaseModel):
    label: str | None           # from MeasurementData.label
    n_points: int
    best_fit: list[float]       # model output for this dataset (NaN allowed at masked points)
    residuals: list[float]      # (y - f) / sigma for this dataset
    chi2: float                 # this dataset's part of FitResult.chi2
    n_points_used: int | None   # points the fit used; set on every slice (None only in old stored JSON)
    mask: list[bool] | None     # masked request: this dataset's mask (all False if it had none)
    noise_scale: float | None   # noise level estimated for this dataset (None with sigma)
    redundancy: float | None    # its spare points; set when the fit estimates scales
    rss: float | None           # its sum((y - f)^2); set like redundancy

class FitResult(BaseModel):
    schema_version: str = "0.2"
    parameters: dict[str, ParameterResult]
    covariance: list[list[float | None]] | None
    chi2: float                 # weighted by sigma when every dataset has one, else rss
    noise_model: NoiseModel | None  # "known_sigma" | "scale_from_residuals" | "partial_sigma_scaled" | "scale_per_dataset" | "poisson" | "banded" | "partial_sigma"
    rss: float                  # sum((y - f)^2), with and without sigma
    reduced_chi2: float
    residual_variance: float | None  # rss / (N - p) without any sigma, else None
    r_squared: float
    dof: int
    aic: float
    bic: float
    n_iter: int
    n_func_evals: int | None    # None if unavailable
    n_jac_evals: int | None     # None if unavailable
    success: bool
    message: str
    best_fit: list[float]       # concatenated across all datasets; NaN (JSON null) only at masked points
    residuals: list[float]      # concatenated across all datasets
    init_fit: list[float]       # model at initial parameter values
    components: dict[str, list[float]]   # node_id → best_fit per DAG node
    dataset_slices: list[DatasetSlice] | None  # None for single-dataset
    condition_number: float | None       # cond(J^T J) at the solution
    n_de_generations: int | None         # differential-evolution generations, if used
    cost_history: list[float]            # per-iteration cost ½‖r‖² trajectory
    gradient_norm_history: list[float]   # per-iteration ‖J^T r‖_∞
    params_history: list[list[float]]    # per-iteration parameter vector
    covariance_param_order: list[str] | None  # free-param names indexing `covariance`
    derived: dict[str, DerivedQuantity]  # "<node>.area|fwhm|height" -> value, stderr, stderr_reason, fold, fold_distance_se
    derived_fold_margin_se: float | None # near-fold margin k (2.5 se) the derived stderrs were withheld with
    termination: Termination | None      # typed solver stop reason (closed set of 8)
    stationarity: Stationarity | None    # the engine's stationarity test of the end point
    rng: RngRecord | None                # global: algorithm, seed, draws, seed_drawn
    n_points: int | None                 # all points, masked included; set on every result
    n_points_used: int | None            # points the fit used; dof = max(n_points_used - n_free, 1)
    mask: list[bool] | None              # masked request: the request mask echoed, flat over datasets
    warnings: list[ResultWarning]        # typed warnings, e.g. dof_clamped
```

---

## Python / Rust Boundary

All data crosses the boundary as **JSON strings**:

- Python → Rust:  `pydantic_obj.model_dump_json()` passed as `&str` via pyo3
- Rust → Python:  `serde_json::to_string(&result)` returned as `String`

This keeps the pyo3 FFI layer trivial (no custom type conversions) and makes
the boundary independently testable with plain string I/O.

Future: replace JSON with MessagePack for large-dataset performance.

---

## Versioning

A result of the engine carries `schema_version` `"0.2"`. `FitGraph`, `GlobalFitGraph`,
`MeasurementData` and `FitOptions` are read as `"0.1"` or `"0.2"`, with the same result, and are written
as `"0.1"`, or as `"0.2"` when they use a field that `"0.1"` does not have, such as `derived` or `parameters` of a graph. Any other version is refused. Breaking schema changes bump the minor version.

`"0.2"` marks the present meaning of the statistics: `noise_model` says which case applies, and `chi2`
is weighted by `sigma` where it was given. A stored `"0.1"` result with `noise_model` has the same
meaning. One without it is read with unchanged values and a `UserWarning`: its `chi2` is the
unweighted residual sum of squares even if errors were given. See
[Result version 0.2 and older results](docs/explanation/solver-selection.md#result-version-02-and-older-results).
Unknown fields **raise a validation error** (`ConfigDict(extra="forbid")`) —
not silently ignored.

A payload may come in an envelope that names the hash of its schema. Which payloads stay readable, what the
envelope holds and what a change of the format needs is on the page
[Wire compatibility](docs/reference/wire-compatibility.md).

---

## Numerical determinism

- **Same build, same machine: bit for bit.** The same request gives the same result to the last bit, at any
  number of threads, in a single fit and in a batch. A fit that draws random numbers (`solver="global"`)
  needs the same `seed`; without one, the seed it drew is recorded in `result.rng`.
- **Across platforms: within stated bounds.** Between Linux and macOS, the project promises agreement of
  `chi2` to a relative $10^{-10}$ and of every parameter to $10^{-3}$ of its standard error, for a fit that
  converges. This is the bound the project holds itself to, not a measured difference.
  `tests/parity/test_cross_platform_golden.py` holds a few fits to it against the values recorded on Linux.
- **Why not bit for bit across platforms.** `faer` dispatches its linear algebra to the vector instructions
  of the CPU it runs on, the system `libm` rounds `exp` and other functions differently in the last bit,
  and on macOS the batch evaluation uses Apple Accelerate's `vvexp`. A fit that is sensitive to its last
  digits, such as one with nearly identical components, can turn such a difference into a visible one.

---

## Out of Scope

| Feature                         | Notes                                   |
|---------------------------------|-----------------------------------------|
| Confidence interval profiling   | Needs profile-likelihood / MCMC         |
| Plugin / custom model registry  | Needs safe Rust FFI plugin loader       |
| Full covariance matrix input    | Requires Cholesky weight transform      |
| Energy-axis unit metadata       | Orthogonal to fitting logic             |

(`ExprEdge` Rust evaluation and the benchmark/verification engine — both
formerly listed here as out of scope — are implemented; see "Edges" above and
"Benchmark Engine + Report" below.)

---

## Benchmark Engine + Report (`python/oracles`)

The benchmark/verification suite is **registry-driven and pydantic-first**, emitting a
frozen JSON contract consumed by a Vite + React UI. There is no Jinja2/HTML artifact — one
data flow: **benchmark run → results.json → FastAPI → React**.

### Module structure

```
python/oracles/           # was python/benchmark/, then python/extras/bench/ — merged
├── cases.py       # CategoryDef registry + CaseSpec/CaseFamily + build_catalog/materialize
├── models.py      # MODEL_REGISTRY — numpy formulas (the parity oracle for the Rust kernels)
├── backends/      # spectrafit (the SUBJECT) + lmfit, jax/optimistix (cross-check oracles)
├── engine.py      # build_report: run_suite (all 139) + run_featured (deep-dive every case);
│                  #   re-imports _multidim/_global_fit from _engine_multidim (see below)
├── _engine_base.py, _engine_multidim.py, _engine_nested.py, _engine_profile.py
│                  #   engine.py facade split — _engine_multidim.py's _multidim() fits
│                  #   a genuine ≥3-D gaussian_nd recovery (real subject, not a 2-D map);
│                  #   _global_fit() runs a GlobalFitGraph shared-model multi-spectrum joint fit
├── metrics.py     # timing / accuracy / ECDF / spread / pull statistics
├── synth.py       # deterministic synthetic BenchReport (test fixture; never served)
├── bench_contract.py  # the FROZEN BenchReport contract (Pydantic) — single source of truth
├── contract.py    # small shared-leaf module (SolverMeta, _Contract base) — NOT the BenchReport home
├── api.py         # FastAPI: GET /api/report (latest), /api/runs, /api/report/{run_id}
├── reports.py     # run-centric output: .spectrafit_reports/<category>/<date>_run_NNN/
└── cli.py         # `run` (write results.json + manifest.json) · `gate` (regression gate)
```

### Contract → UI

`bench_contract.py` (not `contract.py` — that's a small shared-leaf module) defines the
frozen `BenchReport` contract and is the single source of truth. The FastAPI app publishes
its OpenAPI schema from it; `web/src/openapi.gen.ts` is generated from that live schema
(`npm run contract`) and `web/src/contract/index.ts` re-exports the view types — so the React
views never drift from the Python models. The web app (`web/`, Vite + React) fetches
`/api/report` at boot and renders **2 destinations** — **Standing** (`#standing`, default:
facts masthead + per-backend results table) and **Evidence** (`#evidence`: all cases side
by side, including the N-D and global-fit "Native showcases" section; `#audit` redirects
here) — with no silent fallback and no hardcoded backend ids (enforced by a vitest
source-scan test). A `vitest` suite (`web/src/__tests__/*`) renders every panel from
fixtures without a browser.

### Run & gate

`uv run poe benchmark` writes `results.json` + `manifest.json` into a fresh run dir;
`uv run poe serve` serves the latest over FastAPI; `python -m oracles.cli gate` fails if
the geomean speedup vs the pinned `baseline_solver_id` (default `lmfit`) drops below 1× or
max |Δr²| (LM-family cases) exceeds 1e-3. The test suite (`tests/unit/benchmark/`,
`tests/audit/`) proves the JSON is real (every category deep-dived, analyzed set multiple +
unique, per-case plots distinct, all-finite) before the UI consumes it.

> Adding a model/case is a multi-crate change — see `CLAUDE.md` → "Adding a New Benchmark Model".
