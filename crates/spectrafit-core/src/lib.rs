//! spectrafit-core — PyO3 cdylib bindings.
//!
//! Exposes Python-callable functions:
//!   - `fit(graph_json, data_json, options_json) -> str`
//!   - `fit_arrays(graph_json, x, y, sigma, dataset_sizes, n_dims, options_json,
//!     *, mask=None, threads=None, has_sigma=None, noise_json=None) -> str`
//!   - `fit_arrays_numpy(graph_json, x, y, sigma, dataset_sizes, n_dims, options_json,
//!     *, mask=None, threads=None, has_sigma=None, noise_json=None) -> (str, ndarray)` — like `fit_arrays`, but
//!     bypasses JSON serialisation of per-point arrays and returns the fitted
//!     curve as a NumPy array
//!   - `kernel_jacobian(kind, params_json, x) -> (str, ndarray)` — analytic Jacobian of
//!     a kernel, for all but ten, as an `(n_points, n_params)` array, parameters keyed by name
//!   - `describe(graph_json, dataset_sizes, has_sigma, n_dims, options_json, *, has_noise=None) -> str` — what a
//!     fit would do, without data: solver, Jacobian, order of the free parameters, or the
//!     problems of the request
//!   - `evaluate(graph_json, params_json, data_json, *, dataset=None) -> str`
//!   - `bands(graph_json, result_json, x, n_dims, level, *, sigma=None, quantile=None, dataset=None)
//!     -> str` — the curve of a result with its standard errors
//!   - `evaluate_components(graph_json, params_json, data_json, *, dataset=None) -> str`
//!   - `model_type_wire_strings() -> str` — returns the canonical wire-format
//!     string of every supported model type, in `ModelTypeStr` declaration order
//!   - `fit_arrays_batch(graph_json, x, y, sigma, dataset_sizes, n_dims, options_json,
//!     *, has_sigma=None, threads=None, compact=False, mask=None, align=None, noise_json=None)
//!     -> str` — one independent fit per dataset
//!     (not a joint fit), results in input order, per-item errors
//!   - `fit_multistart_arrays(graph_json, starts, x, y, sigma, dataset_sizes, n_dims,
//!     options_json, *, threads=None, compact=False, mask=None, has_sigma=None, noise_json=None)
//!     -> str` — one fit per start point (rows of `starts`, free parameters in `free_keys` order), rows in
//!     start order, per-row errors
//!   - `capabilities() -> str` — JSON object of engine capabilities that callers
//!     probe instead of checking versions (`{"releases_gil": true, "core_sha": ..., "wire_major": 1,
//!     "schema_hashes": {...}}`)
//!   - `check_jvp(kind, params_json, points_json, options_json) -> str` — the
//!     test kit's Jacobian check of one built-in kernel along random directions
//!     (`spectrafit_models::testing::check_jvp`), as a JSON report
//!   - `deglitch_batch(axes, spectra, excluded, spec_json, *, threads=None) -> str` — the glitches of
//!     many spectra in one call, results in input order, per-item errors
//!   - `baseline(x, y, spec_json) -> str` — a baseline of one spectrum that needs no model of its peaks
//!   - `warmup() -> str` — builds the default worker pool ahead of the first fit
//!     and returns `{"threads": n}`
//!
//! Parallel work runs in the engine's own pools (the `pool` module): importing
//! the extension starts no thread, a pool of named workers (`spectrafit-0`, …)
//! is built on first use and cached per size, and `threads=1` runs on the
//! calling thread without any worker. Rayon's process-wide pool is never built.
//! A process forked from one that used the engine can use it too (the `fork`
//! module).
//!
//! Every solver- or evaluator-invoking entry point runs the solve through
//! `enter_core`: the GIL is released (`Python::detach`) for the whole solve, so
//! other Python threads keep running and a Python thread pool over these entry
//! points scales (Python-side validation in `spectrafit_core.fit` still holds
//! the GIL and limits its scaling).
//!
//! `fit` accepts JSON-encoded data (backwards-compatible, MCP-friendly).
//! `fit_arrays` accepts raw numpy buffers and eliminates JSON serialisation
//! of measurement data — the dominant bottleneck for large datasets.
//! `fit_arrays_numpy` extends `fit_arrays`: returns `(compact_json, best_fit_ndarray)`
//! so the large per-point arrays bypass JSON entirely, cutting 2–3 ms per call.
//! Graph/options remain JSON for reproducibility and language-neutrality.
//! Each JSON graph, data and options argument is the payload itself or an envelope around it
//! (`spectrafit_types::wire`).
//! Errors reach Python as the typed exceptions of `spectrafit_core.exceptions`
//! (see the `errors` module): `SpecError` and its subclass `ParseError` for an
//! invalid request, `EngineError` for an engine failure and `InternalError`
//! for a caught panic. Each carries `kind`, `node` and `param` attributes;
//! `SpecError` and `ParseError` are `ValueError` subclasses, `InternalError`
//! is a `RuntimeError` and `EngineError` neither. The array
//! entry points take a keyword-only `mask`.

#![warn(missing_docs)]
mod errors;
#[cfg(unix)]
mod fork;
mod pool;

/// The stiff ODE solver, only with the cargo feature `ode`.
#[cfg(feature = "ode")]
pub use spectrafit_ode as ode;

use std::borrow::Cow;
use std::collections::HashMap;

use errors::{core_err, engine_err, json_err, panic_err, spec_err};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use spectrafit_solver::{BandsRequest, DataShape};
use spectrafit_types::{
    CoreError, FitGraphSpec, FitOptionsSpec, FitResultSpec, InputError, MeasurementInput,
    MeasurementSpec, ModelTypeStr, NamedGraph, NoiseSpec, QuantileFamily, SpecErrorKind, WireType,
};

/// Git commit of the build, from the `SPECTRAFIT_CORE_SHA` environment variable at
/// compile time; `"unknown"` when unset (for example a plain `maturin develop`).
/// It identifies the compiled binary, which the wheel metadata alone does not.
const CORE_SHA: &str = match option_env!("SPECTRAFIT_CORE_SHA") {
    Some(sha) => sha,
    None => "unknown",
};

// ---------------------------------------------------------------------------
// Internal helper: panic boundary
//
// A Rust panic crossing the PyO3 boundary surfaces in Python as
// `pyo3_runtime.PanicException`, a `BaseException` subclass that slips past
// `except Exception`. `guard` runs the entrypoint body inside `catch_unwind`
// and maps any caught panic to `InternalError` (a `RuntimeError` subclass), so a degenerate input
// (e.g. a kernel arity precondition violated — see the `Model` trait `# Panics`
// contract in spectrafit-models) always reaches the caller as a catchable
// `Exception` rather than an uncatchable `PanicException`.
//
// The JSON entrypoints (`fit`, `evaluate`, `evaluate_components`) capture only
// `&str`, so their closures are `UnwindSafe` and call `guard` directly. The
// array entrypoints (`fit_arrays`, `fit_arrays_numpy`, `kernel_jacobian`) capture PyO3 handles
// (`PyReadonlyArray1`, `Python<'py>`) that are not `UnwindSafe`, so they wrap
// the closure in `std::panic::AssertUnwindSafe`. That assertion is sound here
// because the guarded closure only *reads* its inputs (the numpy buffers are
// read-only views, never written) and builds fresh owned outputs; it mutates no
// shared or long-lived state, so an unwind cannot leave a caller-visible value
// half-modified. The captured handles are borrows the interpreter keeps alive
// for the whole call, and PyO3 itself re-raises whatever this returns.
// ---------------------------------------------------------------------------

fn guard<T>(f: impl FnOnce() -> PyResult<T> + std::panic::UnwindSafe) -> PyResult<T> {
    match std::panic::catch_unwind(f) {
        Ok(result) => result,
        Err(payload) => {
            let msg = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".to_string());
            Err(panic_err(&msg))
        }
    }
}

// ---------------------------------------------------------------------------
// Internal helper: GIL release
//
// `enter_core` runs `work` with the GIL released (`Python::detach`) and inside
// the same `guard` panic boundary, so a panic still reaches Python as a
// catchable `InternalError` (a `RuntimeError`) and errors map exactly as before. `work` must own or
// borrow only `Send` data: no `Bound`, `PyReadonlyArray` or `Python` value may
// be captured (the `Send` bound enforces this at compile time, since those
// handles are `!Send`). Decoding of NumPy buffers therefore happens under the
// GIL first (`decode_array_call`), and only owned data enters `work`.
//
// Releasing the GIL changes no number: the solver is a pure function of its
// owned inputs, and the same code runs, on the same thread, as before.
// ---------------------------------------------------------------------------

fn enter_core<T, F>(py: Python<'_>, work: F) -> PyResult<T>
where
    F: FnOnce() -> PyResult<T> + Send + std::panic::UnwindSafe,
    T: Send,
{
    py.detach(move || {
        guard(move || {
            panic_probe();
            work()
        })
    })
}

/// Reject a `threads` argument of zero or above `pool::MAX_THREADS` before any decoding.
///
/// # Errors
/// `SpecError` with kind `invalid_option` and a message naming `threads`.
fn check_threads(threads: Option<usize>) -> PyResult<()> {
    pool::check(threads).map_err(pool_err)
}

/// Run `work` with `threads` workers (`pool::run`) and flatten its result.
///
/// Called inside an `enter_core` closure, so it runs without the GIL and
/// inside the panic boundary. `None` uses the default pool, `Some(1)` the
/// calling thread.
///
/// # Errors
/// The error of `work`; `SpecError` (`invalid_option`) for zero or too many threads;
/// `EngineError` (`thread_pool`) when the pool cannot be built.
fn in_pool<T, F>(threads: Option<usize>, work: F) -> PyResult<T>
where
    F: FnOnce() -> PyResult<T> + Send,
    T: Send,
{
    pool::run(threads, work).map_err(pool_err)?
}

/// Convert a `pool::PoolError` to its Python exception.
fn pool_err(e: pool::PoolError) -> PyErr {
    let too_many = |name: &str, n: usize| {
        let message = format!("{name} must be <= {}, got {n}", pool::MAX_THREADS);
        spec_err(SpecErrorKind::InvalidOption, message)
    };
    match e {
        pool::PoolError::ZeroThreads => {
            spec_err(SpecErrorKind::InvalidOption, "threads must be >= 1, got 0")
        }
        pool::PoolError::TooManyThreads(n) => too_many("threads", n),
        pool::PoolError::TooManyInEnvironment(n) => too_many("RAYON_NUM_THREADS", n),
        pool::PoolError::Build(msg) => {
            engine_err("thread_pool", format!("cannot build thread pool: {msg}"))
        }
    }
}

/// Name of the environment variable that arms [`panic_probe`].
#[cfg(feature = "panic-probe")]
const PANIC_PROBE_ENV: &str = "SPECTRAFIT_CORE_PANIC_PROBE";

/// Panic on purpose when `SPECTRAFIT_CORE_PANIC_PROBE` is set (test builds only).
///
/// The Python tests of the panic boundary need a real Rust panic inside the
/// guarded closure of `enter_core`, and the input they used to panic on is now
/// refused as a typed error. With the non-default cargo feature `panic-probe`, this runs
/// first inside that closure and panics while the variable is set, so every
/// guarded entry point can be driven into `guard`'s panic arm. Without the
/// feature it compiles to nothing: no wheel build enables the feature, and
/// `tests/meta/test_panic_probe_scope.py` pins that.
///
/// # Panics
///
/// With the `panic-probe` feature, whenever the variable is set.
#[cfg(feature = "panic-probe")]
fn panic_probe() {
    if std::env::var_os(PANIC_PROBE_ENV).is_some() {
        panic!("{PANIC_PROBE_ENV} is set");
    }
}

/// No-op stand-in for the test-only panic probe (feature `panic-probe` off).
#[cfg(not(feature = "panic-probe"))]
#[inline(always)]
fn panic_probe() {}

/// Owned inputs of one array-based fit call, decoded under the GIL.
struct ArrayCall {
    graph: FitGraphSpec,
    options: FitOptionsSpec,
    datasets: Vec<MeasurementSpec>,
}

/// The payload in `json`, taken out of its envelope if it has one ([`spectrafit_types::open_payload`]).
///
/// Every entry point that takes a graph, data or options as JSON does this first, so what is wrong with an
/// envelope is said before anything in it is read, and nothing is compiled. A bare payload comes back as it is.
///
/// # Errors
/// `SpecError` with kind `invalid_envelope`, `unsupported_wire_major`, `unknown_schema_hash` or
/// `unmigratable_schema`.
fn open(wire_type: WireType, json: &str) -> PyResult<Cow<'_, str>> {
    spectrafit_types::open_payload(wire_type, json).map_err(core_err)
}

/// Refuse an unsupported `schema_version` in any JSON payload of a call
/// before any of them is parsed strictly: graph, then measurements, then
/// options. A payload of another wire version is refused for its version even
/// when it also carries fields this version lacks, which the strict parse
/// would report first. Every entry point calls this before its `decode_*`.
fn peek_versions(
    graph_json: &str,
    data_json: Option<&str>,
    options_json: Option<&str>,
) -> PyResult<()> {
    spectrafit_types::peek_schema_version("graph", graph_json).map_err(core_err)?;
    if let Some(data) = data_json {
        spectrafit_types::peek_measurement_schema_versions(data).map_err(core_err)?;
    }
    if let Some(options) = options_json {
        spectrafit_types::peek_schema_version("options", options).map_err(core_err)?;
    }
    Ok(())
}

/// Decode a graph payload and refuse an unsupported `schema_version`.
///
/// Every entry point that takes graph JSON goes through this (a meta test
/// pins it), after [`peek_versions`], so unknown fields
/// (`deny_unknown_fields`) and versions are checked the same way on every
/// path, before anything is compiled. The identifiers are checked here too,
/// so on every path they come after the versions and before the bounds. A
/// `ParseError` keeps the line and column of the original text.
fn decode_graph(json: &str) -> PyResult<FitGraphSpec> {
    let graph: FitGraphSpec = serde_json::from_str(json).map_err(json_err)?;
    spectrafit_types::check_schema_version("graph", Some(graph.schema_version.as_str()))
        .map_err(core_err)?;
    spectrafit_graph::check_identifiers(&graph).map_err(core_err)?;
    Ok(graph)
}

/// Decode an options payload and refuse an unsupported `schema_version`.
fn decode_options(json: &str) -> PyResult<FitOptionsSpec> {
    let options: FitOptionsSpec = serde_json::from_str(json).map_err(json_err)?;
    spectrafit_types::check_schema_version("options", options.schema_version.as_deref())
        .map_err(core_err)?;
    Ok(options)
}

/// Decode a measurement payload (one object or an array) and refuse an
/// unsupported `schema_version` on any of its measurements.
fn decode_data(json: &str) -> PyResult<MeasurementInput> {
    let input: MeasurementInput = serde_json::from_str(json).map_err(json_err)?;
    let check = |i: usize, m: &MeasurementSpec| {
        spectrafit_types::check_schema_version(
            &format!("measurement {i}"),
            m.schema_version.as_deref(),
        )
        .map_err(core_err)
    };
    match &input {
        MeasurementInput::Single(m) => check(0, m)?,
        MeasurementInput::Multi(ms) => {
            for (i, m) in ms.iter().enumerate() {
                check(i, m)?;
            }
        }
    }
    Ok(input)
}

impl ArrayCall {
    /// The call with σ removed from the datasets whose `has_sigma` entry is
    /// `false`: the flat `sigma` buffer holds a value for every point, so it
    /// cannot say by itself that a dataset has none.
    ///
    /// # Errors
    /// `shape_mismatch` when `has_sigma` does not have one entry per dataset.
    fn without_absent_sigma(mut self, has_sigma: Option<Vec<bool>>) -> PyResult<Self> {
        let Some(flags) = has_sigma else {
            return Ok(self);
        };
        if flags.len() != self.datasets.len() {
            return Err(spec_err(
                SpecErrorKind::ShapeMismatch,
                format!(
                    "has_sigma has {} entries but dataset_sizes has {}",
                    flags.len(),
                    self.datasets.len()
                ),
            ));
        }
        for (ds, present) in self.datasets.iter_mut().zip(flags) {
            if !present {
                ds.sigma = None;
            }
        }
        Ok(self)
    }

    /// The call with the correlated noise of its datasets: `noise_json` is a JSON array with a
    /// [`NoiseSpec`] or `null` for each.
    ///
    /// # Errors
    /// `ParseError` for a text that is no such array, `shape_mismatch` when it does not have one entry
    /// per dataset.
    fn with_noise(mut self, noise_json: Option<&str>) -> PyResult<Self> {
        let Some(json) = noise_json else {
            return Ok(self);
        };
        let noise: Vec<Option<NoiseSpec>> = serde_json::from_str(json).map_err(json_err)?;
        if noise.len() != self.datasets.len() {
            return Err(spec_err(
                SpecErrorKind::ShapeMismatch,
                format!(
                    "noise_json has {} entries but dataset_sizes has {}",
                    noise.len(),
                    self.datasets.len()
                ),
            ));
        }
        for (ds, noise) in self.datasets.iter_mut().zip(noise) {
            ds.noise = noise;
        }
        Ok(self)
    }
}

/// The values of a NumPy `bool` mask, read as bytes: a byte other than 0 is `true`.
///
/// NumPy lets a `bool` array hold any byte (`uint8_array.view(bool)`), while a
/// Rust `bool` is 0 or 1 only, so the array is never read as `&[bool]`.
///
/// # Errors
/// `SpecError` (`non_contiguous_array`) for a strided array.
fn mask_values(mask: &Bound<'_, PyArray1<bool>>) -> PyResult<Vec<bool>> {
    let bytes: PyReadonlyArray1<u8> = mask.call_method1("view", ("uint8",))?.extract()?;
    let bytes = bytes.as_slice().map_err(|e| {
        spec_err(
            SpecErrorKind::NonContiguousArray,
            format!("mask array not contiguous: {e}"),
        )
    })?;
    Ok(bytes.iter().map(|&b| b != 0).collect())
}

/// Decode the arguments of `fit_arrays` / `fit_arrays_numpy` into owned data.
///
/// Runs under the GIL (it reads the NumPy views). The checks and their order:
/// the versions of graph and options ([`peek_versions`]), graph JSON, options
/// JSON, then the contiguity and size checks of `x`, `y` and `sigma`.
// Allowed: the decoder takes the array arguments of the binding one to one.
#[allow(clippy::too_many_arguments)]
fn decode_array_call(
    graph_json: &str,
    x: &PyReadonlyArray1<f64>,
    y: &PyReadonlyArray1<f64>,
    sigma: Option<&PyReadonlyArray1<f64>>,
    mask: Option<&Bound<'_, PyArray1<bool>>>,
    dataset_sizes: &[usize],
    n_dims: usize,
    options_json: &str,
) -> PyResult<ArrayCall> {
    let graph_json = &open(WireType::Graph, graph_json)?;
    let options_json = &open(WireType::Options, options_json)?;
    peek_versions(graph_json, None, Some(options_json))?;
    let graph = decode_graph(graph_json)?;
    let options = decode_options(options_json)?;

    let x_slice = x.as_slice().map_err(|e| {
        spec_err(
            SpecErrorKind::NonContiguousArray,
            format!("x array not contiguous: {e}"),
        )
    })?;
    let y_slice = y.as_slice().map_err(|e| {
        spec_err(
            SpecErrorKind::NonContiguousArray,
            format!("y array not contiguous: {e}"),
        )
    })?;
    let sigma_vec: Option<Vec<f64>> = sigma
        .map(|s| {
            s.as_slice().map(|sl| sl.to_vec()).map_err(|e| {
                spec_err(
                    SpecErrorKind::NonContiguousArray,
                    format!("sigma array not contiguous: {e}"),
                )
            })
        })
        .transpose()?;
    let mask_vec: Option<Vec<bool>> = mask.map(mask_values).transpose()?;
    // A flat `sigma` or `mask` of the wrong length is a typed input error that
    // names the first dataset it does not cover exactly, as on the JSON path.
    // Checked once `dataset_sizes` matches `y` (else that error comes first).
    if total_points(dataset_sizes) == Some(y_slice.len()) {
        if let Some((dataset, expected, got)) =
            flat_length_mismatch(dataset_sizes, sigma_vec.as_ref().map(Vec::len))
        {
            return Err(core_err(CoreError::Input(
                InputError::SigmaLengthMismatch {
                    dataset,
                    expected,
                    got,
                },
            )));
        }
        if let Some((dataset, expected, got)) =
            flat_length_mismatch(dataset_sizes, mask_vec.as_ref().map(Vec::len))
        {
            return Err(core_err(CoreError::Input(InputError::MaskLengthMismatch {
                dataset,
                expected,
                got,
            })));
        }
    }

    let mut datasets = split_array_datasets(
        x_slice,
        y_slice,
        sigma_vec.as_deref(),
        dataset_sizes,
        n_dims,
    )?;
    if let Some(m) = mask_vec {
        let mut offset = 0usize;
        for ds in &mut datasets {
            let n = ds.y.len();
            ds.mask = Some(m[offset..offset + n].to_vec());
            offset += n;
        }
    }
    Ok(ArrayCall {
        graph,
        options,
        datasets,
    })
}

/// The number of points `dataset_sizes` adds up to, or `None` when the sum
/// does not fit a `usize`: a wrapped sum could equal `len(y)` and pass the
/// length checks with sizes that no array has.
fn total_points(dataset_sizes: &[usize]) -> Option<usize> {
    dataset_sizes
        .iter()
        .try_fold(0usize, |sum, &size| sum.checked_add(size))
}

/// The first dataset that a flat per-point array of `len` values does not
/// cover exactly, as `(dataset, expected, got)`: `got` is the part of the
/// array that falls in that dataset (the rest of the array for the last one).
/// `None` when `len` is `None` or equals the total point count.
fn flat_length_mismatch(
    dataset_sizes: &[usize],
    len: Option<usize>,
) -> Option<(usize, usize, usize)> {
    let len = len?;
    let total: usize = dataset_sizes.iter().sum();
    if len == total {
        return None;
    }
    let mut offset = 0usize;
    for (dataset, &size) in dataset_sizes.iter().enumerate() {
        let got = len.saturating_sub(offset);
        let last = dataset + 1 == dataset_sizes.len();
        if got < size || (last && got != size) {
            return Some((dataset, size, got));
        }
        offset += size;
    }
    // No dataset at all, but values: they belong to no point.
    Some((0, 0, len))
}

// ---------------------------------------------------------------------------
// Internal helper: flatten MeasurementSpec.x into a Vec<f64>
//
// Python sends x as "points × dims" where each inner list is one point's
// coordinates: x[i] = [x_value_for_point_i].  We extract x[i][0] for each i.
// ---------------------------------------------------------------------------

/// Flatten a validated 1-D MeasurementSpec's x into a `Vec<f64>` (point's first
/// coordinate). The caller (`collect_eval_x`) has already rejected empty rows, so
/// `first()` is guaranteed present — no silent `unwrap_or(0.0)` fabrication.
fn flatten_x(spec: &MeasurementSpec) -> Vec<f64> {
    spec.x.iter().map(|row| row[0]).collect()
}

/// Collect the 1-D x grid for `evaluate`/`evaluate_components`. Both wrap the
/// graph's 1-D, single-dataset evaluator, so reject multi-dataset / n-D inputs
/// explicitly rather than silently using only the first dataset's first dimension
/// (which produced wrong curves with no error for `Multi`/2-D input). Empty
/// coordinate rows are rejected too — previously they were silently fabricated as
/// `x = 0.0`, returning a wrong curve with no error. A graph of n-D models is
/// refused for such a grid by [`check_eval_graph`].
fn collect_eval_x(input: MeasurementInput) -> PyResult<Vec<f64>> {
    let datasets = input.into_vec();
    if datasets.len() > 1 {
        return Err(spec_err(SpecErrorKind::ShapeMismatch, format!(
            "evaluate() supports a single dataset only (got {}); use fit() for multi-dataset graphs",
            datasets.len()
        )));
    }
    match datasets.first() {
        Some(spec) if spec.x.iter().any(|row| row.len() > 1) => Err(spec_err(
            SpecErrorKind::ShapeMismatch,
            "evaluate() is 1-D only; got n-D coordinates — use fit_arrays with n_dims for n-D models",
        )),
        Some(spec) if spec.x.iter().any(Vec::is_empty) => Err(spec_err(
            SpecErrorKind::ShapeMismatch,
            "evaluate() received an x point with no coordinates (empty row); \
             every point must carry at least one coordinate",
        )),
        Some(spec) => Ok(flatten_x(spec)),
        None => Ok(Vec::new()),
    }
}

/// Refuse a graph that cannot be evaluated on the 1-D grid `x`: first one that
/// does not compile, then one whose models read more than one coordinate, which
/// would take neighbouring points of the grid for the coordinates of one. An
/// empty grid has no points to misread.
///
/// # Errors
/// The first problem of `spectrafit_graph::check_graph`, then `SpecError` with
/// kind `dimensionality_mismatch`.
fn check_eval_graph(graph: &FitGraphSpec, x: &[f64]) -> PyResult<()> {
    spectrafit_graph::check_graph(graph)
        .and_then(|()| spectrafit_graph::check_dimensions(graph, x.first().map(|_| (0, 1))))
        .map_err(core_err)
}

/// The number of a dataset, counted from 0.
///
/// # Errors
/// `SpecError` with kind `dataset_index_out_of_range` for a negative one.
fn dataset_number(asked: i64) -> PyResult<usize> {
    usize::try_from(asked).map_err(|_| {
        spec_err(
            SpecErrorKind::DatasetIndexOutOfRange,
            format!("dataset must be at least 0, got {asked}: datasets are counted from 0"),
        )
    })
}

// ---------------------------------------------------------------------------
// Internal helper: transpose Python "points × dims" x format to Rust solver's
// "dims × points" format.
//
// Python schema:  x[i][d]  — i-th data point, d-th dimension
// Rust solver:    x[d][i]  — d-th dimension, i-th value along that dimension
//
// Example: [[0.0],[1.0],[2.0]] (3 pts × 1 dim) → [[0.0,1.0,2.0]] (1 dim × 3 pts)
// ---------------------------------------------------------------------------

fn transpose_x_for_solver(spec: MeasurementSpec) -> PyResult<MeasurementSpec> {
    if spec.x.is_empty() {
        return Ok(spec);
    }

    let n_points = spec.x.len();
    let n_dims = spec.x[0].len();
    if n_dims == 0 {
        return Err(spec_err(
            SpecErrorKind::ShapeMismatch,
            "fit() received an x point with no coordinates (empty row); \
             every point must carry at least one coordinate",
        ));
    }
    // Reject ragged input rather than silently padding short rows with 0.0,
    // which produced a wrong fit with no error.
    if let Some(bad) = spec.x.iter().position(|row| row.len() != n_dims) {
        return Err(spec_err(
            SpecErrorKind::ShapeMismatch,
            format!(
                "fit() received ragged x: point 0 has {n_dims} coordinate(s) but point \
             {bad} has {}; all points must share the same dimensionality",
                spec.x[bad].len()
            ),
        ));
    }

    let mut transposed: Vec<Vec<f64>> = vec![Vec::with_capacity(n_points); n_dims];
    for row in &spec.x {
        for (d, col) in transposed.iter_mut().enumerate() {
            col.push(row[d]);
        }
    }

    Ok(MeasurementSpec {
        x: transposed,
        ..spec
    })
}

// ---------------------------------------------------------------------------
// #[pyfunction] fit
// ---------------------------------------------------------------------------

/// Run a full fit and return the result as JSON.
///
/// The solver is selected by `options_json`'s `solver` field (default `lm`);
/// see `spectrafit_solver::fit` for the accepted solver strings.
///
/// Arguments (all JSON strings):
/// - `graph_json`   — serialised `FitGraphSpec`
/// - `data_json`    — serialised `MeasurementInput` (single or array)
/// - `options_json` — serialised `FitOptionsSpec`
///
/// Returns a JSON string matching the `FitResult` Python schema. The solve
/// runs in the default worker pool.
#[pyfunction]
fn fit(py: Python<'_>, graph_json: &str, data_json: &str, options_json: &str) -> PyResult<String> {
    enter_core(py, || {
        // 1. Deserialise inputs
        let graph_json = &open(WireType::Graph, graph_json)?;
        let data_json = &open(WireType::Measurements, data_json)?;
        let options_json = &open(WireType::Options, options_json)?;
        peek_versions(graph_json, Some(data_json), Some(options_json))?;
        let graph = decode_graph(graph_json)?;
        let input = decode_data(data_json)?;
        let options = decode_options(options_json)?;

        let datasets: Vec<MeasurementSpec> = input
            .into_vec()
            .into_iter()
            .map(transpose_x_for_solver)
            .collect::<PyResult<_>>()?;

        // 2. Run solver
        let result = in_pool(None, || {
            spectrafit_solver::fit(&graph, datasets, &options).map_err(core_err)
        })?;

        // 3. Serialise result to JSON
        serde_json::to_string(&result).map_err(json_err)
    })
}

// ---------------------------------------------------------------------------
// #[pyfunction] describe
// ---------------------------------------------------------------------------

/// Decode a graph whose models need not exist, so that a list of its problems can name them.
///
/// Versions are checked as in [`decode_graph`]; identifiers are part of the list.
fn decode_named_graph(json: &str) -> PyResult<NamedGraph> {
    let named = NamedGraph::from_json(json).map_err(json_err)?;
    spectrafit_types::check_schema_version("graph", Some(named.graph.schema_version.as_str()))
        .map_err(core_err)?;
    Ok(named)
}

/// What a fit of the graph to data of this shape would do, as a JSON object with the fields
/// of [`spectrafit_types::DescriptionSpec`]; no data and no evaluation of a model.
///
/// A request that cannot be fitted gives the list `problems` instead of an error. `n_dims`
/// is the number of coordinates per point, `None` for the one the models read. `has_noise` says which
/// datasets have correlated noise, `None` for no one.
#[pyfunction]
#[pyo3(signature = (graph_json, dataset_sizes, has_sigma, n_dims, options_json, *, has_noise=None))]
fn describe(
    py: Python<'_>,
    graph_json: &str,
    dataset_sizes: Vec<usize>,
    has_sigma: Vec<bool>,
    n_dims: Option<usize>,
    options_json: &str,
    has_noise: Option<Vec<bool>>,
) -> PyResult<String> {
    enter_core(py, || {
        let graph_json = &open(WireType::Graph, graph_json)?;
        let options_json = &open(WireType::Options, options_json)?;
        peek_versions(graph_json, None, Some(options_json))?;
        let graph = decode_named_graph(graph_json)?;
        let options = decode_options(options_json)?;
        let shape = DataShape {
            sizes: &dataset_sizes,
            n_dims,
            has_sigma: &has_sigma,
            has_noise: &has_noise.unwrap_or_default(),
        };
        let description =
            spectrafit_solver::describe(&graph, &shape, &options).map_err(core_err)?;
        serde_json::to_string(&description).map_err(json_err)
    })
}

// ---------------------------------------------------------------------------
// #[pyfunction] validate_graph
// ---------------------------------------------------------------------------

/// The problems of a graph that is to be fitted, as a JSON array of
/// `{"kind", "node", "param", "message"}`; empty when the graph can be fitted.
/// The list ends after about 1 MiB of text and its cycles share no
/// tie, so it stays small whatever the graph.
///
/// The list is sorted for someone who corrects the graph: by the position of
/// the node in the graph, then by parameter name, problems at the same place in
/// the order of `spectrafit_graph::validate`. Problems without a node come
/// first, those on a node the graph does not have last. A fit raises the first
/// problem in the order of the rules, which need not be the first here.
#[pyfunction]
fn validate_graph(py: Python<'_>, graph_json: &str) -> PyResult<String> {
    enter_core(py, || {
        let graph_json = &open(WireType::Graph, graph_json)?;
        peek_versions(graph_json, None, None)?;
        let graph = decode_graph(graph_json)?;
        let mut problems: Vec<_> = spectrafit_graph::validate(&graph)
            .into_iter()
            .map(|problem| {
                let kind = problem.kind();
                match problem {
                    CoreError::Spec {
                        node,
                        param,
                        message,
                        ..
                    } => (kind, node, param, message),
                    other => (kind, None, None, other.to_string()),
                }
            })
            .collect();
        let mut positions: HashMap<&str, usize> = HashMap::new();
        for (position, (id, _)) in graph.parameter_sets().enumerate() {
            positions.entry(id).or_insert(position);
        }
        problems.sort_by_cached_key(|(_, node, param, _)| {
            let place = node.as_ref().map(|id| {
                let position = positions.get(id.as_str()).copied();
                position.unwrap_or(usize::MAX)
            });
            (place, param.clone())
        });
        let listed: Vec<_> = problems
            .iter()
            .map(|(kind, node, param, message)| {
                serde_json::json!({
                    "kind": kind, "node": node, "param": param, "message": message
                })
            })
            .collect();
        serde_json::to_string(&listed).map_err(json_err)
    })
}

// ---------------------------------------------------------------------------
// #[pyfunction] canonicalize
// ---------------------------------------------------------------------------

/// The graph in its canonical form ([`spectrafit_graph::to_canonical_json`]) as a JSON object:
/// the same text for the same graph, whatever the order of its nodes and ties.
#[pyfunction]
fn canonicalize(py: Python<'_>, graph_json: &str) -> PyResult<String> {
    enter_core(py, || {
        let graph_json = &open(WireType::Graph, graph_json)?;
        peek_versions(graph_json, None, None)?;
        let graph = decode_graph(graph_json)?;
        spectrafit_graph::to_canonical_json(&graph).map_err(core_err)
    })
}

// ---------------------------------------------------------------------------
// #[pyfunction] evaluate
// ---------------------------------------------------------------------------

/// Evaluate the model sum at every x-point and return a JSON array.
///
/// Arguments (all JSON strings):
/// - `graph_json`  — serialised `FitGraphSpec`
/// - `params_json` — flat dict `{"node.param": value, ...}`
/// - `data_json`   — serialised `MeasurementInput`
/// - `dataset`     — optional keyword: whose curve, for a graph with nodes of one dataset. Such a graph is
///                   refused without it (`invalid_option`)
///
/// Returns a JSON array `[f64, ...]`. Evaluation runs in the default worker
/// pool.
#[pyfunction]
#[pyo3(signature = (graph_json, params_json, data_json, *, dataset=None))]
fn evaluate(
    py: Python<'_>,
    graph_json: &str,
    params_json: &str,
    data_json: &str,
    dataset: Option<i64>,
) -> PyResult<String> {
    enter_core(py, || {
        // 1. Deserialise
        let graph_json = &open(WireType::Graph, graph_json)?;
        let data_json = &open(WireType::Measurements, data_json)?;
        peek_versions(graph_json, Some(data_json), None)?;
        let graph = decode_graph(graph_json)?;
        let params: HashMap<String, f64> = serde_json::from_str(params_json).map_err(json_err)?;
        let input = decode_data(data_json)?;

        // 2. Collect x values (single-dataset, 1-D only — rejects Multi/n-D explicitly)
        let x: Vec<f64> = collect_eval_x(input)?;

        check_eval_graph(&graph, &x)?;
        let dataset = dataset.map(dataset_number).transpose()?;

        // 3. Evaluate
        let values = in_pool(None, || {
            spectrafit_graph::evaluate_dataset(&graph, &params, &x, dataset).map_err(core_err)
        })?;

        // 4. Serialise
        serde_json::to_string(&values).map_err(json_err)
    })
}

// ---------------------------------------------------------------------------
// #[pyfunction] evaluate_components
// ---------------------------------------------------------------------------

/// Evaluate each node independently and return a JSON object.
///
/// Arguments (all JSON strings):
/// - `graph_json`  — serialised `FitGraphSpec`
/// - `params_json` — flat dict `{"node.param": value, ...}`
/// - `data_json`   — serialised `MeasurementInput`
/// - `dataset`     — optional keyword: whose curve, for a graph with nodes of one dataset. Such a graph is
///                   refused without it (`invalid_option`)
///
/// Returns a JSON object `{"node_id": [f64, ...], ...}`. Evaluation runs in
/// the default worker pool.
#[pyfunction]
#[pyo3(signature = (graph_json, params_json, data_json, *, dataset=None))]
fn evaluate_components(
    py: Python<'_>,
    graph_json: &str,
    params_json: &str,
    data_json: &str,
    dataset: Option<i64>,
) -> PyResult<String> {
    enter_core(py, || {
        // 1. Deserialise
        let graph_json = &open(WireType::Graph, graph_json)?;
        let data_json = &open(WireType::Measurements, data_json)?;
        peek_versions(graph_json, Some(data_json), None)?;
        let graph = decode_graph(graph_json)?;
        let params: HashMap<String, f64> = serde_json::from_str(params_json).map_err(json_err)?;
        let input = decode_data(data_json)?;

        // 2. Collect x values (single-dataset, 1-D only — rejects Multi/n-D explicitly)
        let x: Vec<f64> = collect_eval_x(input)?;

        check_eval_graph(&graph, &x)?;
        let dataset = dataset.map(dataset_number).transpose()?;

        // 3. Evaluate components
        let components = in_pool(None, || {
            spectrafit_graph::evaluate_components_dataset(&graph, &params, &x, dataset)
                .map_err(core_err)
        })?;

        // 4. Serialise
        serde_json::to_string(&components).map_err(json_err)
    })
}

// ---------------------------------------------------------------------------
// #[pyfunction] bands
// ---------------------------------------------------------------------------

/// The curve of a result at new points with its standard errors, as a JSON object with the fields of
/// [`spectrafit_types::BandsSpec`].
///
/// - `graph_json`  — the fitted graph
/// - `result_json` — a `FitResultSpec`; its per-point arrays are not read and may be empty
/// - `x`           — the points, point-major with stride `n_dims`
/// - `level`       — the probability of the band
/// - `sigma`       — the noise of a new measurement, one value or one per point
/// - `quantile`    — `"normal"` or `"t"`; `None` for the one that goes with the covariance
/// - `dataset`     — whose curve, for a graph with nodes of one dataset
// Allowed: the keywords of the binding one to one.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (graph_json, result_json, x, n_dims, level, *, sigma=None, quantile=None, dataset=None))]
fn bands(
    py: Python<'_>,
    graph_json: &str,
    result_json: &str,
    x: PyReadonlyArray1<f64>,
    n_dims: usize,
    level: f64,
    sigma: Option<PyReadonlyArray1<f64>>,
    quantile: Option<&str>,
    dataset: Option<i64>,
) -> PyResult<String> {
    // The order of the points matters and not their place in memory, so strides are fine.
    let x: Vec<f64> = x.as_array().iter().copied().collect();
    let sigma: Option<Vec<f64>> = sigma.map(|s| s.as_array().iter().copied().collect());
    enter_core(py, || {
        let graph_json = &open(WireType::Graph, graph_json)?;
        let result_json = &open(WireType::Result, result_json)?;
        peek_versions(graph_json, None, None)?;
        let graph = decode_graph(graph_json)?;
        let result: FitResultSpec = serde_json::from_str(result_json).map_err(json_err)?;
        let quantile = match quantile {
            None => None,
            Some("normal") => Some(QuantileFamily::Normal),
            Some("t") => Some(QuantileFamily::T),
            Some(other) => {
                return Err(spec_err(
                    SpecErrorKind::InvalidOption,
                    format!("quantile must be 'normal' or 't', got '{other}'"),
                ))
            }
        };
        let request = BandsRequest {
            x: &x,
            n_dims,
            sigma: sigma.as_deref(),
            level,
            quantile,
            dataset,
        };
        let bands = in_pool(None, || {
            spectrafit_solver::bands(&graph, &result, &request).map_err(core_err)
        })?;
        serde_json::to_string(&bands).map_err(json_err)
    })
}

// ---------------------------------------------------------------------------
// #[pyfunction] fit_arrays
// ---------------------------------------------------------------------------

/// Run a fit using raw numpy arrays for measurement data.
///
/// The solver is selected by `options_json`'s `solver` field (default `lm`);
/// see `spectrafit_solver::fit` for the accepted solver strings.
///
/// This eliminates JSON serialisation of x/y/sigma, which is the dominant
/// bottleneck for large datasets (scales as O(n)).
///
/// Arguments:
/// - `graph_json`     — serialised `FitGraphSpec` (JSON string)
/// - `x`              — flat 1-D numpy array of x-values in point-major layout
///                      (stride `n_dims`): point `i` of a dataset occupies the
///                      slice `x[i*n_dims .. (i+1)*n_dims]`, concatenated across
///                      datasets (shape `(n_total * n_dims,)`)
/// - `y`              — flat 1-D numpy array of observed values (shape `(n_total,)`)
/// - `sigma`          — optional 1-D numpy array of per-point σ (shape `(n_total,)`)
/// - `dataset_sizes`  — Python list of `int` giving the number of points per
///                      dataset; must sum to `len(y)`.  Pass `[len(y)]` for a
///                      single dataset.
/// - `n_dims`         — number of x-dimensions per point (1 or 2).  The flat `x`
///                      buffer is strided by this and reshaped to dims × points.
/// - `options_json`   — serialised `FitOptionsSpec` (JSON string)
/// - `mask`           — optional keyword, 1-D bool array (shape `(n_total,)`);
///                      `true` leaves the point out of the fit (see
///                      `spectrafit_solver::fit`)
/// - `threads`        — optional keyword, worker count (1 to 1024) for this call.
///                      `None` runs in the default pool, `1` on the calling
///                      thread with no worker; the result is the same at any
///                      count. Any other is a `SpecError` (`invalid_option`).
/// - `has_sigma`      — optional keyword, list of `bool`, one per dataset. When
///                      `sigma` is given, a `false` entry fits that dataset
///                      without σ (its slice of `sigma` is ignored).
///
/// Returns a JSON string matching the `FitResult` Python schema.
///
/// Every failure reaches Python as a catchable exception of
/// `spectrafit_core.exceptions`; a Rust panic raised inside the solver becomes
/// `InternalError`, a `RuntimeError` (see the `guard` panic boundary above).
#[pyfunction]
#[pyo3(signature = (graph_json, x, y, sigma, dataset_sizes, n_dims, options_json, *, mask=None, threads=None, has_sigma=None, noise_json=None))]
// Allowed: PyO3 binding contract — the arguments mirror the Python boundary
// (see `fit_arrays_numpy`); `py` is the injected GIL token, not a Python argument.
#[allow(clippy::too_many_arguments)]
fn fit_arrays(
    py: Python<'_>,
    graph_json: &str,
    x: PyReadonlyArray1<f64>,
    y: PyReadonlyArray1<f64>,
    sigma: Option<PyReadonlyArray1<f64>>,
    dataset_sizes: Vec<usize>,
    n_dims: usize,
    options_json: &str,
    mask: Option<PyReadonlyArray1<bool>>,
    threads: Option<usize>,
    has_sigma: Option<Vec<bool>>,
    noise_json: Option<&str>,
) -> PyResult<String> {
    check_threads(threads)?;
    // 1-2. Under the GIL: decode JSON and copy the NumPy buffers into owned
    // data, inside the panic boundary (see the `guard` block above for why
    // `AssertUnwindSafe` is sound: the closure only reads the views).
    let call = guard(std::panic::AssertUnwindSafe(|| {
        decode_array_call(
            graph_json,
            &x,
            &y,
            sigma.as_ref(),
            mask.as_deref(),
            &dataset_sizes,
            n_dims,
            options_json,
        )
    }))?
    .without_absent_sigma(has_sigma)?
    .with_noise(noise_json)?;

    // 3. Without the GIL: run the solver and encode the JSON result.
    enter_core(py, move || {
        in_pool(threads, move || {
            let result = spectrafit_solver::fit(&call.graph, call.datasets, &call.options)
                .map_err(core_err)?;
            serde_json::to_string(&result).map_err(json_err)
        })
    })
}

// ---------------------------------------------------------------------------
// Internal helper: split flat point-major arrays into per-dataset specs.
//
// `x_slice` is point-major with stride `n_dims`: point `i` of the concatenated
// stream occupies `x_slice[i*n_dims .. (i+1)*n_dims]`.  Each per-dataset spec is
// reshaped to the solver's dims × points layout (matching `transpose_x_for_solver`
// on the JSON path).  `n_dims` of 1 reproduces the original 1-D behaviour.
// ---------------------------------------------------------------------------

fn split_array_datasets(
    x_slice: &[f64],
    y_slice: &[f64],
    sigma_slice: Option<&[f64]>,
    dataset_sizes: &[usize],
    n_dims: usize,
) -> PyResult<Vec<MeasurementSpec>> {
    if n_dims == 0 {
        return Err(spec_err(
            SpecErrorKind::InvalidOption,
            "n_dims must be >= 1",
        ));
    }

    let n_total = total_points(dataset_sizes).ok_or_else(|| {
        spec_err(
            SpecErrorKind::ShapeMismatch,
            "the sum of dataset_sizes overflows usize",
        )
    })?;
    if n_total != y_slice.len() {
        return Err(spec_err(
            SpecErrorKind::ShapeMismatch,
            format!(
                "dataset_sizes sum ({}) != len(y) ({})",
                n_total,
                y_slice.len()
            ),
        ));
    }
    // Checked multiply: an adversarial dataset_sizes could overflow usize and make
    // the length check pass spuriously, then panic on slice indexing below.
    let x_expected = n_total.checked_mul(n_dims).ok_or_else(|| {
        spec_err(
            SpecErrorKind::ShapeMismatch,
            "n_total * n_dims overflows usize (dataset_sizes too large)",
        )
    })?;
    if x_expected != x_slice.len() {
        return Err(spec_err(
            SpecErrorKind::ShapeMismatch,
            format!(
                "n_total * n_dims ({n_total} * {n_dims} = {x_expected}) != len(x) ({})",
                x_slice.len()
            ),
        ));
    }

    // Without points the length check above accepts any `n_dims`, so it must not decide how
    // much memory is reserved. With points it is bounded by the length of x.
    let n_rows = if n_total == 0 { 1 } else { n_dims };

    let mut datasets: Vec<MeasurementSpec> = Vec::with_capacity(dataset_sizes.len());
    let mut point_offset = 0usize;
    for &size in dataset_sizes {
        let x_base = point_offset * n_dims;
        // Reshape point-major (points × dims) into dims × points rows. The size
        // checks above guarantee these ranges are in-bounds, but use `get(..)` so
        // any future invariant drift surfaces as a clean ValueError, not a panic.
        let mut x_dims: Vec<Vec<f64>> = vec![Vec::with_capacity(size); n_rows];
        for i in 0..size {
            let pt = x_slice
                .get(x_base + i * n_dims..x_base + (i + 1) * n_dims)
                .ok_or_else(|| {
                    spec_err(
                        SpecErrorKind::ShapeMismatch,
                        "x slice out of bounds while reshaping",
                    )
                })?;
            for (d, col) in x_dims.iter_mut().enumerate() {
                col.push(pt[d]);
            }
        }
        let y_chunk = y_slice
            .get(point_offset..point_offset + size)
            .ok_or_else(|| {
                spec_err(
                    SpecErrorKind::ShapeMismatch,
                    "y slice out of bounds while splitting datasets",
                )
            })?
            .to_vec();
        let sigma_chunk = match sigma_slice {
            Some(s) => Some(
                s.get(point_offset..point_offset + size)
                    .ok_or_else(|| {
                        spec_err(
                            SpecErrorKind::ShapeMismatch,
                            "sigma slice out of bounds while splitting datasets",
                        )
                    })?
                    .to_vec(),
            ),
            None => None,
        };
        datasets.push(MeasurementSpec {
            schema_version: None,
            x: x_dims,
            y: y_chunk,
            sigma: sigma_chunk,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        });
        point_offset += size;
    }
    Ok(datasets)
}

// ---------------------------------------------------------------------------
// #[pyfunction] fit_arrays_numpy
// ---------------------------------------------------------------------------

/// Like `fit_arrays`, but bypasses JSON serialisation of per-point arrays.
///
/// Returns `(compact_result_json, best_fit_array)` where:
/// - `compact_result_json` contains parameters, scalar fit metrics and the
///   derived quantities only (best_fit / residuals / init_fit / components
///   are stripped out).
/// - `best_fit_array` is a 1-D float64 NumPy array of fitted values.
///
/// This eliminates the dominant per-call overhead (~2 ms) when the caller
/// only needs the fitted curve as a NumPy array, not as a JSON list.
///
/// The keywords `mask`, `threads`, `has_sigma` and `noise_json` are those of `fit_arrays`.
///
/// This is one of the two deliberate exemptions from the "every `#[pyfunction]`
/// returns a JSON string" boundary rule (the other is `kernel_jacobian`): the
/// ndarray is the whole point of the zero-copy path. Any other `#[pyfunction]`
/// must keep returning a JSON string.
///
/// Every failure reaches Python as a catchable exception of
/// `spectrafit_core.exceptions`; a Rust panic raised inside the solver becomes
/// `InternalError`, a `RuntimeError` (see the `guard` panic boundary above).
// Allowed: PyO3 binding contract — 8 args mirror the Python boundary the
// caller already constructs; squashing into a struct would force the Python
// side to build an intermediate object on every call (defeats the
// "eliminates ~2 ms per-call overhead" goal stated above).
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (graph_json, x, y, sigma, dataset_sizes, n_dims, options_json, *, mask=None, threads=None, has_sigma=None, noise_json=None))]
fn fit_arrays_numpy<'py>(
    py: Python<'py>,
    graph_json: &str,
    x: PyReadonlyArray1<f64>,
    y: PyReadonlyArray1<f64>,
    sigma: Option<PyReadonlyArray1<f64>>,
    dataset_sizes: Vec<usize>,
    n_dims: usize,
    options_json: &str,
    mask: Option<PyReadonlyArray1<bool>>,
    threads: Option<usize>,
    has_sigma: Option<Vec<bool>>,
    noise_json: Option<&str>,
) -> PyResult<(String, Bound<'py, PyArray1<f64>>)> {
    check_threads(threads)?;
    // Under the GIL: decode JSON and copy the NumPy buffers into owned data,
    // inside the panic boundary (see the `guard` block above for why
    // `AssertUnwindSafe` is sound: the closure only reads the views).
    let call = guard(std::panic::AssertUnwindSafe(|| {
        decode_array_call(
            graph_json,
            &x,
            &y,
            sigma.as_ref(),
            mask.as_deref(),
            &dataset_sizes,
            n_dims,
            options_json,
        )
    }))?
    .without_absent_sigma(has_sigma)?
    .with_noise(noise_json)?;

    // Without the GIL: solve, strip the per-point arrays, encode the compact JSON.
    let (compact_json, best_fit) = enter_core(py, move || {
        let mut result = in_pool(threads, move || {
            spectrafit_solver::fit(&call.graph, call.datasets, &call.options).map_err(core_err)
        })?;

        // Extract best_fit before stripping the large arrays from the result.
        let best_fit = std::mem::take(&mut result.best_fit);
        result.residuals.clear();
        result.init_fit.clear();
        result.components.clear();
        result.dataset_slices = None;

        let compact_json = serde_json::to_string(&result).map_err(json_err)?;
        Ok((compact_json, best_fit))
    })?;

    // Back under the GIL: hand the fitted curve to NumPy without a JSON round trip.
    let best_fit_array = PyArray1::from_vec(py, best_fit);
    Ok((compact_json, best_fit_array))
}

// ---------------------------------------------------------------------------
// #[pyfunction] kernel_jacobian
// ---------------------------------------------------------------------------

/// JSON form of a validity ratio: the number when finite, else the string `"inf"` or
/// `"nan"`.
///
/// `serde_json` would write a non-finite `f64` as `null`, which a reader cannot tell
/// from a missing value; `sigma = 0` makes `gamma_over_sigma` `inf` (or `nan` for
/// `gamma = 0`) and `reach_over_sigma` `inf` (or `nan`).
fn json_ratio(v: f64) -> serde_json::Value {
    if v.is_finite() {
        serde_json::json!(v)
    } else if v.is_nan() {
        serde_json::json!("nan")
    } else {
        serde_json::json!("inf")
    }
}

/// Decode the arguments of `kernel_jacobian` into owned data, under the GIL.
///
/// Checks run in the documented order: contiguity of `x`, then the parameter
/// JSON (an object of numbers keyed by parameter name; a repeated key is a
/// `JSON parse error: duplicate parameter key '<name>'`, never a silent last-wins).
fn decode_kernel_jacobian(
    params_json: &str,
    x: &PyReadonlyArray1<f64>,
) -> PyResult<(std::collections::BTreeMap<String, f64>, Vec<f64>)> {
    let xs = x
        .as_slice()
        .map_err(|e| {
            spec_err(
                SpecErrorKind::NonContiguousArray,
                format!("x array not contiguous: {e}"),
            )
        })?
        .to_vec();
    let params = spectrafit_types::parse_unique_param_map(params_json).map_err(json_err)?;
    Ok((params, xs))
}

/// Exact Jacobian of one kernel with one coordinate, as a NumPy array.
///
/// Returns `(meta_json, J)`: `J` is a new, owned, C-contiguous float64 array of
/// shape `(len(x), n_params)` with `J[i, j] = d f(x_i) / d p_j`, columns in the
/// kernel's `param_names` order; `meta_json` carries `kind`, `param_names`,
/// `method` (`"analytic"`), `n_points` and `layout`. Parameters are passed by
/// name in `params_json`, so a permuted vector cannot yield a valid but wrong
/// Jacobian. Finite inputs that overflow a kernel (`sigma = 0`) return the IEEE
/// `inf`/`nan` entries as computed; for `true_voigt` the then non-finite
/// `validity.gamma_over_sigma` and `validity.reach_over_sigma` appear in `meta_json`
/// as the strings `"inf"` or `"nan"` (never `null`), with `inside` false.
///
/// This is one of the two deliberate exemptions from the "every `#[pyfunction]`
/// returns a JSON string" boundary rule (the other is `fit_arrays_numpy`): the
/// matrix is the whole point, and a JSON round trip would cost more than the
/// kernel call. Errors reach Python as `ValueError` (`x array not contiguous:`,
/// `JSON parse error:` (also for a repeated key in `params_json`), `evaluation
/// error:`, also for the ten kernels it does not accept: `gaussian2d`, `gaussian2d_corr`, `gaussian_nd`,
/// `poly2d`, `exp_gaussian`, `chebyshev`, `bspline`, `reference`, `kinetic_species`, `kinetic_ode`); a wrong dtype
/// or a 2-D `x` is a `TypeError` from the PyO3 extraction.
#[pyfunction]
#[pyo3(signature = (kind, params_json, x))]
fn kernel_jacobian<'py>(
    py: Python<'py>,
    kind: &str,
    params_json: &str,
    x: PyReadonlyArray1<f64>,
) -> PyResult<(String, Bound<'py, PyArray2<f64>>)> {
    let (params, xs) = guard(std::panic::AssertUnwindSafe(|| {
        decode_kernel_jacobian(params_json, &x)
    }))?;

    let kind_owned = kind.to_string();
    let (meta_json, values, n_points, n_params) = enter_core(py, move || {
        let out = spectrafit_models::jacobian_api::kernel_jacobian(&kind_owned, &params, &xs)
            .map_err(core_err)?;
        let mut meta = serde_json::json!({
            "kind": kind_owned,
            "param_names": out.param_names,
            "method": out.method,
            "n_points": out.n_points,
            "layout": "row_major_points_by_params",
            "core_sha": CORE_SHA,
        });
        if let Some(v) = &out.validity {
            use spectrafit_models::jacobian_api::{
                TRUE_VOIGT_RATIO_MAX, TRUE_VOIGT_RATIO_MIN, TRUE_VOIGT_REACH_MAX,
                TRUE_VOIGT_REACH_MIN,
            };
            meta["validity"] = serde_json::json!({
                "gamma_over_sigma": json_ratio(v.gamma_over_sigma),
                "reach_over_sigma": json_ratio(v.reach_over_sigma),
                "gamma_over_sigma_range": [TRUE_VOIGT_RATIO_MIN, TRUE_VOIGT_RATIO_MAX],
                "reach_over_sigma_min": TRUE_VOIGT_REACH_MIN,
                "reach_over_sigma_max": TRUE_VOIGT_REACH_MAX,
                "inside": v.inside,
            });
        }
        let meta = serde_json::to_string(&meta).map_err(json_err)?;
        Ok((meta, out.values, out.n_points, out.param_names.len()))
    })?;

    let jac = PyArray1::from_vec(py, values).reshape([n_points, n_params])?;
    Ok((meta_json, jac))
}

// ---------------------------------------------------------------------------
// #[pyfunction] model_type_wire_strings
// ---------------------------------------------------------------------------

/// Return the canonical wire-format string of every supported model type, in
/// `ModelTypeStr` declaration order.
///
/// This exposes the single Rust source of truth — the
/// `model_manifest!`-generated [`ModelTypeStr::ALL`] — to Python so the
/// `ModelType` ↔ Rust parity test can pin the hand-written Python enum against
/// the ACTUAL Rust variant set rather than a second hand-maintained list.
/// Adding a model to the manifest auto-updates this enumeration, so the Python
/// enum can drift from Rust only by failing that test (never silently).
///
/// Returns a JSON-encoded array of strings (not `Vec<String>`) — every
/// `#[pyfunction]` in this module returns a JSON string, except the two array
/// paths (`fit_arrays_numpy`, `kernel_jacobian`), so the PyO3 boundary has one
/// uniform contract; callers `json.loads()` the result.
#[pyfunction]
fn model_type_wire_strings() -> PyResult<String> {
    let wire: Vec<&str> = ModelTypeStr::ALL.iter().map(|m| m.as_str()).collect();
    serde_json::to_string(&wire).map_err(json_err)
}

// ---------------------------------------------------------------------------
// #[pyfunction] fit_arrays_batch
// ---------------------------------------------------------------------------

/// Run one independent fit per dataset in one call and return a JSON array.
///
/// This is not the joint fit of `fit_arrays`: each entry of `dataset_sizes` is
/// its own spectrum, fitted alone with the same graph and options
/// (`spectrafit_solver::fit_batch`). Datasets may differ in length. Item `i`
/// equals `fit_arrays` on dataset `i` bit for bit, at any `threads`.
///
/// Arguments are those of `fit_arrays`, plus these keywords:
/// - `has_sigma` — optional list of `bool`, one per dataset. When `sigma` is
///   given, a `false` entry fits that dataset without σ (its slice of `sigma`
///   is ignored), exactly as `fit_arrays` does for a dataset without σ.
/// - `threads` — optional worker count (1 to 1024) for this call. `None` runs in
///   the default worker pool, `1` on the calling thread. Inner fits always run
///   serially; the batch parallelises over datasets only.
/// - `compact` — drop `residuals`, `init_fit`, `components` and
///   `dataset_slices` from every result (default `false`); the remaining
///   fields are bitwise those of the full result.
/// - `mask` — optional 1-D bool array over all points (`true` = left out),
///   split per dataset like `sigma`.
/// - `align` — optional id of a `reference` node whose `shift` (and `amplitude`) start is found
///   for every dataset by its weighted residual sum, in place of the one of the graph
///   (`spectrafit_solver::fit_batch_aligned`).
///
/// Returns a JSON array in input order; each element is either
/// `{"index": i, "result": <FitResult>}` or
/// `{"index": i, "error": "<message>", "kind": "<kind>", "node": <id or null>, "param": <name or null>}`.
/// A failing or panicking item becomes an error element; the others are kept.
/// The graph and the number of coordinates per point are shared by every item, so
/// a problem in them rejects the whole call, typed, before any fit starts.
// Allowed: PyO3 binding contract — the arguments mirror `fit_arrays` plus
// keywords; `py` is the injected GIL token, not a Python argument.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (graph_json, x, y, sigma, dataset_sizes, n_dims, options_json, *, has_sigma=None, threads=None, compact=false, mask=None, align=None, noise_json=None))]
fn fit_arrays_batch(
    py: Python<'_>,
    graph_json: &str,
    x: PyReadonlyArray1<f64>,
    y: PyReadonlyArray1<f64>,
    sigma: Option<PyReadonlyArray1<f64>>,
    dataset_sizes: Vec<usize>,
    n_dims: usize,
    options_json: &str,
    has_sigma: Option<Vec<bool>>,
    threads: Option<usize>,
    compact: bool,
    mask: Option<PyReadonlyArray1<bool>>,
    align: Option<String>,
    noise_json: Option<&str>,
) -> PyResult<String> {
    check_threads(threads)?;
    let call = guard(std::panic::AssertUnwindSafe(|| {
        decode_array_call(
            graph_json,
            &x,
            &y,
            sigma.as_ref(),
            mask.as_deref(),
            &dataset_sizes,
            n_dims,
            options_json,
        )
    }))?;
    if align.is_some() && noise_json.is_some() {
        return Err(spec_err(
            SpecErrorKind::InvalidOption,
            "align does not go with noise: its search for the start takes the points as independent; \
             leave align out",
        ));
    }

    enter_core(py, || {
        spectrafit_solver::check_request(&call.graph, &call.datasets, &call.options)
            .map_err(core_err)?;
        // Every item is a fit of one dataset.
        spectrafit_graph::check_dataset_indices(&call.graph, 1).map_err(core_err)?;
        let call = call
            .without_absent_sigma(has_sigma)?
            .with_noise(noise_json)?;
        // Fit and encode in the same pool: encoding ~100 kB of JSON per
        // 1000-point result is a large share of a batch, so it runs per item
        // too. `collect` on an indexed parallel iterator keeps input order.
        in_pool(threads, move || {
            let (graph, options) = (&call.graph, &call.options);
            let outcomes = match &align {
                None => spectrafit_solver::fit_batch(graph, call.datasets, options),
                Some(node) => {
                    spectrafit_solver::fit_batch_aligned(graph, node, call.datasets, options)
                        .map_err(core_err)?
                }
            };
            encode_batch(outcomes, compact, |index, e| {
                let (node, param) = e.place();
                serde_json::json!({
                    "index": index, "error": e.to_string(), "kind": e.kind(), "node": node, "param": param
                })
            })
        })
    })
}

/// Encode batch outcomes as the JSON array returned by `fit_arrays_batch`.
///
/// Each result is encoded exactly as `fit_arrays` encodes it, so item `i`
/// carries the same bytes as the single call on dataset `i`. With `compact`,
/// the per-point arrays other than `best_fit` (`residuals`, `init_fit`,
/// `components`, `dataset_slices`) are dropped first, as `fit_arrays_numpy`
/// drops them; every field that remains keeps its bits. `failed` gives the element of an item without a
/// result, from its index and its error. Items are encoded in
/// parallel in the current pool, or one after another inside a
/// `with_sequential` scope (`threads=1`), in input order either way.
fn encode_batch(
    outcomes: Vec<Result<FitResultSpec, CoreError>>,
    compact: bool,
    failed: impl Fn(usize, &CoreError) -> serde_json::Value + Sync,
) -> PyResult<String> {
    use rayon::prelude::*;
    let encode = |(index, outcome): (usize, Result<FitResultSpec, CoreError>)| match outcome {
        Ok(mut result) => {
            if compact {
                result.residuals.clear();
                result.init_fit.clear();
                result.components.clear();
                result.dataset_slices = None;
            }
            serde_json::to_string(&result).map(|r| format!("{{\"index\":{index},\"result\":{r}}}"))
        }
        Err(e) => serde_json::to_string(&failed(index, &e)),
    };
    let items: Result<Vec<String>, _> = if spectrafit_graph::sequential_active() {
        outcomes.into_iter().enumerate().map(encode).collect()
    } else {
        outcomes.into_par_iter().enumerate().map(encode).collect()
    };
    let items = items.map_err(json_err)?;
    Ok(format!("[{}]", items.join(",")))
}

// ---------------------------------------------------------------------------
// #[pyfunction] fit_multistart_arrays
// ---------------------------------------------------------------------------

/// Run one fit per start point in one call and return a JSON object.
///
/// Row `i` of `starts` (shape `(n_starts, n_free)`) replaces the values of the
/// free parameters, in the order of the returned `free_keys` (the order of
/// `covariance_param_order`), and the graph is fitted to the data from there
/// (`spectrafit_solver::fit_multistart`). The data arguments are those of
/// `fit_arrays` and describe one joint data set shared by every start.
///
/// Keywords:
/// - `threads` — optional worker count (1 to 1024) for this call. `None` runs in the
///   default worker pool, `1` on the calling thread. Inner fits always run
///   serially; the call
///   parallelises over starts only, so row `i` equals the single fit of start
///   `i` bit for bit at any `threads`.
/// - `compact` — drop `residuals`, `init_fit`, `components` and
///   `dataset_slices` from every row (default `false`).
/// - `mask` — optional 1-D bool array over all points of the shared data
///   (`true` = left out).
/// - `has_sigma` — as for `fit_arrays`.
///
/// Returns `{"free_keys": [...], "rows": [...]}` with one row per start in
/// start order, each `{"index": i, "result": <FitResult>}` or
/// `{"index": i, "error": "<message>"}`. A `starts` row whose width is not the
/// number of free parameters fails the whole call with a `ValueError` that
/// names `starts`.
// Allowed: PyO3 binding contract — the arguments mirror `fit_arrays` plus
// `starts` and two keywords; `py` is the injected GIL token.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (graph_json, starts, x, y, sigma, dataset_sizes, n_dims, options_json, *, threads=None, compact=false, mask=None, has_sigma=None, noise_json=None))]
fn fit_multistart_arrays(
    py: Python<'_>,
    graph_json: &str,
    starts: PyReadonlyArray2<f64>,
    x: PyReadonlyArray1<f64>,
    y: PyReadonlyArray1<f64>,
    sigma: Option<PyReadonlyArray1<f64>>,
    dataset_sizes: Vec<usize>,
    n_dims: usize,
    options_json: &str,
    threads: Option<usize>,
    compact: bool,
    mask: Option<PyReadonlyArray1<bool>>,
    has_sigma: Option<Vec<bool>>,
    noise_json: Option<&str>,
) -> PyResult<String> {
    check_threads(threads)?;
    let call = guard(std::panic::AssertUnwindSafe(|| {
        decode_array_call(
            graph_json,
            &x,
            &y,
            sigma.as_ref(),
            mask.as_deref(),
            &dataset_sizes,
            n_dims,
            options_json,
        )
    }))?
    .without_absent_sigma(has_sigma)?
    .with_noise(noise_json)?;
    let start_rows: Vec<Vec<f64>> = starts
        .as_array()
        .outer_iter()
        .map(|row| row.to_vec())
        .collect();

    enter_core(py, move || {
        in_pool(threads, move || {
            let outcome = spectrafit_solver::fit_multistart(
                &call.graph,
                &start_rows,
                call.datasets,
                &call.options,
            )
            .map_err(core_err)?;
            let rows = encode_batch(
                outcome.rows,
                compact,
                |index, e| serde_json::json!({"index": index, "error": e.to_string()}),
            )?;
            let keys = serde_json::to_string(&outcome.free_keys).map_err(json_err)?;
            Ok(format!("{{\"free_keys\":{keys},\"rows\":{rows}}}"))
        })
    })
}

// ---------------------------------------------------------------------------
// #[pyfunction] capabilities
// ---------------------------------------------------------------------------

/// Return the engine's capabilities as a JSON object.
///
/// Callers probe capabilities instead of comparing versions. Keys:
/// - `releases_gil` (`true`): every solver- and evaluator-invoking entry point
///   releases the GIL for the solve (see `enter_core`), so a Python thread pool
///   over these entry points runs the solves in parallel.
/// - `core_sha`: the git commit this binary was built from, or `"unknown"` when
///   the build did not set `SPECTRAFIT_CORE_SHA`.
/// - `wire_major`: the major version of the envelopes this build reads.
/// - `schema_hashes`: the hash of the JSON Schema of each wire type by the name of the Rust
///   type, as in `crates/spectrafit-types/schema/hashes.json`.
/// - `ode` (`true`): present only in a build with the cargo feature `ode`, which can solve the
///   equations of a `kinetic_ode` node; no wheel has it.
/// - `panic_probe` (`true`): present only in test builds with the cargo feature
///   `panic-probe`, never in a wheel; see `panic_probe`.
#[pyfunction]
fn capabilities() -> PyResult<String> {
    let mut caps = serde_json::json!({
        "releases_gil": true,
        "core_sha": CORE_SHA,
        "wire_major": spectrafit_types::WIRE_MAJOR,
        "schema_hashes": spectrafit_types::schema_hashes(),
    });
    if cfg!(feature = "ode") {
        caps["ode"] = serde_json::Value::Bool(true);
    }
    if cfg!(feature = "panic-probe") {
        caps["panic_probe"] = serde_json::Value::Bool(true);
    }
    serde_json::to_string(&caps).map_err(json_err)
}

/// Settings of `check_jvp`, decoded strictly: an unknown key is an error.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct JvpOptions {
    #[serde(default = "default_n_directions")]
    n_directions: usize,
    #[serde(default)]
    seed: u64,
    #[serde(default = "default_rtol")]
    rtol: f64,
    #[serde(default)]
    atol: Option<f64>,
}

/// Decode `check_jvp`'s options: a JSON object only. serde would also read a
/// struct from an array by field position, which an options object must not
/// allow.
fn decode_jvp_options(options_json: &str) -> Result<JvpOptions, serde_json::Error> {
    let map: serde_json::Map<String, serde_json::Value> = serde_json::from_str(options_json)?;
    serde_json::from_value(serde_json::Value::Object(map))
}

fn default_n_directions() -> usize {
    spectrafit_models::testing::JvpCheck::default().n_directions
}

fn default_rtol() -> f64 {
    spectrafit_models::testing::JvpCheck::default().rtol
}

/// JSON form of a float that may be non-finite: the number when finite, else
/// the string `"inf"`, `"-inf"` or `"nan"` (`serde_json` would write `null`).
fn json_float(v: f64) -> serde_json::Value {
    if v.is_finite() {
        serde_json::json!(v)
    } else if v.is_nan() {
        serde_json::json!("nan")
    } else if v > 0.0 {
        serde_json::json!("inf")
    } else {
        serde_json::json!("-inf")
    }
}

/// The JSON report of one `check_jvp` call.
fn encode_jvp_report(
    kind: &str,
    param_names: &[String],
    report: &spectrafit_models::testing::JvpReport,
) -> serde_json::Value {
    let failures: Vec<serde_json::Value> = report
        .failures
        .iter()
        .map(|f| {
            serde_json::json!({
                "point": f.point,
                "direction": f.direction,
                "analytic": json_float(f.analytic),
                "reference": json_float(f.reference),
                "rel_err": json_float(f.rel_err),
                "reference_err": json_float(f.reference_err),
            })
        })
        .collect();
    serde_json::json!({
        "kind": kind,
        "param_names": param_names,
        "worst_rel_err": json_float(report.worst_rel_err),
        "atol": json_float(report.atol),
        "feature_scales": report.feature_scales.iter().map(|s| json_float(*s)).collect::<Vec<_>>(),
        "n_checked": report.n_checked,
        "passed": report.passed(),
        "failures": failures,
        "core_sha": CORE_SHA,
    })
}

/// Check the declared Jacobian of one built-in kernel along random directions.
///
/// Wraps `spectrafit_models::testing::check_jvp`: at every point, `J(x, p) * v`
/// from the kernel's own Jacobian (the path the solvers use) is compared with a
/// Richardson-extrapolated central difference along `n_directions` seeded
/// directions `v`, whose step comes from the kernel's own lengths. An entry fails when `|a - r| > max(rtol * |r|, atol)`.
///
/// Arguments (all JSON strings):
/// - `kind`: the kernel's wire string (a `ModelType` value).
/// - `params_json`: an object of numbers keyed by parameter name, exactly the
///   kernel's names (a repeated key is a `JSON parse error`).
/// - `points_json`: an array of points, each an array of the kernel's number
///   of coordinates (for `gaussian_nd` the first point sets the dimension).
/// - `options_json`: a JSON object (an array is rejected) with the optional
///   keys `n_directions` (10, at most 10 000), `seed` (0), `rtol` (1e-6) and
///   `atol` (`null`: 1e-10 times the largest `|f|` over the points); any other
///   key is a `JSON parse error`.
///
/// Returns a JSON object with `kind`, `param_names`, `worst_rel_err`, `atol`,
/// `feature_scales` (the length of each parameter), `n_checked`, `passed`, `failures` (each with `point`, `direction`,
/// `analytic`, `reference`, `rel_err`, `reference_err`) and `core_sha`. A
/// non-finite number is written as the string `"inf"`, `"-inf"` or `"nan"`.
/// Errors reach Python as `SpecError` (a `ValueError`): `JSON parse error:` for
/// malformed input and `evaluation error:` for an unknown kernel, wrong
/// parameter names, a non-finite value, no points, a point of the wrong size,
/// `n_directions` outside 1 to 10 000 or a non-positive `rtol` or `atol`. The
/// GIL is released for the check.
#[pyfunction]
fn check_jvp(
    py: Python<'_>,
    kind: &str,
    params_json: &str,
    points_json: &str,
    options_json: &str,
) -> PyResult<String> {
    enter_core(py, || {
        let params = spectrafit_types::parse_unique_param_map(params_json).map_err(json_err)?;
        let points: Vec<Vec<f64>> = serde_json::from_str(points_json).map_err(json_err)?;
        let options = decode_jvp_options(options_json).map_err(json_err)?;
        let cfg = spectrafit_models::testing::JvpCheck {
            n_directions: options.n_directions,
            seed: options.seed,
            rtol: options.rtol,
            atol: options.atol,
        };
        let (param_names, report) =
            spectrafit_models::testing::check_jvp_named(kind, &params, &points, &cfg)
                .map_err(core_err)?;
        serde_json::to_string(&encode_jvp_report(kind, &param_names, &report)).map_err(json_err)
    })
}

/// The rows of a complex matrix in JSON: `{"re": [[..]], "im": [[..]]}`, `im` optional.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct MatrixRows {
    re: Vec<Vec<f64>>,
    #[serde(default)]
    im: Option<Vec<Vec<f64>>>,
}

/// The line shapes a spectrum of `eigh` can have.
#[derive(serde::Deserialize, Clone, Copy)]
#[serde(rename_all = "snake_case")]
enum LineShape {
    Lorentzian,
    Gaussian,
}

/// A request that has to be a JSON object: serde would also read a struct from an array by position.
fn decode_object<T: serde::de::DeserializeOwned>(json: &str) -> PyResult<T> {
    let request: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(json).map_err(json_err)?;
    serde_json::from_value(serde_json::Value::Object(request)).map_err(json_err)
}

/// The part of an `eigh` request that asks for a spectrum.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SpectrumRequest {
    observable: MatrixRows,
    x: Vec<f64>,
    shape: LineShape,
    width: f64,
}

/// The request of `eigh`, decoded strictly: an unknown key is an error.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct EighRequest {
    matrix: MatrixRows,
    #[serde(default)]
    directions: Vec<MatrixRows>,
    #[serde(default)]
    spectrum: Option<SpectrumRequest>,
    #[serde(default)]
    cluster_tau_rel: Option<f64>,
}

/// An error of the eigen-decomposition as a `SpecError` or an `EngineError`.
fn eigh_err(e: spectrafit_models::eigh::EighError) -> PyErr {
    use spectrafit_models::eigh::EighError;
    let kind = match e {
        EighError::WrongShape { .. } => SpecErrorKind::ShapeMismatch,
        EighError::NoConvergence => return core_err(CoreError::Solver(e.to_string())),
        EighError::NotFinite | EighError::NotHermitian { .. } | EighError::InvalidTolerance(_) => {
            SpecErrorKind::InvalidOption
        }
    };
    core_err(CoreError::spec(kind, e.to_string()))
}

/// The answer to one `eigh` request.
fn eigh_report(request: &EighRequest) -> PyResult<serde_json::Value> {
    use spectrafit_models::eigh::{eigh, from_rows, EighConfig};
    let matrix = |m: &MatrixRows| from_rows(&m.re, m.im.as_deref()).map_err(eigh_err);
    let config = request
        .cluster_tau_rel
        .map_or_else(EighConfig::default, |cluster_tau_rel| EighConfig {
            cluster_tau_rel,
        });
    let levels = eigh(matrix(&request.matrix)?.as_ref(), &config).map_err(eigh_err)?;
    let directions = request
        .directions
        .iter()
        .map(matrix)
        .collect::<PyResult<Vec<_>>>()?;
    let sums = directions
        .iter()
        .map(|dh| levels.cluster_sum_derivatives(dh.as_ref()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(eigh_err)?;
    let u = levels.vectors();
    let part = |of: fn(&faer::c64) -> f64| -> Vec<Vec<f64>> {
        let row = |i| (0..u.ncols()).map(|j| of(&u[(i, j)])).collect();
        (0..u.nrows()).map(row).collect()
    };
    let floats = |v: &[f64]| v.iter().map(|&x| json_float(x)).collect::<Vec<_>>();
    let mut report = serde_json::json!({
        "values": levels.values(),
        "vectors": { "re": part(|z| z.re), "im": part(|z| z.im) },
        "clusters": levels.clusters().iter().map(|c| [c.start, c.end]).collect::<Vec<_>>(),
        "cluster_sums": levels.cluster_sums(),
        "cluster_sum_derivatives": sums,
        "cluster_tau_rel": levels.config().cluster_tau_rel,
        "core_sha": CORE_SHA,
    });
    if let Some(s) = &request.spectrum {
        let invalid =
            |message: &str| core_err(CoreError::spec(SpecErrorKind::InvalidOption, message));
        if !(s.width.is_finite() && s.width > 0.0) {
            return Err(invalid("width must be positive and finite"));
        }
        if s.x.iter().any(|x| !x.is_finite()) {
            return Err(invalid("every x must be finite"));
        }
        let observable = levels
            .observable(matrix(&s.observable)?.as_ref(), &directions)
            .map_err(eigh_err)?;
        // The line of height 1 and its derivative over the position.
        let line = |x: f64, position: f64| {
            let u = (x - position) / s.width;
            match s.shape {
                LineShape::Lorentzian => {
                    let f = 1.0 / (1.0 + u * u);
                    (f, 2.0 * u / s.width * f * f)
                }
                LineShape::Gaussian => {
                    let f = (-0.5 * u * u).exp();
                    (f, u / s.width * f)
                }
            }
        };
        let mut row = Vec::new();
        let (mut values, mut derivatives) = (Vec::new(), vec![Vec::new(); directions.len()]);
        for &x in &s.x {
            values.push(observable.evaluate(|position| line(x, position), &mut row));
            for (column, &d) in derivatives.iter_mut().zip(&row) {
                column.push(d);
            }
        }
        report["spectrum"] = serde_json::json!({
            "values": values,
            "derivatives": derivatives.iter().map(|d| floats(d)).collect::<Vec<_>>(),
        });
    }
    Ok(report)
}

/// Eigen-decomposition of a Hermitian matrix with derivatives that hold at degenerate levels.
///
/// Wraps `spectrafit_models::eigh`. `request_json` is an object with `matrix`
/// (`{"re": rows, "im": rows}`, `im` optional), and optionally
/// - `directions`: matrices along which the matrix changes;
/// - `spectrum`: `observable` (a matrix), `x`, `shape` (`"lorentzian"` or `"gaussian"`, height 1) and
///   `width`, for `S(x) = tr(W f(x - H))`;
/// - `cluster_tau_rel`: the largest distance of neighbouring levels of one cluster, relative
///   to the Frobenius norm of the matrix (1e-8; 0 turns clustering off).
///
/// Any other key is a `JSON parse error`. Returns a JSON object with `values` (ascending), `vectors`,
/// `clusters` (`[start, end)` positions), `cluster_sums`, `cluster_sum_derivatives` (one list
/// per direction), `cluster_tau_rel` as used, `core_sha` and, when asked for, `spectrum` with `values` and
/// `derivatives` (one list per direction). There is no derivative of a single level, since a
/// degenerate one has none. A derivative that is not finite is the string `"inf"`, `"-inf"` or `"nan"`.
///
/// Errors reach Python as `SpecError`: `shape_mismatch` for a matrix that is not square or of
/// another size, `invalid_option` for one that is not finite or not Hermitian, and for a bad
/// `width`, `x` or `cluster_tau_rel`. An iteration that does not converge is an
/// `EngineError`. The GIL is released.
#[pyfunction]
fn eigh(py: Python<'_>, request_json: &str) -> PyResult<String> {
    enter_core(py, || {
        let request: EighRequest = decode_object(request_json)?;
        serde_json::to_string(&eigh_report(&request)?).map_err(json_err)
    })
}

// ---------------------------------------------------------------------------
// #[pyfunction] deglitch_batch
// ---------------------------------------------------------------------------

/// The settings of `deglitch_batch`, decoded strictly: an unknown key is an error.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct DeglitchRequest {
    window_x: f64,
    k_mad: f64,
    min_neighbours: usize,
}

/// One spectrum of a `deglitch_batch` call.
struct DeglitchItem {
    axis: Vec<f64>,
    values: Vec<f64>,
    excluded: Option<Vec<bool>>,
}

/// The values of a one-dimensional array; `name` is its argument in an error.
///
/// # Errors
/// `SpecError` (`non_contiguous_array`) for a strided array.
fn float_values(array: &PyReadonlyArray1<f64>, name: &str) -> PyResult<Vec<f64>> {
    array.as_slice().map(<[f64]>::to_vec).map_err(|e| {
        spec_err(
            SpecErrorKind::NonContiguousArray,
            format!("{name} array not contiguous: {e}"),
        )
    })
}

/// The glitches of many spectra, each searched on its own, in one call.
///
/// Wraps `spectrafit_models::deglitch`, the filter of Hampel with a window in units of the axis and a
/// noise floor of the whole spectrum. Spectrum `i` is `spectra[i]` over `axes[i]`; the lengths of the
/// spectra may differ. `excluded` is a list of bool arrays (`true` = the point does not count), or
/// `None`. `spec_json` is an object with exactly `window_x`, `k_mad` and `min_neighbours`.
/// `threads` is as for `fit_arrays_batch`; it changes no bit of the result.
///
/// Returns a JSON array in input order. Each element is
/// `{"index": i, "flagged": [positions], "noise_floor": f}` or, for a spectrum that cannot be
/// searched, `{"index": i, "error": {"kind": k, "message": m}}`; the other spectra are kept.
///
/// # Errors
/// `SpecError` for lists of different lengths (`shape_mismatch`), a strided array, a
/// setting out of range or `threads` 0 or above 1024 (`invalid_option`); `ParseError` for a
/// malformed `spec_json`.
#[pyfunction]
#[pyo3(signature = (axes, spectra, excluded, spec_json, *, threads=None))]
fn deglitch_batch(
    py: Python<'_>,
    axes: Vec<PyReadonlyArray1<f64>>,
    spectra: Vec<PyReadonlyArray1<f64>>,
    excluded: Option<Vec<Bound<'_, PyArray1<bool>>>>,
    spec_json: &str,
    threads: Option<usize>,
) -> PyResult<String> {
    use spectrafit_models::deglitch::{deglitch, Deglitch};
    check_threads(threads)?;
    let (spec, items) = guard(std::panic::AssertUnwindSafe(|| {
        let r: DeglitchRequest = decode_object(spec_json)?;
        let spec = Deglitch::new(r.window_x, r.k_mad, r.min_neighbours)
            .map_err(|message| spec_err(SpecErrorKind::InvalidOption, message))?;
        let masks = excluded.as_ref().map(Vec::len);
        if axes.len() != spectra.len() || masks.is_some_and(|n| n != spectra.len()) {
            let masks = masks.map_or(String::new(), |n| format!(" and {n} masks"));
            return Err(spec_err(
                SpecErrorKind::ShapeMismatch,
                format!("{} axes for {} spectra{masks}", axes.len(), spectra.len()),
            ));
        }
        let items = axes
            .iter()
            .zip(&spectra)
            .enumerate()
            .map(|(i, (axis, values))| {
                Ok(DeglitchItem {
                    axis: float_values(axis, "axis")?,
                    values: float_values(values, "spectrum")?,
                    excluded: excluded.as_ref().map(|m| mask_values(&m[i])).transpose()?,
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok((spec, items))
    }))?;

    enter_core(py, move || {
        in_pool(threads, move || {
            use rayon::prelude::*;
            let search = |(index, item): (usize, &DeglitchItem)| match deglitch(
                &item.axis,
                &item.values,
                item.excluded.as_deref(),
                &spec,
            ) {
                Ok(found) => serde_json::json!({
                    "index": index,
                    "flagged": found.flagged,
                    "noise_floor": found.noise_floor,
                }),
                Err(e) => serde_json::json!({
                    "index": index,
                    "error": { "kind": e.kind(), "message": e.to_string() },
                }),
            };
            let found: Vec<serde_json::Value> = if spectrafit_graph::sequential_active() {
                items.iter().enumerate().map(search).collect()
            } else {
                items.par_iter().enumerate().map(search).collect()
            };
            serde_json::to_string(&found).map_err(json_err)
        })
    })
}

// ---------------------------------------------------------------------------
// #[pyfunction] baseline
// ---------------------------------------------------------------------------

/// The method and the settings of `baseline`; an unknown key is an error.
#[derive(serde::Deserialize)]
#[serde(tag = "method", rename_all = "snake_case", deny_unknown_fields)]
enum BaselineRequest {
    Asls {
        lam: f64,
        p: f64,
        max_iter: usize,
        tol: f64,
    },
    Airpls {
        lam: f64,
        max_iter: usize,
        tol: f64,
    },
    Arpls {
        lam: f64,
        max_iter: usize,
        tol: f64,
    },
    Modpoly {
        degree: usize,
        max_iter: usize,
        tol: f64,
    },
    Snip {
        half_window: usize,
    },
    RollingBall {
        half_window: usize,
    },
    Morphological {
        half_window: usize,
    },
}

/// An error of a baseline as a `SpecError` or an `EngineError`.
fn baseline_err(e: spectrafit_models::baselines::BaselineError) -> PyErr {
    use spectrafit_models::baselines::BaselineError;
    let kind = match e {
        BaselineError::TooFewPoints { .. }
        | BaselineError::ShapeMismatch { .. }
        | BaselineError::TooFewDistinctPoints => SpecErrorKind::ShapeMismatch,
        BaselineError::NotFinite { .. } => SpecErrorKind::NonFiniteValue,
        BaselineError::InvalidOption(_) => SpecErrorKind::InvalidOption,
        BaselineError::NotSolved | BaselineError::Overflow => {
            return core_err(CoreError::Solver(e.to_string()))
        }
    };
    core_err(CoreError::spec(kind, e.to_string()))
}

/// The baseline that `request` asks for.
fn run_baseline(
    x: Option<&[f64]>,
    y: &[f64],
    request: &BaselineRequest,
) -> PyResult<spectrafit_models::baselines::Baseline> {
    use spectrafit_models::baselines as b;
    let repeat = |&max_iter: &usize, &tol: &f64| b::Repeat { max_iter, tol };
    if x.is_some() && !matches!(request, BaselineRequest::Modpoly { .. }) {
        return Err(spec_err(
            SpecErrorKind::InvalidOption,
            "x is read by the method modpoly only; the others take the points as evenly spaced",
        ));
    }
    match request {
        BaselineRequest::Asls {
            lam,
            p,
            max_iter,
            tol,
        } => b::asls(y, *lam, *p, repeat(max_iter, tol)),
        BaselineRequest::Airpls { lam, max_iter, tol } => b::airpls(y, *lam, repeat(max_iter, tol)),
        BaselineRequest::Arpls { lam, max_iter, tol } => b::arpls(y, *lam, repeat(max_iter, tol)),
        BaselineRequest::Modpoly {
            degree,
            max_iter,
            tol,
        } => b::modpoly(x, y, *degree, repeat(max_iter, tol)),
        BaselineRequest::Snip { half_window } => b::snip(y, *half_window),
        BaselineRequest::RollingBall { half_window } => b::rolling_ball(y, *half_window),
        BaselineRequest::Morphological { half_window } => b::morphological(y, *half_window),
    }
    .map_err(baseline_err)
}

/// A baseline of one spectrum that needs no model of its peaks.
///
/// Wraps `spectrafit_models::baselines`. `y` are the values and `x` their coordinates, which only the
/// method `modpoly` reads; with another method `x` has to be `None`. `spec_json` is an object with
/// `method` and exactly its settings:
/// - `asls`: `lam`, `p`, `max_iter`, `tol`;
/// - `airpls`, `arpls`: `lam`, `max_iter`, `tol`;
/// - `modpoly`: `degree`, `max_iter`, `tol`;
/// - `snip`, `rolling_ball`, `morphological`: `half_window`, in points.
///
/// Returns a JSON object with `values` (one per point), `fits` (the number of fits made) and `stop`:
/// `converged`, `max_iterations`, `no_points_below` or `direct`.
///
/// Errors reach Python as `ParseError` for a malformed `spec_json`, as `SpecError` for a setting out of range
/// (`invalid_option`), too few points or arrays of different lengths (`shape_mismatch`), a value that is not
/// finite (`non_finite_value`) or a strided array, and as `EngineError` when `lam` is too large
/// for the equations to be solved with enough digits. The GIL is released.
#[pyfunction]
#[pyo3(signature = (x, y, spec_json))]
fn baseline(
    py: Python<'_>,
    x: Option<PyReadonlyArray1<f64>>,
    y: PyReadonlyArray1<f64>,
    spec_json: &str,
) -> PyResult<String> {
    let (x, y, request) = guard(std::panic::AssertUnwindSafe(|| {
        let request: BaselineRequest = decode_object(spec_json)?;
        let x = x.as_ref().map(|x| float_values(x, "x")).transpose()?;
        Ok((x, float_values(&y, "y")?, request))
    }))?;
    enter_core(py, move || {
        use spectrafit_models::baselines::Stop;
        let found = run_baseline(x.as_deref(), &y, &request)?;
        let stop = match found.stop {
            Stop::Converged => "converged",
            Stop::MaxIterations => "max_iterations",
            Stop::NoPointsBelow => "no_points_below",
            Stop::Direct => "direct",
        };
        serde_json::to_string(&serde_json::json!({
            "values": found.values,
            "fits": found.fits,
            "stop": stop,
        }))
        .map_err(json_err)
    })
}

/// Build the default worker pool now and return `{"threads": n}` as JSON.
///
/// Importing the extension starts no thread; the first call that needs the
/// default pool builds it. `warmup` moves that one-off cost to a moment the
/// caller chooses: it builds the pool of `n` workers (`RAYON_NUM_THREADS` when
/// set to a positive integer, else the machine's available parallelism) and
/// waits until each worker has started. With `n == 1` nothing is built, since
/// one worker runs on the calling thread. Calling it again is cheap.
///
/// # Errors
/// `SpecError` (`invalid_option`) when `RAYON_NUM_THREADS` is above 1024;
/// `EngineError` (`thread_pool`) when the pool cannot be built.
#[pyfunction]
fn warmup(py: Python<'_>) -> PyResult<String> {
    enter_core(py, || {
        let n = pool::warmup().map_err(pool_err)?;
        serde_json::to_string(&serde_json::json!({ "threads": n })).map_err(json_err)
    })
}

// ---------------------------------------------------------------------------
// #[pymodule]
// ---------------------------------------------------------------------------

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fit, m)?)?;
    m.add_function(wrap_pyfunction!(fit_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(fit_arrays_numpy, m)?)?;
    m.add_function(wrap_pyfunction!(kernel_jacobian, m)?)?;
    m.add_function(wrap_pyfunction!(validate_graph, m)?)?;
    m.add_function(wrap_pyfunction!(canonicalize, m)?)?;
    m.add_function(wrap_pyfunction!(describe, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_components, m)?)?;
    m.add_function(wrap_pyfunction!(bands, m)?)?;
    m.add_function(wrap_pyfunction!(model_type_wire_strings, m)?)?;
    m.add_function(wrap_pyfunction!(fit_arrays_batch, m)?)?;
    m.add_function(wrap_pyfunction!(fit_multistart_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(capabilities, m)?)?;
    m.add_function(wrap_pyfunction!(check_jvp, m)?)?;
    m.add_function(wrap_pyfunction!(eigh, m)?)?;
    m.add_function(wrap_pyfunction!(deglitch_batch, m)?)?;
    m.add_function(wrap_pyfunction!(baseline, m)?)?;
    m.add_function(wrap_pyfunction!(warmup, m)?)?;
    #[cfg(unix)]
    fork::prepare(m.py())?;
    Ok(())
}

#[cfg(test)]
mod validity_json_tests {
    use super::json_ratio;

    #[test]
    fn finite_ratio_is_a_number_and_the_rest_are_named() {
        assert_eq!(json_ratio(0.25), serde_json::json!(0.25));
        assert_eq!(json_ratio(0.0), serde_json::json!(0.0));
        assert_eq!(json_ratio(f64::INFINITY), serde_json::json!("inf"));
        assert_eq!(json_ratio(f64::NAN), serde_json::json!("nan"));
    }
}

#[cfg(test)]
mod flat_length_tests {
    use super::flat_length_mismatch;

    #[test]
    fn names_the_first_dataset_not_covered_exactly() {
        assert_eq!(flat_length_mismatch(&[10, 10], None), None);
        assert_eq!(flat_length_mismatch(&[10, 10], Some(20)), None);
        // Short: the dataset where the array runs out, with what it got.
        assert_eq!(flat_length_mismatch(&[10, 10], Some(15)), Some((1, 10, 5)));
        assert_eq!(flat_length_mismatch(&[10, 10], Some(4)), Some((0, 10, 4)));
        assert_eq!(flat_length_mismatch(&[10, 10], Some(10)), Some((1, 10, 0)));
        // Long: the excess counts against the last dataset.
        assert_eq!(flat_length_mismatch(&[10, 10], Some(25)), Some((1, 10, 15)));
        assert_eq!(flat_length_mismatch(&[3], Some(4)), Some((0, 3, 4)));
        assert_eq!(flat_length_mismatch(&[], Some(2)), Some((0, 0, 2)));
        assert_eq!(flat_length_mismatch(&[], Some(0)), None);
    }
}

#[cfg(test)]
mod check_jvp_json_tests {
    use super::{decode_jvp_options, encode_jvp_report, json_float, JvpOptions};
    use spectrafit_models::testing::{JvpCheck, JvpFailure, JvpReport};

    #[test]
    fn non_finite_floats_are_named_with_their_sign() {
        assert_eq!(json_float(-0.5), serde_json::json!(-0.5));
        assert_eq!(json_float(0.0), serde_json::json!(0.0));
        assert_eq!(json_float(f64::INFINITY), serde_json::json!("inf"));
        assert_eq!(json_float(f64::NEG_INFINITY), serde_json::json!("-inf"));
        assert_eq!(json_float(f64::NAN), serde_json::json!("nan"));
    }

    #[test]
    fn options_default_to_the_harness_defaults_and_reject_unknown_keys() {
        let o: JvpOptions = serde_json::from_str("{}").expect("empty object");
        let d = JvpCheck::default();
        assert_eq!(
            (o.n_directions, o.seed, o.rtol, o.atol),
            (d.n_directions, d.seed, d.rtol, d.atol)
        );
        let o: JvpOptions = serde_json::from_str(
            r#"{"n_directions": 3, "seed": 18446744073709551615, "rtol": 1e-3, "atol": 1e-9}"#,
        )
        .expect("full object");
        assert_eq!(
            (o.n_directions, o.seed, o.rtol, o.atol),
            (3, u64::MAX, 1e-3, Some(1e-9))
        );
        let err = serde_json::from_str::<JvpOptions>(r#"{"n_direction": 3}"#)
            .err()
            .expect("unknown key rejected");
        assert!(err.to_string().contains("unknown field"), "{err}");
    }

    #[test]
    fn options_are_an_object_never_an_array() {
        let o = decode_jvp_options(r#"{"n_directions": 3}"#).expect("object");
        assert_eq!(o.n_directions, 3);
        let o = decode_jvp_options("{}").expect("empty object");
        assert_eq!(o.n_directions, 10);
        for bad in [
            "[3, 7, 1e-3, null]",
            "[]",
            "3",
            "null",
            r#"{"seed": 1, "x": 2}"#,
        ] {
            assert!(decode_jvp_options(bad).is_err(), "{bad} accepted");
        }
        let err = decode_jvp_options("[3, 7, 1e-3, null]")
            .err()
            .expect("array rejected");
        assert!(err.to_string().contains("expected a map"), "{err}");
    }

    #[test]
    fn report_carries_every_field() {
        let report = JvpReport {
            worst_rel_err: f64::INFINITY,
            failures: vec![JvpFailure {
                point: 2,
                direction: 5,
                analytic: f64::NAN,
                reference: -1.5,
                rel_err: f64::INFINITY,
                reference_err: 1e-12,
            }],
            atol: 1e-12,
            feature_scales: vec![2.0, f64::INFINITY],
            n_checked: 30,
        };
        let names = vec!["amplitude".to_string(), "center".to_string()];
        let json = encode_jvp_report("gaussian", &names, &report);
        assert_eq!(json["kind"], "gaussian");
        assert_eq!(
            json["param_names"],
            serde_json::json!(["amplitude", "center"])
        );
        assert_eq!(json["feature_scales"], serde_json::json!([2.0, "inf"]));
        assert_eq!(json["worst_rel_err"], "inf");
        assert_eq!(json["atol"], 1e-12);
        assert_eq!(json["n_checked"], 30);
        assert_eq!(json["passed"], false);
        assert_eq!(
            json["failures"],
            serde_json::json!([{
                "point": 2, "direction": 5, "analytic": "nan", "reference": -1.5,
                "rel_err": "inf", "reference_err": 1e-12,
            }])
        );
        assert_eq!(json["core_sha"], super::CORE_SHA);
        let passing = JvpReport {
            failures: Vec::new(),
            ..report
        };
        assert_eq!(
            encode_jvp_report("gaussian", &names, &passing)["passed"],
            true
        );
    }
}
