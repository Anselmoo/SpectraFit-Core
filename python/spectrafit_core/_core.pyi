import numpy as np
from numpy.typing import NDArray

__all__ = [
    "bands",
    "baseline",
    "canonicalize",
    "capabilities",
    "check_jvp",
    "deglitch_batch",
    "describe",
    "eigh",
    "evaluate",
    "evaluate_components",
    "fit",
    "fit_arrays",
    "fit_arrays_batch",
    "fit_arrays_numpy",
    "fit_multistart_arrays",
    "kernel_jacobian",
    "model_type_wire_strings",
    "validate_graph",
    "warmup",
]

def fit(graph_json: str, data_json: str, options_json: str) -> str:
    """Run a fit with the solver named in `options_json` and return JSON.

    Runs the solver named by the `solver` field of `options_json` (default
    `"lm"`, Levenberg-Marquardt on the faer-native trust-region core).

    Args:
        graph_json: serialised `FitGraphSpec`.
        data_json: serialised `MeasurementInput` (single or array). `x` holds
            one row of coordinates per point, also in 1-D: `[[x0], [x1], ...]`.
        options_json: serialised `FitOptionsSpec`.

    Returns:
        A JSON string matching the `FitResult` Python schema.

    Raises:
        ParseError: If a JSON argument is malformed (a ``SpecError``).
        SpecError: If the graph, options or data are invalid (a
            ``ValueError`` subclass); ``kind``, ``node`` and ``param`` name the
            problem. ``x`` and ``y`` of different lengths are a
            ``shape_mismatch``, points with another number of coordinates than
            the models read a ``dimensionality_mismatch``.
        EngineError: If the solver cannot produce a result for a valid
            request (not a ``ValueError``). Not reaching the optimum is not an
            error: the result has ``success`` false.
        InternalError: A Rust panic caught at the PyO3 boundary, a bug in
            spectrafit-core (a ``RuntimeError`` subclass, not a
            ``ValueError``), never an uncatchable
            ``pyo3_runtime.PanicException``.
    """

def fit_arrays(
    graph_json: str,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    sigma: NDArray[np.float64] | None,
    dataset_sizes: list[int],
    n_dims: int,
    options_json: str,
    *,
    mask: NDArray[np.bool_] | None = None,
    threads: int | None = None,
    has_sigma: list[bool] | None = None,
    noise_json: str | None = None,
) -> str:
    """Run a fit using raw numpy arrays for measurement data.

    Runs the solver named by the `solver` field of `options_json` (default
    `"lm"`, Levenberg-Marquardt on the faer-native trust-region core).

    This eliminates JSON serialisation of x/y/sigma, which is the dominant
    bottleneck for large datasets (scales as O(n)).

    Args:
        graph_json: serialised `FitGraphSpec` (JSON string).
        x: flat 1-D numpy array of x-values in point-major layout (stride `n_dims`):
            point `i` of a dataset occupies the slice `x[i*n_dims .. (i+1)*n_dims]`,
            concatenated across datasets (shape `(n_total * n_dims,)`).
        y: flat 1-D numpy array of observed values (shape `(n_total,)`).
        sigma: optional 1-D numpy array of per-point σ (shape `(n_total,)`).
        dataset_sizes: Python list of `int` giving the number of points per
            dataset; must sum to `len(y)`.  Pass `[len(y)]` for a single dataset.
        n_dims: number of x-dimensions per point (1 or 2).  The flat `x`
            buffer is strided by this and reshaped to dims × points.
        options_json: serialised `FitOptionsSpec` (JSON string).
        mask: optional 1-D bool array (shape `(n_total,)`); `True` leaves the
            point out of the fit, which then equals the fit of the deleted
            data; the per-point arrays keep every point. At a masked point they
            hold the model evaluated there, written as `null` where it is not
            finite (a model not defined at that `x`); every scalar is unaffected.
        threads: Worker threads for this call (1 to 1024). ``None`` uses the default
            pool (built on first use, see ``warmup``); ``1`` runs on the calling
            thread and starts no worker. The result is the same at any count.
        has_sigma: Optional flag per dataset; ``False`` fits that dataset
            without uncertainties (its slice of ``sigma`` is ignored).
        noise_json: Optional JSON array with one entry per dataset: the covariance of its correlated noise
            as in ``MeasurementData.noise``, or ``null``.

    Returns:
        A JSON string matching the `FitResult` Python schema. When the mask
        leaves out at least one point the result echoes it (`mask`, flat over
        the datasets, and per slice), so `FitResult.model_validate_json(raw)`
        accepts `null` values exactly at the masked points;
        `spectrafit_core.result.result_from_json(raw, mask)` additionally
        requires the passed mask to equal the echoed one.

    Raises:
        ParseError: If a JSON argument is malformed (a ``SpecError``).
        SpecError: If ``threads`` is 0 or above 1024, or is ``None`` with
            ``RAYON_NUM_THREADS`` above 1024 (``kind`` is ``invalid_option``), the
            graph or options are invalid, the array shapes are
            inconsistent (``n_total * n_dims != len(x)``), or the data are
            rejected (a non-finite value, a non-positive sigma at a used
            point, a ``sigma`` or ``mask`` whose length does not match ``y``,
            naming the first dataset it does not cover), or ``n_dims`` is not
            the number of coordinates the models read
            (``dimensionality_mismatch``). A ``ValueError``
            subclass; ``kind``, ``node`` and ``param`` name the problem.
        EngineError: If the solver cannot produce a result for a valid
            request (not a ``ValueError``). Not reaching the optimum is not an
            error: the result has ``success`` false.
        InternalError: A Rust panic caught at the PyO3 boundary, a bug in
            spectrafit-core (a ``RuntimeError`` subclass, not a
            ``ValueError``), never an uncatchable
            ``pyo3_runtime.PanicException``.
    """

def fit_arrays_numpy(
    graph_json: str,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    sigma: NDArray[np.float64] | None,
    dataset_sizes: list[int],
    n_dims: int,
    options_json: str,
    *,
    mask: NDArray[np.bool_] | None = None,
    threads: int | None = None,
    has_sigma: list[bool] | None = None,
    noise_json: str | None = None,
) -> tuple[str, NDArray[np.float64]]:
    """Like `fit_arrays`, but bypasses JSON serialisation of per-point arrays.

    Returns `(compact_result_json, best_fit_array)` where:
    - `compact_result_json` contains parameters, scalar fit metrics and the
      derived quantities with their near-fold margin only (best_fit /
      residuals / init_fit / components are stripped out).
    - `best_fit_array` is a 1-D float64 NumPy array of fitted values.

    This eliminates the dominant per-call overhead (~2 ms) when the caller
    only needs the fitted curve as a NumPy array, not as a JSON list.

    Args:
        graph_json: serialised `FitGraphSpec` (JSON string).
        x: flat 1-D numpy array of x-values in point-major layout (stride `n_dims`).
        y: flat 1-D numpy array of observed values.
        sigma: optional 1-D numpy array of per-point uncertainties.
        dataset_sizes: Python list of point counts per dataset; must sum to `len(y)`.
        n_dims: number of x-dimensions per point (1 or 2).
        options_json: serialised `FitOptionsSpec` (JSON string).
        mask: optional 1-D bool array (`True` = left out), as for `fit_arrays`.
        threads: Worker threads for this call (1 to 1024), as for `fit_arrays`.
        has_sigma: Optional flag per dataset, as for `fit_arrays`.
        noise_json: Optional correlated noise per dataset, as for `fit_arrays`.

    Returns:
        A tuple `(compact_result_json, best_fit_array)` where `compact_result_json`
        is a JSON string and `best_fit_array` is a 1-D float64 NumPy array.

    Raises:
        ParseError: If a JSON argument is malformed (a ``SpecError``).
        SpecError: If ``threads`` is 0 or above 1024 (or ``None`` with ``RAYON_NUM_THREADS`` above
            1024), the graph or options are invalid or the array shapes are inconsistent (``n_total * n_dims != len(x)``); a
            ``ValueError`` subclass.
        EngineError: If the solver cannot produce a result for a valid
            request (not a ``ValueError``). Not reaching the optimum is not an
            error: the result has ``success`` false.
        InternalError: A Rust panic caught at the PyO3 boundary, a bug in
            spectrafit-core (a ``RuntimeError`` subclass, not a
            ``ValueError``), never an uncatchable
            ``pyo3_runtime.PanicException``.
    """

def kernel_jacobian(
    kind: str,
    params_json: str,
    x: NDArray[np.float64],
) -> tuple[str, NDArray[np.float64]]:
    """Exact Jacobian of one kernel, as a NumPy array.

    Every column meets ``|J - R| <= 1e-12 |R| + 1e-12 max|R|`` against a table of
    50-digit derivatives ``R``, the maximum taken over the points of one call
    (``true_voigt``: where ``validity.inside`` is true).

    Args:
        kind: wire string of a kernel. Refused are ``gaussian2d``,
            ``gaussian2d_corr``, ``gaussian_nd`` and ``poly2d``, whose points have several
            coordinates, ``exp_gaussian``, which misses the bound for a narrow peak far from 0
            (2.4e-11 at position 7100 with width 0.01), and ``chebyshev``, ``bspline``,
            ``reference``, ``kinetic_species`` and ``kinetic_ode``.
        params_json: JSON object keyed by parameter name, for example
            ``{"amplitude": 1.0, "center": 0.0, "sigma": 0.5}``. Exactly the
            kernel's parameter names must be present.
        x: 1-D, C-contiguous float64 array of evaluation points; may be empty.

    Returns:
        ``(meta_json, J)``. ``J`` is a new, owned, C-contiguous float64 array of
        shape ``(len(x), n_params)`` with ``J[i, j] = d f(x_i) / d p_j``, columns
        in the kernel's parameter order. ``meta_json`` carries ``kind``,
        ``param_names``, ``method`` (``"analytic"``), ``n_points``, ``layout`` and
        ``core_sha``. For ``true_voigt`` it also carries ``validity``: ``gamma_over_sigma``, ``reach_over_sigma``, the tested
        ``gamma_over_sigma_range`` (0 to 4, so ``gamma = 0`` is inside, with the
        right derivative in gamma), ``reach_over_sigma_min`` (1) and
        ``reach_over_sigma_max`` (2000), and ``inside``, which is true when the call
        lies in the domain where all four columns meet 1e-12 against mpmath. Either
        sign of ``sigma`` is inside; sets that stay within one sigma of the centre,
        points beyond 2000 sigma and ratios above 4 are outside, where the sigma and
        gamma columns can lose digits.
        Finite inputs that overflow a kernel (``sigma = 0``) return the IEEE
        ``inf``/``nan`` entries as computed; then ``validity.gamma_over_sigma`` and
        ``validity.reach_over_sigma`` are the strings ``"inf"`` or ``"nan"`` (never
        ``null``) and ``inside`` is false.

    Raises:
        TypeError: If ``x`` is not a 1-D float64 array.
        ParseError: With a message starting ``JSON parse error:`` (also
            ``JSON parse error: duplicate parameter key '<name>'`` when
            ``params_json`` repeats a key).
        SpecError: With a message starting ``x array not contiguous:`` or
            ``evaluation error:`` (unknown or refused kind, missing
            or unexpected parameter names, a non-finite ``x``). ``ParseError``
            and ``SpecError`` are ``ValueError`` subclasses.
        InternalError: A Rust panic caught at the PyO3 boundary, a bug in
            spectrafit-core (a ``RuntimeError`` subclass).
    """

def validate_graph(graph_json: str) -> str:
    """The problems of a graph that is to be fitted, not only the first.

    The list ends after about 1 MiB of text and its cycles share no
    tie, so it stays small whatever the graph.

    Args:
        graph_json: serialised `FitGraphSpec`.

    Returns:
        A JSON array of objects with ``kind``, ``node``, ``param`` (either may
        be ``null``) and ``message``, by the position of the node in the graph,
        then by parameter name. Problems without a node come first, those on a
        node the graph does not have last. The array is empty when the graph can
        be fitted. The error a fit raises is one of its entries, not necessarily
        the first: a fit reports by rule.

    Raises:
        ParseError: If the JSON is malformed (a ``SpecError``).
        SpecError: If the ``schema_version`` is not supported.

    """

def canonicalize(graph_json: str) -> str:
    """Write a graph in one fixed form, whatever the order it was put together in.

    Nodes are sorted by id, ties by target, keys by name; no fit uses this order.

    Args:
        graph_json: serialised `FitGraphSpec`.

    Returns:
        The graph as JSON without blanks; canonicalizing it again changes nothing.

    Raises:
        ParseError: If the JSON is malformed (a ``SpecError``).
        SpecError: If the ``schema_version`` is not supported or the graph
            cannot be compiled.

    """

def describe(
    graph_json: str,
    dataset_sizes: list[int],
    has_sigma: list[bool],
    n_dims: int | None,
    options_json: str,
    *,
    has_noise: list[bool] | None = None,
) -> str:
    """What a fit would do, from the shape of its data alone.

    Args:
        graph_json: serialised `FitGraphSpec`; the model names need not exist.
        dataset_sizes: points the fit uses, per dataset.
        has_sigma: whether each dataset carries errors, one entry per dataset.
        n_dims: coordinates per point, ``None`` for the number the models read.
        options_json: serialised `FitOptionsSpec`.
        has_noise: whether each dataset has correlated noise, one entry per dataset,
            ``None`` when none has.

    Returns:
        A JSON object with ``solver``, ``solver_reason``, ``jacobian_kind``,
        ``jacobian_reason``, ``free_order``, ``dof``, ``n_dims``, ``n_points``
        and ``noise_model``, or with the reasons in ``problems`` and the rest
        empty when the request cannot be fitted.

    Raises:
        ParseError: If a JSON text is malformed (a ``SpecError``).
        SpecError: If a ``schema_version`` is not supported, or ``has_sigma``
            or ``has_noise`` does not have one entry per dataset.

    """

def evaluate(
    graph_json: str,
    params_json: str,
    data_json: str,
    *,
    dataset: int | None = None,
) -> str:
    """Evaluate model at the given parameters.  Returns a flat JSON array [f64, ...].

    Args:
        graph_json: serialised `FitGraphSpec`.
        params_json: flat dict `{"node.param": value, ...}` as JSON string.
        data_json: serialised `MeasurementInput`.
        dataset: Number of the dataset whose curve is meant, counted from 0. Needed if a node has a
            ``dataset_index``.

    Returns:
        A JSON array `[f64, ...]`.

    Raises:
        ParseError: If a JSON argument is malformed (a ``SpecError``).
        SpecError: If the parameters are inconsistent with the graph, or its
            models read more than one coordinate per point
            (``dimensionality_mismatch``; evaluation is 1-D only), or a node has
            a ``dataset_index`` and ``dataset`` is missing (``invalid_option``). A
            ``ValueError`` subclass; ``kind``, ``node`` and ``param`` name the
            problem.
        InternalError: A Rust panic caught at the PyO3 boundary, a bug in
            spectrafit-core (a ``RuntimeError`` subclass).

    """

def evaluate_components(
    graph_json: str,
    params_json: str,
    data_json: str,
    *,
    dataset: int | None = None,
) -> str:
    """Evaluate each node independently and return a JSON object.

    Args:
        graph_json: serialised `FitGraphSpec`.
        params_json: flat dict `{"node.param": value, ...}` as JSON string.
        data_json: serialised `MeasurementInput`.
        dataset: Number of the dataset whose curve is meant, counted from 0. Needed if a node has a
            ``dataset_index``.

    Returns:
        A JSON object `{"node_id": [f64, ...], ...}`.

    Raises:
        ParseError: If a JSON argument is malformed (a ``SpecError``).
        SpecError: If the parameters are inconsistent with the graph, or its
            models read more than one coordinate per point
            (``dimensionality_mismatch``; evaluation is 1-D only), or a node has
            a ``dataset_index`` and ``dataset`` is missing (``invalid_option``). A
            ``ValueError`` subclass; ``kind``, ``node`` and ``param`` name the
            problem.
        InternalError: A Rust panic caught at the PyO3 boundary, a bug in
            spectrafit-core (a ``RuntimeError`` subclass).

    """

def bands(
    graph_json: str,
    result_json: str,
    x: NDArray[np.float64],
    n_dims: int,
    level: float,
    *,
    sigma: NDArray[np.float64] | None = None,
    quantile: str | None = None,
    dataset: int | None = None,
) -> str:
    """The curve of a result at new points with the standard errors for its bands.

    Args:
        graph_json: The fitted graph.
        result_json: Its result; the per-point arrays are not read and may be empty.
        x: The points, point-major with stride ``n_dims``.
        n_dims: Coordinates per point.
        level: The probability of the band, above 0 and below 1.
        sigma: The noise level of a new measurement, one value or one per point.
        quantile: ``"normal"`` or ``"t"``; ``None`` for the one that goes with the covariance.
        dataset: The dataset whose curve is meant.

    Returns:
        A JSON object with the fields of ``spectrafit_core.Bands``.

    Raises:
        ParseError: If a JSON argument is malformed (a ``SpecError``).
        SpecError: If there is no band (``no_covariance``) or an argument is wrong.
        InternalError: A Rust panic caught at the PyO3 boundary, a bug in
            spectrafit-core (a ``RuntimeError`` subclass).

    """

def model_type_wire_strings() -> str:
    """Return the canonical wire-format string of every supported model type.

    The strings are returned in `ModelTypeStr` declaration order, sourced from
    the single Rust source of truth (the `model_manifest!`-generated
    `ModelTypeStr::ALL`).  This is the canonical model enumerator the Rust ↔
    Python `ModelType` parity test pins the hand-written Python enum against.

    Returns:
        A JSON-encoded array of canonical model-type wire strings.
    """

def fit_arrays_batch(
    graph_json: str,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    sigma: NDArray[np.float64] | None,
    dataset_sizes: list[int],
    n_dims: int,
    options_json: str,
    *,
    has_sigma: list[bool] | None = None,
    threads: int | None = None,
    compact: bool = False,
    mask: NDArray[np.bool_] | None = None,
    align: str | None = None,
    noise_json: str | None = None,
) -> str:
    """Run one independent fit per dataset in one call (not a joint fit).

    Arguments are those of ``fit_arrays``; each entry of ``dataset_sizes`` is
    its own spectrum, fitted alone with the same graph and options. Item ``i``
    equals ``fit_arrays`` on dataset ``i`` bit for bit, at any ``threads``.

    Args:
        graph_json: Serialised ``FitGraph``.
        x: Flat point-major x buffer of all datasets.
        y: Flat y buffer of all datasets.
        sigma: Optional flat sigma buffer of all datasets.
        dataset_sizes: Points per dataset; lengths may differ.
        n_dims: Number of x-dimensions per point.
        options_json: Serialised ``FitOptions``.
        has_sigma: Optional flag per dataset; ``False`` fits that dataset
            without sigma (its slice of ``sigma`` is ignored).
        threads: Worker threads for this call (1 to 1024); ``None`` uses the
            default pool, ``1`` the calling thread. Inner fits run serially.
        compact: Drop ``residuals``, ``init_fit``, ``components`` and
            ``dataset_slices`` from every result; the remaining fields keep
            their bits.
        mask: Optional bool array over all points (``True`` = left out),
            split per dataset like ``sigma``.
        align: Id of a ``reference`` node whose ``shift`` and ``amplitude`` start is found
            for every dataset by its weighted residual sum. ``None`` starts every fit at the
            values of the graph.
        noise_json: Optional correlated noise per dataset, as for ``fit_arrays``. Not together with
            ``align``, whose search takes the points as independent.

    Returns:
        A JSON array in input order; each element is
        ``{"index": i, "result": <FitResult>}`` or
        ``{"index": i, "error": str, "kind": str, "node": str | None, "param": str | None}``.

    Raises:
        SpecError: If ``threads`` is 0 or above 1024 (or ``None`` with ``RAYON_NUM_THREADS`` above
            1024), ``align`` names no reference node with a free shift, ``has_sigma`` has the wrong length, a
            parameter's ``min`` exceeds its ``max`` (``kind`` is
            ``invalid_bounds``, for the whole call), ``n_dims`` is not the
            number of coordinates the models read (``dimensionality_mismatch``,
            for the whole call), a node has a ``dataset_index`` above 0
            (``dataset_index_out_of_range``, for the whole call), or the graph, options or
            array shapes are rejected (a ``ValueError`` subclass;
            ``ParseError`` for malformed JSON).
        EngineError: If the thread pool cannot be built.
        InternalError: A Rust panic caught at the PyO3 boundary, a bug in
            spectrafit-core (a ``RuntimeError`` subclass).
    """

def fit_multistart_arrays(
    graph_json: str,
    starts: NDArray[np.float64],
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    sigma: NDArray[np.float64] | None,
    dataset_sizes: list[int],
    n_dims: int,
    options_json: str,
    *,
    threads: int | None = None,
    compact: bool = False,
    mask: NDArray[np.bool_] | None = None,
    has_sigma: list[bool] | None = None,
    noise_json: str | None = None,
) -> str:
    """Run one fit per start point in one call.

    Row ``i`` of ``starts`` replaces the values of the free parameters (in the
    order of the returned ``free_keys``, which is ``covariance_param_order``)
    and the graph is fitted to the shared data from there. Row ``i`` equals the
    single fit of start ``i`` bit for bit, at any ``threads``.

    Args:
        graph_json: Serialised ``FitGraph``.
        starts: ``(n_starts, n_free)`` float64 array of start values.
        x: Flat point-major x buffer of all datasets (one joint data set).
        y: Flat y buffer of all datasets.
        sigma: Optional flat sigma buffer of all datasets.
        dataset_sizes: Points per dataset of the joint data set.
        n_dims: Number of x-dimensions per point.
        options_json: Serialised ``FitOptions``.
        threads: Worker threads for this call (1 to 1024); ``None`` uses the
            default pool, ``1`` the calling thread. Inner fits run serially.
        compact: Drop ``residuals``, ``init_fit``, ``components`` and
            ``dataset_slices`` from every row.
        mask: Optional bool array over all points of the shared data
            (``True`` = left out).
        has_sigma: Optional flag per dataset, as for ``fit_arrays``.
        noise_json: Optional correlated noise per dataset, as for ``fit_arrays``.

    Returns:
        A JSON object ``{"free_keys": [...], "rows": [...]}``; each row is
        ``{"index": i, "result": <FitResult>}`` or ``{"index": i, "error": str}``,
        in start order.

    Raises:
        SpecError: If ``threads`` is 0 or above 1024 (or ``None`` with ``RAYON_NUM_THREADS`` above
            1024), a row of ``starts`` does not have one value per free parameter (the message names ``starts``, ``kind``
            is ``shape_mismatch``), ``n_dims`` is not the number of coordinates
            the models read (``dimensionality_mismatch``), or the graph, options
            or array shapes are rejected (a ``ValueError`` subclass; ``ParseError`` for malformed
            JSON).
        EngineError: If the thread pool cannot be built.
        InternalError: A Rust panic caught at the PyO3 boundary, a bug in
            spectrafit-core (a ``RuntimeError`` subclass).
    """

def capabilities() -> str:
    """Return the engine's capabilities as a JSON object.

    Callers probe capabilities instead of comparing versions.

    Returns:
        A JSON object. ``releases_gil`` is ``true``: every solver- and
        evaluator-invoking entry point releases the GIL while it solves, so a
        Python thread pool over the ``_core`` entry points runs the solves in
        parallel (Python-side validation in ``spectrafit_core.fit`` still
        holds the GIL and limits its scaling). ``core_sha`` is the git commit the
        binary was built from, or ``"unknown"`` when the build did not set
        ``SPECTRAFIT_CORE_SHA``. ``wire_major`` is the major version of the envelopes the
        engine reads, and ``schema_hashes`` holds the hash of the JSON Schema of each
        wire type by the name of the Rust type (``FitGraphSpec``, ``MeasurementInput``,
        ``FitOptionsSpec``, ``FitResultSpec``). ``ode`` (``true``) appears only in a build with the cargo
        feature ``ode``, which can solve the equations of a ``kinetic_ode`` node; no wheel has
        it. ``panic_probe`` (``true``) appears only in
        test builds with the cargo feature ``panic-probe``, never in a wheel.
    """

def check_jvp(kind: str, params_json: str, points_json: str, options_json: str) -> str:
    """Check the declared Jacobian of one built-in kernel along random directions.

    The engine side of ``spectrafit_core.testing.check_jvp``: at every point the
    kernel's own ``J(x, p) v`` is compared with a Richardson-extrapolated central
    difference along ``n_directions`` seeded directions ``v``, whose step comes from
    the kernel's own lengths. The GIL is released for the check.

    Args:
        kind: the kernel's wire string (a ``ModelType`` value).
        params_json: JSON object of numbers keyed by parameter name, exactly the
            kernel's names.
        points_json: JSON array of points, each an array of the kernel's number
            of coordinates (for ``gaussian_nd`` the first point sets the
            dimension).
        options_json: JSON object (an array is rejected) with the optional keys
            ``n_directions`` (10, at most 10 000), ``seed`` (0), ``rtol`` (1e-6)
            and ``atol`` (``null``: 1e-10 times the largest ``|f|`` over the
            points); any other key is rejected.

    Returns:
        A JSON object with ``kind``, ``param_names``, ``worst_rel_err``,
        ``atol``, ``feature_scales`` (the length of each parameter),
        ``n_checked``, ``passed``, ``failures`` (each with ``point``,
        ``direction``, ``analytic``, ``reference``, ``rel_err`` and
        ``reference_err``) and ``core_sha``. A non-finite number is the string
        ``"inf"``, ``"-inf"`` or ``"nan"``.

    Raises:
        ParseError: If a JSON argument is malformed, repeats a parameter key,
            has an unknown option key or gives the options as anything but an
            object (a ``SpecError``).
        SpecError: For an unknown kernel, parameter names that are not exactly
            the kernel's, a non-finite parameter or coordinate, no points, a
            point of the wrong size, ``n_directions`` outside 1 to 10 000 or a
            non-positive ``rtol`` or ``atol`` (a ``ValueError`` subclass).
        InternalError: A Rust panic caught at the PyO3 boundary (a
            ``RuntimeError`` subclass).
    """

def eigh(request_json: str) -> str:
    """Decompose a Hermitian matrix, with derivatives that hold at degenerate levels.

    The engine side of ``spectrafit_core.eigen``. The GIL is released.

    Args:
        request_json: JSON object with ``matrix`` (``{"re": rows, "im": rows}``, ``im``
            optional) and, optionally, ``directions`` (matrices along which it changes),
            ``spectrum`` (``observable``, ``x``, ``shape``, ``width``) and
            ``cluster_tau_rel``; any other key is rejected.

    Returns:
        A JSON object with ``values``, ``vectors``, ``clusters`` (``[start, end)``),
        ``cluster_sums``, ``cluster_sum_derivatives`` (one list per direction),
        ``cluster_tau_rel``, ``core_sha`` and, when asked for, ``spectrum`` with ``values``
        and ``derivatives``. A derivative that is not finite is the string ``"inf"``,
        ``"-inf"`` or ``"nan"``.

    Raises:
        ParseError: If the JSON is malformed or has an unknown key (a ``SpecError``).
        SpecError: For a matrix that is not square, of another size, not finite or
            not Hermitian, or a bad ``width``, ``x`` or ``cluster_tau_rel``.
        EngineError: If the eigenvalue iteration does not converge.
        InternalError: A Rust panic caught at the PyO3 boundary (a
            ``RuntimeError`` subclass).
    """

def deglitch_batch(
    axes: list[NDArray[np.float64]],
    spectra: list[NDArray[np.float64]],
    excluded: list[NDArray[np.bool_]] | None,
    spec_json: str,
    *,
    threads: int | None = None,
) -> str:
    """Find the glitches of many independent spectra in one call.

    The engine side of ``spectrafit_core.deglitch``. The GIL is released.

    Args:
        axes: The axis of each spectrum, strictly ascending or descending.
        spectra: The values of each spectrum; lengths may differ.
        excluded: Optional bool array per spectrum; ``True`` marks a point that does not count.
        spec_json: JSON object with exactly ``window_x``, ``k_mad`` and ``min_neighbours``.
        threads: Worker threads for this call (1 to 1024); ``None`` uses the default
            pool, ``1`` the calling thread. The result is the same at any count.

    Returns:
        A JSON array in input order; each element is
        ``{"index": i, "flagged": [positions], "noise_floor": f}`` or, for a spectrum that
        cannot be searched, ``{"index": i, "error": {"kind": str, "message": str}}``.

    Raises:
        ParseError: If ``spec_json`` is malformed or has an unknown key (a ``SpecError``).
        SpecError: For lists of different lengths (``shape_mismatch``), an array that is not
            contiguous, a setting out of range, or ``threads`` 0 or above 1024 or ``None`` with
            ``RAYON_NUM_THREADS`` above 1024 (``invalid_option``).
        EngineError: If the thread pool cannot be built.
        InternalError: A Rust panic caught at the PyO3 boundary (a
            ``RuntimeError`` subclass).
    """

def baseline(
    x: NDArray[np.float64] | None,
    y: NDArray[np.float64],
    spec_json: str,
) -> str:
    """Calculate a baseline of one spectrum that needs no model of its peaks.

    The engine side of ``spectrafit_core.baselines``. The GIL is released.

    Args:
        x: The coordinates, in any order; only the method ``modpoly`` reads them, and any
            other refuses them. ``None`` means evenly spaced points.
        y: The values.
        spec_json: JSON object with ``method`` and exactly its settings: ``lam``, ``p``,
            ``max_iter``, ``tol`` for ``asls``; the same without ``p`` for ``airpls`` and
            ``arpls``; ``degree``, ``max_iter``, ``tol`` for ``modpoly``; ``half_window`` for
            ``snip``, ``rolling_ball`` and ``morphological``.

    Returns:
        A JSON object with ``values``, ``fits`` (the number of fits made) and ``stop``
        (``"converged"``, ``"max_iterations"``, ``"no_points_below"`` or ``"direct"``).

    Raises:
        ParseError: If ``spec_json`` is malformed, or has an unknown method or key (a
            ``SpecError``).
        SpecError: For a setting out of range (``invalid_option``), too few points or arrays of
            different lengths (``shape_mismatch``), a value that is not finite
            (``non_finite_value``), or an array that is not contiguous.
        EngineError: If ``lam`` is so large that too few digits of a smooth curve are
            certain, or the baseline overflows.
        InternalError: A Rust panic caught at the PyO3 boundary (a
            ``RuntimeError`` subclass).
    """

def warmup() -> str:
    """Build the default worker pool now and return its size as JSON.

    Importing the extension starts no thread; the first call that needs the
    default pool builds it. ``warmup`` moves that one-off cost to a moment the
    caller chooses and waits until every worker has started. The pool size is
    ``RAYON_NUM_THREADS`` when it holds a positive integer, else the machine's
    available parallelism. With a size of one nothing is built: one worker runs
    on the calling thread. Workers are named ``spectrafit-0``, ``spectrafit-1``,
    and so on.

    Returns:
        A JSON object ``{"threads": n}`` with ``n >= 1``.

    Raises:
        SpecError: If ``RAYON_NUM_THREADS`` is above 1024 (``kind`` is
            ``invalid_option``).
        EngineError: If the pool cannot be built.
        InternalError: A Rust panic caught at the PyO3 boundary, a bug in
            spectrafit-core (a ``RuntimeError`` subclass).
    """
