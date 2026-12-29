//! `FitOptionsSpec.jacobian`: `"finite_difference"` forces the graph-level
//! forward-difference Jacobian for every kernel and every LM-family front end;
//! `"analytic"` (the default) leaves the executor Jacobian untouched.
//!
//! The finite-difference reference below is written independently of
//! [`LmProblem::fd_weighted_jacobian_rowmajor`]: it rebuilds the node buffers
//! from a flat `"node.param" -> value` map for every perturbation, applies the
//! step-direction and `Parameter.scale` rules itself, and never touches the
//! problem's own parameter state. It deliberately evaluates residuals through
//! the production evaluator `residuals_compiled_indexed_into`: a forward
//! quotient divides by `h ~ 1e-7`, so a one-ulp difference between two
//! evaluation paths (batched `eval_slice_into` versus scalar `eval`) would show
//! up as a ~1e-9 relative difference and hide the property under test.
//!
//! Forward difference: Nocedal & Wright, *Numerical Optimization*, 2nd ed.,
//! §8.1, eq. (8.1). MINPACK `fdjac2` (Moré, Garbow & Hillstrom, ANL-80-74,
//! 1980), behind `lmfit`'s `leastsq`, uses the same forward difference with a
//! different step.

use std::cell::RefCell;
use std::collections::HashMap;

use faer::Mat;
use levenberg_marquardt::LeastSquaresProblem;
use nalgebra::DVector;
use spectrafit_graph::{
    jacobian_compiled_indexed_weighted_into, residuals_compiled_indexed_into, CompiledGraph,
};
use spectrafit_levenberg_marquardt::TrustRegionProblem;
use spectrafit_types::{
    FitGraphSpec, JacobianMode, ModelNodeSpec, ModelTypeStr, ParameterSpec, TableSpec,
};

use crate::lm_problem::LmProblem;

/// Relative tolerance of the comparison with the reference below.
const REL_TOL: f64 = 1e-12;

/// Number of points on the 1-D grid of every fixture.
const N_POINTS_1D: usize = 25;

/// One evaluation fixture per kernel: parameter values (all free, unbounded),
/// the coordinate grid (point-major), and the coordinate dimensionality.
pub(crate) struct KernelFixture {
    pub(crate) params: Vec<(&'static str, f64)>,
    pub(crate) x: Vec<f64>,
}

fn grid_1d(lo: f64, hi: f64) -> Vec<f64> {
    (0..N_POINTS_1D)
        .map(|i| lo + (hi - lo) * i as f64 / (N_POINTS_1D - 1) as f64)
        .collect()
}

/// Point-major tensor grid with `n` points per axis over `[lo, hi]^dims`.
fn grid_nd(dims: usize, n: usize, lo: f64, hi: f64) -> Vec<f64> {
    let axis: Vec<f64> = (0..n)
        .map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64)
        .collect();
    let total = n.pow(dims as u32);
    let mut out = Vec::with_capacity(total * dims);
    for flat in 0..total {
        let mut rem = flat;
        for _ in 0..dims {
            out.push(axis[rem % n]);
            rem /= n;
        }
    }
    out
}

/// The fixture for every model type. An exhaustive `match`: a new
/// `ModelTypeStr` variant fails to compile here until it has a fixture, so the
/// per-kernel coverage of this file cannot silently fall behind the manifest.
/// Values are smooth interior points of each kernel's domain (no parameter at
/// zero, no grid point on a kink).
pub(crate) fn fixture(model: &ModelTypeStr) -> KernelFixture {
    use ModelTypeStr as M;
    let peak = |extra: &[(&'static str, f64)]| {
        let mut p = vec![("amplitude", 3.0), ("center", 0.2), ("sigma", 0.9)];
        p.extend_from_slice(extra);
        p
    };
    let (params, x) = match model {
        M::Gaussian | M::Lorentzian | M::ArctanStep | M::TanhStep | M::ErfcStep => {
            (peak(&[]), grid_1d(-3.0, 3.0))
        }
        M::Gaussian2D => (
            vec![
                ("amplitude", 2.0),
                ("center_x", 0.1),
                ("center_y", -0.2),
                ("sigma_x", 1.0),
                ("sigma_y", 1.3),
            ],
            grid_nd(2, 5, -2.0, 2.0),
        ),
        M::GaussianNd => (
            vec![
                ("amplitude", 1.5),
                ("center_0", 0.1),
                ("center_1", -0.1),
                ("center_2", 0.2),
                ("sigma_0", 1.0),
                ("sigma_1", 1.2),
                ("sigma_2", 0.9),
            ],
            grid_nd(3, 3, -1.5, 1.5),
        ),
        M::Voigt | M::PseudoVoigt => (peak(&[("fraction", 0.4)]), grid_1d(-3.0, 3.0)),
        M::Constant => (vec![("c", 1.7)], grid_1d(-3.0, 3.0)),
        M::Linear => (vec![("slope", 0.5), ("intercept", 1.2)], grid_1d(-3.0, 3.0)),
        M::Quadratic => (
            vec![("amplitude", 0.7), ("center", 0.3), ("offset", 1.1)],
            grid_1d(-3.0, 3.0),
        ),
        M::Polynomial2 => (
            vec![("c0", 1.1), ("c1", -0.4), ("c2", 0.7), ("x0", 0.3)],
            grid_1d(-3.0, 3.0),
        ),
        M::Chebyshev => (
            vec![
                ("c0", 1.1),
                ("c1", -0.4),
                ("c2", 0.7),
                ("c3", 0.2),
                ("x_min", -3.2),
                ("x_max", 3.1),
            ],
            grid_1d(-3.0, 3.0),
        ),
        M::BSpline => (
            vec![
                ("c0", 1.1),
                ("c1", -0.4),
                ("c2", 0.7),
                ("c3", 0.2),
                ("c4", 0.9),
                ("t0", -3.2),
                ("t1", 0.07),
                ("t2", 3.1),
            ],
            grid_1d(-3.0, 3.0),
        ),
        M::Poly2D => (
            vec![
                ("c_0_0", 0.7),
                ("c_1_0", -1.2),
                ("c_0_1", 0.8),
                ("c_2_0", 1.5),
                ("c_1_1", 0.3),
                ("c_0_2", -0.6),
                ("c_3_0", 0.9),
                ("c_2_1", 0.4),
                ("c_1_2", -1.1),
                ("c_0_3", 0.5),
                ("x_min", -2.1),
                ("x_max", 2.2),
                ("y_min", -2.3),
                ("y_max", 2.4),
            ],
            grid_nd(2, 5, -2.0, 2.0),
        ),
        M::Fano => (
            vec![
                ("amplitude", 2.0),
                ("center", 0.1),
                ("gamma", 0.9),
                ("q", 1.5),
            ],
            grid_1d(-3.0, 3.0),
        ),
        M::DoubleExponential => (
            vec![("A1", 2.0), ("lam1", 0.8), ("A2", 1.0), ("lam2", 0.2)],
            grid_1d(0.0, 5.0),
        ),
        M::TrueVoigt => (peak(&[("gamma", 0.4)]), grid_1d(-3.0, 3.0)),
        M::SkewedGaussian => (peak(&[("gamma", 1.5)]), grid_1d(-3.0, 3.0)),
        M::ExpGaussian | M::ExpGaussianLeft | M::ExpGaussianStep => {
            (peak(&[("gamma", 1.2)]), grid_1d(-3.0, 3.0))
        }
        M::KineticSpecies => (
            vec![
                ("amplitude_0", 1.5),
                ("amplitude_1", -0.7),
                ("k_0_1", 1.3),
                ("k_1", 0.4),
                ("population_0", 1.0),
                ("population_1", 0.3),
                ("center", 0.2),
                ("sigma", 0.3),
            ],
            grid_1d(-3.0, 3.0),
        ),
        M::KineticOde => unreachable!("left out of `kinds`"),
        M::IrfExp => (peak(&[("tau", 1.2)]), grid_1d(-3.0, 3.0)),
        M::DoniachSunjic => (peak(&[("gamma", 0.2)]), grid_1d(-3.0, 3.0)),
        M::LogNormal => (
            vec![("amplitude", 2.0), ("center", 1.5), ("sigma", 0.4)],
            grid_1d(0.3, 5.0),
        ),
        M::Pearson7 => (peak(&[("m", 1.8)]), grid_1d(-3.0, 3.0)),
        M::SplitGaussian => (
            vec![
                ("amplitude", 3.0),
                ("center", 0.2),
                ("sigma_l", 0.8),
                ("sigma_r", 1.3),
            ],
            grid_1d(-3.0, 3.0),
        ),
        M::Moffat => (peak(&[("beta", 2.5)]), grid_1d(-3.0, 3.0)),
        M::StudentsT => (peak(&[("nu", 4.0)]), grid_1d(-3.0, 3.0)),
        M::SplitPearson7 => (
            vec![
                ("amplitude", 3.0),
                ("center", 0.2),
                ("sigma_l", 0.8),
                ("sigma_r", 1.2),
                ("m_l", 1.5),
                ("m_r", 2.5),
            ],
            grid_1d(-3.0, 3.0),
        ),
        M::BreitWigner => (peak(&[("q", 2.0)]), grid_1d(-3.0, 3.0)),
        M::AsymIr => (peak(&[("k", 0.5)]), grid_1d(-3.0, 3.0)),
        M::HarmonicIr => (
            vec![("amplitude", 2.0), ("center", 1.5), ("sigma", 0.3)],
            grid_1d(0.5, 3.0),
        ),
        M::Tauc => (
            vec![("amplitude", 2.0), ("e_gap", 1.0), ("exponent", 0.5)],
            grid_1d(1.2, 4.0),
        ),
        M::CauchyDispersion => (
            vec![("a", 1.5), ("b", 0.02), ("c", 0.001)],
            grid_1d(0.4, 1.0),
        ),
        M::Kww => (
            vec![("amplitude", 2.0), ("tau", 1.5), ("beta", 0.7)],
            grid_1d(0.1, 5.0),
        ),
        M::SaturatingExponential => (vec![("amplitude", 2.0), ("rate", 0.6)], grid_1d(0.0, 5.0)),
        M::PowerSaturation => (vec![("amplitude", 2.0), ("rate", 0.3)], grid_1d(0.0, 5.0)),
        M::PowerLawOffset => (
            vec![("amplitude", 2.0), ("offset", 1.5), ("shape", 1.2)],
            grid_1d(0.0, 5.0),
        ),
        M::Mgh09Rational => (
            vec![
                ("amplitude", 0.2),
                ("num_lin", 0.2),
                ("den_lin", 0.12),
                ("den_const", 0.14),
            ],
            grid_1d(0.1, 4.0),
        ),
        M::RationalCubic => (
            vec![
                ("a0", 1.0),
                ("a1", 0.5),
                ("a2", 0.1),
                ("a3", 0.01),
                ("b1", 0.05),
                ("b2", 0.01),
                ("b3", 0.001),
            ],
            grid_1d(0.0, 3.0),
        ),
        M::GeneralisedLogistic => (
            vec![
                ("amplitude", 70.0),
                ("shift", 2.5),
                ("rate", 0.07),
                ("shape", 1.3),
            ],
            grid_1d(1.0, 50.0),
        ),
        M::ExpOverLinear => (
            vec![("rate", 0.19), ("lin_const", 0.006), ("lin_slope", 0.01)],
            grid_1d(0.5, 6.0),
        ),
        M::PciApprox => (peak(&[("asymmetry", 0.7)]), grid_1d(-3.0, 3.0)),
        M::ExpConvExp | M::ExpConvExpStep => (
            vec![
                ("amplitude", 3.0),
                ("center", 0.05),
                ("lam1", 1.6),
                ("lam2", 0.5),
            ],
            grid_1d(0.3, 6.0),
        ),
        M::Hill => (
            vec![("amplitude", 2.0), ("x_half", 1.4), ("n", 2.2)],
            grid_1d(0.2, 5.0),
        ),
        M::Logarithmic => (vec![("amplitude", 2.0), ("x_off", 1.3)], grid_1d(0.0, 5.0)),
        M::Reference => (
            vec![("amplitude", 2.0), ("shift", 0.13)],
            grid_1d(-3.0, 3.0),
        ),
        M::Sinusoid => (
            vec![("amplitude", 2.0), ("omega", 1.3), ("phase", 0.4)],
            grid_1d(-3.0, 3.0),
        ),
        M::Gaussian2DCorr => (
            vec![
                ("amplitude", 2.0),
                ("center_x", 0.1),
                ("center_y", -0.2),
                ("sigma_x", 1.0),
                ("sigma_y", 1.3),
                ("rho", 0.4),
            ],
            grid_nd(2, 5, -2.0, 2.0),
        ),
    };
    KernelFixture { params, x }
}

fn free_param(value: f64) -> ParameterSpec {
    ParameterSpec {
        value,
        min: f64::NEG_INFINITY,
        max: f64::INFINITY,
        vary: true,
        expr: None,
        scale: None,
    }
}

/// The table of a node of `kind`, for a kind that needs one: a peak of width 1.
fn table_of(kind: &ModelTypeStr) -> Option<TableSpec> {
    let x: Vec<f64> = (-20..=20).map(|i| 0.4 * f64::from(i)).collect();
    (*kind == ModelTypeStr::Reference).then(|| TableSpec {
        y: x.iter().map(|x| (-0.5 * x * x).exp()).collect(),
        x,
        extrapolate: false,
    })
}

pub(crate) fn single_node_graph(
    model: &ModelTypeStr,
    params: &[(&'static str, f64)],
) -> FitGraphSpec {
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes: vec![ModelNodeSpec {
            shared: Default::default(),
            id: "n".into(),
            model_type: model.clone(),
            dataset_index: None,
            parameters: params
                .iter()
                .map(|&(name, v)| (name.to_string(), free_param(v)))
                .collect(),
            table: table_of(model),
        }],
        expr_edges: vec![],
    }
}

/// `"node.param" -> value` for every parameter of `cg` (free and fixed).
pub(crate) fn flat_params(graph: &FitGraphSpec) -> HashMap<String, f64> {
    graph
        .nodes
        .iter()
        .flat_map(|n| {
            n.parameters
                .iter()
                .map(move |(p, spec)| (format!("{}.{}", n.id, p), spec.value))
        })
        .collect()
}

/// Build an `LmProblem` the way `dispatch::fit` does, with the given mode,
/// bounds and scales (in `cg.free_keys` order) and per-point `sigma`.
pub(crate) fn problem<'a>(
    cg: &'a CompiledGraph,
    all_params: &HashMap<String, f64>,
    (bounds, scales): (Vec<(f64, f64)>, Vec<f64>),
    (x, y, sigma): (Vec<f64>, Vec<f64>, Vec<f64>),
    mode: JacobianMode,
) -> LmProblem<'a> {
    let free_keys = cg.free_keys.clone();
    let node_param_bufs: Vec<Vec<f64>> = (0..cg.nodes.len())
        .map(|i| cg.node_params(i, all_params).expect("node params"))
        .collect();
    let free_to_node_param = cg.free_slots.clone();
    let tied_to_node_param = cg.tied_slots.clone();
    let init: Vec<f64> = free_keys
        .iter()
        .zip(scales.iter())
        .map(|(k, &s)| all_params[k] / s)
        .collect();
    let n_free = free_keys.len();
    let n_points = y.len();
    LmProblem {
        compiled: cg,
        free_keys,
        bounds,
        all_params: all_params.clone(),
        node_param_bufs,
        free_to_node_param,
        tied_to_node_param,
        x_concat: x,
        y_concat: y,
        params: DVector::from_vec(init),
        scales,
        sigma,
        whitening: None,
        jacobian_mode: mode,
        residual_buf: RefCell::new(vec![0.0; n_points]),
        jacobian_buf: RefCell::new(vec![0.0; n_points * n_free]),
        plan: None,
        residual_count: RefCell::new(0),
        jacobian_count: RefCell::new(0),
        residual_time_ns: RefCell::new(0),
        jacobian_time_ns: RefCell::new(0),
        current_tie_failure: None,
        stop_tie_failure: RefCell::new(None),
        rejecting_tie: RefCell::new(None),
        tie_rejections: RefCell::new(0),
        outside_table: RefCell::new(None),
        accepted: RefCell::new(None),
        tie_scratch: RefCell::default(),
        node_curve: RefCell::default(),
    }
}

/// Weighted residuals `(y_hat - y) / sigma` at the flat parameter map `flat`.
fn residuals_at(
    cg: &CompiledGraph,
    flat: &HashMap<String, f64>,
    x: &[f64],
    y: &[f64],
    sigma: &[f64],
) -> Vec<f64> {
    let bufs: Vec<Vec<f64>> = (0..cg.nodes.len())
        .map(|i| cg.node_params(i, flat).expect("node params"))
        .collect();
    let mut out = vec![0.0; y.len()];
    residuals_compiled_indexed_into(cg, &bufs, x, y, sigma, &mut out).expect("residuals");
    out
}

/// Independent forward-difference reference of the weighted Jacobian with
/// respect to the optimiser's scaled variable `theta'_k = theta_k / s_k`, row
/// major `[i * n_free + k]`. The step is `sqrt(eps)` of the length the kernel states for
/// the parameter, or of the range of the data over its reach where the curve is
/// linear in it and that is longer. It is flipped to a backward step when the forward
/// step would leave the upper bound (bounds are physical); when the interval is
/// narrower than the step in both directions, the step goes into the side with
/// more room, by that room. The quotient divides by the physical step actually taken.
/// Graphs here have one node and no tie.
fn fd_reference(
    cg: &CompiledGraph,
    flat0: &HashMap<String, f64>,
    bounds: &[(f64, f64)],
    scales: &[f64],
    (x, y, sigma): (&[f64], &[f64], &[f64]),
) -> Vec<f64> {
    let n_free = cg.free_keys.len();
    let node = &cg.nodes[0];
    let values = cg.node_params(0, flat0).expect("node params");
    let axis: Vec<f64> = x.iter().step_by(x.len() / y.len()).copied().collect();
    let highest = y.iter().copied().fold(f64::MIN, f64::max);
    let y_range = highest - y.iter().copied().fold(f64::MAX, f64::min);
    let lengths: Vec<f64> = node
        .primitive
        .feature_scales(&values)
        .into_iter()
        .zip(node.primitive.linear_reach(&values, &axis))
        .map(|(length, reach)| match reach {
            Some(r) if r != 0.0 && r.is_finite() => length.max(y_range / r.abs()),
            _ => length,
        })
        .collect();
    let r0 = residuals_at(cg, flat0, x, y, sigma);
    let mut jac = vec![0.0; y.len() * n_free];
    for (k, key) in cg.free_keys.iter().enumerate() {
        let s = scales[k];
        let name = key.split_once('.').expect("node.param").1;
        let param = node
            .param_names
            .iter()
            .position(|p| p == name)
            .expect("slot");
        let theta_scaled = flat0[key] / s;
        let mut h = f64::EPSILON.sqrt() * lengths[param] / s;
        let (lo, hi) = bounds[k];
        if hi.is_finite() && (theta_scaled + h) * s > hi {
            if lo.is_finite() && (theta_scaled - h) * s < lo {
                let up = hi / s - theta_scaled;
                let down = theta_scaled - lo / s;
                h = if up >= down { up } else { -down };
            } else {
                h = -h;
            }
        }
        let mut flat = flat0.clone();
        flat.insert(key.clone(), (theta_scaled + h) * s);
        let rp = residuals_at(cg, &flat, x, y, sigma);
        let step = flat[key] - flat0[key];
        for i in 0..y.len() {
            jac[i * n_free + k] = if step == 0.0 {
                0.0
            } else {
                (rp[i] - r0[i]) / step * s
            };
        }
    }
    jac
}

fn assert_rel_eq(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: shape");
    for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        let ok = g == w || (g - w).abs() <= REL_TOL * g.abs().max(w.abs());
        assert!(ok, "{what}: element {idx}: got {g:e}, reference {w:e}");
    }
}

pub(crate) fn faer_rowmajor(m: &Mat<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for i in 0..m.nrows() {
        for j in 0..m.ncols() {
            out.push(m[(i, j)]);
        }
    }
    out
}

pub(crate) fn nalgebra_rowmajor(m: &nalgebra::DMatrix<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for i in 0..m.nrows() {
        for j in 0..m.ncols() {
            out.push(m[(i, j)]);
        }
    }
    out
}

/// Data for a fixture: observations offset from the model so residuals are
/// non-trivial, and a non-unit, point-dependent sigma so the weighting is
/// exercised.
pub(crate) fn data_for(
    cg: &CompiledGraph,
    flat: &HashMap<String, f64>,
    x: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n = x.len() / cg.n_dims().expect("n_dims");
    let ones = vec![1.0; n];
    let zeros = vec![0.0; n];
    let model = residuals_at(cg, flat, x, &zeros, &ones);
    let y: Vec<f64> = model
        .iter()
        .enumerate()
        .map(|(i, m)| m + 0.05 * ((i % 7) as f64 - 3.0))
        .collect();
    let sigma: Vec<f64> = (0..n).map(|i| 0.5 + 0.01 * i as f64).collect();
    (y, sigma)
}

/// Every kernel but `kinetic_ode`, which has no curve in a build without its solver and no
/// finite-difference mode with it (`tests/kinetic_ode.rs`).
pub(crate) fn kinds() -> impl Iterator<Item = &'static ModelTypeStr> {
    let all = ModelTypeStr::ALL.iter();
    all.filter(|kind| **kind != ModelTypeStr::KineticOde)
}

/// Acceptance 1, per kernel: in `finite_difference` mode both front ends
/// (`TrustRegionProblem::jacobian_into` for lm/trf/geodesic/dogleg/newton-cg,
/// `LeastSquaresProblem::jacobian` for lm-legacy) return the forward-difference
/// Jacobian, equal to the independent reference to 1e-12 relative.
#[test]
fn finite_difference_mode_matches_independent_reference_for_every_kernel() {
    for model in kinds() {
        let fx = fixture(model);
        let graph = single_node_graph(model, &fx.params);
        let cg = CompiledGraph::compile(&graph).expect("fixture graph compiles");
        let flat = flat_params(&graph);
        let (y, sigma) = data_for(&cg, &flat, &fx.x);
        let n_free = cg.free_keys.len();
        let bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); n_free];
        let scales = vec![1.0; n_free];
        let want = fd_reference(&cg, &flat, &bounds, &scales, (&fx.x, &y, &sigma));

        let mut p = problem(
            &cg,
            &flat,
            (bounds.clone(), scales.clone()),
            (fx.x.clone(), y.clone(), sigma.clone()),
            JacobianMode::FiniteDifference,
        );
        let mut jac = Mat::<f64>::zeros(y.len(), n_free);
        p.jacobian_into(jac.as_mut()).expect("jacobian_into");
        assert_rel_eq(
            &faer_rowmajor(&jac),
            &want,
            &format!("{} jacobian_into", model.as_str()),
        );

        let legacy = LeastSquaresProblem::jacobian(&p).expect("legacy jacobian");
        assert_rel_eq(
            &nalgebra_rowmajor(&legacy),
            &want,
            &format!("{} lm-legacy jacobian", model.as_str()),
        );
    }
}

/// Acceptance 2, per kernel: the default `analytic` mode returns exactly the
/// executor's per-kernel Jacobian on both front ends (bit-identical), so the
/// default path is unchanged by the option.
#[test]
fn analytic_mode_is_the_unchanged_executor_jacobian_for_every_kernel() {
    for model in kinds() {
        let fx = fixture(model);
        let graph = single_node_graph(model, &fx.params);
        let cg = CompiledGraph::compile(&graph).expect("fixture graph compiles");
        let flat = flat_params(&graph);
        let (y, sigma) = data_for(&cg, &flat, &fx.x);
        let n_free = cg.free_keys.len();

        let bufs: Vec<Vec<f64>> = (0..cg.nodes.len())
            .map(|i| cg.node_params(i, &flat).expect("node params"))
            .collect();
        let mut want = Vec::new();
        jacobian_compiled_indexed_weighted_into(&cg, &bufs, &fx.x, &sigma, &mut want)
            .expect("executor jacobian");

        let mut p = problem(
            &cg,
            &flat,
            (
                vec![(f64::NEG_INFINITY, f64::INFINITY); n_free],
                vec![1.0; n_free],
            ),
            (fx.x.clone(), y.clone(), sigma.clone()),
            JacobianMode::Analytic,
        );
        let mut jac = Mat::<f64>::zeros(y.len(), n_free);
        p.jacobian_into(jac.as_mut()).expect("jacobian_into");
        assert_eq!(
            faer_rowmajor(&jac),
            want,
            "{}: analytic jacobian_into must be the executor Jacobian bit for bit",
            model.as_str()
        );
        let legacy = LeastSquaresProblem::jacobian(&p).expect("legacy jacobian");
        assert_eq!(
            nalgebra_rowmajor(&legacy),
            want,
            "{}: analytic lm-legacy jacobian must be the executor Jacobian bit for bit",
            model.as_str()
        );
    }
}

/// The forced FD path honours `Parameter.scale` (it differentiates the scaled
/// working variable) and the backward-step rule at an upper bound, exactly as
/// the independent reference does.
#[test]
fn finite_difference_mode_honours_scale_and_upper_bound_step_flip() {
    let model = ModelTypeStr::Gaussian;
    let fx = fixture(&model);
    let graph = single_node_graph(&model, &fx.params);
    let cg = CompiledGraph::compile(&graph).expect("compiles");
    let flat = flat_params(&graph);
    let (y, sigma) = data_for(&cg, &flat, &fx.x);
    let n_free = cg.free_keys.len();
    let mut bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); n_free];
    let mut scales = vec![1.0; n_free];
    for (k, key) in cg.free_keys.iter().enumerate() {
        match key.as_str() {
            // Upper bound just above the value: the forward step would leave
            // the box, so the step must flip to a backward one.
            "n.amplitude" => bounds[k] = (f64::NEG_INFINITY, flat[key] + 1e-9),
            "n.sigma" => scales[k] = 2.5,
            _ => {}
        }
    }
    let want = fd_reference(&cg, &flat, &bounds, &scales, (&fx.x, &y, &sigma));
    let mut p = problem(
        &cg,
        &flat,
        (bounds, scales),
        (fx.x.clone(), y.clone(), sigma),
        JacobianMode::FiniteDifference,
    );
    let mut jac = Mat::<f64>::zeros(y.len(), n_free);
    p.jacobian_into(jac.as_mut()).expect("jacobian_into");
    assert_rel_eq(&faer_rowmajor(&jac), &want, "scaled + bounded gaussian");
}

/// The columns of a forced finite-difference Jacobian against the kernel's exact ones,
/// largest error relative to the largest entry of the column.
fn forced_column_errors(
    model: ModelTypeStr,
    params: &[(&'static str, f64)],
    (x, y): (&[f64], &[f64]),
    scale: f64,
) -> Vec<(String, f64)> {
    let graph = single_node_graph(&model, params);
    let cg = CompiledGraph::compile(&graph).expect("compiles");
    let flat = flat_params(&graph);
    let nf = cg.free_keys.len();
    let jacobian = |mode| {
        let mut p = problem(
            &cg,
            &flat,
            (
                vec![(f64::NEG_INFINITY, f64::INFINITY); nf],
                vec![scale; nf],
            ),
            (x.to_vec(), y.to_vec(), vec![1.0; y.len()]),
            mode,
        );
        let mut jac = Mat::<f64>::zeros(y.len(), nf);
        p.jacobian_into(jac.as_mut()).expect("jacobian_into");
        jac
    };
    let (exact, forced) = (
        jacobian(JacobianMode::Analytic),
        jacobian(JacobianMode::FiniteDifference),
    );
    let error = |(k, key): (usize, &String)| {
        let norm = (0..y.len()).fold(0.0_f64, |m, i| m.max(exact[(i, k)].abs()));
        let worst = (0..y.len())
            .map(|i| (forced[(i, k)] - exact[(i, k)]).abs())
            .fold(0.0, f64::max);
        (key.clone(), worst / norm)
    };
    cg.free_keys.iter().enumerate().map(error).collect()
}

/// The step follows the width of a peak and not its position or the size of its values: the
/// columns of a narrow peak are as good at 7100 as at 0, in any unit of the working
/// variable.
#[test]
fn a_forced_step_follows_the_width_of_the_peak() {
    for (center, width) in [
        (0.0, 1.0),
        (0.0, 1e-4),
        (7100.0, 1.0),
        (7100.0, 0.01),
        (1e-9, 1e-3),
    ] {
        for scale in [1.0, 1e-3, 3.0, 7e3] {
            let x: Vec<f64> = (0..81)
                .map(|i| center + width * (0.1 * f64::from(i) - 4.0))
                .collect();
            let peak = |xi: f64| 2.0 * (-0.5 * ((xi - center) / width).powi(2)).exp();
            let y: Vec<f64> = x.iter().map(|&xi| peak(xi) + 0.01).collect();
            let p = [("amplitude", 2.0), ("center", center), ("sigma", width)];
            for (key, e) in forced_column_errors(ModelTypeStr::Gaussian, &p, (&x, &y), scale) {
                assert!(
                    e < 1e-7,
                    "{key} at {center}, width {width}, scale {scale}: {e:.1e}"
                );
            }
        }
    }
}

/// Largest error of the forced column of the rate in `3·e^(−rate·x)`, relative to its largest
/// entry, that the step rule allows.
///
/// The curve is accurate to `2ε|ŷ|` (the exponential to one unit in the last place, half a unit
/// for the product and for the sum), a residual `r = ŷ − y` to `ε|r|/2` more, and the
/// difference has two of them. The step is `√ε` times the rate; when it changes no residual by
/// more than `ε^(3/4)` of `|r| + |y|`, it is taken `√(√ε/q)` times as long, at most `ε^(−1/4)`
/// times, with `q` the largest such ratio. The curvature adds half the step times the largest `x`.
fn rate_column_bound(rate: f64, x: &[f64], y: &[f64]) -> f64 {
    let eps = f64::EPSILON;
    let (mut largest, mut q, mut rounding) = (0.0_f64, 0.0_f64, 0.0_f64);
    let first = eps.sqrt() * rate;
    for (&xi, &yi) in x.iter().zip(y) {
        let curve = 3.0 * (-rate * xi).exp();
        let (slope, residual) = (xi * curve, (curve - yi).abs());
        largest = largest.max(slope);
        q = q.max(first * slope / (residual + yi.abs()));
        rounding = rounding.max(2.0 * eps * (2.0 * curve + 0.5 * residual));
    }
    let longer = if q < eps.powf(0.75) {
        (eps.sqrt() / q).sqrt().min(eps.powf(-0.25))
    } else {
        1.0
    };
    let step = first * longer;
    rounding / (step * largest) + 0.5 * step * x.iter().fold(0.0_f64, |m, &v| m.max(v))
}

/// A height at or near 0 gets its step from the data, and a rate near 0, which has no
/// other size than its value, a longer one because its effect is lost in the rounding.
#[test]
fn a_value_near_zero_keeps_its_column() {
    let x: Vec<f64> = (0..50).map(|i| 0.2 * f64::from(i)).collect();
    let y: Vec<f64> = x.iter().map(|xi| 3.0 + (0.3 * xi).sin()).collect();
    for a in [0.0, 1e-300, 1e-12, -1e-9, 1e-3] {
        let p = [("amplitude", a), ("center", 5.0), ("sigma", 1.0)];
        let errors = forced_column_errors(ModelTypeStr::Gaussian, &p, (&x, &y), 1.0);
        let (key, e) = &errors[0];
        assert_eq!(key, "n.amplitude");
        assert!(*e < 1e-7, "amplitude {a:e}: {e:.1e}");
    }
    // The bounds are 7e-7, 6e-6, 6e-5 and 2e-4.
    for rate in [1e-2, 1e-5, 1e-7, 1e-8] {
        let bound = rate_column_bound(rate, &x, &y);
        assert!(bound < 1e-3, "rate {rate:e}: bound {bound:.1e}");
        let p = [("A1", 3.0), ("lam1", rate), ("A2", 0.0), ("lam2", 1.0)];
        let errors = forced_column_errors(ModelTypeStr::DoubleExponential, &p, (&x, &y), 1.0);
        let e = errors.iter().find(|(k, _)| k == "n.lam1").expect("lam1").1;
        assert!(e < bound, "rate {rate:e}: {e:.1e}, bound {bound:.1e}");
    }
}

/// The FD Jacobian leaves the problem's working state untouched: computing it
/// must not move the optimiser's parameters or the node buffers.
#[test]
fn finite_difference_jacobian_does_not_move_the_problem_state() {
    let model = ModelTypeStr::Gaussian;
    let fx = fixture(&model);
    let graph = single_node_graph(&model, &fx.params);
    let cg = CompiledGraph::compile(&graph).expect("compiles");
    let flat = flat_params(&graph);
    let (y, sigma) = data_for(&cg, &flat, &fx.x);
    let n_free = cg.free_keys.len();
    let mut p = problem(
        &cg,
        &flat,
        (
            vec![(f64::NEG_INFINITY, f64::INFINITY); n_free],
            vec![0.3; n_free],
        ),
        (fx.x.clone(), y.clone(), sigma),
        JacobianMode::FiniteDifference,
    );
    let params_before = p.params.clone();
    let bufs_before = p.node_param_bufs.clone();
    let mut jac = Mat::<f64>::zeros(y.len(), n_free);
    p.jacobian_into(jac.as_mut()).expect("jacobian_into");
    let _ = LeastSquaresProblem::jacobian(&p).expect("legacy jacobian");
    assert_eq!(p.params, params_before, "working parameters must not move");
    assert_eq!(p.node_param_bufs, bufs_before, "node buffers must not move");
}

/// The option is read in exactly one place: `fd_jacobian_forced` is true only
/// for the `finite_difference` mode.
#[test]
fn switch_point_reads_the_option() {
    let model = ModelTypeStr::Gaussian;
    let fx = fixture(&model);
    let graph = single_node_graph(&model, &fx.params);
    let cg = CompiledGraph::compile(&graph).expect("compiles");
    let flat = flat_params(&graph);
    let (y, sigma) = data_for(&cg, &flat, &fx.x);
    let n_free = cg.free_keys.len();
    for (mode, forced) in [
        (JacobianMode::Analytic, false),
        (JacobianMode::FiniteDifference, true),
    ] {
        let p = problem(
            &cg,
            &flat,
            (
                vec![(f64::NEG_INFINITY, f64::INFINITY); n_free],
                vec![1.0; n_free],
            ),
            (fx.x.clone(), y.clone(), sigma.clone()),
            mode,
        );
        assert_eq!(p.fd_jacobian_forced(), forced);
    }
}
