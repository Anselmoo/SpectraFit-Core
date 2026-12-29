//! spectrafit-varpro — Variable Projection (VarPro) solver for separable models.
//!
//! A graph is **separable** when every model node is a sum of linear parameters times
//! functions of its remaining (shape) parameters, and its kernel offers these linear parameters:
//! one `amplitude` for Gaussian, Lorentzian, Voigt, step functions and Fano, every
//! coefficient for a polynomial background.
//!
//! For such graphs varpro eliminates the linear dimensions from the
//! optimisation, reducing it to a pure nonlinear problem over the shape params.
//! This gives faster convergence and better numerical conditioning vs vanilla LM.
//!
//! # Bounds
//! A graph with a finite bound on any free parameter (see
//! [`has_finite_bound`]) is fitted by this crate's bounded variable
//! projection: the linear coefficients by bounded-variable least squares
//! (Stark and Parker 1995), a coefficient on its bound becoming an offset
//! that moves with the shape parameters, and the shape parameters by the
//! workspace's faer Levenberg-Marquardt driver, which projects every trial
//! point onto the box and holds a parameter on a bound whose descent
//! direction leaves it, on the exact Golub-Pereyra Jacobian of the projected
//! residual (module `projected`). Every result lies inside the box; there is
//! no fallback to another solver. A graph without a finite bound runs on the
//! `varpro` crate, unless it has ties, nodes of one dataset, a
//! `kinetic_species`, a ridge or a budget, which need this solver too. `solver = "auto"` sends a bounded graph here only
//! with a ridge; without one it fits it with `trf`.
//!
//! # Several datasets
//! Datasets that share their shape parameters and have linear parameters of their own (nodes with a
//! `dataset_index`) form one projection each, joined by the shape parameters. The cost of a step is
//! that of small least-squares problems, one per dataset, and not that of one with the linear parameters
//! of all of them (G. Golub, V. Pereyra, "Separable nonlinear least squares: the variable projection method and
//! its applications", Inverse Problems 19(2):R1-R26, 2003).
//! Such a graph, and one with ties or a `kinetic_species` node, runs on the bounded projection above, with or without
//! a bound.
//!
//! # Jacobian variant of the unbounded path: Kaufman approximation
//! On the unbounded path, the projected-residual Jacobian that drives the nonlinear optimisation
//! step is supplied by the `varpro` crate (the `[dependencies] varpro`
//! entry in this crate's `Cargo.toml`), not by this crate's own code. That
//! crate implements the **Kaufman (1975)** approximation to the classic
//! Golub-Pereyra (1973) projected Jacobian — confirmed by its own module
//! doc comment (`varpro` v0.14.0, `src/lib.rs`, line 99): "The VarPro
//! algorithm implemented here follows (O'Leary2013), but uses the Kaufman
//! approximation to calculate the Jacobian." Concretely, the full
//! Golub-Pereyra derivative of the projected residual has two terms; the
//! Kaufman approximation drops the second one (the term involving the
//! derivative of the projector `P = I - Φ Φ⁺` itself), keeping only the
//! cheaper first term. This is the standard trade-off documented in the
//! literature: fewer FLOPs per Jacobian evaluation, at the cost of a
//! Gauss-Newton-only convergence-rate guarantee near the solution (full
//! Golub-Pereyra retains second-order terms that can matter on
//! ill-conditioned or rank-deficient projections) and a covariance that is
//! only an approximation of the true joint covariance over both linear and
//! nonlinear parameters. `tests/parity/test_varpro_equivalence.py` checks
//! empirically that, on a well-posed separable problem, this approximation
//! still converges to the *same* minimum as full joint LM — the
//! approximation changes the path and the covariance, not the optimum.
//!
//! References:
//! - Golub, G., Pereyra, V. (1973). "The Differentiation of Pseudo-Inverses
//!   and Nonlinear Least Squares Problems Whose Variables Separate." *SIAM
//!   J. Numer. Anal.* 10(2), 413-432.
//! - Kaufman, L. (1975). "A variable projection method for solving
//!   separable nonlinear least squares problems." *BIT* 15, 49-57.
#![warn(missing_docs)]

// Modules are private: the crate's public surface is the curated `pub use`
// list below (house rule 26). Nothing outside this crate reached
// `model::`/`solver::` by module path.
mod bvls;
mod lstsq;
mod model;
mod projected;
mod solver;
mod ties;

pub use bvls::{bvls, BoundState, BvlsSolution};
pub use model::GraphSeparableModel;
pub use projected::lm_termination;
pub use solver::{solve_varpro, solve_varpro_with_noise, Effort};
pub use ties::unsupported_tie;

use std::collections::HashSet;

use spectrafit_graph::CompiledGraph;
use spectrafit_types::{FitGraphSpec, ModelNodeSpec, ModelTypeStr};

/// The linear parameters of `node`, by name, as its kernel offers them to variable projection
/// ([`Model::varpro_columns`](spectrafit_models::Model::varpro_columns)); `None` for a kernel that
/// does not and for a node without a valid kernel.
fn linear_parameters(node: &ModelNodeSpec) -> Option<Vec<String>> {
    let kernel = spectrafit_graph::node_kernel(node).ok()?;
    let names = kernel.param_names();
    let linear = kernel.varpro_columns()?;
    linear
        .into_iter()
        .map(|i| names.get(i).map(ToString::to_string))
        .collect()
}

/// The keys `"node_id.param_name"` of all parameters of `graph` that this crate solves for linearly, those
/// that are held included.
pub fn linear_keys(graph: &FitGraphSpec) -> HashSet<String> {
    let of_node = |node: &ModelNodeSpec| {
        let id = node.id.clone();
        let names = linear_parameters(node).unwrap_or_default().into_iter();
        names.map(move |name| format!("{id}.{name}"))
    };
    graph.nodes.iter().flat_map(of_node).collect()
}

/// Returns `true` when the kernel of every node offers its linear parameters to
/// variable projection.
///
/// A height times a shape is the usual case; a polynomial background offers all its
/// coefficients. Which kernels do is their own statement
/// ([`Model::varpro_columns`](spectrafit_models::Model::varpro_columns)); a graph with any other node
/// or an operator goes to the general solvers.
pub fn is_separable(graph: &FitGraphSpec) -> bool {
    graph.operators.is_empty() && not_separable(graph).is_none()
}

/// The first node whose kernel does not offer its linear parameters to variable projection, or `None`.
pub fn not_separable(graph: &FitGraphSpec) -> Option<&ModelNodeSpec> {
    let not_offered = |node: &&ModelNodeSpec| linear_parameters(node).is_none();
    graph.nodes.iter().find(not_offered)
}

/// The id of the first node with a fixed (or absent) linear parameter while one of its
/// shape parameters is free, or `None`.
///
/// Variable projection fits `y − offset ≈ Φ(α)·c`, where the offset may not
/// depend on α. A fixed amplitude times a shape with a free parameter is such
/// an α-dependent term, so a graph with one cannot be solved by this crate:
/// explicit `solver = "varpro"` refuses it and `solver = "auto"` routes it to
/// the joint solvers. A node without shape parameters (`constant`, `linear`, `polynomial2`, whose
/// `x0` no fit may vary) is never reported: its fixed parameters are a constant offset.
pub fn fixed_amplitude_with_free_shape(graph: &FitGraphSpec) -> Option<String> {
    let tied = !graph.expr_edges.is_empty()
        || graph
            .nodes
            .iter()
            .any(|n| n.parameters.values().any(|p| p.expr.is_some()));
    let compiled = tied.then(|| CompiledGraph::compile(graph).ok()).flatten();
    let aliases = compiled
        .as_ref()
        .map(|cg| ties::aliases(&cg.tied_plan))
        .unwrap_or_default();
    let free: HashSet<&str> = compiled
        .iter()
        .flat_map(|cg| cg.free_keys.iter().map(String::as_str))
        .collect();
    let blocked = |node: &&ModelNodeSpec| {
        let Some(linear) = linear_parameters(node) else {
            return false;
        };
        let varies = |name: &String| node.parameters.get(name).is_some_and(|p| p.vary);
        let shape_is_free = node.parameters.iter().any(|(name, p)| {
            let key = format!("{}.{name}", node.id);
            let moves = match aliases.get(&key) {
                Some(root) => free.contains(root.as_str()),
                None => p.vary,
            };
            moves && !linear.contains(name)
        });
        shape_is_free && !linear.iter().all(varies)
    };
    graph.nodes.iter().find(blocked).map(|n| n.id.clone())
}

/// The id of the first node that keeps a graph with nodes of single datasets out of this crate: one that
/// contributes to every dataset with a free linear parameter, or `None`.
///
/// The datasets are projected one by one, and such a parameter would belong to all of them. Nodes for every
/// dataset may share their shape parameters and hold their linear ones fixed.
pub fn linear_across_datasets(graph: &FitGraphSpec) -> Option<String> {
    if graph.nodes.iter().all(|n| n.dataset_index.is_none()) {
        return None;
    }
    let across = |node: &&ModelNodeSpec| {
        let free = |name: &String| node.parameters.get(name).is_some_and(|p| p.vary);
        node.dataset_index.is_none() && linear_parameters(node).is_some_and(|l| l.iter().any(free))
    };
    graph.nodes.iter().find(across).map(|n| n.id.clone())
}

/// Whether any free (`vary = true`) parameter of the graph has a finite
/// `min` or `max`, whatever its role: an `amplitude`, a background
/// coefficient (`c`, `slope`, `intercept`) or a shape parameter.
///
/// Fixed parameters are not counted: their value is held, so their bounds
/// constrain nothing.
pub fn has_finite_bound(graph: &FitGraphSpec) -> bool {
    graph.nodes.iter().any(|n| {
        n.parameters
            .values()
            .any(|p| p.vary && (p.min.is_finite() || p.max.is_finite()))
    })
}

/// Whether `graph` has a node that gives no value at some of its parameters, wherever the data lie: a
/// `kinetic_species` with rates that have no sum of decays. A fit must be able to reject a step there.
pub(crate) fn can_refuse_rates(graph: &FitGraphSpec) -> bool {
    let kinetic = |node: &ModelNodeSpec| node.model_type == ModelTypeStr::KineticSpecies;
    graph.nodes.iter().any(kinetic)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use spectrafit_types::{ParameterSpec, TableSpec};
    use std::collections::HashMap;

    // ── Helpers ──────────────────────────────────────────────────────────────

    fn make_param(value: f64, vary: bool) -> ParameterSpec {
        ParameterSpec {
            value,
            min: f64::NEG_INFINITY,
            max: f64::INFINITY,
            vary,
            expr: None,
            scale: None,
        }
    }

    /// Build a minimal single-node FitGraphSpec.
    /// The table of a node of `kind`, for a kind that needs one: a peak of width 1.
    fn table_of(kind: &ModelTypeStr) -> Option<TableSpec> {
        let x: Vec<f64> = (-20..=20).map(|i| 0.4 * f64::from(i)).collect();
        (*kind == ModelTypeStr::Reference).then(|| TableSpec {
            y: x.iter().map(|x| (-0.5 * x * x).exp()).collect(),
            x,
            extrapolate: false,
        })
    }

    fn single_node_graph(model_type: ModelTypeStr) -> FitGraphSpec {
        let mut parameters = HashMap::new();
        match &model_type {
            ModelTypeStr::Gaussian => {
                parameters.insert("amplitude".into(), make_param(1.0, true));
                parameters.insert("center".into(), make_param(0.0, true));
                parameters.insert("sigma".into(), make_param(1.0, true));
            }
            ModelTypeStr::Constant => {
                parameters.insert("amplitude".into(), make_param(0.0, true));
            }
            ModelTypeStr::TrueVoigt => {
                parameters.insert("amplitude".into(), make_param(1.0, true));
                parameters.insert("center".into(), make_param(0.0, true));
                parameters.insert("sigma".into(), make_param(1.0, true));
                parameters.insert("gamma".into(), make_param(1.0, true));
            }
            _ => {
                parameters.insert("amplitude".into(), make_param(1.0, true));
            }
        }
        let table = table_of(&model_type);
        FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "n0".into(),
                model_type,
                parameters: parameters.into_iter().collect(),
                dataset_index: None,
                table,
            }],
            expr_edges: vec![],
        }
    }

    // ── has_finite_bound: every role of a free parameter counts ──────────────

    #[test]
    fn has_finite_bound_counts_every_free_parameter_and_no_fixed_one() {
        let graph = single_node_graph(ModelTypeStr::Gaussian);
        assert!(!has_finite_bound(&graph), "an unbounded graph");
        for name in ["amplitude", "center", "sigma"] {
            for (min, max) in [(0.0, f64::INFINITY), (f64::NEG_INFINITY, 1.5)] {
                let mut g = single_node_graph(ModelTypeStr::Gaussian);
                let p = g.nodes[0].parameters.get_mut(name).expect("param");
                p.min = min;
                p.max = max;
                assert!(has_finite_bound(&g), "{name} in [{min}, {max}]");
                g.nodes[0].parameters.get_mut(name).expect("param").vary = false;
                assert!(!has_finite_bound(&g), "fixed {name} in [{min}, {max}]");
            }
        }
        let mut g = single_node_graph(ModelTypeStr::Linear);
        let mut slope = make_param(0.1, true);
        slope.min = -1.0;
        g.nodes[0].parameters.insert("slope".into(), slope);
        assert!(has_finite_bound(&g), "a bounded background coefficient");
    }

    // ── is_separable returns true for a pure-Gaussian graph ──────────────────

    #[test]
    fn is_separable_true_for_gaussian() {
        let graph = single_node_graph(ModelTypeStr::Gaussian);
        assert!(
            is_separable(&graph),
            "A pure-Gaussian graph must be separable"
        );
    }

    // ── is_separable returns false for a non-separable model ────────────

    #[test]
    fn is_separable_false_for_true_voigt() {
        let graph = single_node_graph(ModelTypeStr::TrueVoigt);
        assert!(
            !is_separable(&graph),
            "true_voigt offers no linear parameter"
        );
    }

    // ── Mixed separable+non-separable graph is non-separable ────

    #[test]
    fn is_separable_false_for_mixed_graph() {
        let mut graph = single_node_graph(ModelTypeStr::Gaussian);
        // Append a true_voigt node to make it non-separable
        let mut params = HashMap::new();
        params.insert("amplitude".into(), make_param(1.0, true));
        params.insert("center".into(), make_param(0.0, true));
        params.insert("sigma".into(), make_param(1.0, true));
        params.insert("gamma".into(), make_param(1.0, true));
        graph.nodes.push(ModelNodeSpec {
            shared: Default::default(),
            id: "tv0".into(),
            model_type: ModelTypeStr::TrueVoigt,
            parameters: params.into_iter().collect(),
            dataset_index: None,
            table: None,
        });
        assert!(
            !is_separable(&graph),
            "A graph containing true_voigt must not be separable"
        );
    }

    // ── every kernel either offers linear parameters or is listed with a reason ─

    /// The kernels that offer linear parameters, and which; every other one is listed with the reason
    /// why not. A new kernel is in neither list and fails, so nobody routes it
    /// away from variable projection without noticing.
    #[test]
    fn every_kernel_is_offered_or_left_out_for_a_reason() {
        let offered: &[(&str, &[&str])] = &[
            ("gaussian", &["amplitude"]),
            ("lorentzian", &["amplitude"]),
            ("voigt", &["amplitude"]),
            ("arctan_step", &["amplitude"]),
            ("tanh_step", &["amplitude"]),
            ("erfc_step", &["amplitude"]),
            ("pseudo_voigt", &["amplitude"]),
            ("fano", &["amplitude"]),
            ("constant", &["c"]),
            ("linear", &["slope", "intercept"]),
            ("polynomial2", &["c0", "c1", "c2"]),
            ("irf_exp", &["amplitude"]),
            // Without parameters the node has one species.
            ("kinetic_species", &["amplitude_0"]),
            // Without parameters the node has the smallest series and spline.
            ("chebyshev", &["c0"]),
            ("bspline", &["c0", "c1", "c2", "c3"]),
            ("reference", &["amplitude"]),
        ];
        let non_varpro: &[&str] = &[
            // --- N-D kernels: no 1-D VarPro basis-column concept applies ----------
            "gaussian2d",
            "gaussian_nd", // parametric N-D Gaussian; multi-dimensional, like gaussian2d
            "gaussian2d_corr", // two coordinates, like gaussian2d
            "kinetic_ode", // a curve of a solver, which every step of the projection would solve anew
            "poly2d", // two coordinates; linear in every coefficient, so a joint solver takes one step
            // --- Quadratic has no amplitude as a pure linear scaler ---------------
            "quadratic",
            // --- Non-separable asymmetric/complex lineshapes ----------------------
            "double_exponential", // two amplitudes, not one linear coefficient
            "true_voigt",         // Faddeeva convolution — not A × f(σ,γ,x)
            "skewed_gaussian",    // error-function modulated; asymmetric shape
            "exp_gaussian",       // exponentially-modified Gaussian; EMG tail integral
            "doniach_sunjic",     // XPS asymmetric; power-law tail, not separable
            "log_normal",         // domain-restricted (x>0); shape not amplitude-linear
            "pearson7",           // exponent `m` couples with amplitude
            "split_gaussian",     // two sigmas; shape not uniform across center
            "moffat",             // beta exponent couples with amplitude
            "students_t",         // nu exponent couples with amplitude
            "split_pearson7",     // split variant; two exponents, two sigmas
            "breit_wigner",       // complex resonance; not separable
            "asym_ir",            // logistic sigmoid modulation; not amplitude-linear
            "harmonic_ir",        // driven oscillator; amplitude couples with damping
            "tauc",               // power-law edge; exponent makes it non-separable
            "cauchy_dispersion",  // multi-coefficient refractive-index; not one amplitude
            "kww",                // stretched-exponential; beta exponent non-separable
            "rational_cubic", // 4 independent linear numerator coeffs (a0..a3), no single amplitude
            "exp_over_linear", // lin_const/lin_slope both reshape the curve, not just scale it
            // --- Separable, but not offered to VarPro ------------------------------
            // These have `amplitude` as a single linear scaler × shape(α), so
            // they could be offered. They are not, since that would change which
            // solver `auto` picks for them.
            "saturating_exponential", // BoxBOD: amplitude·(1−exp(−rate·x))
            "power_saturation",       // Misra1b: amplitude·(1−(1+rate·x/2)^−2)
            "power_law_offset",       // Bennett5: amplitude·(offset+x)^(−1/shape)
            "mgh09_rational",         // MGH09: amplitude·rational(x;α)
            "generalised_logistic",   // Rat43: amplitude/(1+exp(shift-rate·x))^(1/shape)
            "pci_approx",             // amplitude·shape
            "exp_conv_exp",           // amplitude·shape
            "exp_gaussian_left",      // amplitude·shape
            "exp_conv_exp_step",      // amplitude·shape
            "exp_gaussian_step",      // amplitude·shape
            "hill",                   // amplitude·shape
            "logarithmic",            // amplitude·shape
            "sinusoid",               // amplitude·shape
        ];

        for variant in ModelTypeStr::ALL {
            let wire = variant.as_str();
            let got = linear_parameters(&single_node_graph(variant.clone()).nodes[0]);
            let expected = offered.iter().find(|(kind, _)| *kind == wire);
            assert_eq!(
                expected.is_none(),
                non_varpro.contains(&wire),
                "{wire} belongs in exactly one of the two lists"
            );
            let expected = expected.map(|(_, names)| names.iter().map(ToString::to_string));
            assert_eq!(got, expected.map(Iterator::collect), "{wire}");
        }
    }

    /// The curve is the sum of the linear parameters times their columns, without a further
    /// term: what the projection assumes of every kernel that offers columns.
    #[test]
    fn an_offered_kernel_is_the_sum_of_its_columns() {
        for variant in ModelTypeStr::ALL {
            let node = &single_node_graph(variant.clone()).nodes[0];
            let kernel = spectrafit_graph::node_kernel(node).expect("a kernel");
            let Some(linear) = kernel.varpro_columns() else {
                continue;
            };
            // Any values with positive widths; the linear ones differ from each other.
            let n = kernel.param_names().len();
            let params: Vec<f64> = (0..n).map(|i| 0.7 + 0.31 * i as f64).collect();
            for x in [-3.0, -0.4, 0.0, 1.1, 2.6] {
                let unit = |one: usize| {
                    let mut p = params.clone();
                    for &i in &linear {
                        p[i] = f64::from(i == one);
                    }
                    kernel.eval(&[x], &p)
                };
                let sum: f64 = linear.iter().map(|&i| params[i] * unit(i)).sum();
                let curve = kernel.eval(&[x], &params);
                assert!(
                    (sum - curve).abs() <= 1e-14 * curve.abs().max(1.0),
                    "{variant:?}"
                );
                // The derivative over a linear parameter is its column, to the last bit.
                let slopes = kernel.jacobian(&[x], &params);
                for &i in &linear {
                    assert_eq!(slopes[i], unit(i), "{variant:?}, parameter {i} at {x}");
                }
            }
            let reach = kernel.linear_reach(&params, &[-3.0, 2.6]);
            assert!(linear.iter().all(|&i| reach[i].is_some()), "{variant:?}");
        }
    }
}
