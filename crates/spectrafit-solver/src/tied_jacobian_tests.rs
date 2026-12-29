//! The Jacobian of a graph with ties is exact: every free column holds the
//! kernels' own derivatives and the chain-rule terms of every tie it feeds.
//!
//! The reference is written out by hand. Each case states the slots its free
//! parameters reach and the derivative of each slot over each free parameter;
//! the Gaussian's partial derivatives are evaluated here in closed form. At a
//! position of 7100 the reference loses nothing: `x - c` is an exact
//! subtraction there.

use std::collections::HashMap;

use faer::Mat;
use levenberg_marquardt::LeastSquaresProblem;
use spectrafit_graph::CompiledGraph;
use spectrafit_levenberg_marquardt::TrustRegionProblem;
use spectrafit_types::{
    ExprEdge, FitGraphSpec, JacobianMode, ModelNodeSpec, ModelTypeStr, ParameterSpec,
};

use crate::jacobian_mode_tests::{faer_rowmajor, flat_params, nalgebra_rowmajor, problem};
use crate::lm_problem::LmProblem;

/// Largest relative error of a column, `‖got − ref‖∞ / ‖ref‖∞`.
const COLUMN_RTOL: f64 = 1e-9;

/// Centre and width of the peaks: far from 0 and at 0.
const PLACES: [(f64, f64); 4] = [(7100.0, 1.0), (7100.0, 0.01), (0.0, 1.0), (0.0, 0.01)];

/// Points per dataset.
const N: usize = 61;

/// `slot = expression`, and its derivatives as `(free key, value)`.
struct Tie {
    target: &'static str,
    expression: String,
    derivatives: Vec<(&'static str, f64)>,
}

fn tie(target: &'static str, expression: &str, derivatives: &[(&'static str, f64)]) -> Tie {
    Tie {
        target,
        expression: expression.into(),
        derivatives: derivatives.to_vec(),
    }
}

/// Gaussians `(id, dataset, amplitude, centre, width)` and the ties between
/// them. The derivatives of a tie are with respect to *free* parameters, so a
/// chained tie states the product along its chain.
struct Case {
    name: &'static str,
    peaks: Vec<(&'static str, Option<usize>, f64, f64, f64)>,
    ties: Vec<Tie>,
    n_datasets: usize,
}

/// One case per kind of tie, for peaks of width `w` around `c`.
fn cases(c: f64, w: f64) -> Vec<Case> {
    let a = ("a", None, 3.0, c - 1.5 * w, w);
    let b = ("b", None, 1.7, c + 1.5 * w, 1.2 * w);
    let d = ("d", None, 0.9, c + 4.0 * w, 0.8 * w);
    let offset = 3.0 * w;
    let case = |name, peaks: &[_], ties| Case {
        name,
        peaks: peaks.to_vec(),
        ties,
        n_datasets: 1,
    };
    vec![
        case(
            "identity",
            &[a, b],
            vec![tie("b.sigma", "a.sigma", &[("a.sigma", 1.0)])],
        ),
        case(
            "offset",
            &[a, b],
            vec![tie(
                "b.center",
                &format!("a.center + {offset:?}"),
                &[("a.center", 1.0)],
            )],
        ),
        case(
            "ratio of two free parameters",
            &[a, b],
            vec![tie(
                "b.amplitude",
                "a.amplitude * a.sigma / b.sigma",
                &[
                    ("a.amplitude", a.4 / b.4),
                    ("a.sigma", a.2 / b.4),
                    ("b.sigma", -a.2 * a.4 / (b.4 * b.4)),
                ],
            )],
        ),
        case(
            "fixed ratio",
            &[a, b],
            vec![tie(
                "b.amplitude",
                "0.5 * a.amplitude",
                &[("a.amplitude", 0.5)],
            )],
        ),
        case(
            "chain",
            &[a, b, d],
            vec![
                tie("d.sigma", "1.5 * b.sigma", &[("a.sigma", 3.0)]),
                tie("b.sigma", "2 * a.sigma", &[("a.sigma", 2.0)]),
            ],
        ),
        case(
            "one tie fed by two centres, one source feeding two ties",
            &[a, b, d],
            vec![
                tie(
                    "d.center",
                    "(a.center + b.center) / 2",
                    &[("a.center", 0.5), ("b.center", 0.5)],
                ),
                tie("b.sigma", "a.sigma", &[("a.sigma", 1.0)]),
                tie("d.sigma", "0.7 * a.sigma", &[("a.sigma", 0.7)]),
            ],
        ),
        Case {
            name: "across datasets",
            peaks: vec![("a", Some(0), a.2, a.3, a.4), ("b", Some(1), b.2, b.3, b.4)],
            ties: vec![tie(
                "b.center",
                &format!("a.center + {offset:?}"),
                &[("a.center", 1.0)],
            )],
            n_datasets: 2,
        },
        Case {
            // What `GlobalFitGraph` with `shared_local_params = ["sigma"]` builds.
            name: "shared local width over three datasets and a global peak",
            peaks: vec![
                ("g", None, 0.4, c + 2.0 * w, 2.0 * w),
                ("p_s0", Some(0), a.2, a.3, a.4),
                ("p_s1", Some(1), b.2, b.3, b.4),
                ("p_s2", Some(2), d.2, c, d.4),
            ],
            ties: vec![
                tie("p_s1.sigma", "p_s0.sigma", &[("p_s0.sigma", 1.0)]),
                tie("p_s2.sigma", "p_s0.sigma", &[("p_s0.sigma", 1.0)]),
            ],
            n_datasets: 3,
        },
    ]
}

fn spec(value: f64) -> ParameterSpec {
    ParameterSpec {
        value,
        min: f64::NEG_INFINITY,
        max: f64::INFINITY,
        vary: true,
        expr: None,
        scale: None,
    }
}

fn graph_of(case: &Case) -> FitGraphSpec {
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes: case
            .peaks
            .iter()
            .map(|&(id, dataset_index, a, c, s)| ModelNodeSpec {
                shared: Default::default(),
                id: id.into(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index,
                parameters: [("amplitude", a), ("center", c), ("sigma", s)]
                    .into_iter()
                    .map(|(k, v)| (k.to_string(), spec(v)))
                    .collect(),
                table: None,
            })
            .collect(),
        expr_edges: case
            .ties
            .iter()
            .map(|t| {
                let (node, param) = t.target.split_once('.').expect("node.param");
                ExprEdge {
                    target_node: node.into(),
                    target_param: param.into(),
                    expression: t.expression.clone(),
                }
            })
            .collect(),
    }
}

/// `∂(a·exp(−(x−c)²/2s²))/∂(amplitude, center, sigma)`.
fn gaussian_partials(x: f64, a: f64, c: f64, s: f64) -> [(&'static str, f64); 3] {
    let z = (x - c) / s;
    let e = (-0.5 * z * z).exp();
    [
        ("amplitude", e),
        ("center", a * e * z / s),
        ("sigma", a * e * z * z / s),
    ]
}

/// The weighted Jacobian over the scaled free parameters from the closed
/// forms, at the values `flat` (ties included), row-major.
fn reference(
    case: &Case,
    cg: &CompiledGraph,
    flat: &HashMap<String, f64>,
    scales: &[f64],
    (x, sigma): (&[f64], &[f64]),
) -> Vec<f64> {
    let nf = cg.free_keys.len();
    let column = |key: &str| cg.free_keys.iter().position(|k| k == key);
    let mut out = vec![0.0; x.len() * nf];
    for (i, &xi) in x.iter().enumerate() {
        for &(id, dataset, ..) in &case.peaks {
            if dataset.is_some_and(|d| d != i / N) {
                continue;
            }
            let at = |p: &str| flat[&format!("{id}.{p}")];
            for (p, partial) in gaussian_partials(xi, at("amplitude"), at("center"), at("sigma")) {
                let slot = format!("{id}.{p}");
                let tied = case.ties.iter().find(|t| t.target == slot);
                let reached: Vec<(&str, f64)> = match tied {
                    Some(t) => t.derivatives.clone(),
                    None => vec![(slot.as_str(), 1.0)],
                };
                for (key, d) in reached {
                    let j = column(key).expect("a free parameter");
                    out[i * nf + j] += partial * d * scales[j] / sigma[i];
                }
            }
        }
    }
    out
}

/// Everything one case needs at one place: grid, weights, scales.
struct Setup {
    graph: FitGraphSpec,
    cg: CompiledGraph,
    flat: HashMap<String, f64>,
    x: Vec<f64>,
    y: Vec<f64>,
    sigma: Vec<f64>,
    scales: Vec<f64>,
}

fn setup(case: &Case, c: f64, w: f64) -> Setup {
    let graph = graph_of(case);
    let mut cg = CompiledGraph::compile(&graph).expect("compiles");
    if case.n_datasets > 1 {
        cg.dataset_offsets = (0..=case.n_datasets).map(|d| d * N).collect();
    }
    let mut flat = flat_params(&graph);
    cg.tied_plan.apply(&mut flat).expect("ties evaluate");
    let n = N * case.n_datasets;
    let x = (0..n)
        .map(|i| c + w * (-6.0 + 12.0 * (i % N) as f64 / (N - 1) as f64))
        .collect();
    let y = (0..n).map(|i| 0.05 * (i as f64).sin()).collect();
    // Every point has its own weight, and the datasets differ by a factor.
    let sigma = (0..n)
        .map(|i| (0.5 + 0.01 * (i % N) as f64) * 3.0_f64.powi((i / N) as i32))
        .collect();
    // Scales are powers of two, so that `value / s * s` is the value.
    let scales = (0..cg.free_keys.len())
        .map(|j| [1.0, 4.0, 0.5][j % 3])
        .collect();
    Setup {
        graph,
        cg,
        flat,
        x,
        y,
        sigma,
        scales,
    }
}

impl Setup {
    /// The problem a fit would solve, its ties applied.
    fn problem(&self, mode: JacobianMode) -> LmProblem<'_> {
        let nf = self.cg.free_keys.len();
        let mut p = problem(
            &self.cg,
            &self.flat,
            (
                vec![(f64::NEG_INFINITY, f64::INFINITY); nf],
                self.scales.clone(),
            ),
            (self.x.clone(), self.y.clone(), self.sigma.clone()),
            mode,
        );
        let start: Vec<f64> = p.params.iter().copied().collect();
        p.set_free_and_tied(&start);
        p
    }

    /// The Jacobian the faer drivers and the one `lm-legacy` see.
    fn both_front_ends(&self, mode: JacobianMode) -> [(&'static str, Vec<f64>); 2] {
        let mut p = self.problem(mode);
        let mut jac = Mat::<f64>::zeros(self.y.len(), self.cg.free_keys.len());
        p.jacobian_into(jac.as_mut()).expect("jacobian_into");
        let legacy = LeastSquaresProblem::jacobian(&p).expect("legacy jacobian");
        [
            ("faer", faer_rowmajor(&jac)),
            ("lm-legacy", nalgebra_rowmajor(&legacy)),
        ]
    }
}

/// `‖got − want‖∞ / ‖want‖∞` of column `j` of two row-major matrices with
/// `nf` columns; NaN when an entry is NaN.
fn column_error(got: &[f64], want: &[f64], nf: usize, j: usize) -> f64 {
    let column = |m: &[f64]| m.iter().skip(j).step_by(nf).copied().collect::<Vec<_>>();
    let (g, w) = (column(got), column(want));
    let norm = w.iter().fold(0.0_f64, |n, v| n.max(v.abs()));
    assert!(norm > 0.0, "reference column {j} is zero");
    g.iter().zip(&w).fold(0.0_f64, |m, (a, b)| {
        let e = (a - b).abs() / norm;
        if e.is_nan() || m.is_nan() {
            f64::NAN
        } else {
            m.max(e)
        }
    })
}

/// Every kind of tie, at 7100 and at 0, with widths 1 and 0.01, scales and
/// weights: both front ends return the closed-form Jacobian.
#[test]
fn tied_jacobian_matches_the_closed_form() {
    let mut failures = Vec::new();
    for (c, w) in PLACES {
        for case in cases(c, w) {
            let s = setup(&case, c, w);
            let nf = s.cg.free_keys.len();
            let want = reference(&case, &s.cg, &s.flat, &s.scales, (&s.x, &s.sigma));
            for (front_end, got) in s.both_front_ends(JacobianMode::Analytic) {
                for (j, key) in s.cg.free_keys.iter().enumerate() {
                    let e = column_error(&got, &want, nf, j);
                    if e.is_nan() || e > COLUMN_RTOL {
                        failures.push(format!(
                            "{} at {c}, width {w}, {front_end}, {key}: {e:.1e}",
                            case.name
                        ));
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} columns above {COLUMN_RTOL:e}:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// `jacobian = "finite_difference"` on a tied graph takes its steps from the widths. A
/// tied position at 7100 is rounded after the step, which costs `√(ε·7100/width)`,
/// 1e-5 at a width of 0.01; every other column is good to about 1e-7.
#[test]
fn forced_finite_difference_follows_the_widths_through_ties() {
    for (c, w) in PLACES {
        for case in cases(c, w) {
            let s = setup(&case, c, w);
            let nf = s.cg.free_keys.len();
            let want = reference(&case, &s.cg, &s.flat, &s.scales, (&s.x, &s.sigma));
            let tolerance = if c == 0.0 {
                2e-7
            } else {
                4e-8 * (c / w).sqrt()
            };
            for (front_end, got) in s.both_front_ends(JacobianMode::FiniteDifference) {
                for (j, key) in s.cg.free_keys.iter().enumerate() {
                    let e = column_error(&got, &want, nf, j);
                    assert!(
                        e < tolerance,
                        "{} at {c}, width {w}, {front_end}, {key}: {e:.2e}",
                        case.name
                    );
                }
            }
        }
    }
}

/// The tied columns of a graph whose ties are removed are those of the untied
/// graph: without a tie both paths are the same executor call.
#[test]
fn a_graph_without_ties_keeps_the_executor_jacobian() {
    let (c, w) = (7100.0, 0.01);
    for mut case in cases(c, w) {
        case.ties.clear();
        let s = setup(&case, c, w);
        assert!(s.graph.expr_edges.is_empty());
        let mut want = Vec::new();
        let p = s.problem(JacobianMode::Analytic);
        spectrafit_graph::jacobian_compiled_indexed_weighted_into(
            &s.cg,
            &p.node_param_bufs,
            &s.x,
            &s.sigma,
            &mut want,
        )
        .expect("executor");
        let nf = s.cg.free_keys.len();
        for row in want.chunks_exact_mut(nf) {
            for (v, scale) in row.iter_mut().zip(&s.scales) {
                *v *= scale;
            }
        }
        for (front_end, got) in s.both_front_ends(JacobianMode::Analytic) {
            assert_eq!(got, want, "{}: {front_end}", case.name);
        }
    }
}

/// Peaks `a` and `b` and a free constant `k.c` that the width of `b` is tied
/// to by `expression`, starting at `c0`.
fn divisor_setup(expression: &str, c0: f64) -> Setup {
    let case = Case {
        name: "divisor",
        peaks: vec![("a", None, 2.0, -1.5, 0.8), ("b", None, 2.0, 1.5, 0.8)],
        ties: vec![],
        n_datasets: 1,
    };
    let mut s = setup(&case, 0.0, 1.0);
    s.graph.nodes.push(ModelNodeSpec {
        shared: Default::default(),
        id: "k".into(),
        model_type: ModelTypeStr::Constant,
        dataset_index: None,
        parameters: [("c".to_string(), spec(c0))].into_iter().collect(),
        table: None,
    });
    s.graph.expr_edges.push(ExprEdge {
        target_node: "b".into(),
        target_param: "sigma".into(),
        expression: expression.into(),
    });
    s.cg = CompiledGraph::compile(&s.graph).expect("compiles");
    s.flat = flat_params(&s.graph);
    s.scales = vec![1.0; s.cg.free_keys.len()];
    s
}

/// A tie that fails on one side of the point keeps its exact derivative: here
/// `b.sigma = a.sigma · (c − q)/(c − q)` with `q` one forward step above `c`.
#[test]
fn a_tie_that_fails_on_one_side_keeps_its_derivative() {
    let h = f64::EPSILON.sqrt();
    let s = divisor_setup(&format!("a.sigma * (k.c - {h:?}) / (k.c - {h:?})"), 0.0);
    let mut flat = s.flat.clone();
    flat.insert("b.sigma".into(), flat["a.sigma"]);
    let case = Case {
        name: "one side",
        peaks: vec![("a", None, 0.0, 0.0, 0.0), ("b", None, 0.0, 0.0, 0.0)],
        ties: vec![tie("b.sigma", "", &[("a.sigma", 1.0)])],
        n_datasets: 1,
    };
    let want = reference(&case, &s.cg, &flat, &s.scales, (&s.x, &s.sigma));
    let nf = s.cg.free_keys.len();
    for (front_end, got) in s.both_front_ends(JacobianMode::Analytic) {
        for (j, key) in s.cg.free_keys.iter().enumerate() {
            if key != "k.c" {
                let e = column_error(&got, &want, nf, j);
                assert!(e <= COLUMN_RTOL, "{front_end} {key}: {e:.1e}");
            }
        }
    }
}

/// A tie whose derivative overflows at the accepted point, that cannot be
/// evaluated there, or that can be evaluated on neither side of it, stops
/// either driver with the tie on record.
#[test]
fn a_tie_without_a_finite_derivative_stops_the_drivers() {
    let overflow = ("a.sigma + k.c / 1e-310", 0.0, "not finite");
    let unevaluable = ("a.sigma / k.c", 0.0, "division by zero");
    let h = f64::EPSILON.sqrt();
    let alone = format!("a.sigma / ((k.c - {h:?}) * (k.c + {h:?}))");
    let isolated = (alone.as_str(), 0.0, "division by zero");
    for (expression, c0, cause) in [overflow, unevaluable, isolated] {
        let s = divisor_setup(expression, c0);
        let mut p = s.problem(JacobianMode::Analytic);
        let mut jac = Mat::<f64>::zeros(s.y.len(), s.cg.free_keys.len());
        let err = p.jacobian_into(jac.as_mut()).expect_err("no derivative");
        assert!(err.to_string().contains("'b.sigma'"), "{err}");
        let record = p.take_stop_tie_failure().expect("recorded");
        assert_eq!(record.target, "b.sigma");
        assert!(record.cause.contains(cause), "{record}");
        assert!(LeastSquaresProblem::jacobian(&p).is_none());
        assert_eq!(p.take_stop_tie_failure(), Some(record));
    }
}
