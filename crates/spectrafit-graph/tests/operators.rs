//! Graphs with operators: a convolution and the active backgrounds, against closed forms and
//! plain sums written out here.

#[path = "common/operator_graphs.rs"]
mod operator_graphs;

use std::f64::consts::PI;

use operator_graphs::{
    at, graph, graphs_with_operators, node, operator, parameter, peak, points, values,
};
use serde_json::{json, Value};
use spectrafit_graph::{
    coordinates_read, evaluate, evaluate_compiled, evaluate_components, jacobian,
    jacobian_compiled, operator_runs, resolve_operators, to_canonical_json, validate, values_kept,
    CompiledGraph,
};
use spectrafit_types::{CoreError, FitGraphSpec};

fn gaussian(x: f64, sigma: f64) -> f64 {
    (-0.5 * (x / sigma).powi(2)).exp()
}

fn assert_close(got: &[f64], expected: &[f64], allowed: f64) {
    assert_eq!(got.len(), expected.len());
    for (i, (g, e)) in got.iter().zip(expected).enumerate() {
        assert!((g - e).abs() <= allowed, "point {i}: {g:e} and not {e:e}");
    }
}

fn message(graph: &FitGraphSpec) -> (String, String) {
    let error = CompiledGraph::compile(graph).err().unwrap();
    (error.kind().to_owned(), error.to_string())
}

/// `Σ_j w_j·f(x − j·step)` with `w` the values of `k` over their sum.
fn summed(
    x: &[f64],
    step: f64,
    half: i32,
    k: impl Fn(f64) -> f64,
    f: impl Fn(f64) -> f64,
) -> Vec<f64> {
    let weights: Vec<f64> = (-half..=half).map(|j| k(f64::from(j) * step)).collect();
    let total: f64 = weights.iter().sum();
    let at = |x: f64| {
        let terms = (-half..=half).zip(&weights);
        let sum: f64 = terms.map(|(j, w)| w * f(x - f64::from(j) * step)).sum();
        sum / total
    };
    x.iter().map(|&x| at(x)).collect()
}

/// The convolution of a Gaussian and a Lorentzian by the trapezoidal rule on a fine grid.
fn voigt_by_quadrature(x: f64, sigma: f64, gamma: f64) -> f64 {
    let h = sigma / 40.0;
    let terms = (-400..=400).map(|i| f64::from(i) * h);
    let area = h / (sigma * (2.0 * PI).sqrt());
    terms
        .map(|t| area * gaussian(t, sigma) * gamma / PI / ((x - t).powi(2) + gamma * gamma))
        .sum()
}

/// Every kernel on a short and on a long window against the sum written out, by the path its
/// length asks for; ten evaluations at one width transform the kernel once.
#[test]
fn convolve_kernels() {
    let step = 0.05;
    let x = points(-6.0, step, 241);
    let table: Vec<f64> = (0..5).map(|i| f64::from(i * i + 1)).collect();
    let long: Vec<f64> = (0..101).map(|i| f64::from(i % 7 + 1)).collect();
    let line = |half: i32| json!(f64::from(half) * step);
    type Curve = Box<dyn Fn(f64) -> f64>;
    type Case = (&'static str, Value, Vec<(&'static str, f64)>, i32, Curve);
    let cases: Vec<Case> = vec![
        (
            "gaussian",
            line(31),
            vec![("sigma", 0.3)],
            31,
            Box::new(|t| gaussian(t, 0.3)),
        ),
        (
            "gaussian",
            line(32),
            vec![("sigma", 0.3)],
            32,
            Box::new(|t| gaussian(t, 0.3)),
        ),
        (
            "lorentzian",
            line(20),
            vec![("gamma", 0.2)],
            20,
            Box::new(|t| 1.0 / (1.0 + (t / 0.2).powi(2))),
        ),
        (
            "lorentzian",
            line(150),
            vec![("gamma", 0.2)],
            150,
            Box::new(|t| 1.0 / (1.0 + (t / 0.2).powi(2))),
        ),
        (
            "voigt",
            line(25),
            vec![("sigma", 0.2), ("gamma", 0.15)],
            25,
            Box::new(|t| voigt_by_quadrature(t, 0.2, 0.15)),
        ),
        (
            "voigt",
            line(120),
            vec![("sigma", 0.2), ("gamma", 0.15)],
            120,
            Box::new(|t| voigt_by_quadrature(t, 0.2, 0.15)),
        ),
        (
            "tabulated",
            json!(table),
            vec![],
            2,
            Box::new(move |t| table[((t / step).round() + 2.0) as usize]),
        ),
        (
            "tabulated",
            json!(long.clone()),
            vec![],
            50,
            Box::new(move |t| long[((t / step).round() + 50.0) as usize]),
        ),
    ];
    for (kernel, reach, parameters, half, k) in cases {
        let options = if kernel == "tabulated" {
            json!({"kernel": kernel, "table": reach, "table_step": step})
        } else {
            json!({"kernel": kernel, "window": reach})
        };
        let broaden = operator("res", "broaden", &["line", "bg"], options, &parameters);
        let nodes = vec![
            peak("line", "lorentzian", 2.0, 0.4, 0.5),
            node("bg", "linear", &[("slope", 0.1), ("intercept", 0.7)]),
        ];
        let graph = graph(nodes, vec![broaden]);
        let resolved = resolve_operators(&graph, &[&x]).expect("equal steps");
        let run = &operator_runs(&resolved)[0];
        let n_kernel = 2 * half as usize + 1;
        assert_eq!(run.kernel_points, n_kernel, "{kernel}");
        let path = if n_kernel <= 64 { "direct" } else { "fft" };
        assert_eq!(run.path, path, "{kernel}");

        let f = |x: f64| 2.0 / (1.0 + ((x - 0.4) / 0.5).powi(2)) + 0.1 * x + 0.7;
        let expected = summed(&x, step, half, k, f);
        let compiled = CompiledGraph::compile(&resolved).expect("compiles");
        for _ in 0..10 {
            let got = evaluate_compiled(&compiled, &values(&graph), &x).expect("evaluates");
            // The quadrature of the Voigt profile is the coarsest of the references.
            assert_close(&got, &expected, 1e-12);
        }
        assert_eq!(
            compiled.kernel_spectra(),
            usize::from(path == "fft"),
            "{kernel}"
        );
        assert_eq!(compiled.operator_passes(), Some(10));
    }
}

/// Another width is another kernel, and the first width again too.
#[test]
fn convolve_kernels_are_transformed_once_per_width() {
    let x = points(0.0, 0.1, 300);
    let graph = graph(
        vec![peak("line", "gaussian", 1.0, 15.0, 1.0)],
        vec![operator(
            "res",
            "broaden",
            &["line"],
            json!({"kernel": "gaussian", "window": 8.0}),
            &[("sigma", 0.5)],
        )],
    );
    let resolved = resolve_operators(&graph, &[&x]).unwrap();
    let compiled = CompiledGraph::compile(&resolved).unwrap();
    let mut at = values(&graph);
    for (sigma, spectra) in [(0.5, 1), (0.5, 1), (0.6, 2), (0.6, 2), (0.5, 3)] {
        at.insert("res.sigma".into(), sigma);
        evaluate_compiled(&compiled, &at, &x).unwrap();
        at.insert("line.center".into(), 15.0 + sigma);
        jacobian_compiled(&compiled, &at, &x).unwrap();
        assert_eq!(compiled.kernel_spectra(), spectra);
    }
}

/// Gaussian with Gaussian is a Gaussian of variance `σ² + s²` and the same area.
#[test]
fn a_broadened_gaussian_has_the_closed_form() {
    let x = points(-5.0, 0.01, 1001);
    let options = json!({"kernel": "gaussian"});
    let graph = graph(
        vec![peak("line", "gaussian", 1.0, 0.0, 0.5)],
        vec![operator(
            "res",
            "broaden",
            &["line"],
            options,
            &[("sigma", 0.5)],
        )],
    );
    let got = evaluate(&graph, &values(&graph), &x).unwrap();
    let wide = 0.5_f64.sqrt();
    let expected: Vec<f64> = x.iter().map(|&x| 0.5 / wide * gaussian(x, wide)).collect();
    assert_close(&got, &expected, 1e-10);
}

/// A decay that starts on a point of the grid, or beside it by rounding: a convolution counts this point by
/// half, the mean of both sides, so its error goes with the square of the step. With the full height it would be
/// 0.1 here. The decay itself keeps its full height, also beside an operator.
#[test]
fn a_convolution_takes_the_mean_of_both_sides_at_an_onset() {
    let decay = |id: &str, center: f64, sigma: f64| {
        let all = [
            ("amplitude", 1.0),
            ("center", center),
            ("sigma", sigma),
            ("tau", 2.0),
        ];
        node(id, "irf_exp", &all)
    };
    let scheme = |center: f64| {
        let all = [
            ("amplitude_0", 1.0),
            ("k_0", 0.5),
            ("population_0", 1.0),
            ("center", center),
            ("sigma", 0.0),
        ];
        node("s", "kinetic_species", &all)
    };
    let broaden = || {
        let kernel = json!({"kernel": "gaussian"});
        operator("r", "broaden", &["s"], kernel, &[("sigma", 0.2)])
    };
    for (step, allowed) in [(0.1, 6e-3), (0.05, 1.5e-3)] {
        for center in [0.0, 0.3, 0.7] {
            for start in [-2.0, -1.7] {
                let x = points(start, step, 100);
                let on = |graph: FitGraphSpec| {
                    let graph = resolve_operators(&graph, &[&x]).expect("a grid");
                    evaluate(&graph, &values(&graph), &x).expect("evaluates")
                };
                let exact = on(graph(vec![decay("s", center, 0.2)], vec![]));
                for bare in [decay("s", center, 0.0), scheme(center)] {
                    let got = on(graph(vec![bare], vec![broaden()]));
                    assert_close(&got, &exact, allowed);
                }
                let both = vec![decay("s", center, 0.0), decay("t", center, 0.0)];
                let both = on(graph(both, vec![broaden()]));
                let broad = on(graph(vec![decay("s", center, 0.0)], vec![broaden()]));
                let bare: Vec<f64> = both.iter().zip(&broad).map(|(b, s)| b - s).collect();
                let largest = bare.iter().fold(0.0, |m: f64, v| m.max(*v));
                assert!((largest - 1.0).abs() < 1e-14, "{largest}");
            }
        }
    }
}

/// The columns of a broadened decay count the point at its onset by half, as its values do. The curve is linear in the
/// height, so that column is the curve over the height; by the lifetime it is that of the closed form.
#[test]
fn the_columns_of_a_convolution_take_the_mean_at_an_onset_too() {
    let x = points(-2.0, 0.1, 100);
    let decay = |sigma: f64| {
        let all = [
            ("amplitude", 2.5),
            ("center", 0.3),
            ("sigma", sigma),
            ("tau", 2.0),
        ];
        node("s", "irf_exp", &all)
    };
    let kernel = json!({"kernel": "gaussian"});
    let broaden = operator("r", "broaden", &["s"], kernel, &[("sigma", 0.2)]);
    let columns = |graph: FitGraphSpec| {
        let graph = resolve_operators(&graph, &[&x]).expect("a grid");
        let at = values(&graph);
        let matrix = jacobian(&graph, &at, &x).expect("a Jacobian");
        let free = CompiledGraph::compile(&graph)
            .expect("compiles")
            .free_keys
            .clone();
        let column = |name: &str| -> Vec<f64> {
            let j = free.iter().position(|n| n == name).expect("a column");
            matrix.column(j).iter().copied().collect()
        };
        let curve = evaluate(&graph, &at, &x).expect("evaluates");
        (column("s.amplitude"), column("s.tau"), curve)
    };
    let (by_height, by_lifetime, curve) = columns(graph(vec![decay(0.0)], vec![broaden]));
    let (exact_height, exact_lifetime, _) = columns(graph(vec![decay(0.2)], vec![]));
    let over_height: Vec<f64> = curve.iter().map(|y| y / 2.5).collect();
    assert_close(&by_height, &over_height, 1e-14);
    assert_close(&by_height, &exact_height, 6e-3);
    assert_close(&by_lifetime, &exact_lifetime, 6e-3);
}

/// Every column against central differences with the step `ε^(1/3)·max(|θ|, 1)`, to 1e-5 of the
/// largest entry of the column.
#[test]
fn operator_derivatives_match_central_differences() {
    let x = points(0.0, 0.05, 161);
    for (name, graph) in graphs_with_operators() {
        let resolved = resolve_operators(&graph, &[&x]).unwrap();
        let at = at(&graph);
        let matrix = jacobian(&resolved, &at, &x).unwrap();
        let compiled = CompiledGraph::compile(&resolved).unwrap();
        for (column, key) in compiled.free_keys.iter().enumerate() {
            let key = match key.as_str() {
                "b.sigma" | "res.gamma" if name == "shared" => "width",
                key => key,
            };
            let h = f64::EPSILON.cbrt() * at[key].abs().max(1.0);
            let shifted = |by: f64| {
                let mut at = at.clone();
                *at.get_mut(key).unwrap() += by;
                evaluate(&resolved, &at, &x).unwrap()
            };
            let (above, below) = (shifted(h), shifted(-h));
            let differences: Vec<f64> = above
                .iter()
                .zip(&below)
                .map(|(a, b)| (a - b) / (2.0 * h))
                .collect();
            let largest = differences.iter().fold(0.0_f64, |m, d| m.max(d.abs()));
            assert!(largest > 1e-3, "{name}: {key} does nothing");
            let got: Vec<f64> = matrix.column(column).iter().copied().collect();
            assert_close(&got, &differences, 1e-5 * largest);
        }
    }
}

/// A mask, a part of the data or a single point changes no value, and neither does the order.
#[test]
fn a_point_has_its_value_with_and_without_the_others() {
    let x = points(0.0, 0.05, 161);
    for (name, graph) in graphs_with_operators() {
        let resolved = resolve_operators(&graph, &[&x]).unwrap();
        let compiled = CompiledGraph::compile(&resolved).unwrap();
        // Compiled graphs know places, not shared parameters.
        let mut at = at(&graph);
        if name == "shared" {
            at.insert("b.sigma".into(), 0.3);
            at.insert("res.gamma".into(), 0.3);
        }
        if name == "tied" {
            at.insert("a.sigma".into(), 0.7);
        }
        let all = evaluate_compiled(&compiled, &at, &x).unwrap();
        let kept: Vec<usize> = (0..161)
            .filter(|i| i % 7 != 3 && *i != 0 && *i < 140)
            .collect();
        let some: Vec<f64> = kept.iter().map(|&i| x[i]).collect();
        let got = evaluate_compiled(&compiled, &at, &some).err();
        assert!(got.is_none(), "{name}: {got:?}");
        let got = evaluate_compiled(&compiled, &at, &some).unwrap();
        let expected: Vec<f64> = kept.iter().map(|&i| all[i]).collect();
        assert_close(&got, &expected, 1e-14);
        for i in [0, 80, 160] {
            let alone = evaluate_compiled(&compiled, &at, &x[i..=i]).unwrap();
            assert_close(&alone, &all[i..=i], 1e-14);
        }
        let falling: Vec<f64> = x.iter().rev().copied().collect();
        let mut got = evaluate(&graph, &at, &falling).unwrap();
        got.reverse();
        assert_close(&got, &all, 1e-13);
    }
}

#[test]
fn components_of_a_graph_with_operators_add_up() {
    let x = points(0.0, 0.05, 161);
    for (name, graph) in graphs_with_operators() {
        let at = at(&graph);
        let all = evaluate(&graph, &at, &x).unwrap();
        let parts = evaluate_components(&graph, &at, &x).unwrap();
        assert!(
            !parts.contains_key("res"),
            "{name}: a broadening is no part of its own"
        );
        let sum: Vec<f64> = (0..x.len())
            .map(|i| parts.values().map(|c| c[i]).sum())
            .collect();
        assert_close(&sum, &all, 1e-13);
    }
}

/// An operator, its weight over the distance, the name of its path and the kernels it transforms.
type BackgroundCase<'a> = (Value, &'a dyn Fn(f64) -> f64, &'static str, usize);

/// The Shirley and the Tougaard background against the trapezoidal rule written out, both
/// directions of the energy. The Tougaard sum goes through the Fourier transform: the plan names
/// that path, and the evaluation transforms the kernel once. The Shirley one transforms nothing.
#[test]
fn backgrounds_equal_the_quadrature() {
    let step = 0.05;
    let x = points(0.0, step, 401);
    let f = |x: f64| 2.0 * gaussian(x - 9.0, 0.6) + 0.1;
    let nodes = || {
        vec![
            peak("a", "gaussian", 2.0, 9.0, 0.6),
            node("bg", "constant", &[("c", 0.1)]),
        ]
    };
    let quadrature = |i: usize, binding: bool, weight: &dyn Fn(f64) -> f64| -> f64 {
        let to = if binding { 0..=i } else { i..=x.len() - 1 };
        let ends = [*to.start(), *to.end()];
        let term = |j: usize| {
            let half = if ends.contains(&j) { 0.5 } else { 1.0 };
            half * step * weight((x[j] - x[i]).abs()) * f(x[j])
        };
        if ends[0] == ends[1] {
            0.0
        } else {
            to.map(term).sum()
        }
    };
    for (way, binding) in [("binding", true), ("kinetic", false)] {
        let axis = json!({"energy_axis": way});
        let loss = |t: f64| 3.0 * t / (2.0 + t * t).powi(2);
        let cases: [BackgroundCase; 2] = [
            (
                operator("o", "shirley", &["a", "bg"], axis.clone(), &[("k", 0.07)]),
                &|_| 0.07,
                "cumulative",
                0,
            ),
            (
                operator(
                    "o",
                    "tougaard",
                    &["a", "bg"],
                    axis,
                    &[("b", 3.0), ("c", 2.0)],
                ),
                &loss,
                "fft",
                1,
            ),
        ];
        for (operator, weight, path, spectra) in cases {
            let graph = graph(nodes(), vec![operator]);
            let resolved = resolve_operators(&graph, &[&x]).expect("equal steps");
            assert_eq!(operator_runs(&resolved)[0].path, path, "{way}");
            let compiled = CompiledGraph::compile(&resolved).expect("compiles");
            evaluate_compiled(&compiled, &values(&graph), &x).expect("evaluates");
            assert_eq!(compiled.kernel_spectra(), spectra, "{way} {path}");
            let got = evaluate_components(&graph, &values(&graph), &x).unwrap();
            let expected: Vec<f64> = (0..x.len())
                .map(|i| quadrature(i, binding, weight))
                .collect();
            let norm = |v: &mut dyn Iterator<Item = f64>| v.map(|v| v * v).sum::<f64>().sqrt();
            let apart = norm(&mut got["o"].iter().zip(&expected).map(|(a, b)| a - b));
            let size = norm(&mut expected.iter().copied());
            assert!(
                size > 1.0 && apart <= 1e-12 * size,
                "{way}: {apart:e} of {size:e}"
            );
        }
    }
}

/// Steps that differ by 1e-3 are refused, by 1.6e-4 taken. Where they add up to more than 1/256 of a step, each point has
/// its own sum.
#[test]
fn operators_need_equal_steps() {
    let step = 0.05;
    let jittered = |by: f64| -> Vec<f64> {
        let shift = |i: usize| if i % 2 == 1 { by * step } else { 0.0 };
        (0..101).map(|i| i as f64 * step + shift(i)).collect()
    };
    let options = json!({"kernel": "gaussian", "window": 1.0});
    let graph = graph(
        vec![peak("line", "gaussian", 1.0, 2.5, 0.5)],
        vec![operator(
            "res",
            "broaden",
            &["line"],
            options,
            &[("sigma", 0.2)],
        )],
    );
    let refused = resolve_operators(&graph, &[&points(0.0, step, 9), &jittered(1e-3)]);
    let error = refused.err().unwrap();
    assert_eq!(error.kind(), "non_uniform_grid");
    assert!(
        error.to_string().contains("dataset 1: the step to x[1]"),
        "{error}"
    );
    assert!(resolve_operators(&graph, &[&[]]).is_ok());
    for x in [vec![1.0], vec![1.0, 1.0], vec![0.0, 1.0, 0.5]] {
        let error = resolve_operators(&graph, &[&x]).err().unwrap();
        assert_eq!(error.kind(), "non_uniform_grid", "{x:?}");
        let one_point = error.to_string().contains("it has one point");
        assert_eq!(one_point, x.len() == 1, "{error}");
    }

    let bow = |i: usize| i as f64 * step + 8e-8 * (i * (100 - i)) as f64;
    let x: Vec<f64> = (0..101).map(bow).collect();
    let resolved = resolve_operators(&graph, &[&x]).unwrap();
    assert_eq!(operator_runs(&resolved)[0].path, "pointwise");
    let got = evaluate(&graph, &values(&graph), &x).unwrap();
    let mean = (x[100] - x[0]) / 100.0;
    let expected = summed(
        &x,
        mean,
        20,
        |t| gaussian(t, 0.2),
        |x| gaussian(x - 2.5, 0.5),
    );
    assert_close(&got, &expected, 1e-14);
}

/// A window of less than one step would leave the centre of the kernel alone, which changes nothing.
#[test]
fn a_window_shorter_than_a_step_is_refused() {
    let with = |window: f64| {
        let options = json!({"kernel": "gaussian", "window": window});
        let line = peak("line", "gaussian", 1.0, 2.5, 0.5);
        let res = operator("res", "broaden", &["line"], options, &[("sigma", 0.2)]);
        graph(vec![line], vec![res])
    };
    let x = points(0.0, 0.1, 50);
    let error = resolve_operators(&with(0.099), &[&x]).err().unwrap();
    assert_eq!(error.kind(), "invalid_operator");
    assert!(
        error.to_string().contains("shorter than the step"),
        "{error}"
    );
    let whole_step = with(0.1);
    let resolved = resolve_operators(&whole_step, &[&x]).unwrap();
    assert_eq!(operator_runs(&resolved)[0].kernel_points, 3);
    // A dataset without points has no step.
    assert!(resolve_operators(&with(0.099), &[&[]]).is_ok());
}

#[test]
fn an_evaluation_without_the_points_of_the_data_is_refused() {
    let x = points(0.0, 0.1, 50);
    let (_, graph) = graphs_with_operators().remove(0);
    let compiled = CompiledGraph::compile(&graph).unwrap();
    let error = evaluate_compiled(&compiled, &values(&graph), &x)
        .err()
        .unwrap();
    assert!(error.to_string().contains("resolve_operators"), "{error}");
}

#[test]
fn a_graph_without_operators_is_left_alone() {
    let graph = graph(vec![peak("line", "gaussian", 1.0, 0.0, 1.0)], vec![]);
    let uneven = [0.0, 1.0, 1.5];
    let resolved = resolve_operators(&graph, &[&uneven]).unwrap();
    assert!(matches!(resolved, std::borrow::Cow::Borrowed(_)));
    let compiled = CompiledGraph::compile(&graph).unwrap();
    assert_eq!(
        (compiled.operator_passes(), compiled.kernel_spectra()),
        (None, 0)
    );
    assert!(!serde_json::to_string(&graph).unwrap().contains("operators"));
}

/// Every rule on an operator, with the words that tell what is wrong.
#[test]
fn unusable_operators_are_refused() {
    let nodes = || {
        let mut local = peak("local", "gaussian", 1.0, 0.0, 1.0);
        local["dataset_index"] = json!(1);
        vec![peak("a", "gaussian", 1.0, 0.0, 1.0), local]
    };
    let gauss = || json!({"kernel": "gaussian"});
    let table = |t: Value| json!({"kernel": "tabulated", "table": t, "table_step": 0.1});
    let s = [("sigma", 0.5)];
    let k = [("k", 0.5)];
    let cases: Vec<(Vec<Value>, &str, &str)> = vec![
        (
            vec![operator("o", "broaden", &["local"], gauss(), &s)],
            "invalid_operator",
            "'local' has a dataset_index",
        ),
        (
            vec![operator("o", "broaden", &["nobody"], gauss(), &s)],
            "invalid_operator",
            "neither a node nor an operator",
        ),
        (
            vec![operator("o", "broaden", &[], gauss(), &s)],
            "invalid_operator",
            "no inputs",
        ),
        (
            vec![operator("o", "broaden", &["a", "a"], gauss(), &s)],
            "invalid_operator",
            "listed twice",
        ),
        (
            vec![operator("o", "broaden", &["a"], json!({}), &[])],
            "invalid_operator",
            "needs 'kernel'",
        ),
        (
            vec![operator(
                "o",
                "broaden",
                &["a"],
                json!({"kernel": "gaussian", "energy_axis": "binding"}),
                &s,
            )],
            "invalid_operator",
            "has no 'energy_axis'",
        ),
        (
            vec![operator(
                "o",
                "broaden",
                &["a"],
                json!({"kernel": "gaussian", "table": [1.0]}),
                &s,
            )],
            "invalid_operator",
            "has no 'table'",
        ),
        (
            vec![operator(
                "o",
                "broaden",
                &["a"],
                json!({"kernel": "gaussian", "window": -1.0}),
                &s,
            )],
            "invalid_operator",
            "window must be positive",
        ),
        (
            vec![operator(
                "o",
                "broaden",
                &["a"],
                table(json!([1.0, 2.0])),
                &[],
            )],
            "invalid_operator",
            "odd number",
        ),
        (
            vec![operator(
                "o",
                "broaden",
                &["a"],
                table(json!([1.0, -2.0, 1.0])),
                &[],
            )],
            "invalid_operator",
            "positive sum",
        ),
        (
            vec![operator(
                "o",
                "broaden",
                &["a"],
                json!({"kernel": "tabulated", "table": [1.0]}),
                &[],
            )],
            "invalid_operator",
            "needs 'table_step'",
        ),
        (
            vec![operator("o", "shirley", &["a"], json!({}), &k)],
            "invalid_operator",
            "needs 'energy_axis'",
        ),
        (
            vec![operator(
                "o",
                "shirley",
                &["a"],
                json!({"energy_axis": "binding", "window": 1.0}),
                &k,
            )],
            "invalid_operator",
            "has no 'window'",
        ),
        (
            vec![
                operator("o", "broaden", &["a"], gauss(), &s),
                operator("p", "broaden", &["a"], gauss(), &s),
            ],
            "invalid_operator",
            "of the broadening 'o' too",
        ),
        (
            vec![
                operator("o", "broaden", &["p"], gauss(), &s),
                operator("p", "broaden", &["o"], gauss(), &s),
            ],
            "invalid_operator",
            "an input of itself",
        ),
        (
            vec![operator("a", "broaden", &["a"], gauss(), &s)],
            "duplicate_node_id",
            "'a'",
        ),
        (
            vec![operator("o", "broaden", &["a"], gauss(), &[])],
            "missing_parameter",
            "'sigma'",
        ),
        (
            vec![operator(
                "o",
                "broaden",
                &["a"],
                gauss(),
                &[("sigma", 1.0), ("gamma", 1.0)],
            )],
            "unknown_parameter",
            "this 'broaden' has sigma",
        ),
        (
            vec![operator("o.p", "broaden", &["a"], gauss(), &s)],
            "invalid_identifier",
            "operator id",
        ),
    ];
    for (operators, kind, words) in cases {
        let graph = graph(nodes(), operators);
        let (got, text) = message(&graph);
        assert_eq!(got, kind, "{text}");
        assert!(text.contains(words), "{text}");
        assert!(!validate(&graph).is_empty());
    }
    let mut surface = graph(nodes(), vec![operator("o", "broaden", &["s"], gauss(), &s)]);
    let two = json!({"id": "s", "model_type": "gaussian_nd", "parameters": {
        "amplitude": parameter(1.0), "center_0": parameter(0.0), "center_1": parameter(0.0),
        "sigma_0": parameter(1.0), "sigma_1": parameter(1.0)}});
    surface.nodes.push(serde_json::from_value(two).unwrap());
    assert!(message(&surface).1.contains("'s' has 2 coordinates"));
}

#[test]
fn a_table_has_the_step_of_the_data() {
    let options = json!({"kernel": "tabulated", "table": [1.0, 2.0, 1.0], "table_step": 0.2});
    let graph = graph(
        vec![peak("a", "gaussian", 1.0, 0.0, 1.0)],
        vec![operator("o", "broaden", &["a"], options, &[])],
    );
    let error = resolve_operators(&graph, &[&points(0.0, 0.1, 9)])
        .err()
        .unwrap();
    assert!(
        matches!(error, CoreError::Spec { .. }) && error.to_string().contains("step of its table")
    );
    assert!(resolve_operators(&graph, &[&points(0.0, 0.2, 9)]).is_ok());
}

/// The window: the length of the data, 8 `sigma` where they are known and shorter, or what is asked for.
#[test]
fn the_window_follows_the_largest_width() {
    let x = points(0.0, 0.1, 101);
    let half = |sigma: Value, window: Option<f64>| {
        let mut options = json!({"kernel": "gaussian"});
        if let Some(window) = window {
            options["window"] = json!(window);
        }
        let mut broaden = operator("o", "broaden", &["a"], options, &[]);
        broaden["parameters"]["sigma"] = sigma;
        let graph = graph(vec![peak("a", "gaussian", 1.0, 0.0, 1.0)], vec![broaden]);
        let resolved = resolve_operators(&graph, &[&x]).unwrap();
        resolved.operators[0].grids[0].half_width
    };
    let width =
        |vary: bool, max: Value| json!({"value": 0.2, "min": 0.0, "max": max, "vary": vary});
    assert_eq!(half(width(true, Value::Null), None), 100);
    assert_eq!(half(width(false, Value::Null), None), 16);
    assert_eq!(half(width(true, json!(0.5)), None), 40);
    assert_eq!(half(width(true, json!(5.0)), None), 100);
    assert_eq!(half(width(true, Value::Null), Some(0.3)), 3);
}

#[test]
fn the_canonical_form_sorts_operators_and_keeps_their_inputs() {
    let (_, graph) = graphs_with_operators().remove(5);
    let mut turned = graph.clone();
    turned.operators.reverse();
    let text = to_canonical_json(&graph).unwrap();
    assert_eq!(text, to_canonical_json(&turned).unwrap());
    assert!(
        text.contains(r#""inputs":["fine","s","b"]"#) && text.contains(r#""schema_version":"0.2""#)
    );
    let again: FitGraphSpec = serde_json::from_str(&text).unwrap();
    assert_eq!(text, to_canonical_json(&again).unwrap());
}

/// A table that covers just the places a node is read at is enough, and one that is a step
/// shorter at either end is refused with the first point that needs it: operators on operators, both axes
/// of energy, points on a grid and beside it.
#[test]
fn a_table_has_to_reach_as_far_as_the_operators_read() {
    let step = 0.1;
    let broaden = |id: &str, inputs: &[&str], half: i32| {
        let options = json!({"kernel": "lorentzian", "window": f64::from(half) * step});
        operator(id, "broaden", inputs, options, &[("gamma", 0.2)])
    };
    let loss = |axis: &str, inputs: &[&str]| {
        operator(
            "loss",
            "shirley",
            inputs,
            json!({"energy_axis": axis}),
            &[("k", 0.1)],
        )
    };
    // The operators, and how far they read the node below and above the data, in steps.
    let cases = [
        (vec![broaden("one", &["r"], 3)], 3, 3),
        (
            vec![broaden("one", &["r"], 3), broaden("two", &["one"], 2)],
            5,
            5,
        ),
        (vec![loss("binding", &["r"])], 0, 0),
        (
            vec![broaden("one", &["r"], 3), loss("kinetic", &["one"])],
            3,
            3,
        ),
        // The broadened background is read beside the data, on the side it grows to as far as there.
        (
            vec![loss("binding", &["r"]), broaden("one", &["r", "loss"], 4)],
            4,
            4,
        ),
        (
            vec![loss("kinetic", &["r"]), broaden("one", &["loss"], 4)],
            4,
            0,
        ),
        (
            vec![loss("binding", &["r"]), broaden("one", &["loss"], 4)],
            0,
            4,
        ),
    ];
    let on_grid = points(-2.0, step, 41);
    let beside = on_grid.iter().enumerate();
    let beside: Vec<f64> = beside
        .map(|(i, x)| {
            if (1..40).contains(&i) {
                x + 1e-6 * (i as f64).sin()
            } else {
                *x
            }
        })
        .collect();
    for x in [on_grid, beside] {
        for (operators, below, above) in cases.clone() {
            let with_table = |low: i32, high: i32| {
                let mut spec = node("r", "reference", &[("amplitude", 1.0), ("shift", 0.0)]);
                let mut table: Vec<f64> = (-20 - low..=20 + high)
                    .map(|i| f64::from(i) * step)
                    .collect();
                // Points beside the grid read places that are as far beside it.
                table[0] -= 1e-5;
                *table.last_mut().expect("an end") += 1e-5;
                let y: Vec<f64> = table.iter().map(|&x| gaussian(x, 0.7)).collect();
                spec["table"] = json!({"x": table, "y": y});
                graph(vec![spec], operators.clone())
            };
            let enough = with_table(below, above);
            let name = format!("{:?} {below} {above}", enough.operators);
            let resolved = resolve_operators(&enough, &[&x]).expect("equal steps");
            let (low, high) = coordinates_read(&resolved, 0, 0, &x).expect("points");
            assert!(
                (low - (x[0] - f64::from(below) * step)).abs() < 1e-5,
                "{name}: {low}"
            );
            assert!(
                (high - (x[40] + f64::from(above) * step)).abs() < 1e-5,
                "{name}: {high}"
            );
            evaluate(&enough, &values(&enough), &x).unwrap_or_else(|e| panic!("{name}: {e}"));
            evaluate_components(&enough, &values(&enough), &x).expect("the parts");
            for (low, high) in [(below - 1, above), (below, above - 1)] {
                let short = with_table(low, high);
                match evaluate(&short, &values(&short), &x) {
                    Err(CoreError::OutOfTable {
                        index,
                        node,
                        by_operator,
                        ..
                    }) => {
                        assert_eq!(node.as_deref(), Some("r"), "{name}");
                        let table = short.nodes[0].table.as_ref().expect("a table");
                        let ends = table.x[0]..=table.x[table.x.len() - 1];
                        assert_eq!(by_operator, ends.contains(&x[index]), "{name}");
                    }
                    other => panic!("{name}: expected OutOfTable, got {other:?}"),
                }
            }
        }
    }
}

/// `n` backgrounds, each on the one before it.
fn a_chain(n: usize) -> FitGraphSpec {
    let ids: Vec<String> = (0..n).map(|i| format!("o{i}")).collect();
    let input = |i: usize| if i == 0 { "a" } else { ids[i - 1].as_str() };
    let all = (0..n).map(|i| shirley(&ids[i], &[input(i)])).collect();
    graph(vec![peak("a", "gaussian", 1.0, 2.0, 1.0)], all)
}

fn shirley(id: &str, inputs: &[&str]) -> Value {
    let axis = json!({"energy_axis": "kinetic"});
    operator(id, "shirley", inputs, axis, &[("k", 1e-3)])
}

/// `n` backgrounds, each on the peak and all backgrounds before it: `2^n` ways to the peak.
fn all_before(n: usize) -> Vec<Value> {
    let ids: Vec<String> = (0..n).map(|i| format!("o{i}")).collect();
    let mut inputs = vec!["a"];
    let mut all = Vec::new();
    for id in &ids {
        all.push(shirley(id, &inputs));
        inputs.push(id);
    }
    all
}

/// `n` times a convolution and a background on it and on what it acts on, each kernel twice as long as
/// the one before: every way to the peak reads another part of it.
fn growing_windows(n: usize) -> Vec<Value> {
    let mut all = Vec::new();
    let mut input = "a".to_owned();
    for i in 0..n {
        let (wide, sum) = (format!("b{i}"), format!("s{i}"));
        let options = json!({"kernel": "gaussian", "window": 2.0_f64.powi(i as i32)});
        all.push(operator(
            &wide,
            "broaden",
            &[&input],
            options,
            &[("sigma", 1.0)],
        ));
        all.push(shirley(&sum, &[&input, &wide]));
        input = sum;
    }
    all
}

/// `n` convolutions, each on the one before it, that reach `half` steps of 1 to each side.
fn wide_chain(n: usize, half: usize) -> FitGraphSpec {
    let ids: Vec<String> = (0..n).map(|i| format!("o{i}")).collect();
    let input = |i: usize| if i == 0 { "a" } else { ids[i - 1].as_str() };
    let options = json!({"kernel": "gaussian", "window": half});
    let one = |i: usize| {
        operator(
            &ids[i],
            "broaden",
            &[input(i)],
            options.clone(),
            &[("sigma", 1.0)],
        )
    };
    graph(
        vec![peak("a", "gaussian", 1.0, 2.0, 1.0)],
        (0..n).map(one).collect(),
    )
}

/// The refusal of an operator with the words `limit`, from the check of the graph alone.
fn assert_refused(graph: &FitGraphSpec, named: &str, limit: &str) {
    let (kind, text) = message(graph);
    assert_eq!(kind, "invalid_operator", "{text}");
    assert!(
        text.contains(&format!("'{named}'")) && text.contains(limit),
        "{text}"
    );
    let listed: Vec<String> = validate(graph).iter().map(ToString::to_string).collect();
    assert_eq!(listed, [text]);
}

/// 32 operators may stand in a chain and 33 may not, in whatever order they are listed. A chain long
/// enough to use up the stack of a thread is refused like any other.
#[test]
fn a_chain_of_operators_has_a_longest_length() {
    let x = points(0.0, 1.0, 5);
    for n in [1, 31, 32] {
        let mut graph = a_chain(n);
        assert!(validate(&graph).is_empty(), "{n}");
        evaluate(&graph, &values(&graph), &x).expect("a curve");
        graph.operators.reverse();
        evaluate(&graph, &values(&graph), &x).expect("a curve");
    }
    for n in [33, 1300, 100_000] {
        let mut graph = a_chain(n);
        assert_refused(&graph, "o32", "more than 32 operators");
        graph.operators.reverse();
        assert_refused(&graph, "o32", "more than 32 operators");
    }
}

/// The model may read a curve in 1024 ways, counted through all operators, and not in 1025.
#[test]
fn a_curve_has_a_largest_number_of_ways_to_it() {
    let nodes = || vec![peak("a", "gaussian", 1.0, 2.0, 1.0)];
    let x = points(0.0, 1.0, 5);
    let at = graph(nodes(), all_before(10));
    assert!(validate(&at).is_empty());
    evaluate(&at, &values(&at), &x).expect("a curve");
    let one_more = all_before(10).into_iter().chain([shirley("more", &["a"])]);
    let over = graph(nodes(), one_more.collect());
    let (kind, text) = message(&over);
    assert_eq!(kind, "invalid_operator");
    assert!(
        text.contains("its input 'a'") && text.contains("more than 1024 ways"),
        "{text}"
    );
    for n in [26, 60] {
        for operators in [all_before(n), growing_windows(n / 2)] {
            let (kind, text) = message(&graph(nodes(), operators));
            assert_eq!(kind, "invalid_operator");
            assert!(
                text.contains("operators") || text.contains("ways"),
                "{text}"
            );
        }
    }
    // Any number of operators side by side.
    let ids: Vec<String> = (0..500).map(|i| format!("o{i}")).collect();
    let flat = graph(nodes(), ids.iter().map(|id| shirley(id, &["a"])).collect());
    evaluate(&flat, &values(&flat), &x).expect("a curve");
}

/// A curve with its derivatives over three parameters, read at 6 points and 32,765 steps to each side, makes
/// 262,144 values. That is the most on few points, for all datasets together.
#[test]
fn operators_read_a_largest_number_of_values_on_few_points() {
    let table = |half: usize| {
        let options =
            json!({"kernel": "tabulated", "table": vec![1.0; 2 * half + 1], "table_step": 1.0});
        let operator = operator("o", "broaden", &["a"], options, &[]);
        graph(vec![peak("a", "gaussian", 1.0, 2.0, 1.0)], vec![operator])
    };
    let x = points(0.0, 1.0, 6);
    let refused = |graph: &FitGraphSpec, x: &[&[f64]]| {
        let error = resolve_operators(graph, x).expect_err("a refusal");
        assert_eq!(error.kind(), "invalid_operator");
        let text = error.to_string();
        assert!(
            text.contains("'o'") && text.contains("more than 262144 values"),
            "{text}"
        );
    };
    assert!(resolve_operators(&table(32_765), &[&x]).is_ok());
    refused(&table(32_766), &[&x]);
    // Two datasets share it.
    assert!(resolve_operators(&table(16_381), &[&x, &x]).is_ok());
    refused(&table(16_382), &[&x, &x]);
    // A dataset without points takes no part.
    assert!(resolve_operators(&table(32_765), &[&x, &[]]).is_ok());
    // An evaluation has the same limit as a fit.
    let over = table(32_766);
    let error = evaluate(&over, &values(&over), &x).expect_err("a refusal");
    assert_eq!(error.kind(), "invalid_operator");
}

/// On more points the limit is 32 times the values that the graph has at them: here 6 at each of 2000
/// points, two curves and four parameters. A read of 48 times the data makes as many.
#[test]
fn operators_read_a_largest_multiple_of_the_data() {
    let x = points(0.0, 1.0, 2000);
    assert!(resolve_operators(&wide_chain(1, 47_000), &[&x]).is_ok());
    let error = resolve_operators(&wide_chain(1, 47_001), &[&x]).err();
    let text = error.expect("a refusal").to_string();
    assert!(text.contains("more than 384000 values"), "{text}");
}

/// Whatever the data, no more than 400 million values are read, the kernels included: here 64 lines of 4 values
/// at n + 2h places, and a kernel of 2h + 1 weights with its transform and the derivative of both.
#[test]
fn operators_read_a_largest_number_of_values_on_any_data() {
    let x = points(0.0, 1.0, 100_000);
    let ids: Vec<String> = (0..64).map(|i| format!("a{i}")).collect();
    let lines = |half: usize| {
        let nodes = ids.iter().map(|id| peak(id, "gaussian", 1.0, 2.0, 1.0));
        let inputs: Vec<&str> = ids.iter().map(String::as_str).collect();
        let options = json!({"kernel": "gaussian", "window": half});
        let operator = operator("o", "broaden", &inputs, options, &[("sigma", 1.0)]);
        graph(nodes.collect(), vec![operator])
    };
    assert!(resolve_operators(&lines(719_615), &[&x]).is_ok());
    let error = resolve_operators(&lines(719_616), &[&x]).err();
    let text = error.expect("a refusal").to_string();
    assert!(text.contains("more than 400000000 values"), "{text}");
}

/// The transforms count: a Tougaard background on a constant reads 2 values at each point and its kernel has 9.
#[test]
fn the_kernels_count_for_the_largest_number_of_values() {
    let x = points(0.0, 1.0, 100_000);
    let pairs = |n: usize| {
        let (mut nodes, mut operators) = (Vec::new(), Vec::new());
        for i in 0..n {
            let (node_id, id) = (format!("c{i}"), format!("t{i}"));
            nodes.push(node(&node_id, "constant", &[("c", 1.0)]));
            let axis = json!({"energy_axis": "binding"});
            let loss = [("b", 1.0), ("c", 1.0)];
            operators.push(operator(&id, "tougaard", &[&node_id], axis, &loss));
        }
        graph(nodes, operators)
    };
    assert!(resolve_operators(&pairs(363), &[&x]).is_ok());
    let error = resolve_operators(&pairs(364), &[&x]).err();
    let text = error.expect("a refusal").to_string();
    assert!(text.contains("more than 400000000 values"), "{text}");
}

/// The curves count for one dataset, since those of each are gone before the next one: many short
/// spectra with a hundred lines, each with a kernel and a background, below a common kernel and background.
#[test]
fn over_datasets_only_the_kernels_add_up_to_the_largest_number_of_values() {
    let x = points(0.0, 0.05, 1000);
    let (mut nodes, mut operators, mut ids) = (Vec::new(), Vec::new(), Vec::new());
    let axis = || json!({"energy_axis": "binding"});
    let voigt = |id: &str, inputs: &[&str]| {
        let widths = [("sigma", 0.2), ("gamma", 0.2)];
        operator(id, "broaden", inputs, json!({"kernel": "voigt"}), &widths)
    };
    for i in 0..100 {
        let (line, broad, step) = (format!("p{i}"), format!("b{i}"), format!("s{i}"));
        nodes.push(peak(&line, "gaussian", 1.0, 0.4 * f64::from(i), 0.5));
        operators.push(voigt(&broad, &[&line]));
        operators.push(operator(
            &step,
            "shirley",
            &[&broad],
            axis(),
            &[("k", 0.01)],
        ));
        ids.extend([broad, step]);
    }
    let all: Vec<&str> = ids.iter().map(String::as_str).collect();
    operators.push(voigt("common", &all));
    operators.push(operator(
        "under",
        "shirley",
        &["common"],
        axis(),
        &[("k", 0.01)],
    ));
    let graph = graph(nodes, operators);
    let on = |n_datasets: usize| resolve_operators(&graph, &vec![&x[..]; n_datasets]).err();
    assert!(on(60).is_none());
    // Each dataset has kernels of its own, which a fit keeps, so these do add up.
    assert!(on(99).is_none());
    let text = on(100).expect("a refusal").to_string();
    assert!(text.contains("more than 400000000 values"), "{text}");
    assert!(text.contains("a shorter window"), "{text}");
}

/// What the operators keep is counted for the largest dataset, with the kernels of all.
#[test]
fn the_values_kept_are_those_of_one_dataset_and_all_kernels() {
    let options = json!({"kernel": "gaussian", "window": 10.0});
    let broaden = operator("o", "broaden", &["g"], options, &[("sigma", 1.0)]);
    let line = || vec![peak("g", "gaussian", 1.0, 50.0, 3.0)];
    let with = graph(line(), vec![broaden]);
    let (long, short) = (points(0.0, 1.0, 100), points(0.0, 1.0, 40));
    // The line and three derivatives at 100 + 2 * 10 points; 21 weights and their derivative; 64 for
    // the operator on each dataset.
    let (curves, kernel) = (4 * 120, 2 * 21);
    assert_eq!(values_kept(&with, &[&long]), curves + kernel + 64);
    assert_eq!(
        values_kept(&with, &[&short, &long]),
        curves + 2 * kernel + 128
    );
    assert_eq!(values_kept(&graph(line(), vec![]), &[&long]), 0);
    assert_eq!(values_kept(&with, &[&[0.0, 1.0, 5.0]]), 0, "refused");
}

/// A thousand operators on more than a thousand datasets are refused before there is memory for them.
#[test]
fn many_operators_on_many_datasets_are_refused() {
    let axis = || json!({"energy_axis": "kinetic"});
    let of = |i: usize| operator(&format!("s{i}"), "shirley", &["g"], axis(), &[("k", 0.1)]);
    let graph = graph(
        vec![peak("g", "gaussian", 1.0, 0.5, 1.0)],
        (0..1000).map(of).collect(),
    );
    let x = points(0.0, 1.0, 2);
    let error = resolve_operators(&graph, &vec![&x[..]; 1049]).err();
    let text = error.expect("a refusal").to_string();
    assert!(text.contains("1000 operators on 1049 datasets"), "{text}");
}

/// A hundred lines, each with its own kernel and background, on 100,000 points with the default window.
#[test]
fn many_lines_with_a_kernel_and_a_background_each_fit_on_long_data() {
    let x = points(0.0, 1.0, 100_000);
    let (mut nodes, mut operators) = (Vec::new(), Vec::new());
    for i in 0..100 {
        let [line, kernel, loss] = ["a", "k", "b"].map(|kind| format!("{kind}{i}"));
        nodes.push(peak(&line, "gaussian", 1.0, 2.0, 1.0));
        let options = json!({"kernel": "voigt"});
        let widths = [("sigma", 1.0), ("gamma", 1.0)];
        operators.push(operator(&kernel, "broaden", &[&line], options, &widths));
        operators.push(shirley(&loss, &[&kernel]));
    }
    assert!(resolve_operators(&graph(nodes, operators), &[&x]).is_ok());
}

/// The advice of the refusal names only what the graph has.
#[test]
fn the_refusal_of_too_many_values_says_what_helps() {
    let x = points(0.0, 1.0, 200);
    let ids: Vec<String> = (0..49).map(|i| format!("a{i}")).collect();
    let lines = ids.iter().map(String::as_str).chain(["z"]);
    let lines = lines.map(|id| peak(id, "gaussian", 1.0, 2.0, 1.0));
    let inputs: Vec<&str> = ids.iter().map(String::as_str).collect();
    // A window of three steps costs nothing, so making it shorter does not help.
    let short = json!({"kernel": "gaussian", "window": 3.0});
    let short = operator("short", "broaden", &["z"], short, &[("sigma", 1.0)]);
    let flat = (0..49).map(|i| shirley(&format!("b{i}"), &inputs));
    let flat = graph(lines.collect(), flat.chain([short]).collect());
    let table = json!({"kernel": "tabulated", "table": vec![1.0; 80_001], "table_step": 1.0});
    let one = |options: Value, widths: &[(&str, f64)]| {
        let operator = operator("o", "broaden", &["a0"], options, widths);
        graph(vec![peak("a0", "gaussian", 1.0, 2.0, 1.0)], vec![operator])
    };
    let window = json!({"kernel": "gaussian", "window": 900_000});
    let cases = [
        (flat, "fewer inputs per operator"),
        (one(table, &[]), "a shorter kernel table"),
        (one(window, &[("sigma", 1.0)]), "a shorter window"),
        (
            wide_chain(20, 4096),
            "a shorter window or fewer nested operators",
        ),
    ];
    for (graph, advice) in cases {
        let refused = resolve_operators(&graph, &[&x]).err();
        let text = refused.expect("a refusal").to_string();
        assert!(text.ends_with(&format!("what helps is {advice}")), "{text}");
    }
}

/// Points beside an equal grid are evaluated one by one, and the multiple is 16.
#[test]
fn operators_read_less_for_points_beside_a_grid() {
    let mut x = points(0.0, 1.0, 4000);
    assert!(resolve_operators(&wide_chain(1, 46_001), &[&x]).is_ok());
    x[1] += 1e-5;
    assert!(resolve_operators(&wide_chain(1, 46_000), &[&x]).is_ok());
    let error = resolve_operators(&wide_chain(1, 46_001), &[&x]).err();
    let text = error.expect("a refusal").to_string();
    assert!(text.contains("more than 384000 values"), "{text}");
}

/// Each limit is kept for itself and the cost of all together is still too high.
#[test]
fn operators_that_keep_every_other_limit_can_read_too_much() {
    let x = points(0.0, 1.0, 5);
    let error = resolve_operators(&wide_chain(14, 4096), &[&x]).err();
    assert_eq!(error.expect("a refusal").kind(), "invalid_operator");
    let wide = graph(
        vec![peak("a", "gaussian", 1.0, 2.0, 1.0)],
        growing_windows(9),
    );
    assert!(validate(&wide).is_empty());
    let error = resolve_operators(&wide, &[&points(0.0, 1.0, 1000)]).err();
    assert_eq!(error.expect("a refusal").kind(), "invalid_operator");
}
