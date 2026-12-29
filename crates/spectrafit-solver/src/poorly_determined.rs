//! The `parameter_poorly_determined` warning: a free parameter whose standard
//! error is larger than its own size.
//!
//! A standard error above the *value* says little: a centre near the origin or
//! a background of 0 has one, however precisely it is known. It is compared with a size
//! that belongs to the parameter instead:
//!
//! - where the curve is nonlinear in it (positions, widths, shapes, rates): the
//!   length of [`Primitive::feature_scales`] at the solution;
//! - where the curve is linear in it (heights, offsets, slopes, coefficients):
//!   the range of `y` over [`Primitive::linear_reach`], taken in each dataset
//!   the node sees, and the largest of these. The datasets are those of the fit,
//!   with masked points removed.
//!
//! A size that is zero, negative, NaN or infinite is no size, and the parameter is
//! not judged: a width that collapsed to 0, data of no range, an axis of one point.
//! A tied parameter is not judged, since its error is that of its sources.
//!
//! Limits: in the presence of a large feature the height of a small one is
//! measured against the range of all data and can pass unnamed. Without measurement
//! errors the standard errors grow with the misfit, and the warning with them.
//! The intercept of a line depends on the origin of `x`, and is named when the origin
//! is far from the data.

use std::collections::HashSet;

use spectrafit_graph::CompiledGraph;
use spectrafit_models::primitive::Primitive;
use spectrafit_types::{FitResultSpec, MeasurementSpec, ResultWarningKind, ResultWarningSpec};

/// Smallest magnitude of a correlation the message mentions. At 0.9 the standard error would
/// be less than half as large with the partner held, `√(1 − 0.9²) = 0.44`; a partner below that
/// is not what leaves the parameter open.
const PARTNER_CORRELATION: f64 = 0.9;

/// Largest minus smallest value; not finite without a value.
pub(crate) fn range(values: &[f64]) -> f64 {
    let (low, high) = values
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &v| {
            (low.min(v), high.max(v))
        });
    high - low
}

/// Whether a standard error can be compared with `size`.
pub(crate) fn is_size(size: &f64) -> bool {
    size.is_finite() && *size > 0.0
}

/// The size of each parameter of `node` at `values`, `None` where it has none. `seen` are the
/// datasets it is fitted to.
fn sizes(node: &Primitive, values: &[f64], seen: &[MeasurementSpec]) -> Vec<Option<f64>> {
    let reaches: Vec<(f64, Vec<Option<f64>>)> = seen
        .iter()
        .map(|data| {
            let axis = data.x.first().map_or(&[][..], Vec::as_slice);
            (range(&data.y), node.linear_reach(values, axis))
        })
        .collect();
    let from_data = |p: usize| {
        let each = reaches.iter().filter_map(|(y, reach)| Some(y / reach[p]?));
        each.filter(is_size).max_by(f64::total_cmp)
    };
    let nonlinear = node.feature_scales(values);
    let linear = node.linear_reach(values, &[]);
    (0..values.len())
        .map(|p| match linear[p] {
            Some(_) => from_data(p),
            None => Some(nonlinear[p]).filter(is_size),
        })
        .collect()
}

/// The free parameter most correlated with column `c` of the covariance, and the correlation,
/// when that is at least [`PARTNER_CORRELATION`] in magnitude.
fn partner(result: &FitResultSpec, c: usize) -> Option<(&str, f64)> {
    let covariance = result.covariance.as_ref()?;
    let correlation =
        |i: usize| covariance[c][i] / (covariance[c][c].sqrt() * covariance[i][i].sqrt());
    (0..covariance.len())
        .filter(|&i| i != c)
        .map(|i| (i, correlation(i)))
        .filter(|(_, r)| r.abs() >= PARTNER_CORRELATION)
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .map(|(i, r)| (result.covariance_param_order[i].as_str(), r))
}

/// One parameter in the message: its key, the ratio and the partner.
fn describe(result: &FitResultSpec, key: &str, column: usize, ratio: f64) -> String {
    let times = if ratio < 1e4 {
        format!("{ratio:.1}")
    } else {
        format!("{ratio:.1e}")
    };
    let correlated = partner(result, column).map_or_else(String::new, |(other, r)| {
        format!(", correlation {r:.3} with {other}")
    });
    format!("{key} ({times} times its size{correlated})")
}

/// Add the warning to `result`, when a parameter of `graph` calls for it.
///
/// `result` is complete, with its standard errors and its other warnings; a
/// parameter one of those names is left out. `datasets` are those of the fit.
pub(crate) fn attach(
    graph: &CompiledGraph,
    datasets: &[MeasurementSpec],
    result: &mut FitResultSpec,
) {
    let named: HashSet<&str> = result
        .warnings
        .iter()
        .flat_map(|w| w.parameters.iter().map(String::as_str))
        .collect();
    let mut found: Vec<(usize, String, f64)> = Vec::new();
    for (node, free) in graph.nodes.iter().zip(&graph.node_free_cols) {
        let key = |p: usize| format!("{}.{}", node.id, node.param_names[p]);
        let Some(values) = (0..node.param_names.len())
            .map(|p| result.parameters.get(&key(p)).map(|r| r.value))
            .collect::<Option<Vec<f64>>>()
        else {
            continue;
        };
        let seen = match node.dataset_index {
            Some(i) => datasets.get(i..=i).unwrap_or_default(),
            None => datasets,
        };
        let sizes = sizes(&node.primitive, &values, seen);
        for &(p, column) in free {
            let key = key(p);
            let reported = &result.parameters[&key];
            let (Some(stderr), Some(size)) = (reported.stderr, sizes[p]) else {
                continue;
            };
            let judged = reported.at_bound.is_none() && !named.contains(key.as_str());
            if judged && stderr.is_finite() && stderr > size {
                found.push((column, key, stderr / size));
            }
        }
    }
    if found.is_empty() {
        return;
    }
    found.sort_by_key(|(column, ..)| *column);
    let described: Vec<String> = found
        .iter()
        .map(|(column, key, ratio)| describe(result, key, *column, *ratio))
        .collect();
    result.warnings.push(ResultWarningSpec {
        kind: ResultWarningKind::ParameterPoorlyDetermined,
        message: format!(
            "parameters poorly determined, with a standard error larger than their own size: {}; \
             the data leave their values open by more than that size",
            described.join(", ")
        ),
        parameters: found.into_iter().map(|(_, key, _)| key).collect(),
    });
}

#[cfg(test)]
mod tests {
    //! The rule on altered results: a real fit is taken, its warnings removed and its
    //! standard errors replaced, then the warning is attached again.

    use super::*;
    use spectrafit_types::{
        BoundSide, ExprEdge, FitGraphSpec, FitOptionsSpec, ModelNodeSpec, ModelTypeStr,
        ParameterSpec,
    };

    fn node(id: &str, model: ModelTypeStr, values: &[(&str, f64)]) -> ModelNodeSpec {
        let free = |value| ParameterSpec {
            value,
            min: f64::NEG_INFINITY,
            max: f64::INFINITY,
            vary: true,
            expr: None,
            scale: None,
        };
        ModelNodeSpec {
            shared: Default::default(),
            id: id.into(),
            model_type: model,
            parameters: values
                .iter()
                .map(|&(k, v)| (k.to_string(), free(v)))
                .collect(),
            dataset_index: None,
            table: None,
        }
    }

    fn data(x: &[f64], y: &[f64]) -> MeasurementSpec {
        MeasurementSpec {
            schema_version: None,
            x: vec![x.to_vec()],
            y: y.to_vec(),
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        }
    }

    /// A peak of width 0.5 and a line, over 3 ≤ x ≤ 7 with a range of y of 4.
    struct Fixture {
        graph: FitGraphSpec,
        datasets: Vec<MeasurementSpec>,
        result: FitResultSpec,
    }

    impl Fixture {
        fn new(nodes: Vec<ModelNodeSpec>, expr_edges: Vec<ExprEdge>) -> Self {
            let graph = FitGraphSpec {
                relations: Default::default(),
                operators: Default::default(),
                parameters: Default::default(),
                derived: Default::default(),
                schema_version: "0.1".into(),
                nodes,
                expr_edges,
            };
            let x: Vec<f64> = (0..81).map(|i| 3.0 + 0.05 * f64::from(i)).collect();
            let y: Vec<f64> = (0..81).map(|i| f64::from(i % 3) * 2.0).collect();
            let options = FitOptionsSpec {
                solver: "lm".into(),
                max_iterations: 1,
                ..Default::default()
            };
            let datasets = vec![data(&x, &y)];
            let mut result =
                crate::fit(&graph, datasets.clone(), &options).expect("one step of a fit");
            for (key, p) in &mut result.parameters {
                p.value = graph
                    .nodes
                    .iter()
                    .find_map(|n| n.parameters.get(key.strip_prefix(&format!("{}.", n.id))?))
                    .expect("a parameter of the graph")
                    .value;
                p.stderr = p.vary.then_some(0.0);
                p.at_bound = None;
            }
            result.warnings.clear();
            result.covariance = None;
            Self {
                graph,
                datasets,
                result,
            }
        }

        fn peak_and_line() -> Self {
            let peak = [("amplitude", 1.0), ("center", 5.0), ("sigma", 0.5)];
            let line = [("slope", 0.0), ("intercept", 0.0)];
            Self::new(
                vec![
                    node("p", ModelTypeStr::Gaussian, &peak),
                    node("b", ModelTypeStr::Linear, &line),
                ],
                Vec::new(),
            )
        }

        fn set(mut self, key: &str, stderr: f64) -> Self {
            self.result.parameters.get_mut(key).expect(key).stderr = Some(stderr);
            self
        }

        fn warning(&self) -> Option<ResultWarningSpec> {
            let cg = CompiledGraph::compile(&self.graph).expect("compiles");
            let mut result = self.result.clone();
            let before = result.warnings.len();
            attach(&cg, &self.datasets, &mut result);
            assert!(result.warnings.len() <= before + 1);
            result.warnings.into_iter().nth(before)
        }

        fn named(&self) -> Vec<String> {
            self.warning().map_or_else(Vec::new, |w| w.parameters)
        }
    }

    /// Each size is the limit: an error equal to it is not named, the next
    /// larger number is. The values of slope and intercept are 0.
    #[test]
    fn a_parameter_is_named_above_its_size_only() {
        for (key, size) in [
            ("p.amplitude", 4.0),
            ("p.center", 0.5),
            ("p.sigma", 0.5),
            ("b.slope", 4.0 / (7.0 - 3.0)),
            ("b.intercept", 4.0),
        ] {
            let at = |stderr: f64| Fixture::peak_and_line().set(key, stderr).named();
            assert!(at(size).is_empty(), "{key}");
            assert!(at(size.next_down()).is_empty(), "{key}");
            assert_eq!(at(size.next_up()), [key]);
        }
    }

    #[test]
    fn a_fit_without_a_large_error_has_no_warning() {
        assert_eq!(Fixture::peak_and_line().warning(), None);
    }

    /// The parameters stand in the order of the covariance, which sorts by node id and
    /// not by the order of the graph.
    #[test]
    fn the_message_gives_each_ratio_and_the_partner() {
        let mut f = Fixture::peak_and_line()
            .set("p.center", 1.0)
            .set("b.slope", 2.5e4);
        let w = f.warning().expect("two parameters");
        assert_eq!(w.kind, ResultWarningKind::ParameterPoorlyDetermined);
        assert_eq!(w.parameters, ["b.slope", "p.center"]);
        assert!(
            w.message
                .contains(": b.slope (2.5e4 times its size), p.center (2.0 times its size);"),
            "{}",
            w.message
        );
        assert_eq!(f.result.covariance_param_order[3], "p.center");
        // b.slope, b.intercept, p.amplitude, p.center, p.sigma
        let mut c: Vec<Vec<f64>> = (0..5)
            .map(|i| (0..5).map(|j| f64::from(u8::from(i == j))).collect())
            .collect();
        (c[3][1], c[3][2], c[3][4]) = (0.9, -0.95, f64::NAN);
        f.result.covariance = Some(c);
        let message = f.warning().expect("two parameters").message;
        let expected = "p.center (2.0 times its size, correlation -0.950 with p.amplitude);";
        assert!(message.contains(expected), "{message}");
        // The other two are gone, and 0.9 is the smallest correlation to be mentioned.
        let covariance = f.result.covariance.as_mut().expect("set above");
        covariance[3][2] = 0.0;
        let message = f.warning().expect("two parameters").message;
        let expected = "p.center (2.0 times its size, correlation 0.900 with b.intercept);";
        assert!(message.contains(expected), "{message}");
        f.result.covariance.as_mut().expect("set above")[3][1] = 0.9_f64.next_down();
        let message = f.warning().expect("two parameters").message;
        assert!(
            message.contains("p.center (2.0 times its size);"),
            "{message}"
        );
    }

    #[test]
    fn a_missing_or_infinite_error_is_not_judged() {
        let mut f = Fixture::peak_and_line().set("p.center", f64::INFINITY);
        assert!(f.named().is_empty());
        f.result
            .parameters
            .get_mut("p.center")
            .expect("center")
            .stderr = None;
        assert!(f.named().is_empty());
    }

    #[test]
    fn a_parameter_on_a_bound_is_not_judged() {
        let mut f = Fixture::peak_and_line().set("p.center", 9.0);
        assert_eq!(f.named(), ["p.center"]);
        f.result
            .parameters
            .get_mut("p.center")
            .expect("center")
            .at_bound = Some(BoundSide::Upper);
        assert!(f.named().is_empty());
    }

    #[test]
    fn a_parameter_another_warning_names_is_not_named_again() {
        let mut f = Fixture::peak_and_line()
            .set("p.center", 9.0)
            .set("p.sigma", 9.0);
        f.result.warnings = ResultWarningSpec::parameters_unidentified(&["p.center"])
            .into_iter()
            .collect();
        assert_eq!(f.named(), ["p.sigma"]);
    }

    /// The width of a split peak scales its centre by the smaller side, so a
    /// side of 0 leaves the centre and that side without a size; the infinite scale of the
    /// asymmetry of an IR band at width 0 is none either, nor is NaN.
    #[test]
    fn a_parameter_without_a_size_is_not_judged() {
        let split = |left: f64| {
            let values = [
                ("amplitude", 1.0),
                ("center", 5.0),
                ("sigma_l", 0.5),
                ("sigma_r", 0.5),
            ];
            let peak = node("p", ModelTypeStr::SplitGaussian, &values);
            let mut f = ["p.center", "p.sigma_l", "p.sigma_r"]
                .into_iter()
                .fold(Fixture::new(vec![peak], Vec::new()), |f, k| f.set(k, 1e9));
            let side = f.result.parameters.get_mut("p.sigma_l");
            side.expect("a side").value = left;
            f.named()
        };
        assert_eq!(split(0.25), ["p.center", "p.sigma_l", "p.sigma_r"]);
        assert_eq!(split(0.0), ["p.sigma_r"]);
        assert_eq!(split(f64::NAN), ["p.center", "p.sigma_r"]);
        assert_eq!(split(f64::INFINITY), ["p.center", "p.sigma_r"]);
        let band = |sigma: f64| {
            let values = [
                ("amplitude", 1.0),
                ("center", 5.0),
                ("sigma", sigma),
                ("k", 1.0),
            ];
            let band = node("p", ModelTypeStr::AsymIr, &values);
            Fixture::new(vec![band], Vec::new()).set("p.k", 1e9).named()
        };
        assert_eq!(band(0.5), ["p.k"]);
        assert!(band(0.0).is_empty());
    }

    /// Data of no range, an axis of one point and no data give no size to the linear
    /// parameters; the position keeps its width.
    #[test]
    fn data_without_a_range_give_no_size() {
        let keys = ["p.amplitude", "p.center", "b.slope", "b.intercept"];
        let mut f = keys
            .iter()
            .fold(Fixture::peak_and_line(), |f, k| f.set(k, 1e9));
        assert_eq!(f.named().len(), 4);
        f.datasets = vec![data(&[3.0, 7.0], &[2.0, 2.0])];
        assert_eq!(f.named(), ["p.center"]);
        f.datasets = vec![data(&[3.0, 3.0], &[0.0, 4.0])];
        assert_eq!(f.named(), ["b.intercept", "p.amplitude", "p.center"]);
        for empty in [vec![data(&[], &[])], Vec::new()] {
            f.datasets = empty;
            assert_eq!(f.named(), ["p.center"]);
        }
    }

    /// Ranges of y of 4 and 40 in two datasets with the same axis.
    #[test]
    fn a_node_is_measured_against_the_datasets_it_sees() {
        let height = |index: Option<usize>, stderr: f64| {
            let mut f = Fixture::peak_and_line().set("p.amplitude", stderr);
            f.datasets.push(data(&[3.0, 7.0], &[100.0, 140.0]));
            f.graph.nodes[0].dataset_index = index;
            !f.named().is_empty()
        };
        assert!(height(Some(0), 5.0));
        assert!(!height(Some(1), 5.0));
        assert!(height(Some(1), 41.0));
        // Both: the larger range, and not the range of all values, which is 140.
        assert!(!height(None, 5.0));
        assert!(height(None, 41.0));
    }

    /// All points of the second dataset have the same `x`, so it gives the slope no size. The
    /// first one, with 4 over a length of 4, still does.
    #[test]
    fn a_dataset_without_a_size_does_not_hide_another() {
        let mut f = Fixture::peak_and_line().set("b.slope", 2.0);
        f.datasets.push(data(&[3.0, 3.0], &[0.0, 4.0]));
        assert_eq!(f.named(), ["b.slope"]);
    }

    #[test]
    fn a_tied_parameter_is_not_judged() {
        let peak = |id| {
            let values = [("amplitude", 1.0), ("center", 5.0), ("sigma", 0.5)];
            node(id, ModelTypeStr::Gaussian, &values)
        };
        let tie = ExprEdge {
            target_node: "q".into(),
            target_param: "center".into(),
            expression: "p.center".into(),
        };
        let f = Fixture::new(vec![peak("p"), peak("q")], vec![tie])
            .set("p.center", 9.0)
            .set("q.center", 9.0);
        assert_eq!(f.named(), ["p.center"]);
    }
}
