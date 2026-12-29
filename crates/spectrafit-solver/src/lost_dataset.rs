//! The verdict on a joint fit that does not describe one of its datasets.
//!
//! The other checks of a success read all points together. One dataset that is fitted well, or one in large
//! units, then hides another one whose peak was lost. [`refuse`] judges each dataset on its own and finds the plain
//! case: a curve that describes nothing in the dataset.
//!
//! A dataset is lost when all of this holds:
//! - It has something to lose ([`exposed`]): a parameter that enters its curve nonlinearly and that no other
//!   dataset determines. Otherwise only heights and levels are its own, a stationary point is its
//!   best fit, and a poor one says something about the model. A spectrum without the line, in a series that shares the position
//!   of the line, is such a dataset.
//! - Its data scatter at all ([`scatters`]). Blank data, or data at one level, hold no peak, and the remainder of a peak
//!   that ends far below them is smooth without being a misfit.
//! - The curve is no better there than a constant: R² of the dataset, with the weights of the fit, is at most
//!   [`GN_STATIONARY_TOL`], the limit of the checks for a single dataset.
//! - The residuals are no noise: neighbouring ones agree ([`is_structured`]). Noise around a constant, described as such,
//!   has an R² of 0 as well, and there is nothing to lose in it.
//! - The misfit is not a mere remainder ([`is_remainder`]). A peak without a constant beside it imitates a level only until
//!   the χ² of all datasets hardly falls any more. What is left then can be larger than the scatter of nearly constant data.
//!
//! The limits of [`is_structured`] need 16 points or more, and in practice about 20. A smaller dataset, and a peak that
//! only one or two samples show, are not judged.
//!
//! Most lost peaks beside a background of their own are not found either. A peak that misses its line there mostly ends as a dip
//! beside it, with a raised background, and that curve is better than a constant: in simulated fits R² was
//! about 0.1 to 0.2 with a constant and 0.6 to 0.8 with a line as the background. The same dataset fitted alone is a success too. The
//! residuals show it, since neighbouring ones agree.

use std::collections::HashMap;

use spectrafit_graph::CompiledGraph;
use spectrafit_types::{
    FitGraphSpec, FitResultSpec, MeasurementSpec, NoiseModel, ResultWarningKind,
};

use crate::flat_region::row_weights_at;
use crate::free_parameters::is_linear_at;
use crate::lm_problem::compile_scoped;
use crate::postfit::GN_STATIONARY_TOL;

/// The least correlation of neighbouring residuals that counts as structure. Points interpolated
/// linearly between independent ones have 0.5 at most.
const LEAST_CORRELATION: f64 = 0.5;

/// The least correlation of neighbouring residuals in units of its standard error for white noise, `1/√n`.
/// About 3 in 100 000 datasets of pure noise lie above.
const LEAST_SIGNIFICANCE: f64 = 4.0;

/// The rounding of data, relative to their size.
const ROUNDING: f64 = 64.0 * f64::EPSILON;

/// The largest sum of squares of a remainder, relative to that of the data: about 3 % of their size. In simulated fits a
/// Gaussian or Lorentzian peak in the place of a level left up to 2e-4.
const REMAINDER: f64 = 1e-3;

/// Take the success back from a joint `result` that lost a dataset (module docs). The message becomes
/// `lost_dataset (dataset <index> '<label>': r2=<value>, …)` and names every such dataset.
///
/// `graph` and `datasets` are the request, masks included. A fit of one dataset is left as it is.
pub(crate) fn refuse(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    result: &mut FitResultSpec,
) {
    if !result.success || datasets.len() < 2 {
        return;
    }
    let lost = lost(graph, datasets, result);
    if lost.is_empty() {
        return;
    }
    let named = lost.iter().map(|&(index, r_squared)| {
        let label = datasets[index].label.as_ref();
        let label = label.map_or(String::new(), |l| format!(" '{l}'"));
        format!("dataset {index}{label}: r2={r_squared:.3e}")
    });
    let named = named.collect::<Vec<_>>().join(", ");
    result.success = false;
    result.message =
        format!("lost_dataset ({named}; described no better than by a constant, and not noise)");
}

/// The index and R² of every dataset of `result` that is lost.
fn lost(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    result: &FitResultSpec,
) -> Vec<(usize, f64)> {
    let Ok(cg) = compile_scoped(graph, datasets) else {
        return Vec::new();
    };
    let masked = crate::mask::MaskedRequest::new(datasets);
    let used = masked
        .as_ref()
        .map_or(datasets, |request| &request.compacted);
    let kept = |values: &[f64]| -> Vec<f64> {
        let masks = datasets.iter().flat_map(|ds| {
            let hidden = |i| ds.mask.as_ref().is_some_and(|m| m.get(i) == Some(&true));
            (0..ds.y.len()).map(hidden)
        });
        let points = values.iter().zip(masks);
        points
            .filter(|(_, hidden)| !hidden)
            .map(|(v, _)| *v)
            .collect()
    };
    let (curve, residuals) = (kept(&result.best_fit), kept(&result.residuals));
    let weights = row_weights_at(used, result, &curve);
    if residuals.len() != weights.len() {
        return Vec::new();
    }
    let noise = NoiseModel::of(used);
    // The factors of a covariance matrix belong to rows in units of its pivots.
    let units: Vec<f64> = match noise.whitening() {
        Some(_) => noise.levels(used).iter().map(|level| 1.0 / level).collect(),
        None => weights.clone(),
    };
    let exposed = exposed(&cg, result, used.len());
    let scatters = scatters(used, &weights);
    let mut found = Vec::new();
    let mut first = 0;
    for (index, ds) in used.iter().enumerate() {
        let points = first..first + ds.y.len();
        first = points.end;
        if !exposed[index] || !scatters[index] {
            continue;
        }
        let (r, w) = (&residuals[points.clone()], &weights[points.clone()]);
        let r_squared = r_squared(&ds.y, r, w);
        if r_squared.is_nan() || r_squared > GN_STATIONARY_TOL || is_remainder(&ds.y, r, w) {
            continue;
        }
        let mean = weighted_mean(r, w);
        // Rows of zeros in front of and behind the dataset, since the factors are found by position.
        let mut rows = vec![0.0; weights.len()];
        for ((row, r), unit) in rows[points.clone()]
            .iter_mut()
            .zip(r)
            .zip(&units[points.clone()])
        {
            *row = (r - mean) * unit;
        }
        if let Some(whitening) = noise.whitening() {
            whitening.decorrelate_rows(&mut rows, 1);
        }
        let x = ds.x.first().map_or(&[][..], Vec::as_slice);
        if is_structured(x, &rows[points]) {
            found.push((index, r_squared));
        }
    }
    found
}

/// For each of the `datasets` datasets, whether a peak could be lost in it: a parameter enters its curve
/// nonlinearly that either acts on no other dataset, or is one that `result` names as not determined by the data.
fn exposed(cg: &CompiledGraph, result: &FitResultSpec, datasets: usize) -> Vec<bool> {
    let values: HashMap<String, f64> = result
        .parameters
        .iter()
        .map(|(key, p)| (key.clone(), p.value))
        .collect();
    let free = cg.free_slots.iter().enumerate();
    let free = free.map(|(column, &slot)| (slot, vec![column], is_linear_at(cg, slot)));
    let affine = cg.tie_gradients.is_affine();
    let gradients = cg.tie_gradients.evaluate(&values);
    let tied = cg.tied_slots.iter().zip(gradients);
    let tied = tied.map(|(&slot, gradient)| {
        let sources = gradient.unwrap_or_default().into_iter();
        let columns: Vec<usize> = sources.map(|(column, _)| column).collect();
        (slot, columns, affine && is_linear_at(cg, slot))
    });
    let places: Vec<_> = free.chain(tied).collect();
    let acts =
        |node: usize, dataset: usize| cg.nodes[node].dataset_index.is_none_or(|d| d == dataset);
    let undetermined = |column: usize| {
        result.warnings.iter().any(|w| {
            matches!(
                w.kind,
                ResultWarningKind::ParameterUnidentified
                    | ResultWarningKind::ParameterPoorlyDetermined
            ) && w.parameters.contains(&cg.free_keys[column])
        })
    };
    let only_in = |column: usize, dataset: usize| {
        let of_column = places
            .iter()
            .filter(|(_, sources, _)| sources.contains(&column));
        let mut nodes = of_column.map(|&((node, _), _, _)| node);
        nodes.all(|node| (0..datasets).all(|d| d == dataset || !acts(node, d)))
    };
    let could_lose = |dataset: usize| {
        places.iter().any(|((node, _), sources, linear)| {
            let mut sources = sources.iter();
            !linear
                && acts(*node, dataset)
                && sources.any(|&column| undetermined(column) || only_in(column, dataset))
        })
    };
    (0..datasets).map(could_lose).collect()
}

/// For each of `datasets`, whether its values differ from their mean by more than rounding. The rounding is that of the
/// largest dataset, in units of the `weights`: a blank spectrum can hold what a subtraction left.
fn scatters(datasets: &[MeasurementSpec], weights: &[f64]) -> Vec<bool> {
    let mut first = 0;
    let sizes = datasets.iter().map(|ds| {
        let w = &weights[first..first + ds.y.len()];
        first += ds.y.len();
        let size = |values: &[f64]| (energy(values, w) / w.len() as f64).sqrt();
        (size(&ds.y), size(&about_mean(&ds.y, w)))
    });
    let sizes: Vec<(f64, f64)> = sizes.collect();
    let largest = sizes.iter().map(|&(size, _)| size).fold(0.0, f64::max);
    let above = |&(_, scatter): &(f64, f64)| scatter > ROUNDING * largest;
    sizes.iter().map(above).collect()
}

/// Whether the residuals `r` are small beside the data `y`, and yet scatter at least twice as much as the data, in squares.
/// The residuals of a line that was lost on a high level are as small, but they scatter as the data do, also where the curve
/// runs a little beside the level: so the means are taken off.
///
/// Only the dataset itself is the measure. Beside the residuals of another one, in other units, a lost peak can be small too.
fn is_remainder(y: &[f64], r: &[f64], w: &[f64]) -> bool {
    let scatter = |values: &[f64]| energy(&about_mean(values, w), w);
    energy(r, w) <= REMAINDER * energy(y, w) && scatter(r) >= 2.0 * scatter(y)
}

/// `Σ (w v)²` of the `values` `v`.
fn energy(values: &[f64], w: &[f64]) -> f64 {
    values.iter().zip(w).map(|(v, w)| (v * w).powi(2)).sum()
}

/// `values` without their weighted mean. It is taken of the differences from the first value, so that equal
/// values give 0 however many they are.
fn about_mean(values: &[f64], w: &[f64]) -> Vec<f64> {
    let first = values.first().copied().unwrap_or(0.0);
    let differences: Vec<f64> = values.iter().map(|v| v - first).collect();
    let mean = weighted_mean(&differences, w);
    differences.iter().map(|d| d - mean).collect()
}

/// The mean of `values` with the weights `w²`.
fn weighted_mean(values: &[f64], w: &[f64]) -> f64 {
    let sum: f64 = values.iter().zip(w).map(|(v, w)| w * w * v).sum();
    sum / w.iter().map(|w| w * w).sum::<f64>()
}

/// `1 - Σ (w r)² / Σ (w (y - ȳ))²` with the weighted mean `ȳ`: how much better the curve is than the best constant.
/// 1 for residuals that are the rounding of the data, NaN for a dataset without points.
fn r_squared(y: &[f64], r: &[f64], w: &[f64]) -> f64 {
    let left = energy(r, w);
    if left <= ROUNDING.powi(2) * energy(y, w) {
        return if y.is_empty() { f64::NAN } else { 1.0 };
    }
    1.0 - left / energy(&about_mean(y, w), w)
}

/// Whether the residuals `r` at `x`, their mean taken off, agree with their neighbours in the order of `x`
/// more than white noise does: with the correlation `ρ = Σ rᵢ rᵢ₊₁ / Σ rᵢ²`, at least [`LEAST_CORRELATION`] and at
/// least [`LEAST_SIGNIFICANCE`] in units of `1/√n`.
///
/// Points at one `x` keep their order, so on a grid of two coordinates the neighbours lie along the second.
fn is_structured(x: &[f64], r: &[f64]) -> bool {
    let mut order: Vec<usize> = (0..r.len()).collect();
    if x.len() == r.len() {
        order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    }
    let pairs = order.windows(2).map(|pair| r[pair[0]] * r[pair[1]]);
    let correlation = pairs.sum::<f64>() / r.iter().map(|r| r * r).sum::<f64>();
    let significance = correlation * (r.len() as f64).sqrt();
    correlation >= LEAST_CORRELATION && significance >= LEAST_SIGNIFICANCE
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Value};

    use super::*;

    /// The result of some fit, whose parameters and warnings the tests replace.
    fn any_result() -> FitResultSpec {
        let graph = serde_json::from_value(json!({
            "schema_version": "0.1",
            "nodes": [{"id": "k", "model_type": "constant", "parameters": {
                "c": {"value": 1.0, "vary": true, "min": null, "max": null}}}],
            "expr_edges": []
        }))
        .expect("graph");
        let data = serde_json::from_value(json!({"x": [[0.0, 1.0, 2.0]], "y": [1.0, 2.0, 1.0]}));
        let options = spectrafit_types::FitOptionsSpec::default();
        crate::fit(&graph, vec![data.expect("data")], &options).expect("fits")
    }

    /// `n` residuals with the correlation `rho`: a one, `n - 3` zeros, and a pair whose product sets it.
    fn with_correlation(n: usize, rho: f64) -> Vec<f64> {
        // 2 rho = 2ab/(a² + b²) with a = 1 for the pair alone.
        let b = (1.0 - (1.0 - 4.0 * rho * rho).max(0.0).sqrt()) / (2.0 * rho);
        let mut r = vec![0.0; n];
        (r[n - 2], r[n - 1]) = (1.0, b);
        r
    }

    /// A run of `ones` equal residuals among `n`: the correlation is `1 - 1/ones`.
    fn run_of(ones: usize, n: usize) -> Vec<f64> {
        (0..n).map(|i| if i < ones { 1.0 } else { 0.0 }).collect()
    }

    #[test]
    fn structure_needs_both_limits() {
        let structured = |r: &[f64]| is_structured(&vec![0.0; r.len()], r);
        // The correlation: exactly 0.5, and a little less, with 100 points.
        assert!(structured(&run_of(2, 100)));
        assert!(!structured(&with_correlation(100, 0.499)));
        // The significance: 0.8 · √25 is 4, 0.8 · √24 is less.
        assert!(structured(&run_of(5, 25)));
        assert!(!structured(&run_of(5, 24)));
        // At 16 points only a correlation of 1 would do.
        assert!(!structured(&run_of(16, 16)));
        assert!(structured(&run_of(18, 18)));
        for r in [&[][..], &[1.0], &[0.0; 40], &[f64::NAN; 40]] {
            assert!(!structured(r));
        }
    }

    #[test]
    fn neighbours_are_those_in_the_order_of_x() {
        let ramp: Vec<f64> = (0..40).map(|i| f64::from(i) - 19.5).collect();
        let shuffled: Vec<f64> = (0..40).map(|i| ramp[(i * 17) % 40]).collect();
        assert!(is_structured(&ramp, &ramp));
        assert!(is_structured(&shuffled, &shuffled));
        assert!(!is_structured(&ramp, &shuffled));
        // Without a coordinate for each point the order is that of the points.
        assert!(is_structured(&[], &ramp));
    }

    #[test]
    fn r_squared_compares_with_the_best_constant() {
        let y = [1.0, 2.0, 3.0, 6.0];
        let ones = [1.0; 4];
        assert_eq!(r_squared(&y, &[-2.0, -1.0, 0.0, 3.0], &ones), 0.0);
        assert_eq!(r_squared(&y, &y, &ones), 1.0 - 50.0 / 14.0);
        // The weight 0 takes the last point out: the mean is 2.
        assert_eq!(
            r_squared(&y, &[-1.0, 0.0, 1.0, 9.0], &[1.0, 1.0, 1.0, 0.0]),
            0.0
        );
        // Constant data: a residual of 0, or one of rounding, is a full description.
        assert_eq!(r_squared(&[5.0; 4], &[0.0; 4], &ones), 1.0);
        assert_eq!(r_squared(&[5.0; 4], &[1e-15; 4], &ones), 1.0);
        assert!(r_squared(&[5.0; 4], &[1e-3; 4], &ones) < 0.0);
        assert!(r_squared(&[], &[], &[]).is_nan());
    }

    /// Values of one size do not scatter, nor do those that are the rounding of the largest dataset; the
    /// weights set the units, and a point of weight 0 does not count.
    #[test]
    fn data_scatter_when_they_differ_by_more_than_rounding() {
        let of = |ys: &[&[f64]], w: &[f64]| {
            let data = |y: &&[f64]| -> MeasurementSpec {
                let x: Vec<usize> = (0..y.len()).collect();
                serde_json::from_value(json!({"x": [x], "y": y})).expect("data")
            };
            scatters(&ys.iter().map(data).collect::<Vec<_>>(), w)
        };
        let peak = [0.0, 1.0, 0.0];
        for flat in [[0.0; 3], [3.7; 3], [0.0, 1e-15, 0.0]] {
            assert_eq!(of(&[&peak, &flat], &[1.0; 6]), [true, false], "{flat:?}");
        }
        let faint = [0.0, 1e-12, 0.0];
        assert_eq!(of(&[&peak, &faint], &[1.0; 6]), [true, true]);
        // In units of its own precision a dataset of small numbers is as large as the other.
        let small = [0.0, 1e-18, 0.0];
        assert_eq!(of(&[&peak, &small], &[1.0; 6]), [true, false]);
        let precise = [1.0, 1.0, 1.0, 1e18, 1e18, 1e18];
        assert_eq!(of(&[&peak, &small], &precise), [true, true]);
        let hidden = [1.0, 1.0, 1.0, 1.0, 0.0, 1.0];
        assert_eq!(of(&[&peak, &peak], &hidden), [true, false]);
        assert_eq!(of(&[&peak, &[]], &[1.0; 3]), [true, false]);
        assert_eq!(of(&[&[0.0; 3], &[0.0; 3]], &[1.0; 6]), [false, false]);
        for level in [0.1, 3.7, 1e9 / 3.0] {
            let long = vec![level; 100_000];
            assert_eq!(of(&[&long], &vec![0.3; long.len()]), [false], "{level}");
        }
    }

    /// Each limit is tried from both sides: the size beside the data, and the scatter, which an offset does not change.
    #[test]
    fn a_remainder_is_small_and_scatters_more_than_the_data() {
        let ones = [1.0; 4];
        let shape = |size: f64, offset: f64| [1.0, -1.0, 1.0, -1.0].map(|s| offset + size * s);
        let level = [1.0; 4];
        assert!(is_remainder(&level, &shape(0.0316, 0.0), &ones));
        assert!(!is_remainder(&level, &shape(0.0317, 0.0), &ones));
        // Data that scatter by 1e-7 around the level.
        let near = shape(1e-7, 1.0);
        for offset in [0.0, 1e-3] {
            assert!(is_remainder(&near, &shape(1.42e-7, offset), &ones));
            assert!(!is_remainder(&near, &shape(1.41e-7, offset), &ones));
        }
    }

    /// A node `id` for `dataset`; a parameter is free, or tied where it has an expression.
    fn node(id: &str, kind: &str, dataset: Option<usize>, ties: &[(&str, &str)]) -> Value {
        let names: &[&str] = match kind {
            "constant" => &["c"],
            _ => &["amplitude", "center", "sigma"],
        };
        let parameters: serde_json::Map<String, Value> = names
            .iter()
            .map(|&name| {
                let tie = ties.iter().find(|(tied, _)| *tied == name);
                let spec = json!({"value": 1.5, "vary": tie.is_none(), "min": null, "max": null,
                    "expr": tie.map(|(_, expr)| expr)});
                (name.to_owned(), spec)
            })
            .collect();
        json!({"id": id, "model_type": kind, "dataset_index": dataset, "parameters": parameters})
    }

    /// [`exposed`] for `nodes` over `datasets` datasets, with one warning of a kind about a parameter.
    fn exposed_in(nodes: &[Value], datasets: usize, warning: Option<(&str, &str)>) -> Vec<bool> {
        let graph: FitGraphSpec = serde_json::from_value(json!({
            "schema_version": "0.1", "nodes": nodes, "expr_edges": []
        }))
        .expect("graph");
        let data: MeasurementSpec =
            serde_json::from_value(json!({"x": [[0.0, 1.0, 2.0]], "y": [1.0, 2.0, 1.0]}))
                .expect("data");
        let cg = compile_scoped(&graph, &vec![data; datasets]).expect("compiles");
        let mut result = any_result();
        for node in &graph.nodes {
            for name in node.parameters.keys() {
                let key = format!("{}.{name}", node.id);
                let value = json!({"name": key, "value": 1.5, "vary": true});
                let value = serde_json::from_value(value).expect("a parameter");
                result.parameters.insert(key, value);
            }
        }
        result.warnings = warning
            .map(|(kind, key)| json!([{"kind": kind, "message": "", "parameters": [key]}]))
            .map_or_else(Vec::new, |w| serde_json::from_value(w).expect("a warning"));
        exposed(&cg, &result, datasets)
    }

    /// | the dataset has                                       | exposed                |
    /// |-------------------------------------------------------|------------------------|
    /// | a peak of its own                                     | yes                    |
    /// | a level of its own, or no node                        | no                     |
    /// | a height of its own, position and width shared        | only if the result names these as not determined |
    /// | a height that is a square of a parameter of its own   | yes                    |
    /// | a height that is a multiple of one                    | no                     |
    #[test]
    fn a_dataset_is_exposed_by_a_nonlinear_parameter_of_its_own() {
        let own = [
            node("a", "gaussian", Some(0), &[]),
            node("b", "gaussian", Some(1), &[]),
            node("k", "constant", Some(2), &[]),
        ];
        assert_eq!(exposed_in(&own, 4, None), [true, true, false, false]);

        let shape = [("center", "a.center"), ("sigma", "a.sigma")];
        let tied = [
            node("a", "gaussian", Some(0), &[]),
            node("b", "gaussian", Some(1), &shape),
        ];
        let common = [node("a", "gaussian", None, &[])];
        for series in [&tied[..], &common[..]] {
            for (warning, expected) in [
                (None, false),
                (Some(("parameter_unidentified", "a.center")), true),
                (Some(("parameter_poorly_determined", "a.sigma")), true),
                (Some(("parameter_at_bound", "a.center")), false),
                (Some(("parameter_unidentified", "a.amplitude")), false),
            ] {
                let found = exposed_in(series, 2, warning);
                assert_eq!(found, [expected; 2], "{warning:?}");
            }
        }

        for (tie, expected) in [("q.c * q.c", true), ("2 * q.c", false)] {
            let nodes = [
                node("q", "constant", Some(1), &[]),
                node("k", "constant", Some(1), &[("c", tie)]),
            ];
            assert_eq!(exposed_in(&nodes, 2, None), [false, expected], "{tie}");
        }
    }
}
