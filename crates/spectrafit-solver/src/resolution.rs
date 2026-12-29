//! Resolution check on a fitted line (the zero-width trap).
//!
//! A peak whose width has no positive lower bound can shrink until the line
//! sits on one cluster of near-duplicate abscissae (merged scans, repeated
//! reads) or between two samples, where every sample reads about zero. The
//! width's Jacobian column then vanishes, the convergence test fires, and the
//! end point is reported as converged at a χ² orders of magnitude above the
//! fit with a resolved line.
//!
//! The check reads the fitted component curves, not parameter names, so it
//! needs no width rule per line shape: a node is *unresolved* when the
//! samples carrying at least [`SUPPORT_FRACTION`] of its largest sampled
//! magnitude span less than [`SPAN_FRACTION`] of the spacing to the nearest
//! sample outside them, with samples on both sides (an interior feature).
//! A line with that support is narrower than the sampling near it: the data
//! do not determine its width. Features that run off the data range
//! (decays, steps, backgrounds) are never flagged. A peak node whose curve is
//! zero on every sample while its amplitude is not and its centre lies inside
//! the data range has vanished between samples and is flagged too.
//!
//! In a graph with operators the check reads the curves of the nodes before the operators.
//!
//! Only a result reported as a success is restarted; a budget stop is checked to
//! decide whether its derived quantities keep their standard errors. An unresolved end point gets one restart from the request's start values
//! with the widths of the flagged nodes raised to twice the local spacing
//! (only for line shapes whose widths are in x units, listed in
//! [`x_unit_widths`]). If the restart is resolved and not worse, it is the
//! result; otherwise the first result is returned with `success = false` and
//! an `unresolved_line` message.

use std::collections::BTreeMap;

use spectrafit_types::{
    FitGraphSpec, FitResultSpec, MeasurementSpec, ModelTypeStr, NoiseModelKind,
};

use crate::dispatch::point_major_x;
use crate::rejecting_tie::Fitted;

/// Share of the largest sampled magnitude above which a sample counts as
/// carrying the line. A Gaussian is above 1 % within ±3.03 σ.
const SUPPORT_FRACTION: f64 = 1e-2;

/// The support must span at least this share of the spacing to the next
/// sample outside it. A line resolved at a FWHM of one spacing has at least
/// two samples within ±3 σ, a span of one spacing.
const SPAN_FRACTION: f64 = 0.5;

/// A node the check found unresolved, with the sample spacing next to it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Unresolved {
    pub node: String,
    pub spacing: f64,
}

/// The widths in x units of a line shape, by parameter name: the parameters
/// a restart raises. Rates, dimensionless shapes and log-space widths are
/// not listed (`exp_gaussian.gamma` is a rate, `skewed_gaussian.gamma` and
/// `doniach_sunjic.gamma` are dimensionless, `log_normal.sigma` is a
/// log-space width).
///
/// Every type is named, so that a new one does not compile before it is decided here: a peak
/// left out by mistake would never be reported as unresolved.
pub(crate) fn x_unit_widths(model: &ModelTypeStr) -> &'static [&'static str] {
    match model {
        ModelTypeStr::Gaussian
        | ModelTypeStr::Lorentzian
        | ModelTypeStr::Voigt
        | ModelTypeStr::PseudoVoigt
        | ModelTypeStr::SkewedGaussian
        | ModelTypeStr::ExpGaussian
        | ModelTypeStr::DoniachSunjic
        | ModelTypeStr::Pearson7
        | ModelTypeStr::Moffat
        | ModelTypeStr::StudentsT
        | ModelTypeStr::BreitWigner
        | ModelTypeStr::AsymIr
        | ModelTypeStr::PciApprox
        | ModelTypeStr::ExpGaussianLeft => &["sigma"],
        ModelTypeStr::TrueVoigt => &["sigma", "gamma"],
        ModelTypeStr::SplitGaussian | ModelTypeStr::SplitPearson7 => &["sigma_l", "sigma_r"],
        ModelTypeStr::Fano => &["gamma"],
        // `log_normal.sigma` is no length on the axis. `harmonic_ir.sigma`, a damping, is one, but
        // these lines are not checked.
        ModelTypeStr::LogNormal | ModelTypeStr::HarmonicIr => &[],
        // Several coordinates; the check looks at 1-D data only.
        ModelTypeStr::Gaussian2D
        | ModelTypeStr::GaussianNd
        | ModelTypeStr::Gaussian2DCorr
        | ModelTypeStr::Poly2D => &[],
        // The widths of this peak are the inverse of its rates; raising a rate narrows it.
        ModelTypeStr::ExpConvExp => &[],
        // Steps, decays, polynomials and other curves without a line.
        ModelTypeStr::IrfExp
        | ModelTypeStr::KineticSpecies
        | ModelTypeStr::KineticOde
        | ModelTypeStr::Constant
        | ModelTypeStr::Linear
        | ModelTypeStr::Quadratic
        | ModelTypeStr::Polynomial2
        | ModelTypeStr::Chebyshev
        | ModelTypeStr::BSpline
        | ModelTypeStr::ArctanStep
        | ModelTypeStr::TanhStep
        | ModelTypeStr::ErfcStep
        | ModelTypeStr::DoubleExponential
        | ModelTypeStr::Tauc
        | ModelTypeStr::CauchyDispersion
        | ModelTypeStr::Kww
        | ModelTypeStr::SaturatingExponential
        | ModelTypeStr::PowerSaturation
        | ModelTypeStr::PowerLawOffset
        | ModelTypeStr::Mgh09Rational
        | ModelTypeStr::RationalCubic
        | ModelTypeStr::GeneralisedLogistic
        | ModelTypeStr::ExpOverLinear
        | ModelTypeStr::ExpConvExpStep
        | ModelTypeStr::ExpGaussianStep
        | ModelTypeStr::Hill
        | ModelTypeStr::Logarithmic
        | ModelTypeStr::Reference
        | ModelTypeStr::Sinusoid => &[],
    }
}

/// Whether the check can apply to `graph` at all: some node has a free
/// parameter. Lets the caller skip keeping a copy of the data for a restart.
pub(crate) fn applies(graph: &FitGraphSpec) -> bool {
    graph
        .parameter_sets()
        .any(|(_, all)| all.values().any(|p| p.vary && p.expr.is_none()))
}

/// The nodes of `result` whose line the sampling of `datasets` does not
/// resolve, in graph order. Only 1-D datasets are checked; masked points and
/// non-finite component values are left out.
pub(crate) fn unresolved(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    result: &FitResultSpec,
) -> Vec<Unresolved> {
    let mut found = Vec::new();
    let own_curves = curves_below_operators(graph, datasets, result);
    let curves = own_curves.as_ref().unwrap_or(&result.components);
    for node in &graph.nodes {
        if !node.parameters.values().any(|p| p.vary && p.expr.is_none()) {
            continue;
        }
        let Some(curve) = curves.get(&node.id) else {
            continue;
        };
        let mut offset = 0;
        for (d, ds) in datasets.iter().enumerate() {
            let n = ds.y.len();
            let start = offset;
            offset += n;
            if node.dataset_index.is_some_and(|i| i != d) || ds.x.len() != 1 {
                continue;
            }
            let Some(slice) = curve.get(start..start + n) else {
                continue;
            };
            let masked = |i: usize| {
                result
                    .mask
                    .as_ref()
                    .is_some_and(|m| m.get(start + i) == Some(&true))
                    || ds.mask.as_ref().is_some_and(|m| m.get(i) == Some(&true))
            };
            let points = Sampled::new(&ds.x[0], slice, masked);
            let spacing = match support_spacing(&points) {
                Support::Unresolved(h) => Some(h),
                Support::Vanished => vanished_spacing(node, result, &points),
                Support::Resolved => None,
            };
            if let Some(spacing) = spacing {
                found.push(Unresolved {
                    node: node.id.clone(),
                    spacing,
                });
                break;
            }
        }
    }
    found
}

/// The curves of the nodes themselves at the points of `datasets`, for a graph with operators:
/// a line that is broad enough after a convolution can still fall between the points the
/// convolution takes from it. `None` without operators.
fn curves_below_operators(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    result: &FitResultSpec,
) -> Option<BTreeMap<String, Vec<f64>>> {
    if graph.operators.is_empty() {
        return None;
    }
    let mut nodes = graph.clone();
    nodes.operators.clear();
    // The values of the result have the ties applied, and one may name an operator.
    nodes.expr_edges.clear();
    nodes.derived.clear();
    for (_, parameters) in nodes.parameter_sets_mut() {
        parameters.values_mut().for_each(|p| p.expr = None);
    }
    let values = result.parameters.iter();
    let values = values.map(|(k, p)| (k.clone(), p.value)).collect();
    let x: Vec<f64> = datasets.iter().flat_map(point_major_x).collect();
    spectrafit_graph::evaluate_components(&nodes, &values, &x).ok()
}

/// One curve in the order of `x`. It keeps the order and reads the values where they are, since a pair of
/// numbers for each point would be the largest block of memory of a fit in chunks.
struct Sampled<'a> {
    x: &'a [f64],
    curve: &'a [f64],
    order: Vec<usize>,
}

impl<'a> Sampled<'a> {
    /// The points that are not `masked` and have finite values.
    fn new(x: &'a [f64], curve: &'a [f64], masked: impl Fn(usize) -> bool) -> Self {
        let mut order = Vec::with_capacity(x.len());
        let used = |&i: &usize| !masked(i) && x[i].is_finite() && curve[i].is_finite();
        order.extend((0..x.len().min(curve.len())).filter(used));
        order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
        Self { x, curve, order }
    }

    fn len(&self) -> usize {
        self.order.len()
    }

    /// The coordinate of the `k`-th point.
    fn x(&self, k: usize) -> f64 {
        self.x[self.order[k]]
    }

    /// The absolute values of the curve.
    fn sizes(&self) -> impl DoubleEndedIterator<Item = f64> + ExactSizeIterator + '_ {
        self.order.iter().map(|&i| self.curve[i].abs())
    }
}

enum Support {
    Resolved,
    /// Narrower than the sampling; the smaller spacing to the samples next
    /// to the support.
    Unresolved(f64),
    /// Zero (or no finite value) on every sample.
    Vanished,
}

/// The support rule of the module docs.
fn support_spacing(points: &Sampled<'_>) -> Support {
    let peak = points.sizes().fold(0.0_f64, f64::max);
    if peak <= 0.0 {
        return Support::Vanished;
    }
    let carries = |size: f64| size >= SUPPORT_FRACTION * peak;
    let (Some(first), Some(last)) = (
        points.sizes().position(carries),
        points.sizes().rposition(carries),
    ) else {
        return Support::Resolved;
    };
    if first == 0 || last + 1 == points.len() {
        return Support::Resolved;
    }
    let x = |k| points.x(k);
    let gap = (x(first) - x(first - 1)).min(x(last + 1) - x(last));
    let span = x(last) - x(first);
    if gap > 0.0 && span < SPAN_FRACTION * gap {
        Support::Unresolved(gap)
    } else {
        Support::Resolved
    }
}

/// A node with x-unit widths that is zero on every sample, has a non-zero
/// amplitude and its centre strictly inside the sampled range has vanished
/// between samples: returns the spacing of the samples around its centre.
fn vanished_spacing(
    node: &spectrafit_types::ModelNodeSpec,
    result: &FitResultSpec,
    points: &Sampled<'_>,
) -> Option<f64> {
    if x_unit_widths(&node.model_type).is_empty() {
        return None;
    }
    let value = |name: &str| {
        result
            .parameters
            .get(&format!("{}.{name}", node.id))
            .map(|p| p.value)
    };
    let amplitude = value("amplitude")?;
    let center = value("center")?;
    if amplitude == 0.0 || !amplitude.is_finite() {
        return None;
    }
    let right = (0..points.len()).position(|k| points.x(k) > center)?;
    if right == 0 {
        return None;
    }
    let h = points.x(right) - points.x(right - 1);
    (h > 0.0).then_some(h)
}

/// The request graph with the x-unit widths of the `flagged` nodes raised to
/// at least twice their local spacing (clamped into the parameter's bounds).
/// `None` when no free width can be raised.
pub(crate) fn restart_graph(graph: &FitGraphSpec, flagged: &[Unresolved]) -> Option<FitGraphSpec> {
    let mut start = graph.clone();
    let mut changed = false;
    for u in flagged {
        let Some(node) = start.nodes.iter_mut().find(|n| n.id == u.node) else {
            continue;
        };
        let names = x_unit_widths(&node.model_type);
        for name in names {
            if let Some(p) = node.parameters.get_mut(*name) {
                if !p.vary || p.expr.is_some() {
                    continue;
                }
                let target = (2.0 * u.spacing).clamp(p.min, p.max);
                if target > p.value {
                    p.value = target;
                    changed = true;
                }
            }
        }
    }
    changed.then_some(start)
}

/// The reported result when the restart did not resolve the line: the
/// first result with `success = false` and the reason prepended.
pub(crate) fn mark_unresolved(mut result: Fitted, flagged: &[Unresolved]) -> Fitted {
    let nodes: Vec<&str> = flagged.iter().map(|u| u.node.as_str()).collect();
    result.success = false;
    result.message = format!(
        "unresolved_line (node {}: the line is narrower than the sampling near it; a restart at a resolved width did not help); {}",
        nodes.join(", "),
        result.message
    );
    result
}

/// What two fits of the same data and model compare by: the residual sum of squares, the deviance of counts, χ² of correlated noise, or
/// with estimated noise scales the deviance. Those scales put the datasets on one footing, which
/// a plain sum of squares in their different units does not. AIC stands for the
/// deviance here, since both fits have the same number of free parameters.
pub(crate) fn misfit(result: &FitResultSpec) -> f64 {
    match result.noise_model {
        Some(kind) if kind.has_estimated_scales() => result.aic,
        Some(NoiseModelKind::Poisson | NoiseModelKind::Banded) => result.chi2,
        _ => result.rss,
    }
}

/// Picks between the trapped `first` result and the `restart`: the restart
/// wins when it is resolved and its [`misfit`] is not above the first one's.
pub(crate) fn pick(
    first: Fitted,
    flagged: &[Unresolved],
    restart: Option<(Fitted, Vec<Unresolved>)>,
) -> Fitted {
    match restart {
        Some((r, still)) if still.is_empty() && misfit(&r) <= misfit(&first) => r,
        _ => mark_unresolved(first, flagged),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pts<'a>(x: &'a [f64], c: &'a [f64]) -> Sampled<'a> {
        Sampled::new(x, c, |_| false)
    }

    #[test]
    fn the_points_come_in_the_order_of_x_without_the_masked_ones() {
        let x = [3.0, 1.0, f64::NAN, 2.0, 0.0];
        let c = [-3.0, 1.0, 9.0, f64::INFINITY, 5.0];
        let points = Sampled::new(&x, &c, |i| i == 4);
        assert_eq!(points.order, [1, 0]);
        assert_eq!(points.sizes().collect::<Vec<_>>(), [1.0, 3.0]);
    }

    #[test]
    fn a_line_on_a_near_duplicate_pair_is_unresolved() {
        let x = [9.8, 10.0, 10.001, 10.2];
        let c = [0.0, 50.0, 49.0, 0.0];
        assert!(
            matches!(support_spacing(&pts(&x, &c)), Support::Unresolved(h) if (h - 0.199).abs() < 1e-12)
        );
    }

    #[test]
    fn a_line_resolved_at_one_spacing_is_resolved() {
        // Gaussian at FWHM = one spacing (sigma = 0.425 h), centred on a sample.
        let h = 0.2_f64;
        let x: Vec<f64> = (0..11).map(|i| f64::from(i) * h).collect();
        let s = 0.425 * h;
        let c: Vec<f64> = x
            .iter()
            .map(|v| (-0.5 * ((v - 1.0) / s).powi(2)).exp())
            .collect();
        assert!(matches!(support_spacing(&pts(&x, &c)), Support::Resolved));
    }

    #[test]
    fn a_feature_at_the_data_edge_is_never_flagged() {
        let x = [0.0, 1.0, 2.0, 3.0];
        let c = [5.0, 0.0, 0.0, 0.0];
        assert!(matches!(support_spacing(&pts(&x, &c)), Support::Resolved));
    }

    #[test]
    fn a_curve_zero_everywhere_has_vanished() {
        let x = [0.0, 1.0, 2.0];
        assert!(matches!(
            support_spacing(&pts(&x, &[0.0; 3])),
            Support::Vanished
        ));
    }

    /// With estimated noise scales the restart is judged by the deviance, whatever the
    /// residual sum of squares says.
    #[test]
    fn pick_compares_the_deviance_with_estimated_scales() {
        use spectrafit_types::NoiseModelKind as N;
        for kind in [N::PartialSigmaScaled, N::ScalePerDataset] {
            let scaled = |rss: f64, aic: f64| {
                let mut r = with_sums(rss, 1.0);
                (r.noise_model, r.aic) = (Some(kind), aic);
                r
            };
            let first = scaled(2.0, 5.0);
            for (rss, aic, wins) in [(9.0, 4.0, true), (9.0, 5.0, true), (1.0, 5.1, false)] {
                let picked = pick(first.clone(), &[], Some((scaled(rss, aic), vec![])));
                assert_eq!(picked.rss == rss, wins, "{kind:?} rss {rss}, aic {aic}");
            }
        }
    }

    /// A restart of a fit of counts is judged by the deviance of the counts, which is its χ².
    #[test]
    fn pick_compares_the_deviance_of_counts() {
        let counts = |rss: f64, chi2: f64| {
            let mut r = with_sums(rss, chi2);
            r.noise_model = Some(NoiseModelKind::Poisson);
            r
        };
        for (rss, chi2, wins) in [(9.0, 4.0, true), (1.0, 5.1, false)] {
            let picked = pick(counts(2.0, 5.0), &[], Some((counts(rss, chi2), vec![])));
            assert_eq!(picked.rss == rss, wins, "rss {rss}, chi2 {chi2}");
        }
    }

    /// The restart is judged by the residual sum of squares, whatever χ² says.
    #[test]
    fn pick_compares_the_residual_sums_of_squares() {
        let first = with_sums(2.0, 5.0);
        for (rss, chi2, wins) in [
            (1.0, 9.0, true),
            (2.0, 9.0, true),
            (2.0_f64.next_up(), 1.0, false),
            (f64::NAN, 1.0, false),
        ] {
            let restart = Some((with_sums(rss, chi2), vec![]));
            let picked = pick(first.clone(), &[], restart);
            assert_eq!(picked.chi2 == chi2, wins, "rss {rss}");
        }
    }

    /// A one-point result with the given RSS and χ².
    fn with_sums(rss: f64, chi2: f64) -> Fitted {
        let node = serde_json::json!({
            "id": "k", "model_type": "constant", "parameters": {"c": {"value": 1.0, "min": null, "max": null, "vary": true}},
        });
        let graph = serde_json::from_value(serde_json::json!({
            "schema_version": "0.1", "nodes": [node], "expr_edges": [],
        }))
        .expect("graph");
        let data = serde_json::from_value(serde_json::json!({"x": [[0.0, 1.0]], "y": [1.0, 2.0]}))
            .expect("data");
        let mut result = crate::fit(
            &graph,
            vec![data],
            &spectrafit_types::FitOptionsSpec::default(),
        )
        .expect("fit");
        (result.rss, result.chi2) = (rss, chi2);
        result.into()
    }

    #[test]
    fn only_x_unit_widths_are_restarted() {
        assert_eq!(x_unit_widths(&ModelTypeStr::ExpGaussian), &["sigma"]);
        assert_eq!(x_unit_widths(&ModelTypeStr::LogNormal), &[] as &[&str]);
        assert_eq!(x_unit_widths(&ModelTypeStr::Linear), &[] as &[&str]);
    }

    /// These lines have a width along x too: found unresolved, they start again with a wider one.
    #[test]
    fn a_shifted_line_and_a_left_tail_restart_with_a_wider_line() {
        for (kind, shape) in [("pci_approx", "asymmetry"), ("exp_gaussian_left", "gamma")] {
            let free = |value: f64| serde_json::json!({"value": value, "min": null, "max": null, "vary": true});
            let graph: FitGraphSpec = serde_json::from_value(serde_json::json!({
                "schema_version": "0.1", "expr_edges": [],
                "nodes": [{"id": "p", "model_type": kind, "parameters": {
                    "amplitude": free(1.0), "center": free(0.0), "sigma": free(0.01), shape: free(0.5),
                }}],
            }))
            .expect("graph");
            let flagged = [Unresolved {
                node: "p".into(),
                spacing: 0.2,
            }];
            let start = restart_graph(&graph, &flagged).expect("a width to raise");
            let of = |name: &str| start.nodes[0].parameters[name].value;
            assert_eq!((of("sigma"), of(shape)), (0.4, 0.5), "{kind}");
        }
    }
}
