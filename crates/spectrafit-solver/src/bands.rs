//! Confidence and prediction bands of a fitted curve.
//!
//! With the row `J(x)` of the derivatives of the curve over the free parameters and the covariance `C`
//! of the result, the curve has the standard error `σ_f(x) = sqrt(J(x)·C·J(x)ᵀ)`: the delta method
//! (Oehlert 1992), to first order in the errors of the parameters. A new measurement adds the variance
//! `s²` of its own noise. A band is the curve with `q·σ` on either side, `q` the two-sided quantile of
//! the normal or the t distribution at its level. It holds at each point by itself, and not
//! for the curve as a whole.
//!
//! `C` is taken as the result has it, so what it leaves out has no part in the band either. A result without
//! a covariance, with a parameter that has no variance, or with one on its bound is refused, and so is
//! one whose covariance rests on a noise level that neither `sigma` nor the residuals tell.

use std::collections::HashMap;

use spectrafit_graph::linearise;
use spectrafit_types::{
    BandsSpec, CoreError, FitGraphSpec, FitResultSpec, NoiseModelKind, QuantileFamily,
    SpecErrorKind,
};

use crate::error::SolverError;
use crate::quantiles::{chi2_ppf, f_ppf};
use crate::tied_stderr::quadratic_form;

/// Where and how to compute the bands of a result.
#[derive(Debug, Clone, Copy)]
pub struct BandsRequest<'a> {
    /// The points, one after the other with all their coordinates.
    pub x: &'a [f64],
    /// Coordinates per point.
    pub n_dims: usize,
    /// The noise level of a new measurement: one for each point or one for all. `None` takes the one
    /// the fit estimated.
    pub sigma: Option<&'a [f64]>,
    /// The probability of the band, above 0 and below 1.
    pub level: f64,
    /// The distribution of the quantile. `None` takes the t distribution where the fit
    /// estimated the noise level, and the normal one where `sigma` was given.
    pub quantile: Option<QuantileFamily>,
    /// The dataset whose curve is meant, counted from 0. Any number that names none is refused.
    pub dataset: Option<i64>,
}

fn refused(kind: SpecErrorKind, message: impl std::fmt::Display) -> CoreError {
    CoreError::spec(kind, format!("evaluation error: {message}"))
}

/// The covariance of `result`, whole, with every parameter in it and on a noise level that is known.
fn usable_covariance(
    result: &FitResultSpec,
    noise_model: NoiseModelKind,
) -> Result<&[Vec<f64>], CoreError> {
    let refused = |why: String| refused(SpecErrorKind::NoCovariance, why);
    let covariance = result.covariance.as_deref();
    let covariance = covariance.ok_or_else(|| {
        refused(format!(
            "no band without a covariance: the result has no covariance ({})",
            result.message
        ))
    })?;
    let order = &result.covariance_param_order;
    if covariance.len() != order.len() || covariance.iter().any(|row| row.len() != order.len()) {
        return Err(refused(
            "no band: the covariance and covariance_param_order differ in size".into(),
        ));
    }
    match noise_model {
        NoiseModelKind::PartialSigma => {
            return Err(refused(
                "no band: the covariance of this stored result takes sigma = 1 for the datasets \
                 without one (noise_model partial_sigma); fit again"
                    .into(),
            ))
        }
        NoiseModelKind::ScaleFromResiduals if result.residual_variance.is_none() => {
            return Err(refused(
                "no band: the result has no residual_variance, so its noise level is unknown; without \
                 sigma a fit needs more points than free parameters"
                    .into(),
            ))
        }
        NoiseModelKind::ScaleFromResiduals
        | NoiseModelKind::KnownSigma
        | NoiseModelKind::PartialSigmaScaled
        | NoiseModelKind::ScalePerDataset
        | NoiseModelKind::Poisson
        | NoiseModelKind::Banded => {}
    }
    for name in order {
        let on_bound = |p: &spectrafit_types::ParameterResultSpec| p.at_bound.is_some();
        if result.parameters.get(name).is_some_and(on_bound) {
            return Err(refused(format!(
                "no band: '{name}' is on its bound, and the covariance leaves out what it adds; fix \
                 it, or move the bound"
            )));
        }
    }
    if let Some(r) = result.relations.iter().find(|r| r.active.is_some()) {
        return Err(refused(format!(
            "no band: the relation between '{}' and '{}' is at its limit, and the covariance leaves out what \
             it adds; tie the two parameters, or move the limit",
            r.parameter, r.reference
        )));
    }
    // Such a parameter leaves its gap in the rows of the others too; its own variance tells which it is.
    let gap = (0..order.len())
        .find(|&i| !covariance[i][i].is_finite())
        .or_else(|| (0..order.len()).find(|&i| covariance[i].iter().any(|c| !c.is_finite())));
    if let Some(i) = gap {
        return Err(refused(format!(
            "no band: '{}' has no variance in the covariance; fix a parameter that the data do not \
             determine",
            order[i]
        )));
    }
    Ok(covariance)
}

/// How many datasets the fit had at least, for a result without `dataset_slices`: a fit of one dataset, or a
/// result without its per-point parts. A node with a free parameter shows that its dataset was there,
/// as [`usable_covariance`] lets no parameter pass that no point depends on. A fixed one shows nothing: a stored
/// result of one dataset can be from a graph with a node of any other.
fn datasets_shown(graph: &FitGraphSpec, result: &FitResultSpec) -> usize {
    let free = |node: &str, param: &String| {
        let key = format!("{node}.{param}");
        result.covariance_param_order.contains(&key)
    };
    let shown = graph.nodes.iter().filter_map(|n| {
        let index = n.dataset_index?;
        let determined = n.parameters.keys().any(|param| free(&n.id, param));
        determined.then_some(index.saturating_add(1))
    });
    shown.max().unwrap_or(1)
}

/// The dataset to evaluate for and the number of datasets, `None` if every node counts at every point.
fn scope(
    graph: &FitGraphSpec,
    result: &FitResultSpec,
    dataset: Option<i64>,
) -> Result<Option<(usize, usize)>, CoreError> {
    let own = graph.nodes.iter().filter_map(|n| n.dataset_index).max();
    let slices = result.dataset_slices.as_ref().map(|s| s.len().max(1));
    if let Some(asked) = dataset {
        let shown = slices.unwrap_or_else(|| datasets_shown(graph, result));
        let Some(d) = usize::try_from(asked).ok().filter(|d| *d < shown) else {
            let why = match slices {
                Some(n) => format!("dataset {asked} does not exist: the fit had {n}"),
                None => format!(
                    "the result does not show a dataset {asked}: a fit of one dataset has only dataset 0, and \
                     a result without dataset_slices (fit_fast, compact) does not say how many \
                     there were; use the result of fit"
                ),
            };
            return Err(refused(SpecErrorKind::DatasetIndexOutOfRange, why));
        };
        // The number only has to cover the nodes; those of another dataset do not count at `d`.
        let Some(covering) = own.unwrap_or(0).max(d).checked_add(1) else {
            return Err(refused(
                SpecErrorKind::DatasetIndexOutOfRange,
                "the dataset_index of a node is larger than any number of datasets",
            ));
        };
        return Ok(Some((d, slices.unwrap_or(covering))));
    }
    match slices {
        Some(1) => Ok(None),
        _ if own.is_some() => Err(refused(
            SpecErrorKind::InvalidOption,
            "a node of the graph belongs to one dataset; say with `dataset` whose curve is meant",
        )),
        _ => Ok(None),
    }
}

/// The variance of the noise at each of `n` points, `None` if it is not known.
fn noise_variance(
    result: &FitResultSpec,
    noise_model: NoiseModelKind,
    request: &BandsRequest<'_>,
    dataset: Option<usize>,
    n: usize,
) -> Result<Option<Vec<f64>>, CoreError> {
    if let Some(sigma) = request.sigma {
        if sigma.len() != 1 && sigma.len() != n {
            return Err(refused(
                SpecErrorKind::ShapeMismatch,
                format!("sigma has {} values for {n} points", sigma.len()),
            ));
        }
        if let Some(bad) = sigma.iter().find(|s| !(s.is_finite() && **s > 0.0)) {
            return Err(refused(
                SpecErrorKind::InvalidOption,
                format!("sigma must be positive and finite; got {bad}"),
            ));
        }
        return Ok(Some(
            (0..n).map(|i| sigma[i % sigma.len()].powi(2)).collect(),
        ));
    }
    let variance = match noise_model {
        // A new count is no normal variable around the curve, and at low counts far from one.
        NoiseModelKind::KnownSigma
        | NoiseModelKind::PartialSigma
        | NoiseModelKind::Poisson
        | NoiseModelKind::Banded => None,
        NoiseModelKind::ScaleFromResiduals => result.residual_variance,
        NoiseModelKind::PartialSigmaScaled | NoiseModelKind::ScalePerDataset => dataset
            .and_then(|d| result.dataset_slices.as_ref()?.get(d)?.noise_scale)
            .map(|scale| scale * scale),
    };
    Ok(variance.map(|v| vec![v; n]))
}

/// The curve of `graph` at the parameters of `result`, a fit of it, with the standard errors for its bands.
///
/// The curve at a point with operators in the graph depends on all points of the request, as in
/// [`spectrafit_graph::evaluate`].
///
/// # Errors
/// [`CoreError::Spec`] with kind `NoCovariance` when the result has no covariance for the free parameters or one
/// on an unknown noise level, `InvalidOption` for a
/// level outside `(0, 1)`, a result of another graph, a result without
/// [`FitResultSpec::noise_model`], a `sigma` that is no noise level, and a graph with nodes of one dataset where none
/// is named; `DatasetIndexOutOfRange`, `ShapeMismatch` and `DimensionalityMismatch`; and what
/// [`spectrafit_graph::jacobian`] refuses.
pub fn bands(
    graph: &FitGraphSpec,
    result: &FitResultSpec,
    request: &BandsRequest<'_>,
) -> Result<BandsSpec, CoreError> {
    let level = request.level;
    if !(level > 0.0 && level < 1.0) {
        return Err(SolverError::InvalidLevel(level).into());
    }
    spectrafit_graph::check_graph(graph)?;
    spectrafit_graph::check_dimensions(graph, Some((0, request.n_dims)))?;
    let noise_model = result.noise_model.ok_or_else(|| {
        refused(
            SpecErrorKind::InvalidOption,
            "the result does not say what its covariance assumes about the noise (noise_model); fit again",
        )
    })?;
    let covariance = usable_covariance(result, noise_model)?;
    let values: HashMap<String, f64> = result
        .parameters
        .iter()
        .map(|(name, p)| (name.clone(), p.value))
        .collect();
    let scope = scope(graph, result, request.dataset)?;
    let line = linearise(graph, &values, request.x, scope)?;
    if line.free != result.covariance_param_order {
        return Err(refused(
            SpecErrorKind::InvalidOption,
            format!(
                "the result is not from this graph: its free parameters are [{}], those of the graph [{}]",
                result.covariance_param_order.join(", "),
                line.free.join(", ")
            ),
        ));
    }
    let n = line.curve.len();
    let variance: Vec<f64> = (0..n)
        .map(|i| {
            let row: Vec<_> = line.jacobian.row(i).iter().copied().enumerate().collect();
            quadratic_form(&row, covariance).unwrap_or(f64::NAN)
        })
        .collect();
    let noise = noise_variance(result, noise_model, request, scope.map(|(d, _)| d), n)?;
    let covariance_scaled = !matches!(
        noise_model,
        NoiseModelKind::KnownSigma | NoiseModelKind::Poisson | NoiseModelKind::Banded
    );
    let quantile = request.quantile.unwrap_or(if covariance_scaled {
        QuantileFamily::T
    } else {
        QuantileFamily::Normal
    });
    // The square of a t variable is an F variable, that of a normal one a chi-square variable.
    let factor = match quantile {
        QuantileFamily::Normal => chi2_ppf(level, 1.0),
        QuantileFamily::T => f_ppf(level, 1.0, result.dof as f64),
    }
    .sqrt();
    Ok(BandsSpec {
        level,
        quantile,
        factor,
        dof: result.dof,
        covariance_scaled,
        curve: line.curve,
        sigma_prediction: noise.map(|s2| {
            variance
                .iter()
                .zip(s2)
                .map(|(v, s2)| (v + s2).sqrt())
                .collect()
        }),
        sigma_f: variance.into_iter().map(f64::sqrt).collect(),
    })
}
