//! The leverages and the weighted Jacobian of a fit, for diagnostics of influence.
//!
//! With `J_w` the Jacobian of the curve at the solution, its rows divided by the noise level of their
//! point, the leverage of a point is its diagonal entry of `H = J_w(J_wᵀJ_w)⁺J_wᵀ`: how far the
//! fitted value follows the measured one. Cook's distance of point `i` (Cook 1977) is
//! `r_i²·h_i / (p·s²·(1 − h_i)²)` for the residual `r_i`, the residual variance `s²` and `p` free
//! parameters.
//!
//! Both are computed once per [`crate::fit`] from the final result, and only when
//! [`FitOptionsSpec::return_leverage`] or [`FitOptionsSpec::return_jacobian`] asks for them. The derivatives are the
//! analytic ones whatever [`FitOptionsSpec::jacobian`] says, and the robust weights of `irls` are no
//! noise levels and not in the rows. With correlated noise the rows are those of `L⁻¹ J` ([`crate::noise`]), so that
//! `J_wᵀJ_w` is the inverse of the covariance as ever, and there are no leverages. A masked point has no part in the fit: its weight is
//! zero, and with it its row and its leverage.

use faer::Mat;
use spectrafit_types::{
    poisson_level, CoreError, FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec,
    NoiseModel, NoiseModelKind, SpecErrorKind,
};

use crate::covariance::{leverages, JacobianSource};
use crate::dispatch::point_major_x;
use crate::lm_problem::compile_scoped;
use crate::mask::MaskedRequest;
use crate::postfit::weighted_jacobian;

/// The largest Jacobian a result carries, in bytes of its numbers as doubles. As JSON text they take about 2.5 times as much.
pub const MAX_JACOBIAN_PAYLOAD_BYTES: usize = 1 << 24;

/// Refuse a request for more than a result can carry, before the fit of `n_free` parameters to `n_points` points.
///
/// # Errors
/// [`CoreError::PayloadTooLarge`] for a Jacobian above [`MAX_JACOBIAN_PAYLOAD_BYTES`], and
/// [`CoreError::Spec`] with kind `InvalidOption` for leverages of a fit with a ridge, whose fitted values do
/// not follow the data by `H`, and of one with correlated noise, where `H` is that of the whitened points and
/// has no row for a measured one.
pub(crate) fn check(
    options: &FitOptionsSpec,
    n_free: usize,
    n_points: usize,
    correlated: bool,
) -> Result<(), CoreError> {
    if options.return_leverage && correlated {
        return Err(CoreError::spec(
            SpecErrorKind::InvalidOption,
            "evaluation error: return_leverage needs independent points; with correlated noise a fitted \
             value also follows the neighbours of its point",
        ));
    }
    if options.return_leverage && options.ridge.is_some() {
        return Err(CoreError::spec(
            SpecErrorKind::InvalidOption,
            "evaluation error: return_leverage needs a fit without ridge",
        ));
    }
    let bytes = n_points
        .saturating_mul(n_free)
        .saturating_mul(size_of::<f64>());
    if options.return_jacobian && bytes > MAX_JACOBIAN_PAYLOAD_BYTES {
        return Err(CoreError::PayloadTooLarge {
            bytes,
            limit: MAX_JACOBIAN_PAYLOAD_BYTES,
        });
    }
    Ok(())
}

/// The noise level the fit gave each point of `datasets`, which hold the used points only: its σ, for a Poisson fit
/// the root of the curve, else the estimated scale of its dataset, else 1. `curve` has one value per point.
fn noise_levels(
    datasets: &[MeasurementSpec],
    result: &FitResultSpec,
    curve: impl Iterator<Item = f64>,
) -> Vec<f64> {
    if result.noise_model == Some(NoiseModelKind::Poisson) {
        return curve.map(poisson_level).collect();
    }
    let slices = result.dataset_slices.as_deref().unwrap_or_default();
    let level = |(d, ds): (usize, &MeasurementSpec)| match &ds.sigma {
        Some(sigma) => sigma.clone(),
        None => {
            let scale = slices.get(d).and_then(|slice| slice.noise_scale);
            vec![scale.unwrap_or(1.0); ds.y.len()]
        }
    };
    datasets.iter().enumerate().flat_map(level).collect()
}

/// Set what `options` ask for in `result`, the final result of the fit of `graph` to `datasets`, with one entry per
/// point. Both stay `None` when the Jacobian is not finite at the parameters of the result.
///
/// # Errors
/// Those of [`compile_scoped`].
pub(crate) fn attach(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    options: &FitOptionsSpec,
    result: &mut FitResultSpec,
) -> Result<(), CoreError> {
    let masked = MaskedRequest::new(datasets);
    let used = masked.as_ref().map_or(datasets, |m| &m.compacted);
    let cg = compile_scoped(graph, used)?;
    let x: Vec<f64> = used.iter().flat_map(point_major_x).collect();
    let left_out = datasets
        .iter()
        .flat_map(|ds| (0..ds.y.len()).map(|i| ds.mask.as_ref().is_some_and(|m| m[i])));
    let curve = result.best_fit.iter().zip(left_out.clone());
    let curve = curve.filter(|(_, out)| !out).map(|(&m, _)| m);
    let noise = NoiseModel::of(used);
    let levels = match noise.whitening() {
        Some(_) => noise.levels(used),
        None => noise_levels(used, result, curve),
    };
    let Some(mut j) = weighted_jacobian(&cg, &result.parameters, &x, &levels) else {
        return Ok(());
    };
    if let Some(whitening) = noise.whitening() {
        j.column_iter_mut()
            .for_each(|mut column| whitening.decorrelate_rows(column.as_mut_slice(), 1));
    }
    if j.iter().any(|v| !v.is_finite()) {
        return Ok(());
    }
    // The row of each point in `j`, `None` for a masked one.
    let mut next = 0;
    let rows: Vec<Option<usize>> = left_out
        .map(|left_out| {
            (!left_out).then(|| {
                next += 1;
                next - 1
            })
        })
        .collect();
    if options.return_leverage {
        let matrix = Mat::from_fn(j.nrows(), j.ncols(), |i, c| j[(i, c)]);
        let of_used = leverages(&matrix, JacobianSource::Analytic);
        let widen = |h: Vec<f64>| rows.iter().map(|row| row.map_or(0.0, |i| h[i])).collect();
        result.leverage = of_used.map(widen);
    }
    if options.return_jacobian {
        let row = |row: &Option<usize>| match row {
            Some(i) => j.row(*i).iter().copied().collect(),
            None => vec![0.0; j.ncols()],
        };
        result.jacobian = Some(rows.iter().map(row).collect());
    }
    Ok(())
}
