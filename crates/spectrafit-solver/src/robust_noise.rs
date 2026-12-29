//! The robust scales of an `irls` fit, one for each source of noise.
//!
//! The robust weight of a point is `w(u)` of its standardised residual `u`. What it is
//! standardised by depends on which datasets carry σ:
//!
//! | σ on | `noise_scale` | `u` with σ | `u` without σ |
//! |---|---|---|---|
//! | all | any | `r/(σ·s)` | |
//! | none | common, or one dataset | | `r/s` |
//! | some | any | `r/(σ·s)` | `r/s_d` |
//! | none | per dataset | | `r/s_d` |
//!
//! `s` is one scale ([`RobustLoss::scale`]) over all points it stands for: of `r/σ` over
//! every dataset with σ, whose ratios the σ state, or of `r` where all datasets share a noise
//! level. It takes up a common factor in the σ, so that a fixed limit does not call half of the
//! points outliers, and acts on the weights alone: the σ stay the noise in absolute units.
//! `s_d` is the scale of dataset `d` ([`robust_scale`]). A fit with `s_d` divides the points of `d` by
//! it, so the units of a dataset do not matter, as they do not for one with σ.
//!
//! # The loop over the scales
//! The `s_d` depend on the fit and the fit on them, as in [`crate::noise_scale`]. The
//! reweighting passes of `irls` update them with the weights ([`ScaleLoop`]), under the rules of that
//! module: its start scale, its limits on passes and evaluations, its refusals and its
//! warnings. It has no pass from the caller's start at the final scales, as `irls` has none.
//!
//! # Covariance with estimated scales
//! The fit solves `Σ_i c_i·ψ(u_i)·J_i/τ_i = 0`, with `τ_i` the level a point is divided by (its σ, or `s_d`) and
//! `c_i` constant within a source. To first order (Huber, *Robust Statistics*, Wiley 1981, ch. 7) its
//! covariance is `A⁻¹BA⁻¹` with
//!
//! `A = Σ_g a_g·J_gᵀT_g⁻²J_g`, `B = Σ_g b_g·J_gᵀT_g⁻²J_g`
//!
//! over the sources `g`: `a_g` the mean of `ψ'(u)`, `b_g = K_g²·Σψ(u)²/r_g`, the redundancy `r_g` and
//! Huber's `K_g = 1 + (1 − r_g/n_g)·var(ψ')/mean(ψ')²`. For one source this is the covariance of a fit
//! without σ ([`NoiseScale::Robust`](crate::covariance::NoiseScale::Robust)).
//!
//! The datasets with σ are one source with `T = σ`. The scatter of their residuals does not scale the
//! errors, so `s` is left out, and with it the correction for the points the fit took: `b = K²·Σψ(u)²/n`.
//! A mean over the source holds for each of its points only if a rejection does not depend on σ. A rejected point whose σ is
//! stated far too small would dominate `A` and `B` by its `1/σ²`, although it has no influence on the fit. So each
//! point with σ counts in both with its share `w_i/mean(w)` of the robust weights: 0 for a rejected point, and
//! 1 on average. The weights are not negative, so `A` has no negative eigenvalue, which it can have with `ψ'(u_i)` itself.
//! It is singular where every point that determines a parameter is rejected; that parameter then has no error.
//! Outliers raise `s` although the σ are right, and the errors are too small by about that factor.

use spectrafit_types::{
    CoreError, FitOptionsSpec, FitResultSpec, InputError, MeasurementSpec, NoiseModel,
    NoiseModelKind,
};

use crate::covariance::{redundancies, JacobianSource};
use crate::irls::{mad_scale, rms, RobustLoss, EXACT_FIT_SCALE_RATIO, RELATIVE_SCALE_FLOOR};
use crate::noise_scale::{
    largest_change, loop_evaluations, starting_scale, Extent, Progress, Spare, SETTLED,
};

/// The smallest scale of `r/σ`: `1e-12` of the range of `y` in units of the median σ, the largest over
/// the datasets with σ, at least the smallest normal number. The same for a dataset in other units.
pub(crate) fn given_scale_floor(datasets: &[MeasurementSpec]) -> f64 {
    let of_dataset = |ds: &MeasurementSpec| {
        let mut sigma = ds.sigma.clone().filter(|s| !s.is_empty())?;
        let middle = sigma.len() / 2;
        let (_, median, _) = sigma.select_nth_unstable_by(middle, f64::total_cmp);
        Some(RELATIVE_SCALE_FLOOR * (Extent::of(&ds.y).range / *median))
    };
    datasets
        .iter()
        .filter_map(of_dataset)
        .fold(f64::MIN_POSITIVE, f64::max)
}

/// The scale of a dataset without σ: the MAD scale of its `residuals`, raised by
/// `√(n/redundancy)` since a fit makes residuals smaller than the noise.
pub(crate) fn robust_scale(residuals: &[f64], redundancy: f64) -> f64 {
    mad_scale(residuals) * (residuals.len() as f64 / redundancy).sqrt()
}

/// The residuals as the weight function reads them.
pub(crate) struct Standardised {
    /// `u` of each point (module table).
    u: Vec<f64>,
    /// The scale `s` of the points with σ.
    pub(crate) given_scale: f64,
    /// Whether `s` is at its floor: the fit goes through more than half of the points with σ.
    given_collapsed: bool,
}

/// Standardise `residuals` with the levels of `noise`, which is not that of a common scale.
pub(crate) fn standardised(
    loss: &RobustLoss,
    datasets: &[MeasurementSpec],
    noise: &NoiseModel,
    residuals: &[f64],
) -> Standardised {
    let levels = noise.levels(datasets);
    let mut u: Vec<f64> = residuals.iter().zip(&levels).map(|(r, t)| r / t).collect();
    let given = has_sigma(datasets);
    let of_given: Vec<f64> = u
        .iter()
        .zip(&given)
        .filter_map(|(z, given)| given.then_some(*z))
        .collect();
    let scale = loss.scale(&of_given);
    for (z, _) in u.iter_mut().zip(&given).filter(|(_, given)| **given) {
        *z /= scale;
    }
    Standardised {
        u,
        given_scale: scale,
        given_collapsed: scale <= loss.scale_floor,
    }
}

/// Per point, whether its dataset carries σ.
fn has_sigma(datasets: &[MeasurementSpec]) -> Vec<bool> {
    let of_dataset = |ds: &MeasurementSpec| vec![ds.sigma.is_some(); ds.y.len()];
    datasets.iter().flat_map(of_dataset).collect()
}

/// The robust weight of each point at `residuals` (module table).
pub(crate) fn weights(
    loss: &RobustLoss,
    datasets: &[MeasurementSpec],
    noise: &NoiseModel,
    residuals: &[f64],
) -> Vec<f64> {
    if noise.kind() == NoiseModelKind::ScaleFromResiduals {
        return loss.weights(residuals);
    }
    let at = standardised(loss, datasets, noise, residuals);
    at.u.iter().map(|&u| loss.weight_fn.weight(u)).collect()
}

/// What the result of a pass with estimated scales reports about the noise.
pub(crate) struct EndPointNoise {
    /// The scales of the residuals at the end point, not those the pass ran at.
    pub(crate) noise: NoiseModel,
    /// The redundancy of each dataset: its points less their leverages at the noise levels of the pass,
    /// without the robust weights.
    pub(crate) redundancy: Vec<f64>,
    /// `√a/τ` per point: the rows of the Jacobian times it give `A` (module docs).
    pub(crate) row: Vec<f64>,
    /// `√(b/a)` per point.
    pub(crate) spread: Vec<f64>,
}

/// The noise at the end point of a pass that ran at the levels of `noise`, from its `residuals` and the
/// unweighted Jacobian `j` (`None` without a free parameter).
///
/// `None` when a scale cannot be computed: the Jacobian or a residual is not finite, or a scale
/// is 0 or overflows.
pub(crate) fn at_end_point(
    loss: &RobustLoss,
    datasets: &[MeasurementSpec],
    noise: &NoiseModel,
    residuals: &[f64],
    j: Option<(&faer::Mat<f64>, JacobianSource)>,
) -> Option<EndPointNoise> {
    let points: Vec<usize> = datasets.iter().map(|ds| ds.y.len()).collect();
    let redundancy = match j {
        None => points.iter().map(|&n| n as f64).collect(),
        Some((j, source)) => {
            let level = noise.levels(datasets);
            let divided = faer::Mat::from_fn(j.nrows(), j.ncols(), |i, c| j[(i, c)] / level[i]);
            redundancies(&divided, &points, source)?
        }
    };
    let ranges = ranges(&points);
    let scales: Vec<f64> = ranges
        .iter()
        .zip(&redundancy)
        .map(|(range, &spare)| robust_scale(&residuals[range.clone()], spare))
        .collect();
    let usable =
        |(ds, s): (&MeasurementSpec, &f64)| ds.sigma.is_some() || (s.is_finite() && *s > 0.0);
    if !datasets.iter().zip(&scales).all(usable) {
        return None;
    }
    let noise = NoiseModel::with_scales(datasets, &scales);
    let (row, spread) = sandwich(loss, datasets, &noise, residuals, &redundancy);
    Some(EndPointNoise {
        noise,
        redundancy,
        row,
        spread,
    })
}

/// The range of points of each dataset.
fn ranges(points: &[usize]) -> Vec<std::ops::Range<usize>> {
    let mut start = 0;
    let of_dataset = |&n: &usize| {
        start += n;
        start - n..start
    };
    points.iter().map(of_dataset).collect()
}

/// `√a/τ`, with σ times the root of the share of the point, and `√(b/a)` of each point (module docs). Where the scale of the points with σ has
/// vanished, `ψ` means nothing and they count with their robust weights, `√w/σ` and 1.
fn sandwich(
    loss: &RobustLoss,
    datasets: &[MeasurementSpec],
    noise: &NoiseModel,
    residuals: &[f64],
    redundancy: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let at = standardised(loss, datasets, noise, residuals);
    let level = noise.levels(datasets);
    let given = has_sigma(datasets);
    let points: Vec<usize> = datasets.iter().map(|ds| ds.y.len()).collect();
    let mut row: Vec<f64> = level.iter().map(|t| 1.0 / t).collect();
    let mut spread = vec![1.0; row.len()];
    let mut set = |source: &[usize], taken: f64, divisor: f64| {
        let n = source.len() as f64;
        let psi_prime = |i: &usize| loss.weight_fn.psi_prime(at.u[*i]);
        let mean = source.iter().map(psi_prime).sum::<f64>() / n;
        let var = source
            .iter()
            .map(|i| (psi_prime(i) - mean).powi(2))
            .sum::<f64>()
            / n;
        let k = 1.0 + taken / n * var / (mean * mean);
        let psi2: f64 = source
            .iter()
            .map(|&i| loss.weight_fn.psi(at.u[i]).powi(2))
            .sum();
        for &i in source {
            row[i] *= mean.sqrt();
            spread[i] = k * (psi2 / divisor / mean).sqrt();
        }
    };
    let with_sigma: Vec<usize> = (0..given.len()).filter(|&i| given[i]).collect();
    let mut taken_with_sigma = 0.0;
    for ((ds, range), &spare) in datasets.iter().zip(ranges(&points)).zip(redundancy) {
        let taken = range.len() as f64 - spare;
        if ds.sigma.is_some() {
            taken_with_sigma += taken;
        } else {
            set(&range.collect::<Vec<_>>(), taken, spare);
        }
    }
    if !at.given_collapsed && !with_sigma.is_empty() {
        set(&with_sigma, taken_with_sigma, with_sigma.len() as f64);
    }
    let weight = |i: usize| loss.weight_fn.weight(at.u[i]);
    let mean = if at.given_collapsed {
        1.0
    } else {
        with_sigma.iter().map(|&i| weight(i)).sum::<f64>() / with_sigma.len() as f64
    };
    for &i in &with_sigma {
        row[i] *= (weight(i) / mean).sqrt();
    }
    (row, spread)
}

/// The scales of the datasets without σ over the passes of one fit.
pub(crate) struct ScaleLoop {
    /// The noise levels of the next pass.
    pub(crate) noise: NoiseModel,
    scales: Vec<f64>,
    progress: Progress,
    /// Evaluations left, of the model and of the Jacobian together; not known before the first pass.
    left: Option<usize>,
    max_iterations: u64,
}

impl ScaleLoop {
    /// The loop for `datasets`, or `None` when the request has no scale per dataset
    /// ([`NoiseModel::estimates_scales`]).
    pub(crate) fn start(datasets: &[MeasurementSpec], options: &FitOptionsSpec) -> Option<Self> {
        if !NoiseModel::estimates_scales(datasets, options.noise_scale) {
            return None;
        }
        let scales: Vec<f64> = datasets.iter().map(|ds| starting_scale(&ds.y)).collect();
        Some(Self {
            noise: NoiseModel::with_scales(datasets, &scales),
            scales,
            progress: Progress::new(),
            left: None,
            max_iterations: options.max_iterations,
        })
    }

    /// Take the scales from the result of a pass. Returns their largest relative change in units of the
    /// one at which they count as settled, or `None` when a scale cannot be computed.
    ///
    /// # Errors
    /// [`InputError::TooFewSparePoints`] and [`InputError::ExactRobustFit`], as [`refused`] says.
    pub(crate) fn advance(
        &mut self,
        datasets: &[MeasurementSpec],
        result: &FitResultSpec,
    ) -> Result<Option<f64>, CoreError> {
        let n_free = result.covariance_param_order.len();
        let budget = self
            .left
            .unwrap_or(loop_evaluations(self.max_iterations, n_free));
        let evaluations = |n: Option<u64>| n.unwrap_or(1) as usize;
        let cost = evaluations(result.n_func_evals) + evaluations(result.n_jac_evals);
        self.left = Some(budget.saturating_sub(cost));
        let slices = result.dataset_slices.as_deref().unwrap_or_default();
        let mut next = self.scales.clone();
        for (d, (ds, slice)) in datasets.iter().zip(slices).enumerate() {
            if ds.sigma.is_some() {
                continue;
            }
            let (Some(rss), Some(spare)) = (slice.rss, slice.redundancy) else {
                return Ok(None);
            };
            if !rss.is_finite() {
                return Ok(None);
            }
            if let Some(refusal) = refused(d, ds, &slice.residuals, spare) {
                return Err(refusal.into());
            }
            next[d] = robust_scale(&slice.residuals, spare);
            if !(next[d].is_finite() && next[d] > 0.0) {
                return Ok(None);
            }
        }
        let change = largest_change(&self.scales, &next) / SETTLED;
        self.noise = NoiseModel::with_scales(datasets, &next);
        self.scales = next;
        Ok(Some(change))
    }

    /// Whether the evaluations are used up.
    pub(crate) fn is_spent(&self) -> bool {
        self.left == Some(0)
    }

    /// Note the `change` of a pass; whether the loop comes no closer to an end.
    pub(crate) fn stalled(&mut self, change: f64) -> bool {
        self.progress.stalled(change)
    }
}

/// The refusal of dataset `d` without σ, if its `residuals` with `spare` spare points give no scale.
///
/// There is none without a spare point. The fit is exact when it goes through more than half of the
/// points: the scale is at most [`Extent::exact_fit_scale`], or at most [`EXACT_FIT_SCALE_RATIO`] of the root
/// mean square of the residuals. It would give the dataset all the weight.
fn refused(d: usize, ds: &MeasurementSpec, residuals: &[f64], spare: f64) -> Option<InputError> {
    let spare = Spare::new(d, spare, ds.y.len());
    if spare.is_none() {
        return Some(spare.too_few());
    }
    let scale = mad_scale(residuals);
    let exact = scale <= Extent::of(&ds.y).exact_fit_scale()
        || scale <= EXACT_FIT_SCALE_RATIO * rms(residuals);
    exact.then(|| {
        if spare.is_below(crate::noise_scale::MIN_SPARE_POINTS) {
            spare.too_few()
        } else {
            InputError::ExactRobustFit { dataset: d }
        }
    })
}

#[cfg(test)]
#[path = "robust_noise_tests.rs"]
mod tests;
