//! The goodness-of-fit statistics of a result, one set of formulas for every
//! solver.
//!
//! A solver hands over the model at its end point and the number of free
//! parameters; what it minimised and how it got there do not matter. The count
//! holds every free parameter, the linear ones of variable projection included:
//! projecting them out changes the algorithm, neither the model nor the maximum
//! of its likelihood.
//!
//! # AIC and BIC
//! Both are the Gaussian deviance, `−2 ln L` at the fit without the constants
//! that depend on the data and the given σ only, plus a penalty for the free
//! parameters. With σ on every dataset the deviance is χ². Without it the noise
//! level is estimated from the residuals, and the deviance is `n·ln(rss/n)`, as in
//! lmfit. The estimated noise level is **not** counted as a parameter, as in lmfit. So
//! AIC and BIC compare only between fits of the same data with the same noise
//! model.
//!
//! # Counts
//! With the Poisson objective ([`NoiseModelKind::Poisson`]) χ² is the deviance of the counts
//! ([`poisson_deviance`](crate::types::poisson_deviance)). The variance of a point is the curve, so nothing about the
//! noise is estimated.
//!
//! # Correlated noise
//! With a covariance matrix of the noise ([`NoiseModelKind::Banded`]) χ² is the sum of squares of the whitened
//! residuals ([`crate::noise`]). The determinant of the matrix depends on the data only, and the deviance leaves it
//! out like the other such constants.
//!
//! # A noise scale per dataset
//! A dataset without σ can have a noise level of its own, `s = √(rss/r)` with its
//! redundancy `r`, the points less their leverages. A parameter on a bound takes its
//! share of them like a free one, as it counts in `dof`. [`NoiseModel`] carries these
//! scales beside the data, never as a σ in them, so that every formula can tell an
//! estimate from a measurement error. The deviance is then the sum over the datasets,
//! χ² of those with σ and `n·ln(rss/n)` of each of the others: the likelihood
//! with every unknown noise level at its best value, which is `rss/n` and not `s²`.
//! Fits compare by it. χ² at the estimated scales would not do: it is the redundancy,
//! whatever the fit.

use crate::noise::Whitening;
use crate::types::{
    residual_sum_of_squares, DatasetSliceSpec, FitResultSpec, MeasurementSpec, NoiseModelKind,
    NoiseScaleMode,
};

/// Smallest RSS the deviance of a common scale takes the logarithm of, so that a
/// perfect fit stays finite.
const RSS_FLOOR: f64 = 1e-30;

/// What a fit takes for the noise of its data: the σ of the request, and a scale
/// for each dataset whose noise level is estimated.
#[derive(Debug, Clone, PartialEq)]
pub struct NoiseModel {
    kind: NoiseModelKind,
    /// One entry per dataset, `None` for one that carries σ; empty without
    /// estimated scales.
    scales: Vec<Option<f64>>,
    /// What removes the correlation of [`NoiseModelKind::Banded`], `None` for every other kind.
    whitening: Option<Whitening>,
}

/// The smallest variance a point of a Poisson fit is given. It only keeps the weight of an empty bin finite
/// where the curve is 0, as on a background held at its bound 0.
pub const LEAST_POISSON_VARIANCE: f64 = 1e-30;

/// The noise level of a count around the mean `curve`: its root.
#[must_use]
pub fn poisson_level(curve: f64) -> f64 {
    curve.max(LEAST_POISSON_VARIANCE).sqrt()
}

impl NoiseModel {
    /// The noise of counts that follow a Poisson distribution around the curve.
    #[must_use]
    pub fn poisson() -> Self {
        Self {
            kind: NoiseModelKind::Poisson,
            scales: Vec::new(),
            whitening: None,
        }
    }

    /// The noise of `datasets` without an estimated scale per dataset.
    #[must_use]
    pub fn of(datasets: &[MeasurementSpec]) -> Self {
        Self {
            kind: NoiseModelKind::of(datasets),
            scales: Vec::new(),
            whitening: Whitening::of(datasets),
        }
    }

    /// The noise of `datasets` with the estimated `scales`, one entry per dataset. The
    /// entry of a dataset that carries σ is not used.
    #[must_use]
    pub fn with_scales(datasets: &[MeasurementSpec], scales: &[f64]) -> Self {
        debug_assert_eq!(datasets.len(), scales.len());
        let given = |ds: &MeasurementSpec| ds.sigma.is_some();
        Self {
            kind: if datasets.iter().any(given) {
                NoiseModelKind::PartialSigmaScaled
            } else {
                NoiseModelKind::ScalePerDataset
            },
            scales: datasets
                .iter()
                .zip(scales)
                .map(|(ds, &s)| (!given(ds)).then_some(s))
                .collect(),
            whitening: None,
        }
    }

    /// Whether a fit of `datasets` estimates a scale per dataset:
    ///
    /// | σ on | datasets | `mode` | estimates |
    /// |---|---|---|---|
    /// | all | any | any | no |
    /// | some | 2 or more | any | yes |
    /// | none | 1 | any | no, its scale is the common one |
    /// | none | 2 or more | common | no |
    /// | none | 2 or more | per dataset | yes |
    #[must_use]
    pub fn estimates_scales(datasets: &[MeasurementSpec], mode: NoiseScaleMode) -> bool {
        match NoiseModelKind::of(datasets) {
            NoiseModelKind::PartialSigma => true,
            NoiseModelKind::ScaleFromResiduals => {
                mode == NoiseScaleMode::PerDataset && datasets.len() > 1
            }
            _ => false,
        }
    }

    /// The key of this noise model.
    #[must_use]
    pub fn kind(&self) -> NoiseModelKind {
        self.kind
    }

    /// The estimated scale of dataset `index`, if it has one.
    #[must_use]
    pub fn scale(&self, index: usize) -> Option<f64> {
        self.scales.get(index).copied().flatten()
    }

    /// Whether the fit divides residuals by a noise level, given or estimated.
    #[must_use]
    pub fn is_weighted(&self) -> bool {
        match self.kind {
            NoiseModelKind::ScaleFromResiduals => false,
            NoiseModelKind::KnownSigma
            | NoiseModelKind::PartialSigma
            | NoiseModelKind::PartialSigmaScaled
            | NoiseModelKind::ScalePerDataset
            | NoiseModelKind::Poisson
            | NoiseModelKind::Banded => true,
        }
    }

    /// The noise level per point over all `datasets` in order: the given σ, else
    /// the estimated scale of the dataset, else 1. Those of [`NoiseModelKind::Poisson`] depend on
    /// the curve ([`poisson_level`]) and are not here. A point with correlated noise has the pivot of the
    /// [`BandedFactor`](crate::noise::BandedFactor), and residuals divided by these levels are independent only
    /// after [`whitening`](Self::whitening); NaN for a covariance that has no factor.
    #[must_use]
    pub fn levels(&self, datasets: &[MeasurementSpec]) -> Vec<f64> {
        datasets
            .iter()
            .enumerate()
            .flat_map(|(d, ds)| match (&ds.sigma, &ds.noise) {
                (Some(sigma), None) => sigma.clone(),
                (None, None) => vec![self.scale(d).unwrap_or(1.0); ds.y.len()],
                (_, Some(_)) => match self.whitening.as_ref().and_then(|w| w.factor(d)) {
                    Some(factor) => factor.pivots().collect(),
                    None => vec![f64::NAN; ds.y.len()],
                },
            })
            .collect()
    }

    /// What removes the correlation of the noise, `None` when it has none.
    #[must_use]
    pub fn whitening(&self) -> Option<&Whitening> {
        self.whitening.as_ref()
    }
}

/// The scalar goodness-of-fit statistics of a result.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitStatistics {
    /// Residual sum of squares `Σ(ŷ − y)²`.
    pub rss: f64,
    /// χ² under the noise model of the fit ([`NoiseModelKind::chi2`]).
    pub chi2: f64,
    /// `1 − rss/Σ(y − ȳ)²`.
    pub r_squared: f64,
    /// `χ²/dof`, or χ² over the redundancy of the datasets that carry σ
    /// (at least 1) when the others have estimated scales.
    pub reduced_chi2: f64,
    /// `rss/(n_total − n_free)` where no dataset carries σ, the points are no counts and one is to spare
    /// ([`FitResultSpec::residual_variance`]).
    pub residual_variance: Option<f64>,
    /// Akaike information criterion.
    pub aic: f64,
    /// Bayesian information criterion.
    pub bic: f64,
    /// `max(n_total − n_free, 1)`.
    pub dof: i64,
    /// What χ² and the deviance assume about the noise.
    pub noise_model: NoiseModelKind,
}

impl FitStatistics {
    /// The statistics of `best_fit`, the model at every point of `datasets` in
    /// order, for a fit with `n_free` free parameters.
    ///
    /// `datasets` are the caller's, without masked points, and `noise` is the noise
    /// model of the fit; weights a solver adds of its own, as `irls` does, do not
    /// belong in either.
    ///
    /// `redundancy` is that of each dataset. Only the reduced χ² of
    /// [`NoiseModelKind::PartialSigmaScaled`] reads it, and is NaN without.
    ///
    /// `tolerance` is that of the solver ([`FitOptionsSpec::effective_tolerance`](crate::types::FitOptionsSpec::effective_tolerance)).
    /// Only the R² of constant data reads it.
    #[must_use]
    pub fn of_fit(
        datasets: &[MeasurementSpec],
        best_fit: &[f64],
        n_free: usize,
        noise: &NoiseModel,
        redundancy: Option<&[f64]>,
        tolerance: f64,
    ) -> Self {
        let kind = noise.kind();
        let n_total = datasets.iter().map(|ds| ds.y.len()).sum();
        let rss = residual_sum_of_squares(datasets, best_fit);
        let chi2 = kind.chi2(datasets, best_fit);
        let common = Self::new(
            kind,
            rss,
            chi2,
            deviance(datasets, best_fit, kind),
            n_total,
            n_free,
            r_squared(datasets, rss, tolerance),
        );
        if kind != NoiseModelKind::PartialSigmaScaled {
            return common;
        }
        let spare = redundancy.map_or(f64::NAN, |r| {
            let given = datasets.iter().zip(r).filter(|(ds, _)| ds.sigma.is_some());
            given.map(|(_, r)| r).sum::<f64>()
        });
        Self {
            // `clamp` keeps the NaN of an unknown redundancy, `max` would not.
            reduced_chi2: chi2 / spare.clamp(1.0, f64::INFINITY),
            ..common
        }
    }

    /// The statistics of a fit with residual sum of squares `rss`, and `chi2` and
    /// `deviance` under `noise_model`. AIC and BIC are the deviance plus
    /// `2·n_free` and `n_free·ln(n_total)`.
    ///
    /// The values may be non-finite for degenerate inputs (`n_total = 0`, an
    /// infinite `rss`); the caller reports
    /// [`non_finite_as_nan`](Self::non_finite_as_nan).
    ///
    /// # Arguments
    /// * `n_total` — number of points the fit used, over all datasets.
    /// * `n_free`  — number of free parameters; `dof = max(n_total − n_free, 1)`.
    /// * `r_squared` — see [`r_squared`].
    fn new(
        noise_model: NoiseModelKind,
        rss: f64,
        chi2: f64,
        deviance: f64,
        n_total: usize,
        n_free: usize,
        r_squared: f64,
    ) -> Self {
        let spare = n_total as i64 - n_free as i64;
        let dof = spare.max(1);
        let one_level = !noise_model.has_given_sigma() && noise_model != NoiseModelKind::Poisson;
        let residual_variance = (one_level && spare > 0).then_some(rss / spare as f64);
        Self {
            rss,
            chi2,
            r_squared,
            reduced_chi2: chi2 / dof as f64,
            residual_variance,
            aic: deviance + 2.0 * n_free as f64,
            bic: deviance + n_free as f64 * (n_total as f64).ln(),
            dof,
            noise_model,
        }
    }

    /// The statistics `result` carries. One stored without a noise model reads as
    /// [`NoiseModelKind::ScaleFromResiduals`], the only rule there was then.
    #[must_use]
    pub fn of_result(result: &FitResultSpec) -> Self {
        Self {
            rss: result.rss,
            chi2: result.chi2,
            r_squared: result.r_squared,
            reduced_chi2: result.reduced_chi2,
            residual_variance: result.residual_variance,
            aic: result.aic,
            bic: result.bic,
            dof: result.dof,
            noise_model: result
                .noise_model
                .unwrap_or(NoiseModelKind::ScaleFromResiduals),
        }
    }

    /// Write the statistics into `result`.
    pub fn store(self, result: &mut FitResultSpec) {
        result.rss = self.rss;
        result.chi2 = self.chi2;
        result.r_squared = self.r_squared;
        result.reduced_chi2 = self.reduced_chi2;
        result.residual_variance = self.residual_variance;
        result.aic = self.aic;
        result.bic = self.bic;
        result.dof = self.dof;
        result.noise_model = Some(self.noise_model);
    }

    /// Whether every statistic is finite; a result with one that is not never
    /// reports success.
    #[must_use]
    pub fn all_finite(&self) -> bool {
        [
            self.rss,
            self.chi2,
            self.r_squared,
            self.reduced_chi2,
            self.aic,
            self.bic,
        ]
        .iter()
        .all(|v| v.is_finite())
    }

    /// The statistics as reported: NaN, which the JSON writes as `null` and
    /// the Python `FitResult` reads back as NaN, for each one that is not
    /// finite.
    ///
    /// This happens when the model is NaN or ±∞ at a point the fit used (e.g.
    /// a start at which it is not defined, stop reason `numerical_error`).
    /// Every statistic is NaN when `rss` is not finite, and those formed from
    /// χ² when χ² is not, even where their formula would give a number (the
    /// deviance raises the RSS to 1e-30, and `f64::max` drops a NaN). NaN is the
    /// one representation of every case (NaN, +∞, −∞), so a reader tests
    /// `is_finite` only. A neutral number such as 0.0 is not used: it reads
    /// as a perfect fit.
    #[must_use]
    pub fn non_finite_as_nan(self) -> Self {
        let nan_unless = |defined: bool, v: f64| {
            if defined && v.is_finite() {
                v
            } else {
                f64::NAN
            }
        };
        let rss = self.rss.is_finite();
        let chi2 = rss && self.chi2.is_finite();
        Self {
            rss: nan_unless(rss, self.rss),
            chi2: nan_unless(chi2, self.chi2),
            r_squared: nan_unless(rss, self.r_squared),
            reduced_chi2: nan_unless(chi2, self.reduced_chi2),
            residual_variance: self.residual_variance.filter(|v| v.is_finite()),
            aic: nan_unless(chi2, self.aic),
            bic: nan_unless(chi2, self.bic),
            ..self
        }
    }
}

/// `n·ln(rss/n)`, the Gaussian deviance of `n` points whose common noise level is
/// estimated from them, with `rss` raised to `floor`.
fn scaled_deviance(rss: f64, n: usize, floor: f64) -> f64 {
    n as f64 * (rss.max(floor) / n as f64).ln()
}

/// The Gaussian deviance of `best_fit` (over all `datasets` in order) under the
/// noise model `kind`, every unknown noise level at the value that maximises the
/// likelihood at these parameters; constants of the data and the given σ left out.
///
/// A common scale keeps the floor of [`RSS_FLOOR`], in the unit of `y` squared. With a scale
/// per dataset the unit of a dataset must not matter, and a noise of 1e-16 is as good as any
/// other, so only an RSS of 0 is raised, to the smallest normal number.
#[must_use]
pub fn deviance(datasets: &[MeasurementSpec], best_fit: &[f64], kind: NoiseModelKind) -> f64 {
    let chi2 = || kind.chi2(datasets, best_fit);
    match kind {
        NoiseModelKind::KnownSigma | NoiseModelKind::Poisson | NoiseModelKind::Banded => chi2(),
        NoiseModelKind::ScaleFromResiduals | NoiseModelKind::PartialSigma => {
            let points = datasets.iter().map(|ds| ds.y.len()).sum();
            scaled_deviance(chi2(), points, RSS_FLOOR)
        }
        NoiseModelKind::PartialSigmaScaled | NoiseModelKind::ScalePerDataset => {
            let mut offset = 0;
            let mut total = 0.0;
            for ds in datasets {
                let end = offset + ds.y.len();
                let part = (std::slice::from_ref(ds), &best_fit[offset..end]);
                total += match ds.sigma {
                    Some(_) => NoiseModelKind::KnownSigma.chi2(part.0, part.1),
                    None => {
                        let rss = residual_sum_of_squares(part.0, part.1);
                        scaled_deviance(rss, ds.y.len(), f64::MIN_POSITIVE)
                    }
                };
                offset = end;
            }
            total
        }
    }
}

/// Per-dataset best-fit/residual/χ² slices, populated only for multi-dataset
/// fits (`None` for a single dataset). χ² follows the noise model of the
/// whole fit, so the slices add up to the total, except for a dataset with an
/// estimated scale beside others with σ ([`DatasetSliceSpec::chi2`]).
///
/// `redundancy` is that of each dataset, and reported with the scale and the RSS
/// when `noise` has estimated scales.
#[must_use]
pub fn dataset_slices(
    datasets: &[MeasurementSpec],
    best_fit: &[f64],
    noise: &NoiseModel,
    redundancy: Option<&[f64]>,
) -> Option<Vec<DatasetSliceSpec>> {
    if datasets.len() <= 1 {
        return None;
    }
    let scaled = noise.kind().has_estimated_scales();
    let mut offset = 0usize;
    let slices: Vec<DatasetSliceSpec> = datasets
        .iter()
        .enumerate()
        .map(|(d, ds)| {
            let n = ds.y.len();
            let bf_slice = best_fit[offset..offset + n].to_vec();
            let rss = || residual_sum_of_squares(std::slice::from_ref(ds), &bf_slice);
            let ds_chi2 = match (noise.kind(), noise.scale(d)) {
                (NoiseModelKind::PartialSigmaScaled, Some(scale)) => rss() / (scale * scale),
                (kind, _) => kind.chi2(std::slice::from_ref(ds), &bf_slice),
            };
            let ds_rss = scaled.then(rss);
            let res_slice: Vec<f64> =
                ds.y.iter()
                    .zip(bf_slice.iter())
                    .map(|(obs, pred)| obs - pred)
                    .collect();
            offset += n;
            DatasetSliceSpec {
                label: ds.label.clone(),
                n_points: n,
                best_fit: bf_slice,
                residuals: res_slice,
                chi2: ds_chi2,
                n_points_used: Some(n),
                mask: None,
                noise_scale: noise.scale(d),
                redundancy: redundancy
                    .filter(|_| scaled)
                    .and_then(|r| r.get(d).copied()),
                rss: ds_rss,
            }
        })
        .collect();
    Some(slices)
}

/// The rounding of data, relative to their size.
const ROUNDING: f64 = 64.0 * f64::EPSILON;

/// The largest distance from constant data, relative to their size, that still counts as meeting them. A fit with
/// a loose tolerance ends far closer than the tolerance: within 1e-8 of the data for one of 1e-4.
const FARTHEST: f64 = 1e-6;

/// `1 − rss/Σ(y − ȳ)²`: how much better the curve is than the best constant.
///
/// Data without scatter leave nothing to explain, and `Σ(y − ȳ)²` is the rounding error of the mean. A curve
/// that meets such data has 1, every other one 0. It meets them within the `tolerance` of the solver, root mean square
/// and relative to their size, but at least within rounding and at most within [`FARTHEST`]. Only the curve 0 meets
/// zeros.
fn r_squared(datasets: &[MeasurementSpec], rss: f64, tolerance: f64) -> f64 {
    if !is_constant(datasets) {
        let total = total_sum_of_squares(datasets);
        // The squares of data below about 1e-162 are 0; then there is nothing to compare with.
        return if total > 0.0 { 1.0 - rss / total } else { 1.0 };
    }
    let limit = tolerance.clamp(ROUNDING, FARTHEST);
    let energy: f64 = datasets.iter().flat_map(|ds| &ds.y).map(|v| v * v).sum();
    if rss.is_nan() {
        f64::NAN
    } else if rss <= limit.powi(2) * energy {
        1.0
    } else {
        0.0
    }
}

/// Whether all points of `datasets` have one value to rounding; also when there is no point.
fn is_constant(datasets: &[MeasurementSpec]) -> bool {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in datasets.iter().flat_map(|ds| &ds.y) {
        (lo, hi) = (lo.min(v), hi.max(v));
    }
    hi - lo <= ROUNDING * lo.abs().max(hi.abs())
}

/// `Σ(y − ȳ)²` over every point of `datasets`, with one mean for all of them.
fn total_sum_of_squares(datasets: &[MeasurementSpec]) -> f64 {
    let y = || datasets.iter().flat_map(|ds| &ds.y);
    let mean = y().sum::<f64>() / y().count().max(1) as f64;
    y().map(|v| (v - mean).powi(2)).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::poisson_deviance;

    const NOISE_MODELS: [NoiseModelKind; 7] = NoiseModelKind::ALL;

    /// [`FitStatistics::new`] for one dataset, whose deviance is χ² with a known σ
    /// and `n·ln(rss/n)` otherwise.
    fn of_sums(
        kind: NoiseModelKind,
        rss: f64,
        chi2: f64,
        n_total: usize,
        n_free: usize,
        ss_tot: f64,
    ) -> FitStatistics {
        let deviance = match kind {
            NoiseModelKind::KnownSigma | NoiseModelKind::Poisson | NoiseModelKind::Banded => chi2,
            _ => scaled_deviance(rss, n_total, RSS_FLOOR),
        };
        FitStatistics::new(
            kind,
            rss,
            chi2,
            deviance,
            n_total,
            n_free,
            1.0 - rss / ss_tot,
        )
    }

    /// The statistics in a fixed order, for comparisons field by field.
    fn fields(s: &FitStatistics) -> [f64; 6] {
        [s.rss, s.chi2, s.r_squared, s.reduced_chi2, s.aic, s.bic]
    }

    /// A statistic that is not finite is reported as NaN (`null` in the JSON,
    /// read back as NaN) and fails the result, never as a number that looks
    /// like a fit. Three degenerate inputs give non-finite values:
    ///
    /// 1. `n_total = 0`: BIC holds `0 · ln 0`, NaN.
    /// 2. an infinite RSS: every statistic is infinite.
    /// 3. an infinite RSS and total sum of squares: R² is `1 − inf/inf`, NaN.
    #[test]
    fn statistics_are_finite_or_nan_with_failure() {
        let inf = f64::INFINITY;
        let cases = [
            ("n_total=0", 0.5, 0, 0, 1.0),
            ("rss=inf", inf, 10, 2, 1.0),
            ("rss=inf,ss_tot=inf", inf, 10, 2, inf),
        ];
        for noise_model in NOISE_MODELS {
            for (name, rss, n_total, n_free, ss_tot) in cases {
                let raw = of_sums(noise_model, rss, rss, n_total, n_free, ss_tot);
                assert!(
                    !raw.all_finite(),
                    "{name}: {raw:?} must hold a non-finite value"
                );
                let reported = raw.non_finite_as_nan();
                for (raw_v, v) in fields(&raw).iter().zip(fields(&reported)) {
                    if rss.is_finite() && raw_v.is_finite() {
                        assert_eq!(v.to_bits(), raw_v.to_bits(), "{name}: value changed");
                    } else {
                        assert!(v.is_nan(), "{name}: non-finite must be NaN, got {v}");
                    }
                }
            }
            let healthy = of_sums(noise_model, 0.25, 40.0, 50, 3, 10.0);
            assert!(healthy.all_finite());
            assert_eq!(healthy.non_finite_as_nan(), healthy);
        }
    }

    /// Constant data: 1 for a curve that meets them, 0 for any other, whatever the level and the
    /// number of points. Data that scatter by more than rounding keep the definition.
    #[test]
    fn r_squared_of_constant_data_is_one_or_zero() {
        let data = |y: Vec<f64>| vec![spec(&y, None)];
        for level in [0.0, 0.1, 0.3, -2.0, 1e3, 1e-200] {
            for n in [1, 101, 100_000] {
                let flat = data(vec![level; n]);
                assert_eq!(r_squared(&flat, 0.0, 1e-12), 1.0, "{level} {n}");
                let size = if level == 0.0 { 1.0 } else { level * level };
                if size > 0.0 {
                    let misfit = 1e-20 * size * n as f64;
                    assert_eq!(r_squared(&flat, misfit, 1e-12), 0.0, "{level} {n}");
                }
                assert!(r_squared(&flat, f64::NAN, 1e-12).is_nan());
            }
        }
        let within = data(vec![1.0, 1.0 + 60.0 * f64::EPSILON]);
        assert_eq!(r_squared(&within, 1.0, 1e-12), 0.0);
        let beyond = data(vec![1.0, 1.0 + 70.0 * f64::EPSILON]);
        assert!(r_squared(&beyond, 1.0, 1e-12) < -1e20);
        let underflow = data(vec![0.0, 1e-200, 3e-200]);
        assert_eq!(r_squared(&underflow, 0.0, 1e-12), 1.0);
        let steps = [data(vec![1.0; 3]), data(vec![2.0; 3])].concat();
        assert_eq!(r_squared(&steps, 0.75, 1e-12), 0.5);
    }

    /// The curve meets constant data within the tolerance of the solver, but at least within rounding and never
    /// farther than a millionth of their size.
    #[test]
    fn r_squared_of_constant_data_follows_the_tolerance() {
        let flat = [spec(&[-3.0; 50], None)];
        let at = |distance: f64, tolerance: f64| {
            r_squared(&flat, 50.0 * (3.0 * distance).powi(2), tolerance)
        };
        for (tolerance, limit) in [
            (0.0, 64.0 * f64::EPSILON),
            (1e-12, 1e-12),
            (1e-8, 1e-8),
            (1e-6, 1e-6),
            (0.5, 1e-6),
        ] {
            assert_eq!(at(0.99 * limit, tolerance), 1.0, "{tolerance}");
            assert_eq!(at(1.01 * limit, tolerance), 0.0, "{tolerance}");
        }
        let zeros = [spec(&[0.0; 50], None)];
        assert_eq!(r_squared(&zeros, 1e-300, 1e-6), 0.0);
    }

    /// The deviance of AIC and BIC per noise model: χ² with a known σ,
    /// `n·ln(rss/n)` otherwise; R² always reads the RSS and the reduced χ² the χ².
    #[test]
    fn information_criteria_follow_the_noise_model() {
        let (rss, chi2, n, k) = (0.25_f64, 40.0_f64, 50.0_f64, 3.0_f64);
        let from_residuals = n * (rss / n).ln();
        for (noise_model, deviance) in [
            (NoiseModelKind::KnownSigma, chi2),
            (NoiseModelKind::Poisson, chi2),
            (NoiseModelKind::ScaleFromResiduals, from_residuals),
            (NoiseModelKind::PartialSigma, from_residuals),
            (NoiseModelKind::ScalePerDataset, from_residuals),
        ] {
            let got = of_sums(noise_model, rss, chi2, 50, 3, 10.0);
            assert_eq!(got.aic, deviance + 2.0 * k, "{noise_model:?}");
            assert_eq!(got.bic, deviance + k * n.ln(), "{noise_model:?}");
            assert_eq!(got.r_squared, 1.0 - rss / 10.0, "{noise_model:?}");
            assert_eq!(got.reduced_chi2, chi2 / 47.0, "{noise_model:?}");
            let without_sigma = matches!(
                noise_model,
                NoiseModelKind::ScaleFromResiduals | NoiseModelKind::ScalePerDataset
            );
            assert_eq!(
                got.residual_variance,
                without_sigma.then_some(rss / 47.0),
                "{noise_model:?}"
            );
        }
    }

    /// A perfect fit keeps finite criteria, and `dof` stays at least 1 on both
    /// sides of `n_total = n_free`.
    #[test]
    fn statistics_at_the_boundaries() {
        let exact = of_sums(NoiseModelKind::ScaleFromResiduals, 0.0, 0.0, 10, 2, 1.0);
        assert!(exact.all_finite());
        let known = of_sums(NoiseModelKind::KnownSigma, 0.0, 0.0, 10, 2, 1.0);
        assert_eq!((known.chi2, known.aic), (0.0, 4.0));
        for (n_total, dof) in [(2, 1.0), (3, 1.0), (4, 1.0), (5, 2.0)] {
            let s = of_sums(NoiseModelKind::KnownSigma, 6.0, 6.0, n_total, 3, 1.0);
            assert_eq!(s.reduced_chi2, 6.0 / dof, "{n_total} points");
        }
        for (n_total, variance) in [(2, None), (3, None), (4, Some(6.0)), (5, Some(3.0))] {
            let s = of_sums(
                NoiseModelKind::ScaleFromResiduals,
                6.0,
                6.0,
                n_total,
                3,
                1.0,
            );
            assert_eq!(s.residual_variance, variance, "{n_total} points");
        }
        for bad in [f64::NAN, f64::INFINITY] {
            let s = of_sums(NoiseModelKind::ScaleFromResiduals, bad, bad, 5, 3, 1.0);
            assert_eq!(s.non_finite_as_nan().residual_variance, None);
        }
    }

    /// Which statistics a non-finite RSS or χ² takes with it, even when their
    /// own value is a number (the deviance turns a NaN RSS into a finite AIC).
    #[test]
    fn non_finite_sums_take_their_statistics_with_them() {
        let healthy = FitStatistics {
            rss: 2.5,
            chi2: 1.0,
            r_squared: 0.9,
            reduced_chi2: 1.1,
            residual_variance: None,
            aic: 20.0,
            bic: 25.0,
            dof: 10,
            noise_model: NoiseModelKind::KnownSigma,
        };
        for bad in [f64::NAN, f64::INFINITY] {
            let no_rss = FitStatistics {
                rss: bad,
                ..healthy
            };
            assert!(!no_rss.all_finite());
            assert!(fields(&no_rss.non_finite_as_nan())
                .iter()
                .all(|v| v.is_nan()));
            let json = serde_json::to_string(&no_rss.non_finite_as_nan().rss).expect("json");
            assert_eq!(json, "null", "NaN must be written as null");

            let no_chi2 = FitStatistics {
                chi2: bad,
                ..healthy
            };
            assert!(!no_chi2.all_finite());
            let [rss, chi2, r_squared, rest @ ..] = fields(&no_chi2.non_finite_as_nan());
            assert_eq!((rss, r_squared), (2.5, 0.9));
            assert!(chi2.is_nan() && rest.iter().all(|v| v.is_nan()));

            let no_aic = FitStatistics {
                aic: bad,
                ..healthy
            };
            assert!(!no_aic.all_finite());
            let [.., reduced, aic, bic] = fields(&no_aic.non_finite_as_nan());
            assert_eq!((reduced, bic), (1.1, 25.0));
            assert!(aic.is_nan());
        }
    }

    fn spec(y: &[f64], sigma: Option<&[f64]>) -> MeasurementSpec {
        MeasurementSpec {
            schema_version: None,
            x: vec![vec![0.0; y.len()]],
            y: y.to_vec(),
            sigma: sigma.map(<[f64]>::to_vec),
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        }
    }

    /// The statistics of a fit, from its data and best fit: residuals 1, −2 and
    /// 4 with σ 0.5, 1 and 8 give χ² 8.25 and RSS 21. Scales 2 and 3 are
    /// estimated, and the first dataset has a redundancy of 1.6.
    ///
    /// | σ on | scales | χ² | reduced by | deviance |
    /// |---|---|---|---|---|
    /// | every dataset | no | 8.25 | dof 2 | χ² |
    /// | the first one | no | 21 | dof 2 | 3 ln 7 |
    /// | none | no | 21 | dof 2 | 3 ln 7 |
    /// | the first one | yes | 8 | 1.6 | 8 + ln 16 |
    /// | none | yes | 21 | dof 2 | 2 ln 2.5 + ln 16 |
    #[test]
    fn the_statistics_of_a_fit_follow_from_its_data() {
        let best_fit = [2.0, 2.0, 4.0];
        let redundancy = [1.6, 0.4];
        let (first, second) = (Some(&[0.5, 1.0][..]), Some(&[8.0][..]));
        let one = 3.0 * 7f64.ln();
        let each = 2.0 * 2.5f64.ln() + 16f64.ln();
        for (sigma, scaled, chi2, divisor, want) in [
            ([first, second], false, 8.25, 2.0, 8.25),
            ([first, None], false, 21.0, 2.0, one),
            ([None, None], false, 21.0, 2.0, one),
            ([first, None], true, 8.0, 1.6, 8.0 + 16f64.ln()),
            ([None, None], true, 21.0, 2.0, each),
        ] {
            let data = [spec(&[1.0, 4.0], sigma[0]), spec(&[0.0], sigma[1])];
            let noise = if scaled {
                NoiseModel::with_scales(&data, &[2.0, 3.0])
            } else {
                NoiseModel::of(&data)
            };
            let s = FitStatistics::of_fit(&data, &best_fit, 1, &noise, Some(&redundancy), 1e-12);
            assert_eq!((s.rss, s.chi2, s.dof), (21.0, chi2, 2));
            assert_eq!(s.reduced_chi2, chi2 / divisor);
            assert_eq!(s.noise_model, noise.kind());
            assert_eq!(s.noise_model.has_estimated_scales(), scaled);
            assert_eq!(s.aic, want + 2.0);
            assert_eq!(s.bic, want + 3f64.ln());
            // y = 1, 4, 0 with mean 5/3
            assert!((s.r_squared - (1.0 - 21.0 / (26.0 / 3.0))).abs() < 1e-12);

            let slices =
                dataset_slices(&data, &best_fit, &noise, Some(&redundancy)).expect("two datasets");
            let summed = slices
                .iter()
                .filter(|d| !(scaled && sigma[0].is_some() && d.noise_scale.is_some()));
            assert_eq!(summed.map(|d| d.chi2).sum::<f64>(), chi2);
            assert_eq!(slices[0].residuals, [-1.0, 2.0]);
            let scales = [0, 1].map(|i| {
                scaled
                    .then_some([2.0, 3.0][i])
                    .filter(|_| sigma[i].is_none())
            });
            assert_eq!([slices[0].noise_scale, slices[1].noise_scale], scales);
            assert_eq!(slices[0].redundancy, scaled.then_some(1.6));
            assert_eq!(slices[1].rss, scaled.then_some(16.0));
            assert!(dataset_slices(&data[..1], &best_fit[..2], &noise, None).is_none());
        }
    }

    /// The deviance of counts against 40-digit arithmetic: far from the count, beside it, where the
    /// terms cancel, and with none, where it is twice the curve.
    #[test]
    fn the_deviance_of_counts() {
        for (count, curve, want) in [
            (3.0, 5.0, 0.935_046_257_404_055_9),
            (7.0, 4.0, 1.834_621_031_095_917_6),
            (
                10.0,
                10.0 * (1.0 + 2f64.powi(-20)),
                9.094_941_235_321_832e-12,
            ),
            (1e6, 1e6 + 1.0, 9.999_993_333_338_333e-7),
            (1.0, 2f64.powi(-10), 11.864_896_736_198_906),
            (0.0, 0.25, 0.5),
            (0.0, 0.0, 0.0),
            (4.0, 4.0, 0.0),
        ] {
            let got = poisson_deviance([count].into_iter(), &[curve]);
            // The rounding of the terms that cancel, of the size of `curve − count`, stays.
            let rounding = 1e-15 * (want + (curve - count).abs());
            assert!((got - want).abs() <= rounding, "{count} {curve}: {got:e}");
        }
        for (count, curve) in [(1.0, 0.0), (1.0, -1.0), (0.0, -1e-300)] {
            let impossible = poisson_deviance([count].into_iter(), &[curve]);
            assert_eq!(impossible, f64::INFINITY, "{count} {curve}");
        }
        assert!(poisson_deviance([0.0].into_iter(), &[f64::NAN]).is_nan());
    }

    /// Counts have no variance to estimate, and χ² of the datasets add up to that of the fit.
    #[test]
    fn the_statistics_of_counts() {
        let data = [spec(&[3.0, 0.0], None), spec(&[7.0], None)];
        let curve = [5.0, 0.25, 4.0];
        let noise = NoiseModel::poisson();
        let s = FitStatistics::of_fit(&data, &curve, 1, &noise, None, 1e-12);
        let want = 0.935_046_257_404_055_9 + 0.5 + 1.834_621_031_095_917_6;
        assert!((s.chi2 - want).abs() < 1e-14 && (s.aic - want - 2.0).abs() < 1e-14);
        assert_eq!((s.rss, s.residual_variance), (13.0625, None));
        let slices = dataset_slices(&data, &curve, &noise, None).expect("two datasets");
        assert!((slices.iter().map(|d| d.chi2).sum::<f64>() - want).abs() < 1e-14);
        assert!(slices.iter().all(|d| d.noise_scale.is_none()));
        assert_eq!((poisson_level(4.0), poisson_level(0.0)), (2.0, 1e-15));
    }

    /// Beside others with σ the χ² of a dataset is its RSS over the squared scale,
    /// and a redundancy below 1 does not raise the reduced χ².
    #[test]
    fn mixed_noise_at_its_edges() {
        let data = [spec(&[1.0, 4.0], Some(&[0.5, 1.0])), spec(&[0.0], None)];
        let noise = NoiseModel::with_scales(&data, &[7.0, 4.0]);
        assert_eq!(
            (noise.scale(0), noise.scale(1), noise.scale(2)),
            (None, Some(4.0), None)
        );
        assert_eq!(noise.levels(&data), [0.5, 1.0, 4.0]);
        assert_eq!(NoiseModel::of(&data).levels(&data), [0.5, 1.0, 1.0]);
        let best_fit = [2.0, 2.0, 4.0];
        let slices = dataset_slices(&data, &best_fit, &noise, None).expect("two datasets");
        assert_eq!(slices[1].chi2, 1.0);
        let reduced = |r: Option<&[f64]>| {
            FitStatistics::of_fit(&data, &best_fit, 1, &noise, r, 1e-12).reduced_chi2
        };
        for (spare, divisor) in [(0.0, 1.0), (0.99, 1.0), (1.0, 1.0), (1.25, 1.25)] {
            assert_eq!(reduced(Some(&[spare, 50.0])), 8.0 / divisor, "{spare}");
        }
        assert!(reduced(None).is_nan() && reduced(Some(&[f64::NAN, 1.0])).is_nan());
    }

    /// The unit of a dataset with its own scale shifts the deviance by a constant,
    /// `2 n ln(unit)`, however small the unit is; an exact fit stays finite.
    #[test]
    fn a_tiny_unit_does_not_reach_a_floor() {
        let kind = NoiseModelKind::ScalePerDataset;
        let of = |unit: f64, off: f64| {
            let data = [spec(&[1.0, 2.0], None), spec(&[0.0, 2.0 * unit], None)];
            deviance(
                &data,
                &[1.5, 1.5, unit * (1.0 + off), unit * (1.0 + off)],
                kind,
            )
        };
        for unit in [1e-16, 1e-100, 1e100] {
            let shift = of(unit, 0.0) - of(1.0, 0.0);
            assert!((shift - 4.0 * unit.ln()).abs() < 1e-9, "{unit:e}");
            assert!(of(unit, 0.5) > of(unit, 0.0) + 0.1, "{unit:e}");
        }
        let exact = [spec(&[1.0, 2.0], None), spec(&[3.0], None)];
        assert!(deviance(&exact, &[1.5, 1.5, 3.0], kind).is_finite());
    }

    /// The table of [`NoiseModel::estimates_scales`].
    #[test]
    fn scales_are_estimated_beside_sigma_or_on_request() {
        let with = || spec(&[1.0], Some(&[0.5]));
        let without = || spec(&[1.0], None);
        let (common, each) = (NoiseScaleMode::Common, NoiseScaleMode::PerDataset);
        for (data, mode, want) in [
            (vec![with()], common, false),
            (vec![with()], each, false),
            (vec![with(), with()], each, false),
            (vec![with(), without()], common, true),
            (vec![without(), with()], each, true),
            (vec![without()], common, false),
            (vec![without()], each, false),
            (vec![without(), without()], common, false),
            (vec![without(), without()], each, true),
        ] {
            assert_eq!(
                NoiseModel::estimates_scales(&data, mode),
                want,
                "{mode:?} {data:?}"
            );
            assert_eq!(
                NoiseModel::of(&data).is_weighted(),
                data.iter().any(|d| d.sigma.is_some())
            );
        }
        let both = [without(), without()];
        assert!(NoiseModel::with_scales(&both, &[1.0, 2.0]).is_weighted());
    }

    /// What is written into a result is read back from it, and a result stored without
    /// a noise model counts as one without σ.
    #[test]
    fn statistics_are_read_back_from_a_result() {
        let mut result: FitResultSpec = serde_json::from_value(serde_json::json!({
            "schema_version": "0.1", "parameters": {}, "chi2": 1.0, "reduced_chi2": 1.0,
            "r_squared": 0.0, "dof": 1, "aic": 1.0, "bic": 1.0, "n_iter": 0, "success": true,
            "message": "", "best_fit": [], "residuals": [], "init_fit": [], "components": {},
        }))
        .expect("a result stored without the later fields");
        let read = FitStatistics::of_result(&result);
        assert_eq!(read.noise_model, NoiseModelKind::ScaleFromResiduals);
        assert!(read.rss.is_nan() && !read.all_finite());
        let statistics = FitStatistics {
            rss: 2.0,
            chi2: 3.0,
            r_squared: 0.5,
            reduced_chi2: 4.0,
            residual_variance: Some(4.5),
            aic: 5.0,
            bic: 6.0,
            dof: 7,
            noise_model: NoiseModelKind::KnownSigma,
        };
        statistics.store(&mut result);
        assert_eq!(FitStatistics::of_result(&result), statistics);
        assert_eq!((result.rss, result.chi2, result.dof), (2.0, 3.0, 7));
    }
}
