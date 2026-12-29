//! Correlated noise in a fit request: what is accepted, and what the result says about it.
//!
//! With the covariance `Σ = L Lᵀ` of the noise of a dataset the fit minimises `rᵀ Σ⁻¹ r` for the residuals `r`
//! (generalised least squares, A. C. Aitken, Proc. R. Soc. Edinburgh 55, 42 (1936),
//! doi:10.1017/S0370164600014346). The solvers of the LM family do that by themselves once the
//! residuals and the rows of the Jacobian are multiplied by `L⁻¹` ([`Whitening`](spectrafit_types::noise::Whitening)):
//! those have independent noise of unit variance, so the statistics, the covariance and the
//! standard errors are formed as with a known σ.
//!
//! # Masked points
//! The covariance of the points a fit uses is that of all points without the rows and columns of the masked
//! ones. Points on both sides of a gap keep the covariance they have.
//!
//! # An ill-conditioned covariance
//! Where a combination of points has almost no noise, `Σ⁻¹` gives it almost all the weight. The condition number of
//! the correlation matrix ([`correlation_condition`]) says by how much. Interpolation half a step off gives
//! about `0.4 N²`, and smoothing soon gives more than double precision can tell from a singular matrix.
//! Above [`ILL_CONDITIONED`] the result carries a warning, above [`TOO_ILL_CONDITIONED`] the request is refused.

use spectrafit_types::noise::{correlation_condition, BandedFactor};
use spectrafit_types::{
    FitResultSpec, InputError, MeasurementSpec, NoiseSpec, ResultWarningKind, ResultWarningSpec,
};

/// The condition number above which a result warns: half of the digits of double precision are lost.
const ILL_CONDITIONED: f64 = 1e8;

/// The condition number above which a fit is refused: fewer than four digits of a whitened residual are left.
const TOO_ILL_CONDITIONED: f64 = 1e12;

/// Whether the noise of a dataset is correlated. One with a bandwidth of 0 has a σ in another form.
pub(crate) fn is_correlated(datasets: &[MeasurementSpec]) -> bool {
    datasets.iter().any(|ds| {
        ds.noise
            .as_ref()
            .is_some_and(|NoiseSpec::Banded { bandwidth, .. }| *bandwidth > 0)
    })
}

/// What a result says about the covariance of its noise.
pub(crate) struct Correlation {
    /// The largest bandwidth.
    bandwidth: usize,
    /// The largest condition number.
    kappa: f64,
    /// The dataset with that condition number.
    dataset: usize,
}

/// Check the noise of `datasets`, which passed [`crate::mask::validate`], and turn one with a bandwidth of 0 into the
/// `sigma` it is, so that such a fit is that with `sigma` in every bit. `None` when no noise is correlated.
///
/// # Errors
/// [`InputError::NotPositiveDefinite`], [`InputError::IllConditioned`] and [`InputError::NoiseMissing`], each for the
/// first dataset.
pub(crate) fn accept(datasets: &mut [MeasurementSpec]) -> Result<Option<Correlation>, InputError> {
    let mut found: Option<Correlation> = None;
    for (dataset, ds) in datasets.iter_mut().enumerate() {
        let Some(NoiseSpec::Banded {
            bandwidth,
            diagonals,
        }) = &ds.noise
        else {
            continue;
        };
        let used: Vec<usize> = (0..ds.y.len())
            .filter(|&i| !ds.mask.as_ref().is_some_and(|m| m[i]))
            .collect();
        let refused = |row: usize| InputError::NotPositiveDefinite {
            dataset,
            index: used[row],
        };
        if *bandwidth == 0 {
            let variances = &diagonals[0];
            if let Some(row) = used.iter().position(|&i| variances[i] <= 0.0) {
                return Err(refused(row));
            }
            // The value of a masked point is not read, but it has to be finite.
            ds.sigma = Some(variances.iter().map(|v| v.max(0.0).sqrt()).collect());
            ds.noise = None;
            continue;
        }
        let diagonals = between(diagonals, &used);
        let factor = BandedFactor::new(&diagonals).map_err(refused)?;
        let kappa = correlation_condition(&diagonals, &factor);
        // Not above the limit, nor something that is no number.
        if kappa.is_nan() || kappa > TOO_ILL_CONDITIONED {
            let kappa = format!("{kappa:.1e}");
            return Err(InputError::IllConditioned { dataset, kappa });
        }
        let bandwidth = *bandwidth;
        found = Some(match found {
            Some(before) if before.kappa >= kappa => Correlation {
                bandwidth: bandwidth.max(before.bandwidth),
                ..before
            },
            before => Correlation {
                bandwidth: before.map_or(bandwidth, |b| b.bandwidth.max(bandwidth)),
                kappa,
                dataset,
            },
        });
    }
    let bare = |ds: &MeasurementSpec| ds.noise.is_none() && ds.sigma.is_none();
    match datasets.iter().position(bare) {
        Some(dataset) if found.is_some() => Err(InputError::NoiseMissing { dataset }),
        _ => Ok(found),
    }
}

/// The diagonals of the covariance of the points `used`, in ascending order, from the `diagonals` of all points.
/// Points that come closer to each other when those between them are left out have the covariance they had, which is 0
/// beyond the band.
pub(crate) fn between(diagonals: &[Vec<f64>], used: &[usize]) -> Vec<Vec<f64>> {
    (0..diagonals.len())
        .map(|d| {
            let pairs = used.iter().zip(used.iter().skip(d));
            pairs
                .map(|(&j, &i)| diagonals.get(i - j).map_or(0.0, |diagonal| diagonal[j]))
                .collect()
        })
        .collect()
}

impl Correlation {
    /// Say in `result` what the covariance of the noise was, with a warning when it is ill-conditioned.
    pub(crate) fn report(&self, result: &mut FitResultSpec) {
        result.bandwidth = Some(self.bandwidth);
        result.kappa_lower_bound = Some(self.kappa);
        if self.kappa > ILL_CONDITIONED {
            result.warnings.push(ResultWarningSpec {
                kind: ResultWarningKind::NoiseIllConditioned,
                message: format!(
                    "the correlation matrix of the noise of dataset {} has a condition number of at least \
                     {:.1e}: a small error of the covariance, or of the model between neighbouring points, \
                     changes the fit and its standard errors a lot",
                    self.dataset, self.kappa
                ),
                parameters: Vec::new(),
            });
        }
    }
}
