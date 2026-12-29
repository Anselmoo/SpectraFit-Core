//! Confidence interval of one parameter from the profile of χ².
//!
//! With `θ` held at a value and all other free parameters fitted, `χ²(θ)` rises from its minimum `χ²_min`.
//! The interval holds all `θ` with
//!
//! `(χ²(θ) − χ²_min) / s² ≤ q`.
//!
//! With `sigma` given for every dataset, `s² = 1` and `q` is the quantile of the chi-square
//! distribution with 1 degree of freedom. With `sigma` for none, `s²` is the residual variance of the fit and
//! `q` the quantile of the F distribution with 1 and `dof` degrees of freedom, the square of the t
//! quantile. These are the variance and the distribution of an interval `value ± t · stderr`, which is
//! the same for a model that is linear in its parameters. For any other the profile follows the
//! curvature of the model, and the two ends lie at different distances.

use std::collections::BTreeMap;

use spectrafit_types::{
    CoreError, FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, NoiseModelKind,
};

use crate::error::SolverError;
use crate::multistart::with_free_values;
use crate::quantiles::{chi2_ppf, f_ppf};

/// Trials beyond this many times the first step, the root of the quantile times the standard error, are not made.
const FARTHEST: f64 = 1e4;

/// Most refits for one end.
const MAX_TRIALS: usize = 100;

/// Relative accuracy of an end, in units of its distance from the value.
const ACCURACY: f64 = 1e-9;

/// A drop of χ² below that of the fit that is not rounding or an early stop, in units of `s²`.
const DROP: f64 = 1e-6;

/// One end of a [`ProfileInterval`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ProfileEnd {
    /// χ² reaches the limit here.
    At(f64),
    /// The bound of the request comes first; its value.
    Bound(f64),
    /// χ² stays below the limit for ten thousand times the first step: the data set no limit on this side.
    Open,
}

/// The interval of [`profile_interval`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProfileInterval {
    /// The value of the parameter in the fit.
    pub value: f64,
    /// The end below it.
    pub lower: ProfileEnd,
    /// The end above it.
    pub upper: ProfileEnd,
    /// The rise of χ² at an end, in the units of [`FitResultSpec::chi2`].
    pub chi2_rise: f64,
}

/// The confidence interval of the free parameter `key` at the level `level`, 0.6827 for one
/// standard error, from the profile of χ².
///
/// `key` is a name of [`FitResultSpec::covariance_param_order`]: `"node_id.param"`, or that of a
/// shared parameter. The graph is fitted, and then once per trial value with `key` held there, from
/// the parameters of the trial before. Each fit takes `options`.
///
/// # Errors
/// Whatever [`crate::fit`] refuses, also a trial value at which a tied parameter leaves its own limits;
/// [`CoreError::Spec`] for a level outside `(0, 1)`, a `key` that is
/// not a free parameter, the solvers `irls` and `global`, a `ridge`, and a noise level that is known for
/// some datasets only or estimated for each; and [`CoreError::Solver`] when a fit does not
/// converge, the parameter has no standard error, or a trial finds a lower χ² than the fit, which was then not
/// at the minimum.
pub fn profile_interval(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    options: &FitOptionsSpec,
    key: &str,
    level: f64,
) -> Result<ProfileInterval, CoreError> {
    if !(level > 0.0 && level < 1.0) {
        return Err(SolverError::InvalidLevel(level).into());
    }
    if options.solver == "global" || options.solver.starts_with("irls") {
        return Err(SolverError::ProfileUnsupported(options.solver.clone()).into());
    }
    if options.ridge.is_some() {
        return Err(SolverError::ProfileRidge.into());
    }
    let best = crate::fit(graph, datasets.to_vec(), options)?;
    let free = &best.covariance_param_order;
    if !free.iter().any(|name| name == key) {
        return Err(SolverError::NotFree(key.to_owned()).into());
    }
    let (scale, quantile) = match best.noise_model {
        // The rise of the deviance of counts is twice the fall of the log-likelihood (S. S. Wilks, 1938).
        Some(NoiseModelKind::KnownSigma | NoiseModelKind::Poisson | NoiseModelKind::Banded) => {
            (1.0, chi2_ppf(level, 1.0))
        }
        Some(NoiseModelKind::ScaleFromResiduals) => {
            let scale = best.residual_variance.unwrap_or(f64::NAN);
            (scale, f_ppf(level, 1.0, best.dof as f64))
        }
        _ => return Err(SolverError::ProfileNoiseModel.into()),
    };
    let failed = |why: String| CoreError::from(SolverError::ProfileFailure(why));
    if !best.success {
        return Err(failed(format!(
            "the fit did not converge: {}",
            best.message
        )));
    }
    let entry = &best.parameters[key];
    let stderr = entry.stderr.filter(|e| *e > 0.0);
    let stderr = stderr.filter(|_| scale > 0.0 && scale.is_finite());
    let Some(stderr) = stderr else {
        return Err(failed(format!("'{key}' has no standard error")));
    };
    let profile = Profile {
        graph,
        datasets,
        options,
        key,
        best: &best,
        scale,
        limit: quantile.sqrt(),
        stderr,
    };
    let (min, max) = (entry.min, entry.max);
    Ok(ProfileInterval {
        value: entry.value,
        lower: profile.end(-1.0, min.unwrap_or(f64::NEG_INFINITY))?,
        upper: profile.end(1.0, max.unwrap_or(f64::INFINITY))?,
        chi2_rise: quantile * scale,
    })
}

/// The search for the ends of one interval.
struct Profile<'a> {
    graph: &'a FitGraphSpec,
    datasets: &'a [MeasurementSpec],
    options: &'a FitOptionsSpec,
    key: &'a str,
    best: &'a FitResultSpec,
    /// `s²`.
    scale: f64,
    /// `√q`.
    limit: f64,
    stderr: f64,
}

impl Profile<'_> {
    /// The end on the side of `sign`, with the bound `bound` on that side.
    ///
    /// The search is for the root of `√((χ²(θ) − χ²_min)/s²) − √q`. The root of χ² is a straight line
    /// in `θ` for a linear model, so the first trial at `√q` standard errors is then the end.
    fn end(&self, sign: f64, bound: f64) -> Result<ProfileEnd, CoreError> {
        let value = self.best.parameters[self.key].value;
        let room = (bound - value) * sign;
        let mut start = self.values(self.best);
        // Distances from the value with their height over the limit.
        let mut low = (0.0, -self.limit);
        let mut high: Option<(f64, f64)> = None;
        let mut distance = self.limit * self.stderr;
        for _ in 0..MAX_TRIALS {
            let last = distance >= room && high.is_none();
            distance = distance.min(room);
            if last && room <= 0.0 {
                return Ok(ProfileEnd::Bound(bound));
            }
            let theta = if last { bound } else { value + sign * distance };
            let height = self.height(theta, &mut start)? - self.limit;
            if height.abs() <= ACCURACY * self.limit {
                return Ok(ProfileEnd::At(theta));
            }
            if height > 0.0 {
                high = Some((distance, height));
            } else {
                if last {
                    return Ok(ProfileEnd::Bound(bound));
                }
                low = (distance, height);
            }
            let secant = |b: (f64, f64)| low.0 - low.1 * (b.0 - low.0) / (b.1 - low.1);
            distance = match high {
                Some(high) if high.0 - low.0 <= ACCURACY * high.0 => {
                    return Ok(ProfileEnd::At(value + sign * high.0));
                }
                Some(high) => {
                    // A step to a tenth of the bracket at least: one end of it cannot stay.
                    let margin = 0.1 * (high.0 - low.0);
                    let next = secant(high);
                    let near = next - low.0 < margin || high.0 - next < margin;
                    if near && (high.1 - low.1) > 0.1 * self.limit {
                        next.clamp(low.0 + margin, high.0 - margin)
                    } else {
                        next
                    }
                }
                None => {
                    // Along the line from the value, at most four times as far.
                    let slope = (low.1 + self.limit) / low.0;
                    (1.01 * self.limit / slope).clamp(1.1 * low.0, 4.0 * low.0)
                }
            };
            if distance > FARTHEST * self.limit * self.stderr {
                return Ok(ProfileEnd::Open);
            }
        }
        let trials = format!("no end after {MAX_TRIALS} trials for '{}'", self.key);
        Err(SolverError::ProfileFailure(trials).into())
    }

    /// `√((χ²(θ) − χ²_min)/s²)`. `start` gives the other parameters to begin with and gets the
    /// fitted ones.
    fn height(&self, theta: f64, start: &mut BTreeMap<String, f64>) -> Result<f64, CoreError> {
        let (keys, values): (Vec<String>, Vec<f64>) =
            start.iter().map(|(k, v)| (k.clone(), *v)).unzip();
        let mut graph = with_free_values(self.graph, &keys, &values);
        for (id, parameters) in graph.parameter_sets_mut() {
            for (name, spec) in parameters {
                if format!("{id}.{name}") == self.key {
                    (spec.value, spec.vary) = (theta, false);
                }
            }
        }
        if let Some(spec) = graph.parameters.get_mut(self.key) {
            (spec.value, spec.vary) = (theta, false);
        }
        let failed = |why: String| CoreError::from(SolverError::ProfileFailure(why));
        let result = crate::fit(&graph, self.datasets.to_vec(), self.options)?;
        if !result.success {
            let (key, message) = (self.key, &result.message);
            return Err(failed(format!(
                "the fit with '{key}' held at {theta} did not converge: {message}"
            )));
        }
        *start = self.values(&result);
        let rise = (result.chi2 - self.best.chi2) / self.scale;
        if rise < -DROP {
            let key = self.key;
            return Err(failed(format!(
                "the fit with '{key}' held at {theta} has a lower chi2 ({} against {}): the fit was \
                 not at the minimum",
                result.chi2, self.best.chi2
            )));
        }
        Ok(rise.max(0.0).sqrt())
    }

    /// The fitted values of the free parameters but the one in question.
    fn values(&self, result: &FitResultSpec) -> BTreeMap<String, f64> {
        let others = self.best.covariance_param_order.iter();
        let others = others.filter(|key| *key != self.key);
        others
            .map(|key| (key.clone(), result.parameters[key].value))
            .collect()
    }
}
