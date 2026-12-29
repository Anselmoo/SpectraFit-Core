//! Input validation and the data-point mask of a fit request.
//!
//! [`validate`] runs once per public `fit` call, before any solver: every
//! `x`, `y` and `sigma` value must be finite (masked or not), `sigma` and
//! `mask` must have one entry per point, and `sigma` must be positive at every
//! point the fit uses. Violations are typed [`InputError`]s that name the
//! dataset, the point and the field.
//!
//! A mask (`MeasurementSpec::mask`, `true` = left out) is applied by
//! compaction: [`MaskedRequest::new`] builds the datasets with the masked
//! points deleted, the fit runs on those (every solver path sees mask-free
//! data, so a masked fit *is* the fit of the deleted data), and
//! [`MaskedRequest::expand`] widens the per-point arrays of the result back to
//! all points. The values at used points are taken over unchanged; at masked
//! points the model is evaluated there (best fit and components at the fitted
//! parameters, `init_fit` at the start values of the solver run) and the
//! residual is `y − ŷ`. Every scalar of the result is the compacted fit's.
//! The result echoes the request mask (`FitResultSpec::mask`, and per slice
//! `DatasetSliceSpec::mask`), so a stored result names its masked points
//! itself.
//!
//! A model that is not defined at a masked `x` gives a non-finite value there
//! (written as `null` in the JSON). That is not an error: the fit of the
//! deleted data does not see the point, and nothing computed after the
//! expansion (derived quantities) reads the per-point arrays. Used points are
//! never affected.

use std::collections::HashMap;

use spectrafit_graph::{evaluate_compiled, evaluate_components_compiled, CompiledGraph};
use spectrafit_types::noise::check_noise;
use spectrafit_types::{
    CoreError, FitGraphSpec, FitResultSpec, InputError, MeasurementSpec, ModelNodeSpec, NoiseSpec,
    NonFinitePolicy,
};

use crate::dispatch::{check_tables_at, evaluate_start, point_major_x};
use crate::lm_problem::compile_scoped;

/// Check every dataset of a request; the first problem found is returned.
///
/// Per dataset, in order: the `nonfinite` policy, the `mask` and `sigma`
/// lengths, then every `x` coordinate, every `y` value and every `sigma` value
/// for finiteness (point by point), then `sigma > 0` at the used points. A
/// dataset with every point masked is refused.
///
/// # Errors
/// The [`InputError`] (as [`CoreError::Input`]) of the first problem.
pub(crate) fn validate(datasets: &[MeasurementSpec]) -> Result<(), CoreError> {
    for (d, ds) in datasets.iter().enumerate() {
        validate_one(d, ds)?;
    }
    Ok(())
}

fn validate_one(dataset: usize, ds: &MeasurementSpec) -> Result<(), InputError> {
    if ds.nonfinite == Some(NonFinitePolicy::Mask) {
        return Err(InputError::NonFiniteMaskUnsupported { dataset });
    }
    let n = ds.y.len();
    if let Some(mask) = &ds.mask {
        if mask.len() != n {
            return Err(InputError::MaskLengthMismatch {
                dataset,
                expected: n,
                got: mask.len(),
            });
        }
    }
    if let Some(sigma) = &ds.sigma {
        if sigma.len() != n {
            return Err(InputError::SigmaLengthMismatch {
                dataset,
                expected: n,
                got: sigma.len(),
            });
        }
    }
    for dim in &ds.x {
        if let Some(index) = dim.iter().position(|v| !v.is_finite()) {
            return Err(InputError::NonFiniteInput {
                dataset,
                index,
                field: "x",
            });
        }
    }
    if let Some(index) = ds.y.iter().position(|v| !v.is_finite()) {
        return Err(InputError::NonFiniteInput {
            dataset,
            index,
            field: "y",
        });
    }
    check_noise(dataset, ds)?;
    let masked = |i: usize| ds.mask.as_ref().is_some_and(|m| m[i]);
    if let Some(sigma) = &ds.sigma {
        if let Some(index) = sigma.iter().position(|v| !v.is_finite()) {
            return Err(InputError::NonFiniteInput {
                dataset,
                index,
                field: "sigma",
            });
        }
        if let Some(index) = (0..n).find(|&i| !masked(i) && sigma[i] <= 0.0) {
            return Err(InputError::NonPositiveSigma { dataset, index });
        }
    }
    if n > 0 && (0..n).all(masked) {
        return Err(InputError::NoUsedPoints { dataset });
    }
    Ok(())
}

/// Refuse a masked dataset at a solver entry that does not apply masks.
///
/// # Errors
/// [`InputError::MaskNotApplied`] for the first dataset that carries a mask.
pub(crate) fn require_unmasked(datasets: &[MeasurementSpec]) -> Result<(), CoreError> {
    match datasets.iter().position(|ds| ds.mask.is_some()) {
        Some(dataset) => Err(InputError::MaskNotApplied { dataset }.into()),
        None => Ok(()),
    }
}

/// A request with at least one mask: the full datasets, their used-point
/// flags and the compacted datasets the fit runs on.
pub(crate) struct MaskedRequest {
    full: Vec<MeasurementSpec>,
    /// `used[d][i]`: point `i` of dataset `d` is used by the fit.
    used: Vec<Vec<bool>>,
    /// The datasets with the masked points deleted and no mask.
    pub(crate) compacted: Vec<MeasurementSpec>,
}

/// The points of `ds` for which `keep(i)` holds, without a mask.
fn select(ds: &MeasurementSpec, keep: &[bool]) -> MeasurementSpec {
    let pick = |v: &[f64]| -> Vec<f64> {
        v.iter()
            .zip(keep)
            .filter(|(_, &k)| k)
            .map(|(&x, _)| x)
            .collect()
    };
    MeasurementSpec {
        schema_version: ds.schema_version.clone(),
        x: ds.x.iter().map(|dim| pick(dim)).collect(),
        y: pick(&ds.y),
        sigma: ds.sigma.as_deref().map(pick),
        label: ds.label.clone(),
        mask: None,
        nonfinite: ds.nonfinite,
        noise: ds.noise.as_ref().map(|noise| {
            let NoiseSpec::Banded {
                bandwidth,
                diagonals,
            } = noise;
            let kept: Vec<usize> = (0..keep.len()).filter(|&i| keep[i]).collect();
            NoiseSpec::Banded {
                bandwidth: *bandwidth,
                diagonals: crate::noise::between(diagonals, &kept),
            }
        }),
    }
}

/// `used` values in the used slots and `masked` values in the masked slots,
/// in point order. `None` when a length does not match.
fn scatter(used_flags: &[bool], used: &[f64], masked: &[f64]) -> Option<Vec<f64>> {
    let n_used = used_flags.iter().filter(|&&u| u).count();
    if used.len() != n_used || masked.len() != used_flags.len() - n_used {
        return None;
    }
    let (mut u, mut m) = (used.iter(), masked.iter());
    used_flags
        .iter()
        .map(|&flag| if flag { u.next() } else { m.next() }.copied())
        .collect()
}

/// A length mismatch while widening a result array (never expected).
fn expand_error(what: &str) -> CoreError {
    CoreError::Eval(format!(
        "mask expansion: {what} has the wrong length for the masked request"
    ))
}

impl MaskedRequest {
    /// `Some` when any dataset masks at least one point, else `None`: a
    /// request whose masks are all `false` runs as the request without them
    /// (see [`strip_masks`]). Assumes [`validate`] passed.
    pub(crate) fn new(datasets: &[MeasurementSpec]) -> Option<Self> {
        if !datasets
            .iter()
            .any(|ds| ds.mask.as_ref().is_some_and(|m| m.iter().any(|&b| b)))
        {
            return None;
        }
        let used: Vec<Vec<bool>> = datasets
            .iter()
            .map(|ds| match &ds.mask {
                Some(mask) => mask.iter().map(|&m| !m).collect(),
                None => vec![true; ds.y.len()],
            })
            .collect();
        let compacted = datasets
            .iter()
            .zip(&used)
            .map(|(ds, keep)| select(ds, keep))
            .collect();
        Some(Self {
            full: datasets.to_vec(),
            used,
            compacted,
        })
    }

    /// Widen the per-point arrays of `result` (the fit of the compacted
    /// datasets) to every point, and set the point counts and the echoed
    /// mask (`true` = left out, over all datasets in order; per slice too).
    ///
    /// `graph` is the request's graph; `start_graph` holds the start values of
    /// the solver run whose `init_fit` the result carries (the request's graph,
    /// or the refined graph of the global search).
    ///
    /// # Errors
    /// A model evaluation error at the masked points, or a result array whose
    /// length does not match the compacted request.
    pub(crate) fn expand(
        &self,
        graph: &FitGraphSpec,
        start_graph: &FitGraphSpec,
        result: &mut FitResultSpec,
    ) -> Result<(), CoreError> {
        let masked_flags: Vec<Vec<bool>> = self
            .used
            .iter()
            .map(|u| u.iter().map(|&k| !k).collect())
            .collect();
        let masked: Vec<MeasurementSpec> = self
            .full
            .iter()
            .zip(&masked_flags)
            .map(|(ds, keep)| select(ds, keep))
            .collect();
        let mut cg = CompiledGraph::compile(graph)?;
        cg.dataset_offsets = offsets(&masked);
        let x_m: Vec<f64> = masked.iter().flat_map(point_major_x).collect();
        let y_m: Vec<f64> = masked.iter().flat_map(|ds| ds.y.iter().copied()).collect();

        let final_flat: HashMap<String, f64> = result
            .parameters
            .iter()
            .map(|(k, p)| (k.clone(), p.value))
            .collect();
        let start_flat: HashMap<String, f64> = start_graph
            .parameter_sets()
            .flat_map(|(id, parameters)| {
                parameters
                    .iter()
                    .map(move |(pname, p)| (format!("{id}.{pname}"), p.value))
            })
            .collect();
        if graph.nodes.iter().any(ModelNodeSpec::may_lack_a_value) {
            let all = compile_scoped(graph, &self.full)?;
            check_tables_at(&all, &final_flat, &self.full)?;
        }
        let best_m = evaluate_compiled(&cg, &final_flat, &x_m)?;
        let init_m = evaluate_start(start_graph, &cg, &start_flat, &x_m)?;
        let comps_m = evaluate_components_compiled(&cg, &final_flat, &x_m)?;
        let resid_m: Vec<f64> = y_m.iter().zip(&best_m).map(|(y, f)| y - f).collect();

        let used_all: Vec<bool> = self.used.iter().flatten().copied().collect();
        result.best_fit = scatter(&used_all, &result.best_fit, &best_m)
            .ok_or_else(|| expand_error("best_fit"))?;
        result.residuals = scatter(&used_all, &result.residuals, &resid_m)
            .ok_or_else(|| expand_error("residuals"))?;
        result.init_fit = scatter(&used_all, &result.init_fit, &init_m)
            .ok_or_else(|| expand_error("init_fit"))?;
        for (node, values) in result.components.iter_mut() {
            let at_masked = comps_m
                .get(node)
                .ok_or_else(|| expand_error("components"))?;
            *values =
                scatter(&used_all, values, at_masked).ok_or_else(|| expand_error("components"))?;
        }

        if let Some(slices) = result.dataset_slices.as_mut() {
            if slices.len() != self.full.len() {
                return Err(expand_error("dataset_slices"));
            }
            let mut off_m = 0usize;
            for (d, slice) in slices.iter_mut().enumerate() {
                let flags = &self.used[d];
                let n_used = flags.iter().filter(|&&u| u).count();
                let n_masked = flags.len() - n_used;
                let bf = &best_m[off_m..off_m + n_masked];
                let rs = &resid_m[off_m..off_m + n_masked];
                slice.best_fit =
                    scatter(flags, &slice.best_fit, bf).ok_or_else(|| expand_error("slice"))?;
                slice.residuals =
                    scatter(flags, &slice.residuals, rs).ok_or_else(|| expand_error("slice"))?;
                slice.n_points = flags.len();
                slice.n_points_used = Some(n_used);
                slice.mask = Some(masked_flags[d].clone());
                off_m += n_masked;
            }
        }
        result.n_points = Some(used_all.len());
        result.n_points_used = Some(used_all.iter().filter(|&&u| u).count());
        result.mask = Some(masked_flags.into_iter().flatten().collect());
        Ok(())
    }
}

/// `datasets` with every mask removed; for a request that masks no point.
pub(crate) fn strip_masks(mut datasets: Vec<MeasurementSpec>) -> Vec<MeasurementSpec> {
    for ds in &mut datasets {
        ds.mask = None;
    }
    datasets
}

/// Cumulative point offsets of `datasets` (`len + 1` entries), as the
/// executor's dataset scoping expects.
fn offsets(datasets: &[MeasurementSpec]) -> Vec<usize> {
    let mut offs = Vec::with_capacity(datasets.len() + 1);
    let mut acc = 0usize;
    offs.push(0);
    for ds in datasets {
        acc += ds.y.len();
        offs.push(acc);
    }
    offs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ds(y: Vec<f64>, sigma: Option<Vec<f64>>, mask: Option<Vec<bool>>) -> MeasurementSpec {
        let x = (0..y.len()).map(|i| i as f64).collect();
        MeasurementSpec {
            schema_version: None,
            x: vec![x],
            y,
            sigma,
            label: None,
            mask,
            nonfinite: None,
            noise: None,
        }
    }

    fn input_err(r: Result<(), CoreError>) -> InputError {
        match r {
            Err(CoreError::Input(e)) => e,
            other => panic!("expected an input error, got {other:?}"),
        }
    }

    #[test]
    fn nonfinite_names_dataset_and_index() {
        let mut bad = ds(vec![1.0; 6], None, None);
        bad.x[0][3] = f64::NAN;
        let e = input_err(validate(&[ds(vec![1.0; 4], None, None), bad]));
        assert_eq!(
            e,
            InputError::NonFiniteInput {
                dataset: 1,
                index: 3,
                field: "x"
            }
        );
        let mut y = vec![1.0; 5];
        y[2] = f64::INFINITY;
        let e = input_err(validate(&[ds(y, None, None)]));
        assert_eq!(
            e,
            InputError::NonFiniteInput {
                dataset: 0,
                index: 2,
                field: "y"
            }
        );
        let mut s = vec![1.0; 5];
        s[4] = f64::NAN;
        let e = input_err(validate(&[ds(vec![1.0; 5], Some(s), None)]));
        assert_eq!(
            e,
            InputError::NonFiniteInput {
                dataset: 0,
                index: 4,
                field: "sigma"
            }
        );
    }

    /// Non-finite values are an error even at a masked point.
    #[test]
    fn nonfinite_at_a_masked_point_is_still_an_error() {
        let mut y = vec![1.0; 5];
        y[1] = f64::NAN;
        let mut mask = vec![false; 5];
        mask[1] = true;
        let e = input_err(validate(&[ds(y, None, Some(mask))]));
        assert!(matches!(
            e,
            InputError::NonFiniteInput {
                field: "y",
                index: 1,
                ..
            }
        ));
    }

    #[test]
    fn lengths_and_sigma_sign_are_checked() {
        let e = input_err(validate(&[ds(vec![1.0; 4], Some(vec![1.0; 3]), None)]));
        assert_eq!(
            e,
            InputError::SigmaLengthMismatch {
                dataset: 0,
                expected: 4,
                got: 3
            }
        );
        let e = input_err(validate(&[ds(vec![1.0; 4], None, Some(vec![false; 5]))]));
        assert_eq!(
            e,
            InputError::MaskLengthMismatch {
                dataset: 0,
                expected: 4,
                got: 5
            }
        );
        for bad in [0.0, -1.0] {
            let e = input_err(validate(&[ds(
                vec![1.0; 4],
                Some(vec![1.0, 1.0, bad, 1.0]),
                None,
            )]));
            assert_eq!(
                e,
                InputError::NonPositiveSigma {
                    dataset: 0,
                    index: 2
                }
            );
        }
        // A masked point may carry any finite sigma.
        let ok = validate(&[ds(
            vec![1.0; 4],
            Some(vec![1.0, 1.0, 0.0, 1.0]),
            Some(vec![false, false, true, false]),
        )]);
        assert!(ok.is_ok());
    }

    #[test]
    fn all_masked_and_mask_policy_are_refused() {
        let e = input_err(validate(&[ds(vec![1.0; 3], None, Some(vec![true; 3]))]));
        assert_eq!(e, InputError::NoUsedPoints { dataset: 0 });
        let mut d = ds(vec![1.0; 3], None, None);
        d.nonfinite = Some(NonFinitePolicy::Mask);
        let e = input_err(validate(&[d]));
        assert_eq!(e, InputError::NonFiniteMaskUnsupported { dataset: 0 });
        let mut d = ds(vec![1.0; 3], None, None);
        d.nonfinite = Some(NonFinitePolicy::Error);
        assert!(validate(&[d]).is_ok());
        assert!(validate(&[ds(vec![], None, None)]).is_ok(), "empty passes");
    }

    #[test]
    fn require_unmasked_names_the_masked_dataset() {
        let plain = ds(vec![1.0; 3], None, None);
        let masked = ds(vec![1.0; 3], None, Some(vec![false; 3]));
        assert!(require_unmasked(std::slice::from_ref(&plain)).is_ok());
        let e = input_err(require_unmasked(&[plain, masked]));
        assert_eq!(e, InputError::MaskNotApplied { dataset: 1 });
    }

    #[test]
    fn compaction_deletes_the_masked_points() {
        let d = ds(
            vec![1.0, 2.0, 3.0, 4.0],
            Some(vec![0.1, 0.2, 0.3, 0.4]),
            Some(vec![false, true, false, true]),
        );
        let req = MaskedRequest::new(std::slice::from_ref(&d)).expect("masked");
        let c = &req.compacted[0];
        assert_eq!(c.y, vec![1.0, 3.0]);
        assert_eq!(c.x, vec![vec![0.0, 2.0]]);
        assert_eq!(c.sigma, Some(vec![0.1, 0.3]));
        assert!(c.mask.is_none());
        assert!(MaskedRequest::new(&[ds(vec![1.0], None, None)]).is_none());
        let all_false = ds(vec![1.0, 2.0], None, Some(vec![false, false]));
        assert!(MaskedRequest::new(std::slice::from_ref(&all_false)).is_none());
        assert!(strip_masks(vec![all_false])[0].mask.is_none());
    }

    #[test]
    fn scatter_interleaves_and_checks_lengths() {
        let flags = [true, false, true, false, false];
        assert_eq!(
            scatter(&flags, &[1.0, 3.0], &[2.0, 4.0, 5.0]),
            Some(vec![1.0, 2.0, 3.0, 4.0, 5.0])
        );
        assert_eq!(scatter(&flags, &[1.0], &[2.0, 4.0, 5.0]), None);
        assert_eq!(scatter(&flags, &[1.0, 3.0], &[2.0]), None);
        // Too many values on either side is refused too, not truncated.
        assert_eq!(scatter(&flags, &[1.0, 3.0, 9.0], &[2.0, 4.0, 5.0]), None);
        assert_eq!(scatter(&flags, &[1.0, 3.0], &[2.0, 4.0, 5.0, 9.0]), None);
        assert_eq!(offsets(&[ds(vec![1.0; 2], None, None)]), vec![0, 2]);
    }
}
