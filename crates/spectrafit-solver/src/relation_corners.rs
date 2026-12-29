//! The check of an end point in the parameters of a graph with relations.
//!
//! A solver fits hidden variables ([`crate::relations`]), and its own test for a minimum is one in them.
//! Where several limits meet, that is not enough. With `b = a + share · (max − a)` the share moves nothing at
//! `a = max`, so the solver sees one derivative there, that of both parameters together, and stops where
//! moving `a` alone would still lower the misfit. The same happens to a ratio of two parameters
//! that are both 0.
//!
//! [`find`] therefore repeats the test in the parameters themselves, where every bound and
//! every relation is a linear inequality `A d ≥ −s` on a step `d`, with `s ≥ 0` the distance to the limit. The
//! step that lowers the linearised sum of squares most under these inequalities is a small convex
//! problem. Its decrease relative to the sum of squares is the measure of the gate every fit passes
//! ([`GN_STATIONARY_TOL`]), here with the limits as they are. The caller starts the fit again
//! from a point further down that step.
//!
//! The problem is solved by the dual method for strictly convex quadratic programs of D. Goldfarb and A. Idnani, "A
//! numerically stable dual method for solving strictly convex quadratic programs", Mathematical
//! Programming 27 (1983) 1-33, doi:10.1007/BF02591962.

use std::collections::{BTreeMap, HashMap};

use nalgebra::{DMatrix, DVector};
use spectrafit_graph::{evaluate_compiled, jacobian_with_ties, lower_relations, CompiledGraph};
use spectrafit_types::noise::Whitening;
use spectrafit_types::{
    CoreError, FitGraphSpec, FitResultSpec, MeasurementSpec, NoiseModel, NoiseModelKind,
    RelationKind, RelationSpec, StationaritySpec,
};

use crate::dispatch::point_major_x;
use crate::flat_region::row_weights_at;
use crate::irls::{loss_of, WeightFn};
use crate::lm_problem::compile_scoped;
use crate::multistart::with_free_values;
use crate::postfit::GN_STATIONARY_TOL;
use crate::robust_noise;

/// Added to the diagonal of `JᵀJ` with columns of length 1, so that parameters the data do not separate
/// give a finite step.
const DAMPING: f64 = 1e-10;

/// The size a parameter has at least where its own value sets a scale.
const SMALLEST_SIZE: f64 = 1e-3;

/// A limit is kept when it is missed by no more than this part of the step without limits.
const MISSED: f64 = 1e-12;

/// A limit whose normal is, to this part of its square, made up of those of the active ones is no new direction.
const DEPENDENT: f64 = 1e-13;

/// Most halvings of the step.
const MAX_HALVINGS: usize = 40;

/// A way to a lower misfit from an end point that a solver took for a minimum.
pub(crate) struct WayDown {
    /// The decrease of the linearised sum of squares, relative to the sum of squares.
    pub(crate) gn_decrease: f64,
    /// The graph with the values of a point with a lower sum of squares inside all limits, if one was found.
    pub(crate) start: Option<FitGraphSpec>,
}

/// Look for a step from the end point of `result` that keeps the bounds and relations of `graph` and lowers the
/// misfit to the points of `datasets`, which have no mask. `robust` is the loss of an `irls` fit.
///
/// `None` when there is none, or when the question cannot be answered: a model without a value, or a
/// step that is not found. The verdict of the solver stands then.
///
/// # Errors
/// Those of [`CompiledGraph::compile`](spectrafit_graph::CompiledGraph::compile).
pub(crate) fn find(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    robust: Option<WeightFn>,
    result: &FitResultSpec,
) -> Result<Option<WayDown>, CoreError> {
    // An exact fit, or one the gate of the solver refused already.
    let decided = |s: &StationaritySpec| s.zero_residual || !s.stationary;
    let decided = result.stationarity.as_ref().is_none_or(decided);
    let cg = compile_scoped(graph, datasets)?;
    if decided || cg.free_keys.is_empty() {
        return Ok(None);
    }
    let values: HashMap<String, f64> = result
        .parameters
        .iter()
        .map(|(key, p)| (key.clone(), p.value))
        .collect();
    let data = Data {
        x: datasets.iter().flat_map(point_major_x).collect(),
        y: datasets.iter().flat_map(|ds| ds.y.clone()).collect(),
    };
    let (Ok(curve), Ok(jacobian)) = (
        evaluate_compiled(&cg, &values, &data.x),
        jacobian_with_ties(&cg, &values, &data.x),
    ) else {
        return Ok(None);
    };
    let noise = NoiseModel::of(datasets);
    let mut weights = match noise.whitening() {
        Some(_) => noise.levels(datasets).iter().map(|l| 1.0 / l).collect(),
        None => row_weights_at(datasets, result, &curve),
    };
    if let Some(weight_fn) = robust {
        let residuals: Vec<f64> = data.y.iter().zip(&curve).map(|(y, m)| y - m).collect();
        let loss = loss_of(weight_fn, datasets);
        let factors =
            robust_noise::weights(&loss, datasets, &noise_of(datasets, result), &residuals);
        let factors = factors.into_iter().map(f64::sqrt);
        weights.iter_mut().zip(factors).for_each(|(w, f)| *w *= f);
    }
    let limits = limits(graph, &cg, &values);
    let mut residual = DVector::from_fn(weights.len(), |i, _| weights[i] * (data.y[i] - curve[i]));
    let mut weighted = DMatrix::from_fn(weights.len(), cg.free_keys.len(), |i, c| {
        weights[i] * jacobian[(i, c)]
    });
    if let Some(whitening) = noise.whitening() {
        whitening.decorrelate_rows(residual.as_mut_slice(), 1);
        weighted
            .column_iter_mut()
            .for_each(|mut column| whitening.decorrelate_rows(column.as_mut_slice(), 1));
    }
    let from: Vec<f64> = cg.free_keys.iter().map(|key| values[key]).collect();
    let Some(step) = best_step(&weighted, &residual, &from, &limits) else {
        return Ok(None);
    };
    let before = residual.norm_squared();
    let gn_decrease = (before - (&residual - &weighted * &step).norm_squared()) / before;
    // A quotient that is no number is no way down either.
    if gn_decrease.is_nan() || gn_decrease <= GN_STATIONARY_TOL {
        return Ok(None);
    }
    let start = (0..MAX_HALVINGS).find_map(|halvings| {
        let part = 0.5_f64.powi(i32::try_from(halvings).ok()?);
        let to = from.iter().zip(step.iter()).map(|(v, d)| v + part * d);
        let start = with_free_values(graph, &cg.free_keys, &to.collect::<Vec<_>>());
        let after = data.misfit(&start, datasets, &weights, noise.whitening())?;
        (after < before).then_some(start)
    });
    Ok(Some(WayDown { gn_decrease, start }))
}

/// The noise of `datasets` in the fit of `result`, with the scales it estimated.
fn noise_of(datasets: &[MeasurementSpec], result: &FitResultSpec) -> NoiseModel {
    let slices = result.dataset_slices.as_deref().unwrap_or_default();
    let estimated = |kind: NoiseModelKind| kind.has_estimated_scales();
    if !result.noise_model.is_some_and(estimated) || slices.len() != datasets.len() {
        return NoiseModel::of(datasets);
    }
    let scales: Vec<f64> = slices
        .iter()
        .map(|s| s.noise_scale.unwrap_or(1.0))
        .collect();
    NoiseModel::with_scales(datasets, &scales)
}

/// The points of a fit, all datasets in order.
struct Data {
    x: Vec<f64>,
    y: Vec<f64>,
}

impl Data {
    /// The weighted sum of squares where a solver starts for `graph`, inside all limits.
    fn misfit(
        &self,
        graph: &FitGraphSpec,
        datasets: &[MeasurementSpec],
        weights: &[f64],
        whitening: Option<&Whitening>,
    ) -> Option<f64> {
        let lowered = lower_relations(graph).ok()??.graph;
        let cg = compile_scoped(&lowered, datasets).ok()?;
        let mut values = crate::bounds::start_values(&lowered, &cg.free_keys);
        if cg.tied_plan.apply_reporting(&mut values).is_some() {
            return None;
        }
        let curve = evaluate_compiled(&cg, &values, &self.x).ok()?;
        let rows = self.y.iter().zip(&curve).zip(weights);
        let mut rows: Vec<f64> = rows.map(|((y, m), w)| w * (y - m)).collect();
        if let Some(whitening) = whitening {
            whitening.decorrelate_rows(&mut rows, 1);
        }
        Some(rows.iter().map(|r| r.powi(2)).sum())
    }
}

/// `a · d ≥ −slack` for a step `d` of the free parameters.
struct Limit {
    a: DVector<f64>,
    slack: f64,
}

/// The bounds and relations of `graph` around `values`. A ratio is a limit on `parameter − limit · reference`, with
/// the sign of the reference, which a step may not change.
fn limits(graph: &FitGraphSpec, cg: &CompiledGraph, values: &HashMap<String, f64>) -> Vec<Limit> {
    let n = cg.free_keys.len();
    let ties = cg.tied_plan.gradients(values, &cg.free_keys);
    let gradient = |key: &str| {
        let own = cg.free_keys.iter().position(|free| free == key);
        let tied: Option<&BTreeMap<String, f64>> = ties.get(key);
        DVector::from_fn(n, |c, _| match own {
            Some(own) => f64::from(u8::from(own == c)),
            None => tied
                .and_then(|g| g.get(&cg.free_keys[c]))
                .copied()
                .unwrap_or(0.0),
        })
    };
    let mut found = Vec::new();
    let mut add = |a: DVector<f64>, slack: f64| {
        if slack.is_finite() && a.iter().any(|d| *d != 0.0) {
            // An end point may miss a limit by its last digit.
            found.push(Limit {
                a,
                slack: slack.max(0.0),
            });
        }
    };
    for (id, parameters) in graph.parameter_sets() {
        for (name, spec) in parameters {
            let key = format!("{id}.{name}");
            if cg.free_keys.contains(&key) {
                let own = gradient(&key);
                add(own.clone(), values[&key] - spec.min);
                add(-own, spec.max - values[&key]);
            }
        }
    }
    for r in &graph.relations {
        let RelationSpec {
            parameter,
            reference,
            min,
            max,
            ..
        } = r;
        let (p, q) = (values[parameter], values[reference]);
        let (dp, dq) = (gradient(parameter), gradient(reference));
        match r.kind {
            RelationKind::Gap => {
                add(&dp - &dq, p - q - min);
                add(&dq - &dp, max - (p - q));
            }
            RelationKind::Ratio => {
                let sign = if q < 0.0 { -1.0 } else { 1.0 };
                add(&dq * sign, sign * q);
                add((&dp - &dq * *min) * sign, sign * (p - min * q));
                if max.is_finite() {
                    add((&dq * *max - &dp) * sign, sign * (max * q - p));
                }
            }
        }
    }
    found
}

/// The step `d` from `values` with the smallest `‖r − J d‖²` inside `limits`, `None` when it is not found.
fn best_step(
    j: &DMatrix<f64>,
    r: &DVector<f64>,
    values: &[f64],
    limits: &[Limit],
) -> Option<DVector<f64>> {
    let n = j.ncols();
    // In units in which every column has the length 1. A column that moves the residuals by less than the rounding of
    // the largest one counts as zero, and its parameter moves in units of its own size.
    let sizes: Vec<f64> = values.iter().map(|v| v.abs().max(SMALLEST_SIZE)).collect();
    let norms: Vec<f64> = j.column_iter().map(|c| c.norm()).collect();
    let effects = || norms.iter().zip(&sizes).map(|(norm, size)| norm * size);
    let blind = f64::EPSILON * j.nrows().max(n) as f64 * effects().fold(0.0, f64::max);
    let seen: Vec<bool> = effects().map(|effect| effect > blind).collect();
    let unit = DVector::from_fn(n, |c, _| if seen[c] { 1.0 / norms[c] } else { sizes[c] });
    let scaled = DMatrix::from_fn(j.nrows(), n, |i, c| {
        if seen[c] {
            j[(i, c)] * unit[c]
        } else {
            0.0
        }
    });
    let mut h = scaled.transpose() * &scaled;
    (0..n).for_each(|c| h[(c, c)] += if seen[c] { DAMPING } else { 1.0 });
    let rows = limits.iter().filter_map(|limit| {
        let a = limit.a.component_mul(&unit);
        let size = a.norm();
        (size > 0.0 && size.is_finite()).then(|| Limit {
            a: a / size,
            slack: limit.slack / size,
        })
    });
    let step = quadratic_program(h, &(scaled.transpose() * r), &rows.collect::<Vec<_>>())?;
    Some(step.component_mul(&unit))
}

/// The `d` with the smallest `½ dᵀ H d − gᵀ d` inside `limits`, whose normals have the length 1. `d = 0` is
/// inside them.
fn quadratic_program(h: DMatrix<f64>, g: &DVector<f64>, limits: &[Limit]) -> Option<DVector<f64>> {
    let h = h.cholesky()?;
    // In `v = Lᵀ d` the problem is the shortest way to a point, and a normal `a` becomes `L⁻¹ a`.
    let l = h.l();
    let normals: Vec<DVector<f64>> = limits
        .iter()
        .map(|limit| l.solve_lower_triangular(&limit.a))
        .collect::<Option<_>>()?;
    let mut d = h.solve(g);
    let allowed = MISSED * d.norm();
    // The limits the step ends on, with their multipliers.
    let mut active: Vec<(usize, f64)> = Vec::new();
    for _ in 0..100 * (limits.len() + 1) {
        let room = |i: usize| limits[i].a.dot(&d) + limits[i].slack;
        let open = (0..limits.len()).filter(|i| active.iter().all(|(k, _)| k != i));
        let worst = open
            .map(|i| (i, room(i)))
            .min_by(|a, b| a.1.total_cmp(&b.1));
        let Some((new, mut missing)) = worst.filter(|(_, room)| *room < -allowed) else {
            return d.iter().all(|v| v.is_finite()).then_some(d);
        };
        let mut multiplier = 0.0;
        loop {
            // The new normal as a sum of the active ones, and what is left of it.
            let shares = match active.len() {
                0 => DVector::zeros(0),
                _ => {
                    let columns: Vec<_> = active.iter().map(|&(i, _)| normals[i].clone()).collect();
                    let qr = DMatrix::from_columns(&columns).qr();
                    qr.r()
                        .solve_upper_triangular(&(qr.q().transpose() * &normals[new]))?
                }
            };
            let mut left = normals[new].clone();
            for (&(i, _), share) in active.iter().zip(shares.iter()) {
                left.axpy(-share, &normals[i], 1.0);
            }
            let reach = left.norm_squared();
            let full = match reach > DEPENDENT * normals[new].norm_squared() {
                true => -missing / reach,
                false => f64::INFINITY,
            };
            // The first multiplier to reach 0 on the way.
            let first = active
                .iter()
                .zip(shares.iter())
                .enumerate()
                .filter(|(_, (_, share))| **share > 0.0)
                .map(|(at, ((_, own), share))| (at, own / share))
                .min_by(|a, b| a.1.total_cmp(&b.1));
            let length = first.map_or(full, |(_, length)| length.min(full));
            if !length.is_finite() {
                return None;
            }
            if full.is_finite() {
                d += l.transpose().solve_upper_triangular(&left)? * length;
                missing += length * reach;
            }
            for ((_, own), share) in active.iter_mut().zip(shares.iter()) {
                *own = (*own - length * share).max(0.0);
            }
            multiplier += length;
            if length == full {
                active.push((new, multiplier));
                break;
            }
            active.remove(first?.0);
        }
    }
    None
}

/// Name the end point of `result` as one that `way` leads down from: no success, and a record that says so,
/// which also takes the standard errors away.
pub(crate) fn refuse(result: &mut FitResultSpec, way: &WayDown) {
    if let Some(record) = &mut result.stationarity {
        record.gn_decrease_rel = Some(way.gn_decrease);
        record.stationary = false;
    }
    if result.success {
        result.success = false;
        result.message = format!(
            "not_stationary_within_relations (limits of relations and bounds meet here, and the solver found no \
             way along them; start the parameters of the relations further apart); {}",
            result.message
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spectrafit_types::{FitOptionsSpec, NoiseSpec};

    /// The way down of data with correlated noise is that of `rᵀ Σ⁻¹ r`, here with the dense `Σ⁻¹`.
    #[test]
    fn correlated_noise_has_its_own_way_down() {
        const N: usize = 40;
        let graph: FitGraphSpec = serde_json::from_value(serde_json::json!({
            "schema_version": "0.1",
            "nodes": [{"id": "l", "model_type": "linear", "parameters": {
                "slope": {"value": 1.0, "min": null, "max": null, "vary": true},
                "intercept": {"value": 0.0, "min": null, "max": null, "vary": true}
            }}],
            "expr_edges": [],
            "relations": [{"kind": "gap", "parameter": "l.slope",
                "reference": "l.intercept", "min": -50.0, "max": 50.0}]
        }))
        .expect("a graph");
        let x: Vec<f64> = (0..N).map(|i| i as f64 / 10.0).collect();
        let y: Vec<f64> = (0..N)
            .map(|i| 1.0 + 0.5 * x[i] + 0.1 * ((i * 7 % 11) as f64 / 11.0 - 0.5))
            .collect();
        let variances = (0..N).map(|i| 0.01 * (1.0 + (i % 3) as f64)).collect();
        let datasets = [MeasurementSpec {
            schema_version: None,
            x: vec![x.clone()],
            y: y.clone(),
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: Some(NoiseSpec::Banded {
                bandwidth: 1,
                diagonals: vec![variances, vec![0.006; N - 1]],
            }),
        }];
        let Some(NoiseSpec::Banded { diagonals, .. }) = &datasets[0].noise else {
            unreachable!()
        };
        let inverse = DMatrix::from_fn(N, N, |i, j| match i.abs_diff(j) {
            d @ 0..2 => diagonals[d][i.min(j)],
            _ => 0.0,
        })
        .try_inverse()
        .expect("regular");
        let options = FitOptionsSpec::default();
        let mut result = crate::fit(&graph, datasets.to_vec(), &options).expect("fits");
        let at_minimum = find(&graph, &datasets, None, &result).expect("compiles");
        assert!(at_minimum.is_none());

        let (slope, intercept) = (0.52, 1.03);
        for (key, value) in [("l.slope", slope), ("l.intercept", intercept)] {
            result.parameters.get_mut(key).expect("a parameter").value = value;
        }
        let r = DVector::from_fn(N, |i, _| y[i] - slope * x[i] - intercept);
        let j = DMatrix::from_fn(N, 2, |i, c| if c == 0 { x[i] } else { 1.0 });
        let gradient = j.transpose() * &inverse * &r;
        let normal = (j.transpose() * &inverse * &j)
            .try_inverse()
            .expect("regular");
        let chi2 = r.dot(&(&inverse * &r));
        let wanted = gradient.dot(&(normal * &gradient)) / chi2;
        let way = find(&graph, &datasets, None, &result).expect("compiles");
        let way = way.expect("a way down");
        assert!((way.gn_decrease / wanted - 1.0).abs() < 1e-6, "{wanted:e}");
        assert!(way.start.is_some());

        // The misfit that the way is judged by has the correlations too.
        let data = Data {
            x: x.clone(),
            y: y.clone(),
        };
        let noise = NoiseModel::of(&datasets);
        let weights: Vec<f64> = noise.levels(&datasets).iter().map(|l| 1.0 / l).collect();
        let start = with_free_values(
            &graph,
            &["l.slope".to_string(), "l.intercept".to_string()],
            &[slope, intercept],
        );
        let misfit = data.misfit(&start, &datasets, &weights, noise.whitening());
        assert!((misfit.expect("a curve") / chi2 - 1.0).abs() < 1e-10);
    }

    /// The shortest way to `g` inside a set of half spaces, against a search over all sets of active limits.
    #[test]
    fn the_quadratic_program_agrees_with_a_search_over_all_active_sets() {
        let mut state = 20_261_224_u64;
        let mut draw = || {
            // Knuth's multiplier; only the spread of the numbers matters.
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 40) as f64 / f64::from(1_u32 << 23) - 1.0
        };
        let mut on_a_corner = 0;
        for case in 0..400 {
            let n = 1 + case % 4;
            let root = DMatrix::from_fn(n + 1, n, |_, _| draw());
            let h = root.transpose() * &root + DMatrix::identity(n, n) * 1e-3;
            let g = DVector::from_fn(n, |_, _| draw());
            let limits: Vec<Limit> = (0..6)
                .map(|i| Limit {
                    a: DVector::from_fn(n, |_, _| draw()).normalize(),
                    // Half of them meet in the point 0, as in a corner.
                    slack: if i < 3 { 0.0 } else { 0.3 * draw().abs() },
                })
                .collect();
            let value = |d: &DVector<f64>| 0.5 * d.dot(&(&h * d)) - g.dot(d);
            let inside = |d: &DVector<f64>| limits.iter().all(|l| l.a.dot(d) >= -l.slack - 1e-9);
            let mut lowest = 0.0_f64;
            for set in 0..64_u32 {
                let chosen: Vec<&Limit> = (0..6)
                    .filter(|i| set >> i & 1 == 1)
                    .map(|i| &limits[i])
                    .collect();
                let q = chosen.len();
                let mut system = DMatrix::zeros(n + q, n + q);
                let mut right = DVector::zeros(n + q);
                system.view_mut((0, 0), (n, n)).copy_from(&h);
                right.rows_mut(0, n).copy_from(&g);
                for (k, limit) in chosen.iter().enumerate() {
                    system.view_mut((0, n + k), (n, 1)).copy_from(&limit.a);
                    system
                        .view_mut((n + k, 0), (1, n))
                        .copy_from(&limit.a.transpose());
                    right[n + k] = -limit.slack;
                }
                if let Some(point) = system.lu().solve(&right) {
                    let d = point.rows(0, n).into_owned();
                    if inside(&d) {
                        lowest = lowest.min(value(&d));
                    }
                }
            }
            let d = quadratic_program(h.clone(), &g, &limits).expect("a solution");
            assert!(inside(&d), "case {case}");
            assert!(
                (value(&d) - lowest).abs() <= 1e-8,
                "case {case}: {} {lowest}",
                value(&d)
            );
            on_a_corner += u32::from(lowest > -1e-12);
        }
        assert!((20..380).contains(&on_a_corner), "{on_a_corner}");
    }
}
