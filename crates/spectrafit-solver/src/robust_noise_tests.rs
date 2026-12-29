//! The scales of `irls` at their limits, and its covariance against explicit inverses.

use faer::Mat;
use spectrafit_types::{
    DatasetSliceSpec, FitOptionsSpec, FitResultSpec, InputError, MeasurementSpec, NoiseModel,
    NoiseScaleMode,
};

use super::*;
use crate::covariance::{jacobian_covariance_of, NoiseScale, Rows};
use crate::irls::WeightFn;

const LOSSES: [WeightFn; 3] = [
    WeightFn::Huber(1.345),
    WeightFn::Bisquare(4.685),
    WeightFn::Cauchy(2.385),
];

fn dataset(y: &[f64], sigma: Option<&[f64]>) -> MeasurementSpec {
    let x: Vec<f64> = (0..y.len()).map(|i| i as f64).collect();
    serde_json::from_value(serde_json::json!({"x": [x], "y": y, "sigma": sigma})).expect("data")
}

fn loss(weight_fn: WeightFn, datasets: &[MeasurementSpec]) -> RobustLoss {
    RobustLoss {
        weight_fn,
        scale_floor: given_scale_floor(datasets),
    }
}

/// `n` numbers that look like noise, with a spread of about 1.
fn noise(n: usize, seed: usize) -> Vec<f64> {
    let at = |i: usize| ((i * 7919 + seed * 104_729) % 1009) as f64 / 1009.0;
    (0..n).map(|i| 3.4 * (at(i) - 0.5)).collect()
}

/// `1e-12` of range over median σ, the largest of the datasets with σ, and free of their units.
#[test]
fn the_floor_of_the_given_scale_follows_range_and_median_sigma() {
    let one = dataset(&[1.0, 5.0, 3.0], Some(&[1e9, 2.0, 1e-9]));
    assert_eq!(given_scale_floor(std::slice::from_ref(&one)), 2e-12);
    let bare = dataset(&[0.0, 1e9], None);
    let steep = dataset(&[0.0, 6.0], Some(&[1.0, 1.0]));
    assert_eq!(given_scale_floor(&[bare.clone(), one, steep]), 6e-12);
    let constant = dataset(&[3.0, 3.0], Some(&[1.0, 1.0]));
    let small = dataset(&[1.0, 5.0, 3.0], Some(&[0.25; 3]));
    assert_eq!(given_scale_floor(&[small]), 16e-12);
    for datasets in [
        vec![constant],
        vec![bare],
        vec![],
        vec![dataset(&[], Some(&[]))],
    ] {
        assert_eq!(given_scale_floor(&datasets), f64::MIN_POSITIVE);
    }
}

/// What a residual is divided by before it is weighted:
///
/// | σ on | scales | with σ | without |
/// |---|---|---|---|
/// | both | – | `σ·s`, `s` over both | |
/// | none | – | | `s` of both |
/// | first | second | `σ·s`, `s` over the first | `s_d` |
/// | none | both | | `s_d` |
#[test]
fn a_residual_is_standardised_by_its_source_of_noise() {
    let r = [1.0, -2.0, 30.0, 4.0, -80.0, 6.0];
    let sigma: [&[f64]; 2] = [&[1.0, 4.0, 2.0], &[8.0, 16.0, 3.0]];
    let data = |first: bool, second: bool| {
        [
            dataset(&[0.0, 1.0, 2.0], first.then_some(sigma[0])),
            dataset(&[0.0, 1.0, 2.0], second.then_some(sigma[1])),
        ]
    };
    // The medians of |r/σ| are 1.5 = (1 + 2)/2 over both datasets and 1 over the first, that of |r| is 5.
    let mad = |median: f64| median / 0.6745;
    let (all, first) = (mad(1.5), mad(1.0));
    let cases = [
        (
            data(true, true),
            None,
            [
                1.0 * all,
                4.0 * all,
                2.0 * all,
                8.0 * all,
                16.0 * all,
                3.0 * all,
            ],
        ),
        (data(false, false), None, [mad(5.0); 6]),
        (
            data(true, false),
            Some([9.0, 7.0]),
            [first, 4.0 * first, 2.0 * first, 7.0, 7.0, 7.0],
        ),
        (
            data(false, false),
            Some([9.0, 7.0]),
            [9.0, 9.0, 9.0, 7.0, 7.0, 7.0],
        ),
    ];
    for (datasets, scales, unit) in cases {
        let noise = match scales {
            Some(s) => NoiseModel::with_scales(&datasets, &s),
            None => NoiseModel::of(&datasets),
        };
        for weight_fn in LOSSES {
            let got = weights(&loss(weight_fn, &datasets), &datasets, &noise, &r);
            for ((got, r), unit) in got.iter().zip(r).zip(unit) {
                let want = weight_fn.weight(r / unit);
                assert!(
                    (got - want).abs() < 1e-14,
                    "{weight_fn:?} {scales:?}: {got} {want}"
                );
            }
        }
    }
}

/// The scale is the MAD scale times `√(n/redundancy)`.
#[test]
fn the_scale_makes_up_for_the_points_the_fit_took() {
    let r = [1.0, -2.0, 3.0, 4.0];
    assert_eq!(robust_scale(&r, 4.0), 2.5 / 0.6745);
    assert_eq!(robust_scale(&r, 1.0), 2.0 * 2.5 / 0.6745);
    assert_eq!(robust_scale(&r, 0.0), f64::INFINITY);
}

/// Each limit of a refusal, at it and just beside it.
#[test]
fn a_dataset_is_refused_at_the_limits_of_the_scale() {
    let ds = dataset(&[0.0, 1.0, 2.0, 1.0, 0.5], None);
    let many = 0.6745 * Extent::of(&ds.y).exact_fit_scale();
    let few = |e: Option<InputError>| matches!(e, Some(InputError::TooFewSparePoints { .. }));
    let exact =
        |e: Option<InputError>| matches!(e, Some(InputError::ExactRobustFit { dataset: 3 }));
    let noisy = [0.1, -0.1, 0.2, 0.1, -0.3];
    assert!(few(refused(3, &ds, &noisy, 0.0)));
    assert!(few(refused(3, &ds, &noisy, 1e-13)));
    assert!(refused(3, &ds, &noisy, 1e-6).is_none());
    // Both exact-fit limits: against the range of y (all residuals equal), against the root mean square.
    let all = |r: f64| [r; 5];
    assert!(exact(refused(3, &ds, &all(many), 3.0)));
    assert!(refused(3, &ds, &all(many * 1.000_001), 3.0).is_none());
    // Three residuals of `small` and two of 1: MAD scale `small/0.6745`, root mean square `√0.4`.
    let split = |small: f64| [small, 1.0, small, -1.0, small];
    let limit = 1e-6 * 0.6745 * 0.4_f64.sqrt();
    assert!(exact(refused(3, &ds, &split(limit * 0.999_999), 3.0)));
    assert!(refused(3, &ds, &split(limit * 1.000_001), 3.0).is_none());
    // Exact because hardly a point is to spare.
    assert!(few(refused(3, &ds, &all(0.0), 1.9)));
    assert!(exact(refused(3, &ds, &all(0.0), 2.0)));
}

/// `(JᵀD J)⁻¹` for a two-column `j` by the explicit inverse.
fn inverse(j: &Mat<f64>, d: impl Fn(usize) -> f64) -> [[f64; 2]; 2] {
    let g = gram(j, d);
    let det = g[0][0] * g[1][1] - g[0][1] * g[1][0];
    [
        [g[1][1] / det, -g[0][1] / det],
        [-g[1][0] / det, g[0][0] / det],
    ]
}

fn gram(j: &Mat<f64>, d: impl Fn(usize) -> f64) -> [[f64; 2]; 2] {
    let sum = |a: usize, b: usize| (0..j.nrows()).map(|i| d(i) * j[(i, a)] * j[(i, b)]).sum();
    [[sum(0, 0), sum(0, 1)], [sum(1, 0), sum(1, 1)]]
}

fn product(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    let at = |r: usize, c: usize| a[r][0] * b[0][c] + a[r][1] * b[1][c];
    [[at(0, 0), at(0, 1)], [at(1, 0), at(1, 1)]]
}

fn covariance(
    j: &Mat<f64>,
    held: &[bool],
    noise: NoiseScale<'_>,
) -> crate::covariance::JacobianCovariance {
    let magnitude = vec![1.0; j.ncols()];
    let at = |i: usize, c: usize| j[(i, c)];
    jacobian_covariance_of(
        Rows::of_points(j.nrows()),
        j.ncols(),
        at,
        held,
        &magnitude,
        noise,
        JacobianSource::Analytic,
    )
}

/// A line over 24 points, in columns of very different size.
fn line() -> Mat<f64> {
    Mat::from_fn(
        24,
        2,
        |i, c| if c == 0 { 1e3 } else { 1e-3 * (i as f64 - 7.0) },
    )
}

/// `A⁻¹BA⁻¹`, also with a held column, which leaves the error of the other alone.
#[test]
fn the_covariance_of_sources_is_the_sandwich() {
    let j = line();
    let spread: Vec<f64> = (0..24).map(|i| 0.3 + 0.2 * (i % 5) as f64).collect();
    let got = covariance(&j, &[false; 2], NoiseScale::Sources { spread: &spread });
    let a = inverse(&j, |_| 1.0);
    let want = product(product(a, gram(&j, |i| spread[i] * spread[i])), a);
    let c = got.covariance.expect("a covariance");
    for r in 0..2 {
        for s in 0..2 {
            assert!((c[(r, s)] / want[r][s] - 1.0).abs() < 1e-11, "{r} {s}");
        }
        let error = got.stderr[r].expect("an error");
        assert!((error / want[r][r].sqrt() - 1.0).abs() < 1e-11);
    }
    let held = covariance(&j, &[true, false], NoiseScale::Sources { spread: &spread });
    let own = |d: &dyn Fn(usize) -> f64| gram(&j, d)[1][1];
    let alone = own(&|i| spread[i] * spread[i]).sqrt() / own(&|_| 1.0);
    assert!((held.stderr[1].expect("an error") / alone - 1.0).abs() < 1e-12);
    assert_eq!(held.stderr[0], None);
}

/// A spread that is not finite gives no covariance; two equal columns none for either.
#[test]
fn the_sandwich_has_no_errors_where_there_are_none() {
    let mut spread = vec![1.0; 24];
    let twin = Mat::from_fn(24, 3, |i, c| if c < 2 { 1.0 } else { i as f64 - 11.5 });
    let got = covariance(&twin, &[false; 3], NoiseScale::Sources { spread: &spread });
    assert_eq!((got.stderr[0], got.stderr[1]), (None, None));
    let squares: f64 = (0..24).map(|i| (i as f64 - 11.5).powi(2)).sum();
    assert!((got.stderr[2].expect("an error") * squares.sqrt() - 1.0).abs() < 1e-12);
    spread[5] = f64::INFINITY;
    let got = covariance(
        &line(),
        &[false; 2],
        NoiseScale::Sources { spread: &spread },
    );
    assert_eq!(
        (got.covariance.is_none(), got.stderr),
        (true, vec![None; 2])
    );
}

/// One dataset without σ is one source, and its covariance is that of a fit without σ at the
/// same scale.
#[test]
fn one_source_without_sigma_has_the_covariance_of_a_common_scale() {
    let j = line();
    let mut r = noise(24, 3);
    r[4] += 12.0;
    let datasets = [dataset(&noise(24, 5), None)];
    for weight_fn in LOSSES {
        let loss = loss(weight_fn, &datasets);
        let start = NoiseModel::with_scales(&datasets, &[0.7]);
        let end = at_end_point(
            &loss,
            &datasets,
            &start,
            &r,
            Some((&j, JacobianSource::Analytic)),
        );
        let end = end.expect("a scale");
        assert!((end.redundancy[0] - 22.0).abs() < 1e-12);
        let scale = end.noise.scale(0).expect("a scale");
        assert_eq!(scale, robust_scale(&r, end.redundancy[0]));
        let rows = Mat::from_fn(24, 2, |i, c| j[(i, c)] * end.row[i]);
        let got = covariance(
            &rows,
            &[false; 2],
            NoiseScale::Sources {
                spread: &end.spread,
            },
        );
        let of = |f: fn(&WeightFn, f64) -> f64| -> Vec<f64> {
            r.iter().map(|r| f(&weight_fn, r / scale)).collect()
        };
        let (psi, psi_prime) = (of(WeightFn::psi), of(WeightFn::psi_prime));
        let robust = NoiseScale::Robust {
            scale,
            psi: &psi,
            psi_prime: &psi_prime,
        };
        let want = covariance(&j, &[false; 2], robust);
        for (got, want) in got.stderr.iter().zip(want.stderr) {
            let ratio = got.expect("an error") / want.expect("an error");
            assert!((ratio - 1.0).abs() < 1e-12, "{weight_fn:?} {ratio}");
        }
    }
}

/// With σ the scatter of `r/σ` does not enter: residuals and σ that differ by a common factor give one
/// spread. Where their scale has vanished, the points count with their weights.
#[test]
fn the_scale_of_the_given_errors_stays_out_of_the_covariance() {
    let r: Vec<f64> = noise(48, 3);
    let data = |sigma: f64| {
        [
            dataset(&noise(24, 5), Some(&[sigma; 24])),
            dataset(&noise(24, 7), None),
        ]
    };
    let at = |sigma: f64, r: &[f64]| {
        let datasets = data(sigma);
        let noise = NoiseModel::with_scales(&datasets, &[1.0, 1.0]);
        let loss = loss(WeightFn::Huber(1.345), &datasets);
        at_end_point(&loss, &datasets, &noise, r, None).expect("a scale")
    };
    let (one, wide) = (at(1.0, &r), at(8.0, &r));
    for i in 0..24 {
        assert!((one.spread[i] / wide.spread[i] - 1.0).abs() < 1e-12);
        assert!((one.row[i] / wide.row[i] / 8.0 - 1.0).abs() < 1e-12);
    }
    assert_eq!(one.redundancy, [24.0, 24.0]);
    let mut exact = r.clone();
    exact[..24].fill(0.0);
    exact[3] = 5.0;
    let end = at(2.0, &exact);
    assert_eq!((end.row[0], end.spread[0], end.spread[3]), (0.5, 1.0, 1.0));
    assert!(end.row[3] < 1e-5);
}

/// The spread of the points with σ, written out: `K·√(Σψ²/n / mean ψ')` with the leverages they
/// take in `K` and all `n` points in the mean of `ψ²`.
#[test]
fn the_spread_of_the_given_errors_counts_all_their_points() {
    let datasets = [
        dataset(&noise(24, 5), Some(&[0.5; 24])),
        dataset(&noise(24, 7), None),
    ];
    let j = Mat::from_fn(
        48,
        2,
        |i, c| if c == 0 { 1.0 } else { (i % 24) as f64 - 11.5 },
    );
    let r = noise(48, 3);
    let weight_fn = WeightFn::Bisquare(4.685);
    let start = NoiseModel::with_scales(&datasets, &[1.0, 0.5]);
    let end = at_end_point(
        &loss(weight_fn, &datasets),
        &datasets,
        &start,
        &r,
        Some((&j, JacobianSource::Analytic)),
    )
    .expect("a scale");
    // Equal levels and the same x: each dataset takes one of the two parameters.
    assert!((end.redundancy[0] - 23.0).abs() < 1e-12);
    let scale = mad_scale(&r[..24]);
    let mean = |f: &dyn Fn(f64) -> f64| r[..24].iter().map(|r| f(r / scale)).sum::<f64>() / 24.0;
    let slope = mean(&|u| weight_fn.psi_prime(u));
    let var = mean(&|u| (weight_fn.psi_prime(u) - slope).powi(2));
    let k = 1.0 + 1.0 / 24.0 * var / slope.powi(2);
    let want = k * (mean(&|u| weight_fn.psi(u).powi(2)) / slope).sqrt();
    assert!((end.spread[0] / want - 1.0).abs() < 1e-12);
    let share = weight_fn.weight(r[0] / scale) / mean(&|u| weight_fn.weight(u));
    assert!((end.row[0] / ((slope * share).sqrt() / 0.5) - 1.0).abs() < 1e-12);
}

/// A rejected point says nothing about the errors, whatever its σ: with bisquare 1e-9 of the right one
/// gives the same covariance to the last bit, and with Cauchy the one point is worth no more than its weight.
#[test]
fn a_rejected_point_with_a_small_sigma_does_not_shrink_the_errors() {
    let j = Mat::from_fn(
        48,
        2,
        |i, c| if c == 0 { 1.0 } else { (i % 24) as f64 - 11.5 },
    );
    let errors = |weight_fn: WeightFn, sigma: f64| {
        let mut given = vec![1.0; 24];
        given[20] = sigma;
        let datasets = [
            dataset(&noise(24, 5), Some(&given)),
            dataset(&noise(24, 7), None),
        ];
        let mut r = noise(48, 3);
        r[20] = 40.0;
        let noise = NoiseModel::with_scales(&datasets, &[1.0, 1.0]);
        let end = at_end_point(&loss(weight_fn, &datasets), &datasets, &noise, &r, None)
            .expect("a scale");
        let rows = Mat::from_fn(48, 2, |i, c| j[(i, c)] * end.row[i]);
        covariance(
            &rows,
            &[false; 2],
            NoiseScale::Sources {
                spread: &end.spread,
            },
        )
        .stderr
        .into_iter()
        .map(|e| e.expect("an error"))
        .collect::<Vec<_>>()
    };
    let bisquare = WeightFn::Bisquare(4.685);
    assert_eq!(errors(bisquare, 1.0), errors(bisquare, 1e-9));
    let cauchy = WeightFn::Cauchy(2.385);
    for (right, small) in errors(cauchy, 1.0).iter().zip(errors(cauchy, 0.1)) {
        assert!((small / right - 1.0).abs() < 0.03, "{small} {right}");
    }
}

/// No scale from residuals that are all 0 or not finite, or from a Jacobian that is not finite.
#[test]
fn a_scale_that_cannot_be_computed_gives_no_noise() {
    let datasets = [dataset(&noise(24, 5), None)];
    let loss = loss(WeightFn::Huber(1.345), &datasets);
    let start = NoiseModel::with_scales(&datasets, &[1.0]);
    let j = line();
    let mut broken = line();
    broken[(3, 1)] = f64::NAN;
    let r = noise(24, 3);
    let at = |r: &[f64], j: &Mat<f64>| {
        at_end_point(
            &loss,
            &datasets,
            &start,
            r,
            Some((j, JacobianSource::Analytic)),
        )
        .is_some()
    };
    assert!(at(&r, &j));
    assert!(!at(&r, &broken));
    assert!(!at(&[0.0; 24], &j));
    assert!(!at(&[f64::NAN; 24], &j));
}

fn options(noise_scale: NoiseScaleMode, max_iterations: u64) -> FitOptionsSpec {
    FitOptionsSpec {
        noise_scale,
        max_iterations,
        ..Default::default()
    }
}

/// A result of one free parameter on two datasets, the second with these residuals.
fn passed(residuals: &[f64], evaluations: u64) -> FitResultSpec {
    let slice = |residuals: &[f64], noise_scale: Option<f64>| DatasetSliceSpec {
        label: None,
        n_points: residuals.len(),
        best_fit: vec![0.0; residuals.len()],
        residuals: residuals.to_vec(),
        chi2: 0.0,
        n_points_used: Some(residuals.len()),
        mask: None,
        noise_scale,
        redundancy: Some(residuals.len() as f64),
        rss: Some(residuals.iter().map(|r| r * r).sum()),
    };
    let mut result: FitResultSpec = crate::fit(
        &serde_json::from_value(
            serde_json::json!({"schema_version": "0.1", "expr_edges": [], "nodes": [
            {"id": "c", "model_type": "constant", "parameters":
                {"c": {"value": 0.0, "min": null, "max": null, "vary": true}}}]}),
        )
        .expect("graph"),
        vec![dataset(&[0.0, 1.0, 3.0], None)],
        &FitOptionsSpec::default(),
    )
    .expect("a fit");
    result.dataset_slices = Some(vec![slice(&[1.0; 4], None), slice(residuals, Some(1.0))]);
    (result.n_func_evals, result.n_jac_evals) = (Some(evaluations), Some(0));
    result
}

/// The loop exists where the request has scales, measures their change in units of the settled one, and ends
/// when its evaluations are used up or a scale cannot be computed.
#[test]
fn the_loop_follows_the_scales_and_its_budget() {
    use NoiseScaleMode::{Common, PerDataset};
    let y = [-1.0, 1.0, -1.0, 1.0];
    let given = dataset(&y, Some(&[1.0; 4]));
    let bare = dataset(&y, None);
    let start = |datasets: &[MeasurementSpec], mode| ScaleLoop::start(datasets, &options(mode, 7));
    assert!(start(&[bare.clone(), bare.clone()], Common).is_none());
    assert!(start(std::slice::from_ref(&bare), PerDataset).is_none());
    assert!(start(&[given.clone(), given.clone()], PerDataset).is_none());
    assert!(start(&[bare.clone(), bare.clone()], PerDataset).is_some());
    let datasets = [given, bare];
    let mut scaling = start(&datasets, Common).expect("a loop");
    assert_eq!(
        (scaling.noise.scale(0), scaling.noise.scale(1)),
        (None, Some(1.0))
    );
    let size = 0.6745 * 2.0;
    let r = [size, -size, size, -size];
    let change = scaling
        .advance(&datasets, &passed(&r, 1))
        .expect("no refusal");
    assert!((change.expect("a scale") - 1e6 * 2.0_f64.ln()).abs() < 1e-3);
    assert_eq!(scaling.noise.scale(1), Some(2.0));
    let change = scaling
        .advance(&datasets, &passed(&r, 1))
        .expect("no refusal");
    assert_eq!(change, Some(0.0));
    // 20 times 200 iterations of 1 + 1 evaluations, of which two are gone.
    assert!(!scaling.is_spent());
    let rest = 20 * 200 * 2 - 2;
    scaling
        .advance(&datasets, &passed(&r, rest - 1))
        .expect("no refusal");
    assert!(!scaling.is_spent());
    scaling
        .advance(&datasets, &passed(&r, 1))
        .expect("no refusal");
    assert!(scaling.is_spent());
    for bad in [f64::NAN, 1e200] {
        assert_eq!(
            scaling
                .advance(&datasets, &passed(&[bad; 4], 1))
                .expect("no refusal"),
            None
        );
    }
    let refusal = scaling
        .advance(&datasets, &passed(&[0.0; 4], 1))
        .expect_err("exact");
    assert_eq!(refusal.kind(), "exact_fit");
}
