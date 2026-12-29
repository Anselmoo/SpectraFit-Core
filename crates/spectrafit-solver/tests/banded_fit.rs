//! Fits of data with correlated noise against generalised least squares in dense linear algebra.
//!
//! The reference knows nothing of a band or of a factor: it forms `Σ⁻¹` with the LU decomposition of `faer`, the
//! Jacobian of a Gaussian by hand, and checks that the fit is a zero of `Jᵀ Σ⁻¹ r` with the covariance
//! `(Jᵀ Σ⁻¹ J)⁻¹` and `χ² = rᵀ Σ⁻¹ r`.

use faer::prelude::*;
use faer::Mat;
use serde_json::Value;
use spectrafit_solver::{describe, fit, profile_interval, DataShape, ProfileEnd};
use spectrafit_types::noise::BandedFactor;
use spectrafit_types::{
    CoreError, FitGraphSpec, FitOptionsSpec, FitResultSpec, InputError, JacobianMode,
    MeasurementSpec, ModelNodeSpec, ModelTypeStr, NamedGraph, NoiseModelKind, NoiseSpec,
    ObjectiveKind, ParameterSpec, RelationKind, RelationSpec, ResultWarningKind, SpecErrorKind,
};

const N: usize = 80;
const PARAMETERS: [&str; 3] = ["g.amplitude", "g.center", "g.sigma"];

fn param(value: f64) -> ParameterSpec {
    ParameterSpec {
        value,
        min: f64::NEG_INFINITY,
        max: f64::INFINITY,
        vary: true,
        expr: None,
        scale: None,
    }
}

fn gaussian(id: &str, [a, c, s]: [f64; 3]) -> ModelNodeSpec {
    let named = [("amplitude", a), ("center", c), ("sigma", s)];
    ModelNodeSpec {
        shared: Default::default(),
        id: id.to_string(),
        model_type: ModelTypeStr::Gaussian,
        dataset_index: None,
        parameters: named.map(|(k, v)| (k.to_string(), param(v))).into(),
        table: None,
    }
}

fn graph() -> FitGraphSpec {
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes: vec![gaussian("g", [2.5, 0.2, 0.9])],
        expr_edges: vec![],
    }
}

/// A peak with noise that is neither small nor independent, and no σ yet.
fn dataset(seed: usize) -> MeasurementSpec {
    let x: Vec<f64> = (0..N).map(|i| -4.0 + 0.1 * i as f64).collect();
    let white = |i: usize| ((i * 37 + seed * 11) % 23) as f64 / 23.0 - 0.5;
    let y = x.iter().enumerate().map(|(i, &x)| {
        let peak = 3.0 * (-(x - 0.4_f64).powi(2) / (2.0 * 0.7 * 0.7)).exp();
        peak + 0.2 * (white(i) + 0.6 * white(i + 1) + 0.3 * white(i + 2))
    });
    MeasurementSpec {
        schema_version: None,
        y: y.collect(),
        x: vec![x],
        sigma: None,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

/// `σ_i σ_j ρ_|i−j|` with a σ that varies from point to point.
fn diagonals(rho: &[f64]) -> Vec<Vec<f64>> {
    let sigma = |i: usize| 0.05 * (1.0 + 0.5 * (i as f64 * 0.7).sin());
    let entry = |d: usize| (0..N - d).map(move |j| (d, j));
    (0..rho.len())
        .map(|d| {
            entry(d)
                .map(|(d, j)| rho[d] * sigma(j) * sigma(j + d))
                .collect()
        })
        .collect()
}

fn banded(diagonals: Vec<Vec<f64>>) -> Option<NoiseSpec> {
    Some(NoiseSpec::Banded {
        bandwidth: diagonals.len() - 1,
        diagonals,
    })
}

const RHO: [f64; 3] = [1.0, 0.6, 0.2];

fn correlated(seed: usize) -> MeasurementSpec {
    MeasurementSpec {
        noise: banded(diagonals(&RHO)),
        ..dataset(seed)
    }
}

fn options(solver: &str) -> FitOptionsSpec {
    FitOptionsSpec {
        solver: solver.to_string(),
        max_iterations: 200,
        ..FitOptionsSpec::default()
    }
}

/// The dense covariance matrix of all `datasets` over the points that are not masked, and their indices.
fn dense(datasets: &[MeasurementSpec]) -> (Mat<f64>, Vec<(usize, usize)>) {
    let used: Vec<(usize, usize)> = datasets
        .iter()
        .enumerate()
        .flat_map(|(d, ds)| (0..ds.y.len()).map(move |i| (d, i)))
        .filter(|&(d, i)| !datasets[d].mask.as_ref().is_some_and(|m| m[i]))
        .collect();
    let entry = |(d, i): (usize, usize), (e, j): (usize, usize)| {
        if d != e {
            return 0.0;
        }
        match (&datasets[d].noise, &datasets[d].sigma) {
            (Some(NoiseSpec::Banded { diagonals, .. }), _) => {
                diagonals.get(i.abs_diff(j)).map_or(0.0, |v| v[i.min(j)])
            }
            (None, Some(sigma)) if i == j => sigma[i].powi(2),
            _ => 0.0,
        }
    };
    let matrix = Mat::from_fn(used.len(), used.len(), |r, c| entry(used[r], used[c]));
    (matrix, used)
}

/// Assert that `result` is the generalised least-squares fit of one Gaussian to `datasets`, each number to `tolerance`
/// of the size it is compared with.
fn assert_gls(name: &str, result: &FitResultSpec, datasets: &[MeasurementSpec], tolerance: f64) {
    assert!(result.success, "{name}: {}", result.message);
    let [a, c, s] = PARAMETERS.map(|key| result.parameters[key].value);
    let (sigma, used) = dense(datasets);
    let shape = |x: f64| (-(x - c).powi(2) / (2.0 * s * s)).exp();
    let at = |r: usize| {
        (
            datasets[used[r].0].x[0][used[r].1],
            datasets[used[r].0].y[used[r].1],
        )
    };
    let r = Mat::from_fn(used.len(), 1, |i, _| at(i).1 - a * shape(at(i).0));
    let j = Mat::from_fn(used.len(), 3, |i, k| {
        let (x, g) = (at(i).0, shape(at(i).0));
        match k {
            0 => g,
            1 => a * g * (x - c) / (s * s),
            _ => a * g * (x - c).powi(2) / s.powi(3),
        }
    });
    let lu = sigma.partial_piv_lu();
    let (weighted_r, weighted_j) = (lu.solve(&r), lu.solve(&j));
    let chi2 = (r.transpose() * &weighted_r)[(0, 0)];
    let close = |what: &str, got: f64, want: f64, size: f64| {
        assert!(
            (got - want).abs() <= tolerance * size,
            "{name}: {what} is {got:e}, the reference has {want:e}"
        );
    };
    close("chi2", result.chi2, chi2, chi2);
    let covariance = (j.transpose() * &weighted_j)
        .partial_piv_lu()
        .solve(Mat::<f64>::identity(3, 3));
    // How far the reference is from its own minimum, in standard errors.
    let step = &covariance * (j.transpose() * &weighted_r);
    let order: Vec<usize> = PARAMETERS
        .iter()
        .map(|key| {
            let keys = &result.covariance_param_order;
            keys.iter()
                .position(|k| k == key)
                .expect("a free parameter")
        })
        .collect();
    let reported = result.covariance.as_ref().expect("a covariance");
    for k in 0..3 {
        let stderr = covariance[(k, k)].sqrt();
        close("the step to the minimum", step[(k, 0)], 0.0, 1e3 * stderr);
        let got = result.parameters[PARAMETERS[k]].stderr.expect("a stderr");
        close(PARAMETERS[k], got, stderr, stderr);
        for l in 0..3 {
            let size = (covariance[(k, k)] * covariance[(l, l)]).sqrt();
            let got = reported[order[k]][order[l]];
            close("a covariance", got, covariance[(k, l)], size);
        }
    }
}

const TOLERANCE: f64 = 1e-6;

/// Every solver of the family finds the generalised least-squares fit, with either Jacobian, and it is not the fit that
/// takes the points as independent.
#[test]
fn a_banded_fit_is_generalised_least_squares() {
    let data = correlated(1);
    let NoiseSpec::Banded { diagonals, .. } = data.noise.clone().expect("noise");
    let sigma = diagonals[0].iter().map(|v| v.sqrt()).collect();
    let independent = MeasurementSpec {
        sigma: Some(sigma),
        ..dataset(1)
    };
    let independent = fit(&graph(), vec![independent], &options("lm")).expect("fits");
    for solver in [
        "lm",
        "lm-legacy",
        "trf",
        "geodesic",
        "dogleg",
        "newton-cg",
        "auto",
    ] {
        for jacobian in [JacobianMode::Analytic, JacobianMode::FiniteDifference] {
            let options = FitOptionsSpec {
                jacobian,
                ..options(solver)
            };
            let name = format!("{solver} {jacobian:?}");
            let result = fit(&graph(), vec![data.clone()], &options).expect(&name);
            assert_gls(&name, &result, std::slice::from_ref(&data), TOLERANCE);
            for key in PARAMETERS {
                let (own, other) = (&result.parameters[key], &independent.parameters[key]);
                assert!((own.value - other.value).abs() > 1e-4, "{name}: {key}");
            }
        }
    }
}

/// χ² is the sum of squares of the whitened residuals, bit for bit, and the result names the noise.
#[test]
fn banded_chi2_is_the_whitened_sum_of_squares() {
    let data = correlated(1);
    let NoiseSpec::Banded { diagonals, .. } = data.noise.clone().expect("noise");
    let result = fit(&graph(), vec![data.clone()], &options("lm")).expect("fits");
    let factor = BandedFactor::new(&diagonals).expect("positive definite");
    let curve = result.best_fit.iter().zip(&data.y);
    let mut r_w: Vec<f64> = curve.map(|(m, y)| m - y).collect();
    factor.whiten_rows(&mut r_w, 1);
    let mut chi2 = 0.0;
    for w in &r_w {
        chi2 += w * w;
    }
    assert_eq!(result.chi2.to_bits(), chi2.to_bits());
    assert_eq!(result.dof, N as i64 - 3);
    assert_eq!(result.reduced_chi2, chi2 / (N - 3) as f64);
    assert_eq!(result.noise_model, Some(NoiseModelKind::Banded));
    assert_eq!(
        result.noise_model.as_ref().map(NoiseModelKind::as_str),
        Some("banded")
    );
    assert_eq!(result.bandwidth, Some(2));
    let kappa = result.kappa_lower_bound.expect("a condition number");
    assert!(kappa.is_finite() && kappa >= 1.0, "{kappa}");
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
    // With one σ for each point there is neither.
    let sigma = Some(vec![0.05; N]);
    let plain = MeasurementSpec {
        sigma,
        ..dataset(1)
    };
    let plain = fit(&graph(), vec![plain], &options("lm")).expect("fits");
    assert_eq!((plain.bandwidth, plain.kappa_lower_bound), (None, None));
}

/// The FNV-1a digest of the bits of every number in `value`, with the names and the order of the fields.
fn digest(value: &Value, hash: &mut u64) {
    let mut feed = |bytes: &[u8]| {
        for byte in bytes {
            *hash = (*hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3);
        }
    };
    match value {
        Value::Number(n) => feed(&n.as_f64().expect("a double").to_bits().to_le_bytes()),
        Value::Object(fields) => {
            for (name, field) in fields {
                name.bytes()
                    .for_each(|b| *hash = (*hash ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
                digest(field, hash);
            }
        }
        Value::Array(items) => items.iter().for_each(|item| digest(item, hash)),
        other => feed(other.to_string().as_bytes()),
    }
}

/// A covariance matrix with a bandwidth of 0 is a σ, for every solver and with a mask.
#[test]
fn bandwidth_zero_is_the_sigma_path() {
    let sigma: Vec<f64> = (0..N).map(|i| 0.03 + 0.01 * (i % 7) as f64 / 3.0).collect();
    let variances: Vec<f64> = sigma.iter().map(|s| s * s).collect();
    let mask: Vec<bool> = (0..N).map(|i| i % 9 == 4).collect();
    for solver in ["lm", "trf", "auto", "varpro", "irls:huber", "newton-cg"] {
        for mask in [None, Some(mask.clone())] {
            let run = |sigma: Option<Vec<f64>>, noise| {
                let data = MeasurementSpec {
                    sigma,
                    noise,
                    mask: mask.clone(),
                    ..dataset(1)
                };
                let result = fit(&graph(), vec![data], &options(solver)).expect(solver);
                let mut hash = 0xcbf2_9ce4_8422_2325;
                digest(&serde_json::to_value(&result).expect("json"), &mut hash);
                (hash, result.noise_model)
            };
            let given = run(Some(sigma.clone()), None);
            assert_eq!(
                run(None, banded(vec![variances.clone()])),
                given,
                "{solver}"
            );
            assert_eq!(given.1, Some(NoiseModelKind::KnownSigma));
            // The digest sees a change of one variance in the 12th digit, which its root halves.
            let mut other = variances.clone();
            other[41] *= 1.0 + 1e-12;
            assert_ne!(run(None, banded(vec![other])).0, given.0, "{solver}");
        }
    }
}

#[test]
fn banded_noise_rejected_by_varpro_irls_global() {
    for solver in ["varpro", "irls:huber", "global"] {
        let error = fit(&graph(), vec![correlated(1)], &options(solver)).expect_err(solver);
        assert_eq!(error.kind(), "unsupported_by_solver", "{error}");
        let wanted = "does not support correlated noise";
        let named = solver.split(':').next().expect("a name");
        assert!(error.to_string().contains(wanted), "{error}");
        assert!(error.to_string().contains(named), "{error}");
        let described = described(solver, true).expect("describes");
        assert_eq!(described.problems.len(), 1, "{:?}", described.problems);
    }
    for solver in ["lm", "trf"] {
        fit(&graph(), vec![correlated(1)], &options(solver)).expect(solver);
        assert!(described(solver, true)
            .expect("describes")
            .problems
            .is_empty());
    }
    let auto = described("auto", true).expect("describes");
    assert_eq!(auto.solver.as_deref(), Some("trf"));
    let run = |solver| {
        let result = fit(&graph(), vec![correlated(1)], &options(solver)).expect(solver);
        serde_json::to_string(&result).expect("json")
    };
    assert_eq!(run("auto"), run("trf"));
    assert_eq!(auto.noise_model, Some(NoiseModelKind::Banded));
}

fn described(
    solver: &str,
    has_noise: bool,
) -> Result<spectrafit_types::DescriptionSpec, CoreError> {
    let shape = DataShape {
        sizes: &[N],
        n_dims: None,
        has_sigma: &[false],
        has_noise: &[has_noise],
    };
    let named = NamedGraph {
        graph: graph(),
        unknown_models: Vec::new(),
    };
    describe(&named, &shape, &options(solver))
}

/// A masked point takes its row and its column out of the covariance; the covariance of the others stays, also across
/// the gap.
#[test]
fn a_mask_leaves_the_covariance_of_the_other_points() {
    let mut mask: Vec<bool> = (0..N)
        .map(|i| i % 9 == 4 || (20..26).contains(&i))
        .collect();
    mask[0] = true;
    let mut data = MeasurementSpec {
        mask: Some(mask.clone()),
        ..correlated(1)
    };
    // What a masked point holds does not count, its covariances included.
    data.y[22] = 1e6;
    let options = FitOptionsSpec {
        return_jacobian: true,
        ..options("lm")
    };
    let result = fit(&graph(), vec![data.clone()], &options).expect("fits");
    assert_gls("masked", &result, std::slice::from_ref(&data), TOLERANCE);

    // The data without those points, with the covariance written out for them.
    let kept: Vec<usize> = (0..N).filter(|&i| !mask[i]).collect();
    let (matrix, _) = dense(std::slice::from_ref(&data));
    let written = (0..3)
        .map(|d| (0..kept.len() - d).map(|j| matrix[(j + d, j)]).collect())
        .collect();
    let take = |v: &[f64]| -> Vec<f64> { kept.iter().map(|&i| v[i]).collect() };
    let deleted = MeasurementSpec {
        x: vec![take(&data.x[0])],
        y: take(&data.y),
        mask: None,
        noise: banded(written),
        ..data.clone()
    };
    let deleted = fit(&graph(), vec![deleted], &options).expect("fits");
    assert_eq!(result.chi2.to_bits(), deleted.chi2.to_bits());
    assert_eq!(result.kappa_lower_bound, deleted.kappa_lower_bound);
    for key in PARAMETERS {
        let (a, b) = (&result.parameters[key], &deleted.parameters[key]);
        assert_eq!((a.value, a.stderr), (b.value, b.stderr), "{key}");
    }
    let rows = result.jacobian.expect("a Jacobian");
    let of_kept: Vec<_> = kept.iter().map(|&i| rows[i].clone()).collect();
    assert_eq!(Some(of_kept), deleted.jacobian);
    assert!(rows[22].iter().all(|v| *v == 0.0));
}

/// Two datasets, one with correlated noise and one with σ, are one fit with a covariance of two blocks.
#[test]
fn datasets_with_and_without_correlation_fit_together() {
    let sigma = Some((0..N).map(|i| 0.04 + 0.01 * (i % 3) as f64).collect());
    let second = MeasurementSpec {
        sigma,
        ..dataset(5)
    };
    let wide = MeasurementSpec {
        noise: banded(diagonals(&[1.0, 0.7, 0.4, 0.2])),
        ..dataset(8)
    };
    for datasets in [
        vec![correlated(1), second.clone()],
        vec![second.clone(), correlated(1), wide],
    ] {
        let result = fit(&graph(), datasets.clone(), &options("trf")).expect("fits");
        assert_gls("several", &result, &datasets, TOLERANCE);
        assert_eq!(result.dof, (N * datasets.len()) as i64 - 3);
        assert_eq!(result.bandwidth, Some(datasets.len()));
        let slices = result.dataset_slices.expect("slices");
        let parts: f64 = slices.iter().map(|slice| slice.chi2).sum();
        assert!(
            (parts - result.chi2).abs() <= 1e-12 * result.chi2,
            "{parts}"
        );
    }
    let bare = vec![dataset(5), correlated(1)];
    let error = fit(&graph(), bare, &options("lm")).expect_err("no σ");
    let CoreError::Input(InputError::NoiseMissing { dataset: 0 }) = error else {
        panic!("{error}");
    };
}

/// The rows of the returned Jacobian are whitened, so their normal matrix is the inverse of the covariance, and a
/// leverage is refused.
#[test]
fn a_returned_jacobian_is_whitened_and_leverages_are_refused() {
    let with = |jacobian, leverage| {
        let options = FitOptionsSpec {
            return_jacobian: jacobian,
            return_leverage: leverage,
            ..options("lm")
        };
        fit(&graph(), vec![correlated(1)], &options)
    };
    let result = with(true, false).expect("fits");
    let rows = result.jacobian.expect("a Jacobian");
    let covariance = result.covariance.expect("a covariance");
    for a in 0..3 {
        let normal = |k: usize| rows.iter().map(|row| row[a] * row[k]).sum::<f64>();
        for b in 0..3 {
            let products = covariance
                .iter()
                .enumerate()
                .map(|(k, row)| normal(k) * row[b]);
            let entry: f64 = products.sum();
            let want = f64::from(u8::from(a == b));
            assert!((entry - want).abs() < 1e-9, "{entry}");
        }
    }
    let error = with(false, true).expect_err("no leverages");
    assert_eq!(error.kind(), "invalid_option", "{error}");
}

/// Noise of pairs of points with the correlation `(κ − 1)/(κ + 1)`, whose correlation matrix has the condition number κ.
fn pairs(kappa: f64) -> MeasurementSpec {
    let below = |j: usize| {
        if j.is_multiple_of(2) {
            (kappa - 1.0) / (kappa + 1.0)
        } else {
            0.0
        }
    };
    let covariances = (0..N - 1).map(|j| 0.0025 * below(j)).collect();
    let mut data = dataset(1);
    // The curve itself, and noise that a pair shares.
    for i in 0..N {
        let x = data.x[0][i];
        let noise = 0.05 * (((i / 2) * 7 % 11) as f64 / 11.0 - 0.5);
        data.y[i] = 3.0 * (-(x - 0.4_f64).powi(2) / (2.0 * 0.7 * 0.7)).exp() + noise;
    }
    data.noise = banded(vec![vec![0.0025; N], covariances]);
    data
}

#[test]
fn an_ill_conditioned_covariance_warns_and_then_is_refused() {
    let quiet = fit(&graph(), vec![pairs(1e7)], &options("lm")).expect("fits");
    assert!(quiet.warnings.is_empty(), "{:?}", quiet.warnings);
    let result = fit(&graph(), vec![pairs(1e10)], &options("lm")).expect("fits");
    let kappa = result.kappa_lower_bound.expect("a condition number");
    assert!((kappa / 1e10 - 1.0).abs() < 1e-3, "{kappa:e}");
    let kinds: Vec<_> = result.warnings.iter().map(|w| w.kind).collect();
    assert_eq!(kinds, [ResultWarningKind::NoiseIllConditioned]);
    assert!(result.success, "{}", result.message);

    let good = correlated(1);
    let error = fit(&graph(), vec![good, pairs(1e13)], &options("lm")).expect_err("refused");
    let CoreError::Input(InputError::IllConditioned { dataset: 1, kappa }) = &error else {
        panic!("{error}");
    };
    assert_eq!(kappa, "1.0e13");
}

/// The point at which a matrix stops being positive definite is counted over all points, and no fit is tried.
#[test]
fn a_covariance_that_is_not_positive_definite_names_the_point() {
    let mut mask = vec![false; N];
    mask[3] = true;
    for (bandwidth, entry) in [(2, 0.0), (2, -0.1), (0, 0.0), (0, -1.0)] {
        let mut diagonals = diagonals(&RHO[..=bandwidth]);
        diagonals[0][30] = entry;
        let data = MeasurementSpec {
            noise: banded(diagonals),
            mask: Some(mask.clone()),
            ..dataset(1)
        };
        let error = fit(&graph(), vec![data.clone()], &options("lm")).expect_err("refused");
        assert_eq!(error.kind(), "not_positive_definite");
        let CoreError::Input(InputError::NotPositiveDefinite {
            dataset: 0,
            index: 30,
        }) = error
        else {
            panic!("{error}");
        };
        // Masked, the variance is not used.
        let mut mask = mask.clone();
        mask[30] = true;
        let data = MeasurementSpec {
            mask: Some(mask),
            ..data
        };
        fit(&graph(), vec![data], &options("lm")).expect("the others are fine");
    }
}

/// The Poisson objective has its own noise.
#[test]
fn counts_have_no_covariance_matrix() {
    let options = FitOptionsSpec {
        objective: ObjectiveKind::Poisson,
        ..options("lm")
    };
    let error = fit(&graph(), vec![correlated(1)], &options).expect_err("refused");
    assert_eq!(
        error.kind(),
        CoreError::spec(SpecErrorKind::InvalidOption, "").kind(),
        "{error}"
    );
    assert!(error.to_string().contains("noise"), "{error}");
}

/// A limit on two parameters is met, and the fit on the limit is that of a graph with the tie.
#[test]
fn a_relation_holds_with_correlated_noise() {
    let mut tied = graph();
    tied.nodes[0]
        .parameters
        .get_mut("sigma")
        .expect("a width")
        .value = 0.5;
    tied.relations = vec![RelationSpec {
        kind: RelationKind::Ratio,
        parameter: "g.amplitude".into(),
        reference: "g.sigma".into(),
        min: 0.0,
        max: 4.0,
        hidden: None,
    }]
    .into_iter()
    .collect();
    let result = fit(&tied, vec![correlated(1)], &options("trf")).expect("fits");
    let [a, c, s] = PARAMETERS.map(|key| result.parameters[key].value);
    assert!((a / s - 4.0).abs() < 1e-9, "{a} {s}");

    // On the limit the gradient of rᵀΣ⁻¹r/2 for (centre, width), with amplitude = 4 width, is 0.
    let data = correlated(1);
    let (sigma, _) = dense(std::slice::from_ref(&data));
    let x = &data.x[0];
    let shape = |i: usize| (-(x[i] - c).powi(2) / (2.0 * s * s)).exp();
    let r = Mat::from_fn(N, 1, |i, _| data.y[i] - a * shape(i));
    let j = Mat::from_fn(N, 2, |i, k| match k {
        0 => a * shape(i) * (x[i] - c) / (s * s),
        _ => 4.0 * shape(i) + a * shape(i) * (x[i] - c).powi(2) / s.powi(3),
    });
    let lu = sigma.partial_piv_lu();
    let normal = j.transpose() * lu.solve(&j);
    let step = normal.partial_piv_lu().solve(j.transpose() * lu.solve(&r));
    for k in 0..2 {
        let stderr = 1.0 / normal[(k, k)].sqrt();
        assert!(step[(k, 0)].abs() < 1e-3 * stderr, "{:e}", step[(k, 0)]);
    }
}

/// The covariance that smoothing with a width of 5 points leaves is refused, before a solver sees it.
#[test]
fn the_covariance_of_smoothed_data_is_refused() {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/fixtures/banded_smoothing_cov.json");
    let text = std::fs::read_to_string(&path).expect("the fixture");
    let mut fixture: Value = serde_json::from_str(&text).expect("JSON");
    let noise: NoiseSpec = serde_json::from_value(fixture["noise"].take()).expect("a covariance");
    let NoiseSpec::Banded { diagonals, .. } = &noise;
    let n = diagonals[0].len();
    let mut data = dataset(1);
    data.x[0].truncate(n);
    data.y.truncate(n);
    data.noise = Some(noise);
    let error = fit(&graph(), vec![data], &options("lm")).expect_err("refused");
    let kind = error.kind();
    assert!(
        ["not_positive_definite", "ill_conditioned"].contains(&kind),
        "{error}"
    );
}

/// `nnls` solves for the height alone, which has a closed form: `gᵀ Σ⁻¹ y / gᵀ Σ⁻¹ g`.
#[test]
fn a_linear_fit_whitens_too() {
    let mut linear = graph();
    for (name, p) in &mut linear.nodes[0].parameters {
        p.vary = name == "amplitude";
        p.min = 0.0;
    }
    let data = correlated(1);
    let (sigma, _) = dense(std::slice::from_ref(&data));
    let shape = |x: f64| (-(x - 0.2_f64).powi(2) / (2.0 * 0.9 * 0.9)).exp();
    let g = Mat::from_fn(N, 1, |i, _| shape(data.x[0][i]));
    let y = Mat::from_fn(N, 1, |i, _| data.y[i]);
    let lu = sigma.partial_piv_lu();
    let normal = (g.transpose() * lu.solve(&g))[(0, 0)];
    let height = (g.transpose() * lu.solve(&y))[(0, 0)] / normal;
    for solver in ["nnls", "lm"] {
        let result = fit(&linear, vec![data.clone()], &options(solver)).expect(solver);
        let got = &result.parameters["g.amplitude"];
        assert!((got.value / height - 1.0).abs() < 1e-10, "{solver}");
        let stderr = got.stderr.expect("a stderr");
        assert!((stderr * normal.sqrt() - 1.0).abs() < 1e-10, "{solver}");
    }
    // χ² is a parabola in the height, so its profile ends one standard error off.
    let level = 0.682_689_492_137_086;
    let interval = profile_interval(&linear, &[data], &options("lm"), "g.amplitude", level);
    let interval = interval.expect("an interval");
    for (end, sign) in [(interval.lower, -1.0), (interval.upper, 1.0)] {
        let ProfileEnd::At(end) = end else {
            panic!("{end:?}");
        };
        let off = (end - height) * normal.sqrt() - sign;
        assert!(off.abs() < 1e-6, "{off:e}");
    }
}
