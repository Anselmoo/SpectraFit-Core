//! `check_jvp` on existing kernels: it accepts correct Jacobians at generic
//! and degenerate points and rejects a wrong one.

use super::{check_jvp, JvpCheck};
use crate::moffat::Moffat;
use crate::{model_from_str, DerivativeRule, Model, Partials};
use std::borrow::Cow;

fn grid() -> Vec<Vec<f64>> {
    (0..41).map(|i| vec![-2.0 + 0.1 * f64::from(i)]).collect()
}

fn model(name: &str) -> Box<dyn Model> {
    model_from_str(name).unwrap_or_else(|| panic!("unknown model {name}"))
}

fn assert_passes(name: &str, points: &[Vec<f64>], params: &[f64]) {
    let report = check_jvp(model(name).as_ref(), points, params, &JvpCheck::default());
    assert!(
        report.passed(),
        "{name} at {params:?}: worst relative error {:.3e}, {} of {} failed, first {:?}",
        report.worst_rel_err,
        report.failures.len(),
        report.n_checked,
        report.failures.first()
    );
}

/// A Gaussian whose derivative with respect to `sigma` has the wrong sign.
struct BrokenGaussian;

impl Model for BrokenGaussian {
    fn eval(&self, x: &[f64], p: &[f64]) -> f64 {
        model("gaussian").eval(x, p)
    }
    fn jacobian_into(&self, x: &[f64], p: &[f64], out: &mut Partials<'_>) {
        for (j, exact) in model("gaussian").jacobian(x, p).into_iter().enumerate() {
            out.set(j, || if j == 2 { -exact } else { exact });
        }
    }
    fn feature_scales(&self, p: &[f64]) -> Vec<f64> {
        model("gaussian").feature_scales(p)
    }
    fn linear_reach(&self, p: &[f64], axis: &[f64]) -> Vec<Option<f64>> {
        model("gaussian").linear_reach(p, axis)
    }
    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }
    fn param_names(&self) -> Vec<Cow<'static, str>> {
        model("gaussian").param_names()
    }
}

/// A model whose declared Jacobian is NaN everywhere.
struct NanJacobian;

impl Model for NanJacobian {
    fn eval(&self, x: &[f64], p: &[f64]) -> f64 {
        p[0] * x[0]
    }
    fn jacobian_into(&self, _x: &[f64], _p: &[f64], out: &mut Partials<'_>) {
        out.set(0, || f64::NAN);
    }
    fn feature_scales(&self, _p: &[f64]) -> Vec<f64> {
        vec![1.0]
    }
    fn linear_reach(&self, _p: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        vec![None]
    }
    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }
    fn param_names(&self) -> Vec<Cow<'static, str>> {
        vec![Cow::Borrowed("slope")]
    }
}

#[test]
fn check_jvp_detects_sign_error() {
    let report = check_jvp(
        &BrokenGaussian,
        &grid(),
        &[1.0, 0.0, 0.5],
        &JvpCheck::default(),
    );
    assert!(report.worst_rel_err > 1e-2, "{}", report.worst_rel_err);
    assert!(!report.passed());
    // The same points and directions pass with the correct Jacobian.
    assert_passes("gaussian", &grid(), &[1.0, 0.0, 0.5]);
}

#[test]
fn harness_fails_a_non_finite_jacobian() {
    let report = check_jvp(&NanJacobian, &grid(), &[2.0], &JvpCheck::default());
    assert_eq!(report.failures.len(), report.n_checked);
    assert!(report.worst_rel_err.is_infinite());
}

#[test]
fn report_is_reproducible_and_seed_dependent() {
    let m = model("lorentzian");
    let params = [1.0, 0.2, 0.4];
    let cfg = JvpCheck {
        rtol: 1e-12,
        ..JvpCheck::default()
    };
    let a = check_jvp(m.as_ref(), &grid(), &params, &cfg);
    let b = check_jvp(m.as_ref(), &grid(), &params, &cfg);
    assert_eq!(a, b);
    assert_eq!(a.n_checked, 41 * 10);
    let c = check_jvp(
        m.as_ref(),
        &grid(),
        &params,
        &JvpCheck {
            seed: 1,
            ..cfg.clone()
        },
    );
    assert_ne!(a.worst_rel_err, c.worst_rel_err);
}

#[test]
fn explicit_atol_is_used() {
    let cfg = JvpCheck {
        atol: Some(0.5),
        ..JvpCheck::default()
    };
    // With an absolute tolerance of 0.5 the sign error on derivatives far
    // below 0.5 is not resolved, which shows the given atol is applied.
    let report = check_jvp(&BrokenGaussian, &grid(), &[1e-3, 0.0, 0.5], &cfg);
    assert!(report.passed(), "{:?}", report.failures.first());
    assert_eq!(report.atol, 0.5);
}

#[test]
#[should_panic(expected = "parameters given")]
fn wrong_parameter_count_is_a_test_error() {
    let _ = check_jvp(
        model("gaussian").as_ref(),
        &grid(),
        &[1.0, 0.0],
        &JvpCheck::default(),
    );
}

#[test]
fn gaussian_passes_at_generic_and_degenerate_points() {
    // A generic point alone would miss the places where a Jacobian goes
    // wrong: a centre at 0 puts a grid point where the centre derivative
    // vanishes and a step relative to `|p|` would be zero, and a peak far
    // narrower than the grid spacing leaves almost every value at zero, so
    // the default atol, not rtol, decides those entries.
    for params in [[1.0, 0.3, 0.8], [1.0, 0.0, 0.5], [1.0, 0.0, 1e-3]] {
        assert_passes("gaussian", &grid(), &params);
    }
}

#[test]
fn lorentzian_and_pseudo_voigt_pass_at_a_zero_centre() {
    assert_passes("lorentzian", &grid(), &[1.0, 0.0, 0.4]);
    // Mixing fraction strictly inside (0, 1): a central difference across 0
    // or 1 would leave the kernel's domain of the fraction.
    for fraction in [0.05, 0.5, 0.95] {
        assert_passes("pseudo_voigt", &grid(), &[1.5, 0.0, 0.8, fraction]);
    }
}

#[test]
fn true_voigt_passes_at_the_tight_tolerance() {
    assert_passes("true_voigt", &grid(), &[1.5, 0.0, 0.8, 0.6]);
    assert_passes("true_voigt", &grid(), &[1.5, 0.3, 0.2, 1.5]);
}

#[test]
fn gaussian2d_passes_on_a_two_dimensional_grid() {
    let points: Vec<Vec<f64>> = (0..25)
        .map(|k| vec![-1.0 + 0.5 * f64::from(k / 5), -1.0 + 0.5 * f64::from(k % 5)])
        .collect();
    assert_passes("gaussian2d", &points, &[2.0, 0.5, -0.5, 1.0, 1.5]);
    assert_passes("gaussian2d", &points, &[2.0, 0.0, 0.0, 1.0, 1.5]);
}

/// A Moffat whose position derivative is off by the relative `error`.
struct PlantedMoffat {
    error: f64,
}

impl Model for PlantedMoffat {
    fn eval(&self, x: &[f64], p: &[f64]) -> f64 {
        Moffat.eval(x, p)
    }
    fn jacobian_into(&self, x: &[f64], p: &[f64], out: &mut Partials<'_>) {
        for (j, exact) in Moffat.jacobian(x, p).into_iter().enumerate() {
            out.set(j, || {
                if j == 1 {
                    exact * (1.0 + self.error)
                } else {
                    exact
                }
            });
        }
    }
    fn feature_scales(&self, p: &[f64]) -> Vec<f64> {
        Moffat.feature_scales(p)
    }
    fn linear_reach(&self, p: &[f64], axis: &[f64]) -> Vec<Option<f64>> {
        Moffat.linear_reach(p, axis)
    }
    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }
    fn param_names(&self) -> Vec<Cow<'static, str>> {
        Moffat.param_names()
    }
}

/// 41 points over `center ± 4·width`.
fn around(center: f64, width: f64) -> Vec<Vec<f64>> {
    (-20..=20)
        .map(|i| vec![center + 0.2 * f64::from(i) * width])
        .collect()
}

#[test]
fn a_narrow_moffat_far_from_zero_passes_and_a_planted_error_fails() {
    for (center, width) in [(7100.0, 0.01), (7100.0, 1.0), (0.0, 1e-4), (0.0, 0.5)] {
        let params = [1.0, center, width, 2.5];
        let points = around(center, width);
        let cfg = JvpCheck::default();
        let exact = check_jvp(&PlantedMoffat { error: 0.0 }, &points, &params, &cfg);
        assert!(
            exact.passed(),
            "{params:?}: {:.2e}, {:?}",
            exact.worst_rel_err,
            exact.failures.first()
        );
        let planted = check_jvp(&PlantedMoffat { error: 1e-3 }, &points, &params, &cfg);
        assert!(!planted.passed(), "{params:?}");
        // Only a point where the position does not enter (the centre) can pass.
        assert!(
            planted.failures.len() >= planted.n_checked * 9 / 10,
            "{params:?}: {} of {}",
            planted.failures.len(),
            planted.n_checked
        );
        for f in &planted.failures {
            assert!(
                f.reference_err < 1e-2 * (f.analytic - f.reference).abs(),
                "{params:?}: {f:?}"
            );
        }
    }
}

#[test]
fn moffat_and_students_t_pass_at_any_centre() {
    for center in [0.0, 0.3] {
        assert_passes("moffat", &grid(), &[1.0, center, 0.5, 2.5]);
        assert_passes("students_t", &grid(), &[1.0, center, 0.5, 3.0]);
    }
}
