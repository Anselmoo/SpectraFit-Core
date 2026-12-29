//! Test kit for kernel authors: a Jacobian-vector-product check.
//!
//! Compiled only with the `testing` cargo feature (and for this crate's own
//! unit tests). [`check_jvp`](crate::testing::check_jvp) compares a model's
//! declared Jacobian ([`Model::jacobian_into`], the path the solvers use)
//! against a finite-difference reference along random directions in
//! parameter space, at every coordinate point the caller supplies.
//!
//! ## Reference derivative
//!
//! The check runs in relative parameter space: a unit direction `u` moves parameter
//! `i` along `v_i = L_i·u_i`, where `L` are the kernel's own lengths
//! ([`Model::feature_scales`]). So every parameter moves by a comparable part
//! of its length, and an error in the derivative of a wide parameter is not hidden
//! behind that of a narrow one. The reference for `J(x, p) * v` is a
//! Richardson-extrapolated central difference
//!
//! ```text
//! D(h) = [f(x, p + h v) - f(x, p - h v)] / (2 h)
//! R    = (4 D(h/2) - D(h)) / 3
//! h    = eps^(1/3)
//! ```
//!
//! `R` has truncation error of order `h^4`, so the reference is limited by
//! rounding, about `eps * |f| / h = 4e-11 |f|`, at any position and any width. The
//! steps are rounded to ones the parameters can really move by, and `v` with
//! them. The estimate `|R - D(h/2)|` is
//! reported with every failure, so a reader can tell a kernel error from a
//! noisy reference.
//!
//! ## Pass rule
//!
//! An entry fails when `|a - r| > max(rtol * |r|, atol)`, where `a` is the
//! declared `J * v` and `r` the reference. The relative error reported is
//! `|a - r| / max(|r|, atol / rtol)`, so an entry fails exactly when its
//! relative error exceeds `rtol`.
//!
//! ## Directions
//!
//! Directions come from an in-crate SplitMix64 generator (Steele, Lea and
//! Flood, "Fast splittable pseudorandom number generators", OOPSLA 2014,
//! doi:10.1145/2660193.2660195), with components uniform in `[-1, 1)` and the
//! vector scaled to unit Euclidean norm. The same seed gives the same
//! directions on every platform.
//!
//! Comparing a forward-mode derivative with finite differences along random
//! directions follows `check_jvp` in JAX (`jax/_src/public_test_util.py`).

use std::collections::BTreeMap;

use spectrafit_types::{CoreError, ModelTypeStr};

use crate::numdiff::{relative_step, representable_step};
use crate::{jacobian_api::check_arity, model_from_str_with_dims, Model, Partials};

/// Settings of [`check_jvp`].
#[derive(Debug, Clone, PartialEq)]
pub struct JvpCheck {
    /// Number of random directions tested at every point.
    pub n_directions: usize,
    /// Seed of the direction generator.
    pub seed: u64,
    /// Relative tolerance on `J * v`.
    pub rtol: f64,
    /// Absolute tolerance on `J * v`. `None` means `1e-10` times the largest
    /// `|f(x, p)|` over the points (and at least the smallest positive normal
    /// `f64`). That is the rounding of the reference with a margin of 3, so that entries where
    /// `J * v` is close to zero do not fail on rounding alone.
    pub atol: Option<f64>,
}

impl Default for JvpCheck {
    fn default() -> Self {
        Self {
            n_directions: 10,
            seed: 0,
            rtol: 1e-6,
            atol: None,
        }
    }
}

/// One entry of `J * v` that missed the tolerance.
#[derive(Debug, Clone, PartialEq)]
pub struct JvpFailure {
    /// Index into the `points` slice.
    pub point: usize,
    /// Index of the direction (0-based, in generation order).
    pub direction: usize,
    /// The declared Jacobian times the direction.
    pub analytic: f64,
    /// The Richardson-extrapolated finite-difference reference.
    pub reference: f64,
    /// `|analytic - reference| / max(|reference|, atol / rtol)`.
    pub rel_err: f64,
    /// Estimated error of the reference itself, `|R - D(h/2)|`.
    pub reference_err: f64,
}

/// Outcome of [`check_jvp`].
#[derive(Debug, Clone, PartialEq)]
pub struct JvpReport {
    /// Largest relative error over every point and direction (passing or
    /// not). `f64::INFINITY` if any value was not finite.
    pub worst_rel_err: f64,
    /// Every entry that missed the tolerance, in point-major order.
    pub failures: Vec<JvpFailure>,
    /// The absolute tolerance actually used.
    pub atol: f64,
    /// The kernel's own lengths the step was taken from ([`Model::feature_scales`]).
    pub feature_scales: Vec<f64>,
    /// Number of comparisons made (`points.len() * n_directions`; 0 for a
    /// model without parameters).
    pub n_checked: usize,
}

impl JvpReport {
    /// `true` when no entry missed the tolerance.
    #[must_use]
    pub fn passed(&self) -> bool {
        self.failures.is_empty()
    }
}

/// SplitMix64 (Steele, Lea and Flood 2014): a 64-bit generator with a single
/// word of state, enough for reproducible test directions.
pub(crate) struct SplitMix64(pub(crate) u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[-1, 1)` from the top 53 bits.
    fn next_signed_unit(&mut self) -> f64 {
        // 53 bits fit the f64 mantissa: the conversion is exact.
        let u = (self.next_u64() >> 11) as f64 * (1.0 / (1_u64 << 53) as f64);
        2.0 * u - 1.0
    }

    /// Uniform in `[low, high)`, for the property tests of the kernels.
    #[cfg(test)]
    pub(crate) fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * 0.5 * (self.next_signed_unit() + 1.0)
    }
}

/// `n` directions of dimension `dim`, each of unit Euclidean norm; none when
/// `dim` is 0 (a model without parameters has no Jacobian to check).
fn directions(seed: u64, n: usize, dim: usize) -> Vec<Vec<f64>> {
    if dim == 0 {
        return Vec::new();
    }
    let mut rng = SplitMix64(seed);
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let v: Vec<f64> = (0..dim).map(|_| rng.next_signed_unit()).collect();
        let norm = v.iter().map(|c| c * c).sum::<f64>().sqrt();
        // A draw with every component near zero carries no direction; skip it.
        if norm > 1e-3 {
            out.push(v.into_iter().map(|c| c / norm).collect());
        }
    }
    out
}

/// The steps `(h/2)·L_i·u_i` of a direction `u`, each rounded to one its parameter can
/// move by. Twice such a step is one too.
fn half_steps(params: &[f64], scales: &[f64], u: &[f64]) -> Vec<f64> {
    let t = 0.5 * relative_step();
    params
        .iter()
        .zip(scales.iter().zip(u))
        .map(|(&p, (l, u))| representable_step(p, t * l * u))
        .collect()
}

/// A curve with a declared Jacobian at given points: what [`check_curve`] checks.
pub trait Curve {
    /// Number of points.
    fn n_points(&self) -> usize;

    /// The value at the point with index `point`.
    fn value(&self, point: usize, params: &[f64]) -> f64;

    /// Write the declared derivative with respect to every parameter to `out`.
    fn jacobian_into(&self, point: usize, params: &[f64], out: &mut [f64]);

    /// One length per parameter, as [`Model::feature_scales`].
    fn lengths(&self, params: &[f64]) -> Vec<f64>;
}

/// One kernel at a list of coordinate vectors.
struct Kernel<'a> {
    model: &'a dyn Model,
    points: &'a [Vec<f64>],
}

impl Curve for Kernel<'_> {
    fn n_points(&self) -> usize {
        self.points.len()
    }

    fn value(&self, point: usize, params: &[f64]) -> f64 {
        self.model.eval(&self.points[point], params)
    }

    fn jacobian_into(&self, point: usize, params: &[f64], out: &mut [f64]) {
        self.model
            .jacobian_into(&self.points[point], params, &mut Partials::all(out));
    }

    fn lengths(&self, params: &[f64]) -> Vec<f64> {
        self.model.feature_scales(params)
    }
}

/// Check the declared Jacobian of `model` along random directions.
///
/// The step comes from [`Model::feature_scales`] alone (see the module
/// documentation). `points` holds one coordinate vector per point (length `model.n_dims()`
/// or more); `params` is in `model.param_names()` order. Every point is
/// checked along the same `cfg.n_directions` directions.
///
/// # Panics
///
/// Panics if `params.len()` differs from the number of model parameters, if
/// a point has fewer than `model.n_dims()` coordinates, or if `cfg.rtol` is
/// not positive. These are errors in the test, not in the model.
#[must_use]
pub fn check_jvp(
    model: &dyn Model,
    points: &[Vec<f64>],
    params: &[f64],
    cfg: &JvpCheck,
) -> JvpReport {
    let n_params = model.param_names().len();
    assert_eq!(
        params.len(),
        n_params,
        "check_jvp: {} parameters given, the model has {n_params}",
        params.len()
    );
    assert!(cfg.rtol > 0.0, "check_jvp: rtol must be positive");
    for (i, x) in points.iter().enumerate() {
        assert!(
            x.len() >= model.n_dims(),
            "check_jvp: point {i} has {} coordinates, the model needs {}",
            x.len(),
            model.n_dims()
        );
    }

    check_curve(&Kernel { model, points }, params, cfg)
}

/// [`check_jvp`] on any [`Curve`]: the check itself, without the tests of its input.
#[must_use]
pub fn check_curve(curve: &dyn Curve, params: &[f64], cfg: &JvpCheck) -> JvpReport {
    let n_params = params.len();
    let n_points = curve.n_points();
    let atol = cfg.atol.unwrap_or_else(|| {
        let f_max = (0..n_points)
            .map(|point| curve.value(point, params).abs())
            .filter(|f| f.is_finite())
            .fold(0.0_f64, f64::max);
        (1e-10 * f_max).max(f64::MIN_POSITIVE)
    });
    let floor = atol / cfg.rtol;

    let scales = curve.lengths(params);
    let dirs = directions(cfg.seed, cfg.n_directions, n_params);
    let h = relative_step();
    let mut jac = vec![0.0; n_params];
    let mut worst = 0.0_f64;
    let mut failures = Vec::new();

    for pi in 0..n_points {
        curve.jacobian_into(pi, params, &mut jac);
        for (di, u) in dirs.iter().enumerate() {
            let half = half_steps(params, &scales, u);
            let full: Vec<f64> = half.iter().map(|s| 2.0 * s).collect();
            let moved = |steps: &[f64], sign: f64| -> Vec<f64> {
                let pairs = params.iter().zip(steps);
                pairs.map(|(p, s)| p + sign * s).collect()
            };
            let quotient = |steps: &[f64], t: f64| {
                let (plus, minus) = (moved(steps, 1.0), moved(steps, -1.0));
                (curve.value(pi, &plus) - curve.value(pi, &minus)) / (2.0 * t)
            };
            let d_h = quotient(&full, h);
            let d_half = quotient(&half, 0.5 * h);
            let reference = (4.0 * d_half - d_h) / 3.0;
            let reference_err = (reference - d_half).abs();
            let analytic: f64 = jac.iter().zip(&full).map(|(j, s)| j * (s / h)).sum();

            let diff = (analytic - reference).abs();
            let rel_err = if diff.is_finite() {
                diff / reference.abs().max(floor)
            } else {
                f64::INFINITY
            };
            worst = worst.max(rel_err);
            // `rel_err` is never NaN: a non-finite difference is mapped to
            // infinity above.
            if rel_err > cfg.rtol {
                failures.push(JvpFailure {
                    point: pi,
                    direction: di,
                    analytic,
                    reference,
                    rel_err,
                    reference_err,
                });
            }
        }
    }

    JvpReport {
        worst_rel_err: worst,
        failures,
        atol,
        feature_scales: scales,
        n_checked: n_points * dirs.len(),
    }
}

/// Largest `n_directions` [`check_jvp_named`] accepts: 1000 times the default
/// of 10. It bounds the direction table (`n_directions` vectors of the
/// parameter count) and the run time, so a mistyped count is an error instead
/// of an allocation failure that aborts the process.
pub const MAX_DIRECTIONS: usize = 10_000;

/// [`check_jvp`] on a built-in kernel named by its wire string, with the
/// parameters keyed by name: the entry point of the Python test kit.
///
/// Returns the kernel's parameter names (the order of its Jacobian columns)
/// with the report.
///
/// `points` holds one coordinate vector per point; every point must have
/// exactly the kernel's number of coordinates (for `gaussian_nd` the length of
/// the first point sets the dimension). Every precondition of [`check_jvp`] is
/// checked here and returned as an error, so no input reaches its panics.
///
/// # Errors
///
/// [`CoreError::Eval`] for: an unknown kernel name (`unknown model type`); `kinetic_ode`, whose
/// curve has the tolerance of a solver;
/// parameter keys that are not exactly the kernel's names (`kernel '<kind>'
/// takes [..]; missing [..], unexpected [..]`); a non-finite parameter; no
/// points; a point with the wrong number of coordinates or a non-finite one;
/// `n_directions` outside `1..=MAX_DIRECTIONS`; a `rtol` or an `atol` that
/// is not positive and finite.
/// Checks run in that order, before any kernel call.
pub fn check_jvp_named(
    kind: &str,
    params: &BTreeMap<String, f64>,
    points: &[Vec<f64>],
    cfg: &JvpCheck,
) -> Result<(Vec<String>, JvpReport), CoreError> {
    let err = |msg: String| Err(CoreError::Eval(msg));
    let dims = points.first().map(Vec::len);
    let Some(model) = model_from_str_with_dims(kind, dims.or(Some(1))) else {
        return err(format!("unknown model type: '{kind}'"));
    };
    if kind == ModelTypeStr::KineticOde.as_str() {
        return err(format!(
            "check_jvp does not support '{kind}': its curve has the tolerance of a solver, which a difference \
             divides by the step"
        ));
    }
    let names: Vec<String> = model.param_names().iter().map(|n| n.to_string()).collect();
    check_arity(kind, &names, params)?;
    let ordered: Vec<f64> = names.iter().map(|n| params[n]).collect();
    if let Some((n, _)) = names.iter().zip(&ordered).find(|(_, v)| !v.is_finite()) {
        return err(format!("parameter '{n}' is not finite"));
    }
    if points.is_empty() {
        return err("check_jvp needs at least one point".to_string());
    }
    let n_dims = model.n_dims();
    for (i, x) in points.iter().enumerate() {
        if x.len() != n_dims || x.is_empty() {
            return err(format!(
                "point {i} has {} coordinates; kernel '{kind}' takes {n_dims}",
                x.len()
            ));
        }
        if let Some(j) = x.iter().position(|v| !v.is_finite()) {
            return err(format!("point {i} coordinate {j} is not finite"));
        }
    }
    if cfg.n_directions == 0 || cfg.n_directions > MAX_DIRECTIONS {
        return err(format!(
            "n_directions must be between 1 and {MAX_DIRECTIONS}, got {}",
            cfg.n_directions
        ));
    }
    if !(cfg.rtol.is_finite() && cfg.rtol > 0.0) {
        return err(format!(
            "rtol must be positive and finite, got {}",
            cfg.rtol
        ));
    }
    if let Some(atol) = cfg.atol {
        if !(atol.is_finite() && atol > 0.0) {
            return err(format!("atol must be positive and finite, got {atol}"));
        }
    }
    let report = check_jvp(model.as_ref(), points, &ordered, cfg);
    Ok((names, report))
}

#[cfg(test)]
mod kernel_tests;
#[cfg(test)]
mod recipe_tests;
#[cfg(test)]
pub(crate) mod recipes;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_matches_the_reference_sequence() {
        // First outputs for state 0 of the reference C implementation
        // (Vigna, splitmix64.c).
        let mut rng = SplitMix64(0);
        assert_eq!(rng.next_u64(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(rng.next_u64(), 0x6E78_9E6A_A1B9_65F4);
        assert_eq!(rng.next_u64(), 0x06C4_5D18_8009_454F);
    }

    #[test]
    fn directions_are_unit_and_reproducible() {
        let a = directions(7, 10, 4);
        let b = directions(7, 10, 4);
        assert_eq!(a, b);
        for v in &a {
            let norm = v.iter().map(|c| c * c).sum::<f64>().sqrt();
            assert!((norm - 1.0).abs() < 1e-14, "{norm}");
        }
        assert_ne!(a, directions(8, 10, 4));
        assert!(directions(7, 10, 0).is_empty());
    }

    #[test]
    fn default_settings_are_pinned() {
        assert_eq!(
            JvpCheck::default(),
            JvpCheck {
                n_directions: 10,
                seed: 0,
                rtol: 1e-6,
                atol: None,
            }
        );
    }

    #[test]
    fn steps_follow_the_lengths_and_not_the_values() {
        let moffat = crate::model_from_str("moffat").expect("moffat");
        let u = [0.5, -0.5, 0.5, 0.5];
        for center in [7100.0, 0.0] {
            let p = [1.0, center, 0.01, 2.5];
            let half = half_steps(&p, &moffat.feature_scales(&p), &u);
            for (got, want) in half.iter().zip([0.5, -0.005, 0.005, 1.25]) {
                let want = 0.5 * f64::EPSILON.cbrt() * want;
                assert!((got - want).abs() < 1e-4 * want.abs(), "{got} vs {want}");
            }
        }
    }

    #[test]
    fn a_length_below_the_resolution_of_its_parameter_fails_the_check() {
        // A width of 1e-9 at position 7100: the position cannot move by 6e-15.
        let moffat = crate::model_from_str("moffat").expect("moffat");
        let p = [1.0, 7100.0, 1e-9, 2.5];
        let report = check_jvp(moffat.as_ref(), &[vec![7100.0]], &p, &JvpCheck::default());
        assert!(!report.passed());
        assert!(report.worst_rel_err.is_infinite());
    }

    /// `f(x, p) = slope * x`, with an exact Jacobian.
    struct Line;

    impl Model for Line {
        fn eval(&self, x: &[f64], p: &[f64]) -> f64 {
            p[0] * x[0]
        }
        fn jacobian_into(&self, x: &[f64], _p: &[f64], out: &mut Partials<'_>) {
            out.set(0, || x[0]);
        }
        fn feature_scales(&self, _p: &[f64]) -> Vec<f64> {
            vec![1.0]
        }
        fn linear_reach(&self, _p: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
            vec![None]
        }
        fn derivative_rule(&self) -> crate::DerivativeRule {
            crate::DerivativeRule::Exact
        }
        fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
            vec![std::borrow::Cow::Borrowed("slope")]
        }
    }

    #[test]
    fn default_atol_is_1e_10_of_the_largest_value() {
        // Largest |f| over the points is |2 * -3| = 6.
        let points = [vec![1.0], vec![-3.0], vec![0.5]];
        let report = check_jvp(&Line, &points, &[2.0], &JvpCheck::default());
        assert!(report.passed());
        assert_eq!(report.atol, 1e-10 * 6.0);
        // A model that is zero at every point falls back to the smallest
        // positive normal f64.
        let report = check_jvp(&Line, &points, &[0.0], &JvpCheck::default());
        assert_eq!(report.atol, f64::MIN_POSITIVE);
    }

    #[test]
    fn first_direction_is_pinned() {
        // The first of 10 three-component directions for seed 0xC0FFEE. A
        // change of generator or normalisation moves these values.
        let v = &directions(0xC0FFEE, 10, 3)[0];
        // Independently computed in Python (float64, same operations).
        let want: [f64; 3] = [
            0.563_729_657_975_388_4,
            0.823_878_361_113_029_5,
            0.058_594_528_828_723_5,
        ];
        for (got, want) in v.iter().zip(want) {
            assert_eq!(got.to_bits(), want.to_bits(), "{v:?}");
        }
    }

    fn named(pairs: &[(&str, f64)]) -> BTreeMap<String, f64> {
        pairs.iter().map(|(k, v)| ((*k).to_string(), *v)).collect()
    }

    fn line_points() -> Vec<Vec<f64>> {
        (0..21).map(|i| vec![-2.0 + 0.2 * f64::from(i)]).collect()
    }

    fn gaussian_params() -> BTreeMap<String, f64> {
        named(&[("amplitude", 1.5), ("center", 0.2), ("sigma", 0.8)])
    }

    fn named_err(
        kind: &str,
        params: &BTreeMap<String, f64>,
        points: &[Vec<f64>],
        cfg: &JvpCheck,
    ) -> String {
        match check_jvp_named(kind, params, points, cfg) {
            Err(CoreError::Eval(msg)) => msg,
            other => panic!("expected an evaluation error, got {other:?}"),
        }
    }

    #[test]
    fn named_check_equals_the_positional_check() {
        let cfg = JvpCheck::default();
        let (names, report) =
            check_jvp_named("gaussian", &gaussian_params(), &line_points(), &cfg).expect("valid");
        assert_eq!(names, ["amplitude", "center", "sigma"]);
        let positional = check_jvp(
            crate::model_from_str("gaussian")
                .expect("gaussian")
                .as_ref(),
            &line_points(),
            &[1.5, 0.2, 0.8],
            &cfg,
        );
        assert_eq!(report, positional);
        assert!(report.passed());
        assert_eq!(report.n_checked, 21 * 10);
    }

    #[test]
    fn named_check_passes_the_settings_through() {
        let cfg = JvpCheck {
            n_directions: 3,
            seed: 11,
            rtol: 1e-3,
            atol: Some(1e-9),
        };
        let (_, report) =
            check_jvp_named("gaussian", &gaussian_params(), &line_points(), &cfg).expect("valid");
        assert_eq!(report.n_checked, 21 * 3);
        assert_eq!(report.atol, 1e-9);
    }

    #[test]
    fn named_check_sizes_gaussian_nd_from_the_points() {
        let points: Vec<Vec<f64>> = (0..9)
            .map(|k| vec![-1.0 + 0.5 * f64::from(k / 3), -1.0 + 0.5 * f64::from(k % 3)])
            .collect();
        let params = named(&[
            ("amplitude", 2.0),
            ("center_0", 0.1),
            ("center_1", -0.2),
            ("sigma_0", 0.9),
            ("sigma_1", 1.3),
        ]);
        let (names, report) =
            check_jvp_named("gaussian_nd", &params, &points, &JvpCheck::default()).expect("valid");
        assert_eq!(names.len(), 5);
        assert!(report.passed(), "{:?}", report.failures.first());
    }

    #[test]
    fn named_check_accepts_the_largest_direction_count() {
        let cfg = JvpCheck {
            n_directions: MAX_DIRECTIONS,
            ..JvpCheck::default()
        };
        let (_, report) =
            check_jvp_named("gaussian", &gaussian_params(), &[vec![0.3]], &cfg).expect("valid");
        assert_eq!(report.n_checked, MAX_DIRECTIONS);
    }

    #[test]
    fn named_check_rejects_invalid_input_before_any_kernel_call() {
        let cfg = JvpCheck::default();
        let pts = line_points();
        let g = gaussian_params();
        assert!(named_err("no_such_kernel", &g, &pts, &cfg).starts_with("unknown model type"));
        let missing = named(&[("amplitude", 1.0), ("center", 0.0)]);
        assert!(named_err("gaussian", &missing, &pts, &cfg).contains("missing [sigma]"));
        let mut extra = g.clone();
        extra.insert("width".into(), 1.0);
        assert!(named_err("gaussian", &extra, &pts, &cfg).contains("unexpected [width]"));
        let mut nan = g.clone();
        nan.insert("sigma".into(), f64::NAN);
        assert_eq!(
            named_err("gaussian", &nan, &pts, &cfg),
            "parameter 'sigma' is not finite"
        );
        assert_eq!(
            named_err("gaussian", &g, &[], &cfg),
            "check_jvp needs at least one point"
        );
        assert_eq!(
            named_err("gaussian", &g, &[vec![0.0], vec![0.0, 1.0]], &cfg),
            "point 1 has 2 coordinates; kernel 'gaussian' takes 1"
        );
        assert_eq!(
            named_err("gaussian", &g, &[vec![0.0], vec![f64::INFINITY]], &cfg),
            "point 1 coordinate 0 is not finite"
        );
        let nd = named(&[("amplitude", 1.0)]);
        assert_eq!(
            named_err("gaussian_nd", &nd, &[vec![]], &cfg),
            "point 0 has 0 coordinates; kernel 'gaussian_nd' takes 0"
        );
        let zero_dirs = JvpCheck {
            n_directions: 0,
            ..JvpCheck::default()
        };
        assert_eq!(
            named_err("gaussian", &g, &pts, &zero_dirs),
            "n_directions must be between 1 and 10000, got 0"
        );
        for n in [MAX_DIRECTIONS + 1, 1_000_000_000_000, 1 << 62, usize::MAX] {
            let huge = JvpCheck {
                n_directions: n,
                ..JvpCheck::default()
            };
            assert_eq!(
                named_err("gaussian", &g, &pts, &huge),
                format!("n_directions must be between 1 and 10000, got {n}")
            );
        }
        for rtol in [0.0, -1e-6, f64::NAN, f64::INFINITY] {
            let bad = JvpCheck {
                rtol,
                ..JvpCheck::default()
            };
            assert!(named_err("gaussian", &g, &pts, &bad).starts_with("rtol must be positive"));
        }
        for atol in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let bad = JvpCheck {
                atol: Some(atol),
                ..JvpCheck::default()
            };
            assert!(named_err("gaussian", &g, &pts, &bad).starts_with("atol must be positive"));
        }
    }
}
