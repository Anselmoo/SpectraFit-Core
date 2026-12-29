//! The kernels that are linear in every coefficient: Chebyshev series and surfaces, cubic B-splines.

use faer::Mat;
use spectrafit_models::{all_model_types, kernel, model_from_str, KernelArgs, Model};
use spectrafit_types::{CoreError, ModelTypeStr};

fn with_terms(kind: &ModelTypeStr, terms: usize) -> Box<dyn Model> {
    kernel(kind, &KernelArgs::with_terms(terms)).expect("a kernel")
}

/// `n` points from `low` to `high`.
fn grid(low: f64, high: f64, n: u32) -> impl Iterator<Item = f64> {
    (0..n).map(move |i| low + (high - low) * f64::from(i) / f64::from(n - 1))
}

/// Largest over smallest eigenvalue of `JᵀJ`, which is the square of that of the singular values of `J`.
fn condition(rows: &[Vec<f64>]) -> f64 {
    let j = Mat::from_fn(rows.len(), rows[0].len(), |i, k| rows[i][k]);
    let s = j.singular_values().expect("converges");
    (s[0] / s[s.len() - 1]).powi(2)
}

/// Both names are known. The splines of 12 knots add up to 1.
#[test]
fn bspline_chebyshev_registered_and_partition() {
    for kind in ["chebyshev", "bspline"] {
        assert!(all_model_types().contains(&kind), "{kind}");
        assert!(model_from_str(kind).is_some(), "{kind}");
    }
    // Knots at uneven distances, and those of a photon energy.
    let uneven = |i: u32| f64::from(i) + 0.3 * f64::from(i).sin();
    for (origin, step) in [(0.0, 1.0), (7100.0, 0.02), (-3.0, 40.0)] {
        let knots: Vec<f64> = (0..12).map(|i| origin + step * uneven(i)).collect();
        let spline = with_terms(&ModelTypeStr::BSpline, 12);
        assert_eq!(spline.param_names().len(), 14 + 12);
        let params = [vec![1.0; 14], knots.clone()].concat();
        for x in grid(knots[0], knots[11], 10_000) {
            let sum: f64 = spline.jacobian(&[x], &params)[..14].iter().sum();
            assert!((sum - 1.0).abs() <= 1e-14, "{x}: {sum}");
            assert!((spline.eval(&[x], &params) - 1.0).abs() <= 1e-14, "{x}");
        }
    }
}

/// The normal matrix of a series of order 10 is well conditioned, that of powers of the same variable is
/// not.
#[test]
fn chebyshev_columns_are_well_conditioned() {
    let series = with_terms(&ModelTypeStr::Chebyshev, 11);
    let params = [vec![0.3; 11], vec![7100.0, 7250.0]].concat();
    let points: Vec<f64> = grid(7100.0, 7250.0, 10_000).collect();
    let columns = |x: &f64| series.jacobian(&[*x], &params)[..11].to_vec();
    let rows: Vec<Vec<f64>> = points.iter().map(columns).collect();
    let kappa = condition(&rows);
    assert!(kappa < 1e2, "{kappa:e}");
    let powers: Vec<Vec<f64>> = grid(-1.0, 1.0, 10_000)
        .map(|u| (0..11).map(|k| u.powi(k)).collect())
        .collect();
    let kappa = condition(&powers);
    assert!(kappa > 1e6, "{kappa:e}");
}

/// Value and slope are those of NumPy and SciPy, also at the knots and outside the domain
/// (`tests/data/gen_basis_reference.py`).
#[test]
fn the_curves_are_those_of_numpy_and_scipy() {
    let mut seen = 0;
    for line in include_str!("data/basis_reference.csv").lines().skip(1) {
        let cells: Vec<&str> = line.split(',').collect();
        let list = |i: usize| -> Vec<f64> {
            let numbers = cells[i].split(' ').map(|c| c.parse().expect("a number"));
            numbers.collect()
        };
        let (constants, c) = (list(1), list(2));
        let (x, value, slope) = (list(3)[0], list(4)[0], list(5)[0]);
        let (kind, terms) = match cells[0] {
            "chebyshev" => (ModelTypeStr::Chebyshev, c.len()),
            _ => (ModelTypeStr::BSpline, constants.len()),
        };
        let model = with_terms(&kind, terms);
        let params = [c, constants.clone()].concat();
        let size = params[..params.len() - constants.len()]
            .iter()
            .map(|c| c.abs())
            .sum::<f64>()
            .max(value.abs());
        let got = model.eval(&[x], &params);
        // The position has the rounding of its distance to the start of the domain.
        let length = constants[constants.len() - 1] - constants[0];
        let moved = 4.0 * f64::EPSILON * (constants[0].abs() + length) * slope.abs();
        assert!((got - value).abs() <= 1e-13 * size + moved, "{line}: {got}");
        // All constants moved together move the curve: the sum of their columns is −slope.
        let columns = model.jacobian(&[x], &params);
        let by_shift: f64 = columns[params.len() - constants.len()..].iter().sum();
        let steep = size * (terms * terms) as f64 / length;
        let bound = 1e-11 * steep.max(slope.abs()) * (1.0 + constants[0].abs() / length);
        assert!((by_shift + slope).abs() <= bound, "{line}: {by_shift}");
        seen += 1;
    }
    assert_eq!(seen, 296);
}

/// Constants out of order are refused, whatever the points.
#[test]
fn constants_out_of_order_are_refused() {
    let refusal = |kind: ModelTypeStr, params: &[f64]| {
        let model = kernel(&kind, &KernelArgs::with_terms(2)).expect("a kernel");
        match model.check(&[], params) {
            Err(CoreError::Spec { message, .. }) => message,
            other => panic!("expected a refusal, got {other:?}"),
        }
    };
    let series = |low, high| refusal(ModelTypeStr::Chebyshev, &[1.0, 1.0, low, high]);
    assert_eq!(series(2.0, 2.0), "x_min = 2 must lie below x_max = 2");
    assert_eq!(series(3.0, 2.0), "x_min = 3 must lie below x_max = 2");
    let spline = refusal(ModelTypeStr::BSpline, &[1.0, 1.0, 1.0, 1.0, 3.0, 3.0]);
    assert_eq!(spline, "the knots must increase: t0 = 3 and t1 = 3");
}

/// 100 × 100 points on the square from −1 to 1.
fn square() -> impl Iterator<Item = [f64; 2]> {
    grid(-1.0, 1.0, 100).flat_map(|x| grid(-1.0, 1.0, 100).map(move |y| [x, y]))
}

/// The normal matrix of the surface has the condition number 12, that of the powers `xⁱyʲ` 75.
#[test]
fn poly2d_columns_are_well_conditioned() {
    let surface = model_from_str("poly2d").expect("registered");
    let params = [vec![0.3; 10], vec![-1.0, 1.0, -1.0, 1.0]].concat();
    let columns = |x: [f64; 2]| surface.jacobian(&x, &params)[..10].to_vec();
    let kappa = condition(&square().map(columns).collect::<Vec<_>>());
    assert!(kappa < 20.0, "{kappa}");
    let powers = |[x, y]: [f64; 2]| {
        let orders = (0..4).flat_map(|n| (0..=n).map(move |j| (n - j, j)));
        orders.map(|(i, j)| x.powi(i) * y.powi(j)).collect()
    };
    let kappa = condition(&square().map(powers).collect::<Vec<_>>());
    assert!(kappa > 60.0, "{kappa}");
}

/// The surface `K0 + K1·x + K2·y + K3·x² + K4·xy + K5·y² + K6·x³ + K7·x²y + K8·xy² + K9·y³` in the
/// parameters of the kernel on the square from −1 to 1, where `x² = (1 + T₂)/2` and
/// `x³ = (3T₁ + T₃)/4`.
#[test]
fn poly2d_equals_the_surface_in_powers() {
    let k = [1.3, -0.7, 0.4, 2.1, -1.6, 0.9, 0.35, -1.2, 0.8, -0.45];
    let c = [
        k[0] + (k[3] + k[5]) / 2.0,
        k[1] + 3.0 * k[6] / 4.0 + k[8] / 2.0,
        k[2] + 3.0 * k[9] / 4.0 + k[7] / 2.0,
        k[3] / 2.0,
        k[4],
        k[5] / 2.0,
        k[6] / 4.0,
        k[7] / 2.0,
        k[8] / 2.0,
        k[9] / 4.0,
    ];
    let surface = model_from_str("poly2d").expect("registered");
    let params = [&c[..], &[-1.0, 1.0, -1.0, 1.0]].concat();
    let powers = |[x, y]: [f64; 2]| {
        let square = k[3] * x * x + k[4] * x * y + k[5] * y * y;
        let cube = k[6] * x.powi(3) + k[7] * x * x * y + k[8] * x * y * y + k[9] * y.powi(3);
        k[0] + k[1] * x + k[2] * y + square + cube
    };
    let height = square().map(|p| powers(p).abs()).fold(0.0, f64::max);
    for p in square() {
        let (got, want) = (surface.eval(&p, &params), powers(p));
        assert!((got - want).abs() <= 1e-12 * height, "{p:?}: {got} {want}");
    }
}
