//! Derivatives far from zero and of narrow curves, against formulas written out here.
//!
//! At position 7100 with widths 1 and 0.01 and at position 0 with width 1e-4, each derivative has to
//! equal its formula to 1e-6 of the largest entry of its column. The kernels here are `pseudo_voigt`,
//! `true_voigt`, `arctan_step`, `erfc_step`, `exp_gaussian`, the peaks on two coordinates and
//! `kinetic_species`. They are among those that `tests/kernel_jacobian_reference.rs` does not compare
//! at these places. Two others, `gaussian` and `lorentzian`, are compared with their formulas in
//! `tests/parity/test_kernel_jacobian_closed_forms.py` at the root of the repository.
//!
//! With `z = (x − c)/σ` a curve is `f(z)`, so `∂f/∂c = −f'/σ` and `∂f/∂σ = −z·f'/σ` while the other
//! parameters are held. All formulas are in `z`, and `z` is made without `x − c`, so none of them
//! loses digits at 7100.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use spectrafit_models::{model_from_str, Model};

/// Position and width of every comparison.
const PLACES: [(f64, f64); 3] = [(7100.0, 1.0), (7100.0, 0.01), (0.0, 1e-4)];

/// Largest difference allowed, in parts of the largest entry of the column.
const RTOL: f64 = 1e-6;

/// The points in units of the width.
fn steps() -> impl Iterator<Item = f64> {
    (-20..=20).map(|i| 0.2 * f64::from(i))
}

/// The density of the standard normal distribution.
fn phi(z: f64) -> f64 {
    (-0.5 * z * z).exp() / (2.0 * PI).sqrt()
}

/// Compares every column of `model` at `points` with the rows of `exact`, and shows that an error of
/// 1e-3 in any one column is seen.
fn compare(name: &str, model: &dyn Model, params: &[f64], points: &[Vec<f64>], exact: &[Vec<f64>]) {
    let got: Vec<Vec<f64>> = points.iter().map(|x| model.jacobian(x, params)).collect();
    for (j, column) in model.param_names().iter().enumerate() {
        let largest = exact.iter().fold(0.0_f64, |m, row| m.max(row[j].abs()));
        assert!(largest > 0.0, "{name} {column} does nothing");
        let worst = |factor: f64| {
            let pairs = got.iter().zip(exact);
            pairs.fold(0.0_f64, |m, (g, e)| {
                let error = (factor * g[j] - e[j]).abs() / largest;
                if error.is_nan() {
                    f64::INFINITY
                } else {
                    m.max(error)
                }
            })
        };
        let error = worst(1.0);
        assert!(error <= RTOL, "{name} {params:?}, {column}: {error:.1e}");
        assert!(worst(1.001) > RTOL, "{name} {column}: an error is not seen");
    }
}

/// [`compare`] for a kernel of one coordinate at every place. `case` gives the parameters
/// at `(c, σ)`, and the exact derivatives at `z` for them.
fn compare_everywhere(
    kind: &str,
    params: impl Fn(f64, f64) -> Vec<f64>,
    exact: impl Fn(f64, &[f64]) -> Vec<f64>,
) {
    let model = model_from_str(kind).expect("registered");
    for (c, s) in PLACES {
        let p = params(c, s);
        let points: Vec<Vec<f64>> = steps().map(|z| vec![c + z * s]).collect();
        let rows: Vec<Vec<f64>> = steps().map(|z| exact(z, &p)).collect();
        compare(kind, model.as_ref(), &p, &points, &rows);
    }
}

/// `A·(η·L + (1 − η)·G)` with `L = 1/(1 + z²)` and `G = exp(−z²/2)`.
#[test]
fn pseudo_voigt_has_the_closed_form() {
    compare_everywhere(
        "pseudo_voigt",
        |c, s| vec![2.5, c, s, 0.4],
        |z, p| {
            let (a, s, eta) = (p[0], p[2], p[3]);
            let (l, g) = (1.0 / (1.0 + z * z), (-0.5 * z * z).exp());
            let slope = a * (-2.0 * eta * z * l * l - (1.0 - eta) * z * g);
            vec![
                eta * l + (1.0 - eta) * g,
                -slope / s,
                -z * slope / s,
                a * (l - g),
            ]
        },
    );
}

/// `A·(½ + arctan(z)/π)`.
#[test]
fn arctan_step_has_the_closed_form() {
    compare_everywhere(
        "arctan_step",
        |c, s| vec![2.5, c, s],
        |z, p| {
            let slope = p[0] / (PI * (1.0 + z * z));
            vec![0.5 + z.atan() / PI, -slope / p[2], -z * slope / p[2]]
        },
    );
}

/// `(A/2)·erfc(z/√2)`, whose slope over `z` is `−A·φ(z)`.
#[test]
fn erfc_step_has_the_closed_form() {
    compare_everywhere(
        "erfc_step",
        |c, s| vec![2.5, c, s],
        |z, p| {
            let slope = -p[0] * phi(z);
            vec![
                0.5 * libm::erfc(z * FRAC_1_SQRT_2),
                -slope / p[2],
                -z * slope / p[2],
            ]
        },
    );
}

/// The convolution of a Gaussian of width 1 with the Lorentzian `L = g/(t² + g²)` at `z`, and its
/// derivatives over `z` and `g`, up to one common factor.
///
/// The trapezoidal rule with the step `h` is exact up to `exp(−2π·g/h)`, here 1e-32.
fn convolved(z: f64, g: f64) -> [f64; 3] {
    let h = 0.05;
    let mut sum = [0.0; 3];
    for i in -200..=200 {
        let u = f64::from(i) * h;
        let t = z - u;
        let d = t * t + g * g;
        let weight = phi(u);
        sum[0] += weight * g / d;
        sum[1] -= weight * 2.0 * g * t / (d * d);
        sum[2] += weight * (t * t - g * g) / (d * d);
    }
    sum
}

/// `A·V(z, g)/V(0, g)` with `V` the convolution integral and `g = γ/σ`.
#[test]
fn true_voigt_has_the_convolution_integral() {
    compare_everywhere(
        "true_voigt",
        |c, s| vec![2.5, c, s, 0.6 * s],
        |z, p| {
            let (a, s, g) = (p[0], p[2], p[3] / p[2]);
            let ([v, by_z, by_g], [top, _, top_by_g]) = (convolved(z, g), convolved(0.0, g));
            let slope = a * by_z / top;
            let by_g = a * (by_g - v * top_by_g / top) / top;
            vec![v / top, -slope / s, -(z * slope + g * by_g) / s, by_g / s]
        },
    );
}

/// A decay that starts at time 0, convolved with a Gaussian of width 1:
/// `E(k, z) = ½·exp(k²/2 − k·z)·erfc((k − z)/√2)`, and its derivatives over `k` and `z`.
fn decay(k: f64, z: f64) -> [f64; 3] {
    let value = 0.5 * (0.5 * k * k - k * z).exp() * libm::erfc((k - z) * FRAC_1_SQRT_2);
    [value, (k - z) * value - phi(z), phi(z) - k * value]
}

/// `A·γ·E(γσ, z)`.
#[test]
fn exp_gaussian_has_the_closed_form() {
    compare_everywhere(
        "exp_gaussian",
        |c, s| vec![2.5, c, s, 0.8 / s],
        |z, p| {
            let (a, s, gamma) = (p[0], p[2], p[3]);
            let [e, by_k, by_z] = decay(gamma * s, z);
            let slope = a * gamma * by_z;
            vec![
                gamma * e,
                -slope / s,
                -z * slope / s + a * gamma * gamma * by_k,
                a * (e + gamma * s * by_k),
            ]
        },
    );
}

/// The first species turns into the second at the rate `k`, which decays at the rate `l`:
/// `n₀ = p₀·E(k)` and `n₁ = p₁·E(l) + p₀·k·(E(k) − E(l))/(l − k)`, observed as `A₀·n₀ + A₁·n₁`.
#[test]
fn kinetic_species_has_the_closed_form() {
    let names = model_from_str("kinetic_species").expect("registered");
    let expected = [
        "amplitude_0",
        "amplitude_1",
        "k_0_1",
        "k_1",
        "population_0",
        "population_1",
        "center",
        "sigma",
    ];
    assert_eq!(names.param_names(), expected);
    compare_everywhere(
        "kinetic_species",
        |c, s| vec![2.5, -1.1, 1.7 / s, 0.4 / s, 1.0, 0.2, c, s],
        |z, p| {
            let [a0, a1, k, l, p0, p1, _, s] = *p else {
                panic!("eight parameters")
            };
            let ([ek, ek_k, ek_z], [el, el_l, el_z]) = (decay(k * s, z), decay(l * s, z));
            // The signal is `first·E(k) + second·E(l)`.
            let fed = a1 * p0 * k / (l - k);
            let (first, second) = (a0 * p0 + fed, a1 * p1 - fed);
            let (fed_k, fed_l) = (a1 * p0 * l / (l - k).powi(2), -fed / (l - k));
            let slope = first * ek_z + second * el_z;
            vec![
                p0 * ek,
                p1 * el + p0 * k * (ek - el) / (l - k),
                fed_k * (ek - el) + first * s * ek_k,
                fed_l * (ek - el) + second * s * el_l,
                a0 * ek + a1 * k * (ek - el) / (l - k),
                a1 * el,
                -slope / s,
                -z * slope / s + first * k * ek_k + second * l * el_l,
            ]
        },
    );
}

/// `A·exp(−(a² − 2ρ·a·b + b²)/(2·(1 − ρ²)))` with `a` and `b` the coordinates in units of the widths,
/// and its derivatives over the amplitude, both centres, both widths and `ρ`.
fn tilted_peak(a: f64, b: f64, amplitude: f64, widths: [f64; 2], rho: f64) -> Vec<f64> {
    let free = 1.0 - rho * rho;
    let square = a * a - 2.0 * rho * a * b + b * b;
    let unit = (-square / (2.0 * free)).exp();
    let f = amplitude * unit;
    let (by_a, by_b) = (f * (a - rho * b) / free, f * (b - rho * a) / free);
    vec![
        unit,
        by_a / widths[0],
        by_b / widths[1],
        by_a * a / widths[0],
        by_b * b / widths[1],
        f * (a * b / free - rho * square / (free * free)),
    ]
}

/// The three peaks on more than one coordinate, on a grid around `(c, −c)` with the widths `σ` and
/// `1.5·σ`. `gaussian_nd` is made with the two dimensions it has here.
#[test]
fn peaks_on_two_coordinates_have_the_closed_form() {
    let nd = spectrafit_models::gaussian_nd::GaussianND::new(2);
    let plain = model_from_str("gaussian2d").expect("registered");
    let tilted = model_from_str("gaussian2d_corr").expect("registered");
    let models: [(&str, &dyn Model, f64); 3] = [
        ("gaussian2d", plain.as_ref(), 0.0),
        ("gaussian_nd", &nd, 0.0),
        ("gaussian2d_corr", tilted.as_ref(), 0.4),
    ];
    let grid: Vec<(f64, f64)> = (-8..=8)
        .flat_map(|i| (-8..=8).map(move |j| (0.5 * f64::from(i), 0.5 * f64::from(j))))
        .collect();
    for (c, s) in PLACES {
        let widths = [s, 1.5 * s];
        let on = |&(a, b): &(f64, f64)| vec![c + a * widths[0], -c + b * widths[1]];
        let points: Vec<Vec<f64>> = grid.iter().map(on).collect();
        for (name, model, rho) in models {
            let mut params = vec![2.5, c, -c, widths[0], widths[1], rho];
            params.truncate(model.param_names().len());
            let exact: Vec<Vec<f64>> = grid
                .iter()
                .map(|&(a, b)| tilted_peak(a, b, 2.5, widths, rho))
                .collect();
            compare(name, model, &params, &points, &exact);
        }
    }
}
