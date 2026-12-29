//! The eigen-decomposition and its derivatives against their definition, central
//! differences and 50-digit values.

mod support;

use faer::{c64, Mat};
use spectrafit_models::eigh::{eigh, EighConfig, EighError};
use support::Normal;

/// Largest relative error of a derivative.
const RTOL: f64 = 1e-6;

fn norm(m: &Mat<c64>) -> f64 {
    let n = m.nrows();
    let squares = (0..n * m.ncols()).map(|k| {
        let z = m[(k % n, k / n)];
        z.re * z.re + z.im * z.im
    });
    squares.sum::<f64>().sqrt()
}

fn real_diagonal(d: &[f64]) -> Mat<c64> {
    Mat::from_fn(d.len(), d.len(), |i, j| {
        c64::new(if i == j { d[i] } else { 0.0 }, 0.0)
    })
}

/// `diag(levels)` turned by a random unitary matrix.
fn with_levels(rng: &mut Normal, levels: &[f64]) -> Mat<c64> {
    let q = eigh(rng.hermitian(levels.len()).as_ref(), &EighConfig::default()).expect("eigh");
    let q = q.vectors();
    let h = q * real_diagonal(levels) * q.adjoint();
    Mat::from_fn(h.nrows(), h.ncols(), |i, j| {
        (h[(i, j)] + h[(j, i)].conj()) * 0.5
    })
}

/// A Lorentzian at `x` with half width `width`, as a function of its position.
fn line(x: f64, width: f64) -> impl Fn(f64) -> (f64, f64) {
    move |at| {
        let u = (x - at) / width;
        let f = 1.0 / (1.0 + u * u);
        (f, 2.0 * u / width * f * f)
    }
}

/// The spectrum of `w` over `xs` and its derivative along `dh`.
fn spectrum(
    (h, w, dh): (&Mat<c64>, &Mat<c64>, &Mat<c64>),
    (xs, width): (&[f64], f64),
    config: &EighConfig,
) -> (Vec<f64>, Vec<f64>) {
    let e = eigh(h.as_ref(), config).expect("eigh");
    let observable = e
        .observable(w.as_ref(), std::slice::from_ref(dh))
        .expect("observable");
    let mut derivative = Vec::new();
    xs.iter()
        .map(|&x| {
            let value = observable.evaluate(line(x, width), &mut derivative);
            (value, derivative[0])
        })
        .unzip()
}

/// Largest error of `got` relative to the largest entry of `want`, NaN when an entry is.
fn error(got: &[f64], want: &[f64]) -> f64 {
    let largest = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    got.iter().zip(want).fold(0.0_f64, |m, (g, w)| {
        let e = (g - w).abs() / largest;
        if e.is_nan() || m.is_nan() {
            f64::NAN
        } else {
            m.max(e)
        }
    })
}

/// The error of the derivative of the spectrum at `H(p) = h + (p − p₀)·dh` against the central
/// difference with the step `step`.
fn error_against_difference(
    (h, w, dh): (&Mat<c64>, &Mat<c64>, &Mat<c64>),
    (xs, width): (&[f64], f64),
    step: f64,
    config: &EighConfig,
) -> f64 {
    let moved = |t: f64| {
        let h = Mat::from_fn(h.nrows(), h.ncols(), |i, j| h[(i, j)] + dh[(i, j)] * t);
        spectrum((&h, w, dh), (xs, width), config).0
    };
    let (plus, minus) = (moved(step), moved(-step));
    let difference: Vec<f64> = plus
        .iter()
        .zip(&minus)
        .map(|(p, m)| (p - m) / (2.0 * step))
        .collect();
    let derivative = spectrum((h, w, dh), (xs, width), config).1;
    error(&derivative, &difference)
}

fn grid(from: f64, to: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| from + (to - from) * i as f64 / (n - 1) as f64)
        .collect()
}

/// `‖UΛUᴴ − H‖ ≤ 1e-13‖H‖` and `‖UᴴU − 1‖ ≤ 1e-14` up to n = 8, `10·n·ε` above.
#[test]
fn eigh_reproduces_the_matrix_with_orthonormal_vectors() {
    for n in [2, 3, 4, 8, 50, 500] {
        let mut rng = Normal(100 + n as u64);
        let (mut worst_residual, mut worst_overlap) = (0.0_f64, 0.0_f64);
        for _ in 0..if n == 500 { 1 } else { 100 } {
            let h = rng.hermitian(n);
            let e = eigh(h.as_ref(), &EighConfig::default()).expect("eigh");
            let u = e.vectors();
            let back = u * real_diagonal(e.values()) * u.adjoint() - &h;
            worst_residual = worst_residual.max(norm(&back) / norm(&h));
            let overlap = u.adjoint() * u - real_diagonal(&vec![1.0; n]);
            worst_overlap = worst_overlap.max(norm(&overlap));
            assert!(e.values().is_sorted());
        }
        println!("n = {n}: residual {worst_residual:.1e}, overlap {worst_overlap:.1e}");
        assert!(worst_residual <= 1e-13, "n = {n}: {worst_residual:e}");
        let bound = if n <= 8 {
            1e-14
        } else {
            10.0 * n as f64 * f64::EPSILON
        };
        assert!(worst_overlap <= bound, "n = {n}: {worst_overlap:e}");
    }
}

#[test]
fn a_matrix_without_a_decomposition_is_refused() {
    let c = c64::new;
    let of = |m: [[c64; 2]; 2]| {
        let h = Mat::from_fn(2, 2, |i, j| m[i][j]);
        eigh(h.as_ref(), &EighConfig::default()).map(|e| e.values().to_vec())
    };
    let (zero, one) = (c(0.0, 0.0), c(1.0, 0.0));
    let refused = of([[one, c(1.0, 1e-3)], [zero, one]]);
    assert!(matches!(
        refused,
        Err(EighError::NotHermitian { row: 1, column: 0, difference }) if difference > 1.0
    ));
    // An imaginary part on the diagonal is no less wrong.
    assert!(matches!(
        of([[c(1.0, 1e-6), zero], [zero, one]]),
        Err(EighError::NotHermitian {
            row: 0,
            column: 0,
            ..
        })
    ));
    // A difference of the size of rounding is none.
    assert!(of([[one, c(0.1 + 0.2, 0.5)], [c(0.3, -0.5), one]]).is_ok());
    for bad in [f64::NAN, f64::INFINITY] {
        assert_eq!(
            of([[c(bad, 0.0), zero], [zero, one]]),
            Err(EighError::NotFinite)
        );
    }
    let shape = |rows, columns| {
        let h = Mat::<c64>::zeros(rows, columns);
        eigh(h.as_ref(), &EighConfig::default()).err()
    };
    let wrong = |rows, columns, expected| EighError::WrongShape {
        rows,
        columns,
        expected,
    };
    assert_eq!(shape(2, 3), Some(wrong(2, 3, None)));
    assert_eq!(shape(0, 0), Some(wrong(0, 0, None)));
    let h = Mat::<c64>::zeros(2, 2);
    for tau in [-1e-8, f64::NAN, f64::INFINITY] {
        let config = EighConfig {
            cluster_tau_rel: tau,
        };
        assert!(matches!(
            eigh(h.as_ref(), &config),
            Err(EighError::InvalidTolerance(_))
        ));
    }
    let e = eigh(h.as_ref(), &EighConfig::default()).expect("the zero matrix");
    assert_eq!(e.clusters().len(), 1);
    assert_eq!(e.clusters()[0], 0..2);
    let larger = Mat::<c64>::zeros(3, 3);
    assert_eq!(
        e.cluster_sum_derivatives(larger.as_ref()),
        Err(wrong(3, 3, Some(2)))
    );
}

/// Spectrum and level sums of clusters of two and three, and of a matrix without one, against
/// central differences with the step `1e-6·p` at `p = 1`.
#[test]
fn derivatives_hold_at_degenerate_levels() {
    let config = EighConfig::default();
    let xs = grid(-3.0, 5.0, 41);
    let mut rng = Normal(7);
    for (levels, clusters) in [
        (vec![1.0, 1.0, 1.0, 2.0, -0.5], vec![0..1, 1..4, 4..5]),
        (vec![1.0, 1.0, 2.0, 3.0, -1.0], vec![0..1, 1..3, 3..4, 4..5]),
        (vec![], (0..5).map(|i| i..i + 1).collect()),
    ] {
        for _ in 0..20 {
            let h = if levels.is_empty() {
                rng.hermitian(5)
            } else {
                with_levels(&mut rng, &levels)
            };
            let (w, dh) = (rng.hermitian(5), rng.hermitian(5));
            let found = eigh(h.as_ref(), &config).expect("eigh");
            assert_eq!(found.clusters(), clusters);
            assert_eq!(found.config(), &config);
            let e = error_against_difference((&h, &w, &dh), (&xs, 0.4), 1e-6, &config);
            assert!(e <= RTOL, "{levels:?}: {e:e}");

            // The sums over the same positions a step away; the levels of a cluster split there.
            let sums = |t: f64| -> Vec<f64> {
                let h = Mat::from_fn(5, 5, |i, j| h[(i, j)] + dh[(i, j)] * t);
                let e = eigh(h.as_ref(), &config).expect("eigh");
                let sum = |c: &std::ops::Range<usize>| e.values()[c.clone()].iter().sum();
                clusters.iter().map(sum).collect()
            };
            let (plus, minus) = (sums(1e-6), sums(-1e-6));
            let difference: Vec<f64> = plus
                .iter()
                .zip(&minus)
                .map(|(p, m)| (p - m) / 2e-6)
                .collect();
            let derivative = found
                .cluster_sum_derivatives(dh.as_ref())
                .expect("same size");
            let e = error(&derivative, &difference);
            assert!(e <= RTOL, "{levels:?}, level sums: {e:e}");
        }
    }
}

/// Without clustering the quotient of two levels that differ by rounding is noise.
#[test]
fn without_clusters_a_degenerate_level_breaks_the_derivative() {
    let xs = grid(-3.0, 5.0, 41);
    let off = EighConfig {
        cluster_tau_rel: 0.0,
    };
    for levels in [[1.0, 1.0, 1.0, 2.0, -0.5], [1.0, 1.0, 2.0, 3.0, -1.0]] {
        let mut rng = Normal(7);
        let mut broken = 0;
        for _ in 0..20 {
            let h = with_levels(&mut rng, &levels);
            let (w, dh) = (rng.hermitian(5), rng.hermitian(5));
            assert_eq!(eigh(h.as_ref(), &off).expect("eigh").clusters().len(), 5);
            let e = error_against_difference((&h, &w, &dh), (&xs, 0.4), 1e-6, &off);
            // Levels that are equal to the last bit give NaN.
            broken += usize::from(e.is_nan() || e > 1e-2);
        }
        println!("{levels:?}: {broken} of 20 broken");
        assert!(broken > 0, "{levels:?}");
        // Exactly equal levels always break it.
        let h = real_diagonal(&levels);
        let (w, dh) = (rng.hermitian(5), rng.hermitian(5));
        assert!(spectrum((&h, &w, &dh), (&xs, 0.4), &off).1[0].is_nan());
    }
}

/// One case of the table of 50-digit values.
struct Reference {
    name: String,
    matrix: Mat<c64>,
    observable: Mat<c64>,
    directions: Vec<Mat<c64>>,
    x: Vec<f64>,
    width: f64,
    spectrum: Vec<f64>,
    derivatives: Vec<Vec<f64>>,
}

fn reference() -> Vec<Reference> {
    let text = include_str!("data/eigh_reference.json");
    let table: serde_json::Value = serde_json::from_str(text).expect("JSON");
    let numbers = |v: &serde_json::Value| -> Vec<f64> {
        serde_json::from_value(v.clone()).expect("a list of numbers")
    };
    let matrix = |v: &serde_json::Value| {
        let part = |name: &str| -> Vec<Vec<f64>> {
            serde_json::from_value(v[name].clone()).expect("a matrix")
        };
        let (re, im) = (part("re"), part("im"));
        Mat::from_fn(re.len(), re.len(), |i, j| c64::new(re[i][j], im[i][j]))
    };
    let each = |v: &serde_json::Value| v.as_array().expect("a list").clone();
    each(&table["cases"])
        .iter()
        .map(|c| Reference {
            name: c["name"].as_str().expect("a name").to_owned(),
            matrix: matrix(&c["matrix"]),
            observable: matrix(&c["observable"]),
            directions: each(&c["directions"]).iter().map(matrix).collect(),
            x: numbers(&c["x"]),
            width: c["width"].as_f64().expect("a width"),
            spectrum: numbers(&c["spectrum"]),
            derivatives: each(&c["derivatives"]).iter().map(numbers).collect(),
        })
        .collect()
}

/// The nuclear levels of iron without a field and in one of 5 T: field, quadrupole
/// splitting and asymmetry against central differences and against the 50-digit values. The step
/// for the field is 1e-6 T, since `1e-6·|p|` is no step at 0.
#[test]
fn derivatives_of_a_moessbauer_spectrum() {
    let config = EighConfig::default();
    let mut seen = 0;
    for r in reference() {
        if !r.name.starts_with("moessbauer") {
            continue;
        }
        seen += 1;
        let levels = eigh(r.matrix.as_ref(), &config).expect("eigh");
        let sizes: Vec<usize> = levels.clusters().iter().map(|c| c.len()).collect();
        if r.name.contains("B=0") {
            assert_eq!(sizes, [4, 4], "{}", r.name);
        } else {
            let gap = levels.values().windows(2).map(|v| v[1] - v[0]);
            assert!(gap.fold(f64::INFINITY, f64::min) > 1e-3, "{}", r.name);
        }
        for (dh, want) in r.directions.iter().zip(&r.derivatives) {
            let case = (&r.matrix, &r.observable, dh);
            let (value, got) = spectrum(case, (&r.x, r.width), &config);
            assert!(error(&value, &r.spectrum) < 1e-12, "{}", r.name);
            if want.iter().all(|d| d.abs() < 1e-30) {
                // This polarisation does not see the asymmetry to first order.
                assert!(got.iter().all(|d| d.abs() < 1e-12), "{}", r.name);
                continue;
            }
            let e = error(&got, want);
            assert!(e < 1e-12, "{}: {e:e}", r.name);
            let e = error_against_difference(case, (&r.x, r.width), 1e-6, &config);
            assert!(e <= RTOL, "{}, difference: {e:e}", r.name);
        }
    }
    assert_eq!(seen, 3);
}

/// The error of the derivative for a pair of levels from 1e-13 to 1e-4 of the norm apart, as the
/// bound for a cluster changes: rounding below the default, the line's curvature
/// above it.
#[test]
fn the_default_bound_lies_between_rounding_and_the_width_of_a_line() {
    let worst = |tau: f64| {
        let config = EighConfig {
            cluster_tau_rel: tau,
        };
        let cases = reference()
            .into_iter()
            .filter(|r| r.name.starts_with("splitting"));
        cases
            .map(|r| {
                let case = (&r.matrix, &r.observable, &r.directions[0]);
                let got = spectrum(case, (&r.x, r.width), &config).1;
                error(&got, &r.derivatives[0])
            })
            .fold(0.0, f64::max)
    };
    for (tau, low, high) in [
        (1e-12, 1e-9, 1e-6),
        (1e-10, 1e-11, 1e-8),
        (1e-8, 0.0, 1e-9),
        (1e-6, 1e-9, 1e-7),
        (1e-4, 1e-6, 1e-3),
    ] {
        let e = worst(tau);
        println!("tau_rel = {tau:e}: {e:.1e}");
        assert!(e > low && e < high, "tau_rel = {tau:e}: {e:e}");
    }
    assert_eq!(EighConfig::default().cluster_tau_rel, 1e-8);
}
