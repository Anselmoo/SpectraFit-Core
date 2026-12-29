//! Quantiles against mpmath, against closed forms, and at their edges.

use spectrafit_solver::{chi2_ppf, f_ppf, t_ppf};

/// Made by `fixtures/gen_quantiles.py`.
const REFERENCE: &str = include_str!("fixtures/quantiles.csv");

#[test]
fn quantile_fixture() {
    let mut worst = 0.0_f64;
    let mut n = 0;
    for line in REFERENCE.lines().skip(1) {
        let row: Vec<&str> = line.split(',').collect();
        let number = |i: usize| row[i].parse::<f64>().expect(line);
        let (p, nu, expected) = (number(1), number(2), number(4));
        let got = match row[0] {
            "chi2" => chi2_ppf(p, nu),
            "t" => t_ppf(p, nu),
            "f" => f_ppf(p, nu, number(3)),
            other => panic!("unknown distribution {other}"),
        };
        let error = (got / expected - 1.0).abs();
        assert!(error <= 1e-12, "{line}: {got}, relative error {error:e}");
        worst = worst.max(error);
        n += 1;
    }
    assert_eq!(n, 140);
    println!("largest relative error {worst:e}");
}

#[test]
fn quantiles_with_a_closed_form() {
    for p in [1e-12, 0.01, 0.3, 0.6, 0.99, 1.0 - 1e-9] {
        let near = |got: f64, expected: f64| {
            assert!(
                (got / expected - 1.0).abs() < 1e-12,
                "{p}: {got} {expected}"
            );
        };
        let q = 1.0 - p;
        near(chi2_ppf(p, 2.0), -2.0 * (-p).ln_1p());
        near(t_ppf(p, 2.0), (2.0 * p - 1.0) / (2.0 * p * q).sqrt());
        near(f_ppf(p, 2.0, 2.0), p / q);
    }
}

#[test]
fn quantiles_at_their_edges() {
    assert_eq!(chi2_ppf(0.0, 3.0), 0.0);
    assert_eq!(chi2_ppf(1.0, 3.0), f64::INFINITY);
    assert_eq!(f_ppf(0.0, 3.0, 2.0), 0.0);
    assert_eq!(f_ppf(1.0, 3.0, 2.0), f64::INFINITY);
    assert_eq!(t_ppf(0.5, 3.0), 0.0);
    assert_eq!(t_ppf(0.0, 3.0), f64::NEG_INFINITY);
    assert_eq!(t_ppf(1.0, 3.0), f64::INFINITY);
    assert_eq!(t_ppf(0.25, 7.0), -t_ppf(0.75, 7.0));
    for (p, nu) in [
        (-0.1, 1.0),
        (1.1, 1.0),
        (f64::NAN, 1.0),
        (0.5, 0.0),
        (0.5, -1.0),
        (0.5, f64::INFINITY),
        (0.5, f64::NAN),
    ] {
        assert!(chi2_ppf(p, nu).is_nan());
        assert!(t_ppf(p, nu).is_nan());
        assert!(f_ppf(p, nu, 1.0).is_nan());
        assert!(f_ppf(p, 1.0, nu).is_nan());
    }
}

/// Far tails, very few and very many degrees of freedom give a number that grows with `p`.
#[test]
fn quantiles_are_finite_and_ordered() {
    let ps = [1e-15, 1e-6, 0.2, 0.5, 0.8, 1.0 - 1e-6, 1.0 - 1e-15];
    let ordered = |values: Vec<f64>, what: &str| {
        assert!(values.iter().all(|v| v.is_finite()), "{what}: {values:?}");
        assert!(values.windows(2).all(|w| w[0] < w[1]), "{what}: {values:?}");
    };
    for nu in [0.5, 1.0, 100.0, 1e7] {
        ordered(ps.map(|p| chi2_ppf(p, nu)).to_vec(), &format!("chi2 {nu}"));
        ordered(ps.map(|p| t_ppf(p, nu)).to_vec(), &format!("t {nu}"));
        for other in [0.5, 1.0, 100.0, 1e7] {
            ordered(
                ps.map(|p| f_ppf(p, nu, other)).to_vec(),
                &format!("F {nu} {other}"),
            );
        }
    }
}
