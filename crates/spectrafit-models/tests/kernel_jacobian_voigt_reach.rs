//! `true_voigt` Jacobian over far wings, near-centre sets and a negative sigma.
//!
//! `data/kernel_jacobian_voigt_reach.csv` (generator mode `--reach`) holds mpmath
//! derivatives for `sigma` in {0.5, -0.5}, `gamma / |sigma|` in {1e-3, 0.1, 1, 4}
//! and point sets that start at 9 sigma, at 15 sigma up to 2000 sigma, the centre
//! plus those, sets within 8 sigma, and sets that stay near the centre. Each set
//! is held to `|J - R| <= 1e-12 |R| + 1e-12 max |R|` with the maximum per set.
//! `validity.inside` must be true exactly where the measurement says the bound
//! holds, so the predicate limits are the measured ones.

use std::collections::BTreeMap;

use spectrafit_models::jacobian_api::{kernel_jacobian, TRUE_VOIGT_REACH_MAX};

const CSV: &str = include_str!("data/kernel_jacobian_voigt_reach.csv");
const TOL: f64 = 1e-12;
const NAMES: [&str; 4] = ["amplitude", "center", "sigma", "gamma"];

/// `(params, x, expected jacobian)` of one row.
type Row = ([f64; 4], f64, [f64; 4]);

fn sets() -> BTreeMap<String, Vec<Row>> {
    let mut by: BTreeMap<String, Vec<Row>> = BTreeMap::new();
    for l in CSV.lines().skip(1) {
        let f: Vec<&str> = l.split(',').collect();
        let n = |i: usize| f[i].parse::<f64>().unwrap();
        by.entry(f[0].to_string()).or_default().push((
            [n(2), n(3), n(4), n(5)],
            n(1),
            [n(6), n(7), n(8), n(9)],
        ));
    }
    by
}

/// `(inside, worst fraction of the bound)` of one set through the public API.
fn run(rows: &[Row]) -> (bool, f64) {
    let params = NAMES.iter().map(|n| n.to_string()).zip(rows[0].0).collect();
    let xs: Vec<f64> = rows.iter().map(|r| r.1).collect();
    let out = kernel_jacobian("true_voigt", &params, &xs).unwrap();
    let mut worst = 0.0_f64;
    for j in 0..4 {
        let scale = rows.iter().map(|r| r.2[j].abs()).fold(0.0, f64::max);
        for (i, r) in rows.iter().enumerate() {
            let e = (out.values[i * 4 + j] - r.2[j]).abs();
            worst = worst.max(e / (TOL * r.2[j].abs() + TOL * scale));
        }
    }
    (out.validity.unwrap().inside, worst)
}

#[test]
fn far_wings_and_negative_sigma_hold_with_margin() {
    let (mut far, mut negative) = (0, 0);
    for (label, rows) in sets() {
        let (inside, worst) = run(&rows);
        if label.ends_with("/near") || label.ends_with("/reach0_5") {
            continue;
        }
        assert!(inside, "{label} is measured to hold and must be inside");
        assert!(worst <= 0.25, "{label}: {worst:e} of the bound");
        far += usize::from(label.contains("far"));
        negative += usize::from(label.starts_with("s-"));
    }
    assert_eq!((far, negative), (32, 24));
}

#[test]
fn sets_reaching_less_than_one_sigma_are_outside() {
    for (label, rows) in sets() {
        if label.ends_with("/near") || label.ends_with("/reach0_5") {
            assert!(!run(&rows).0, "{label} reaches under 1 sigma");
        }
    }
}

/// The lower limit of the reach is needed: near the centre the derivatives over the widths are
/// differences of nearly equal numbers. Whether one set misses the bound is up to rounding, so
/// most of them have to.
#[test]
fn near_centre_sets_are_outside_and_most_miss_the_bound() {
    let sets = sets();
    let near = sets.iter().filter(|(label, _)| label.ends_with("/near"));
    let mut misses = Vec::new();
    let mut n = 0;
    for (label, rows) in near {
        let (inside, worst) = run(rows);
        assert!(!inside, "{label} is flagged inside");
        misses.extend((worst > 1.0).then_some(label));
        n += 1;
    }
    assert_eq!(n, 8);
    assert!(misses.len() >= 6, "only {misses:?} miss the bound");
}

#[test]
fn reach_cap_is_the_farthest_measured_point() {
    let farthest = sets()
        .values()
        .flat_map(|rows| rows.iter().map(|r| (r.1 / r.0[2]).abs()))
        .fold(0.0, f64::max);
    assert_eq!(farthest, TRUE_VOIGT_REACH_MAX);
    let params = NAMES
        .iter()
        .map(|n| n.to_string())
        .zip([1.0, 0.0, 0.5, 0.5])
        .collect();
    let beyond = [(TRUE_VOIGT_REACH_MAX * 1.001) * 0.5];
    let v = kernel_jacobian("true_voigt", &params, &beyond)
        .unwrap()
        .validity
        .unwrap();
    assert!(!v.inside, "reach {} is unmeasured", v.reach_over_sigma);
}
