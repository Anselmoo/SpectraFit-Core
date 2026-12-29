//! `true_voigt` Jacobian in the Lorentzian-dominated and large-`Im z` regions.
//!
//! `data/kernel_jacobian_voigt_stress.csv` (generator mode `--stress`) holds mpmath
//! derivatives at `gamma/sigma` in {20, 1e2, 1e3, 1e4} and `Im z` in {3.5, 5, 6.9}.
//! `near` rows have `|x - c| <= 1e-3 sigma`, `wide` rows reach `8 sigma`. The bound
//! is the one of `kernel_jacobian_reference.rs`, with the column maximum taken per
//! `region/tag` group.
//!
//! The sigma and gamma columns lose digits where `w(i y) - w(x + i y)` is a tiny
//! difference of two doubles. `KNOWN_MISSES` lists the `(group, column)` pairs
//! measured to exceed the bound; the test asserts they still do, so a kernel fix
//! flips it and the list must then shrink. Every other pair is held to the bound.

use std::collections::BTreeMap;

use spectrafit_models::{model_from_str, Tangent};

const CSV: &str = include_str!("data/kernel_jacobian_voigt_stress.csv");
const TOL: f64 = 1e-12;

/// `(region/tag, column)` pairs whose measured error exceeds the 1e-12 bound.
const KNOWN_MISSES: [(&str, usize); 20] = [
    ("imz_3.5/near", 2),
    ("imz_3.5/near", 3),
    ("imz_5/near", 2),
    ("imz_5/near", 3),
    ("imz_6.9/near", 2),
    ("imz_6.9/near", 3),
    ("ratio_20/near", 2),
    ("ratio_20/near", 3),
    ("ratio_1e2/near", 2),
    ("ratio_1e2/near", 3),
    ("ratio_1e3/near", 2),
    ("ratio_1e3/near", 3),
    ("ratio_1e4/near", 2),
    ("ratio_1e4/near", 3),
    ("imz_6.9/wide", 2),
    ("ratio_1e2/wide", 2),
    ("ratio_1e3/wide", 2),
    ("ratio_1e3/wide", 3),
    ("ratio_1e4/wide", 2),
    ("ratio_1e4/wide", 3),
];

type Row = ([f64; 4], [f64; 4], f64);

fn groups() -> BTreeMap<String, Vec<Row>> {
    let mut by: BTreeMap<String, Vec<Row>> = BTreeMap::new();
    for l in CSV.lines().skip(1) {
        let f: Vec<&str> = l.split(',').collect();
        let n = |i: usize| f[i].parse::<f64>().unwrap();
        let p = [n(2), n(3), n(4), n(5)];
        let want = [n(6), n(7), n(8), n(9)];
        by.entry(f[0].to_string())
            .or_default()
            .push((p, want, n(1)));
    }
    by
}

/// Worst `|J - R| / (1e-12 |R| + 1e-12 max|R|)` for one group and column.
fn worst_ratio(rows: &[Row], j: usize) -> f64 {
    let model = model_from_str("true_voigt").unwrap();
    let scale = rows.iter().map(|r| r.1[j].abs()).fold(0.0, f64::max);
    rows.iter()
        .map(|(p, want, x)| {
            let mut got = [0.0; 4];
            model.jac_slice_into(&[*x], p, &[Tangent::Unit; 4], &mut got);
            (got[j] - want[j]).abs() / (TOL * want[j].abs() + TOL * scale)
        })
        .fold(0.0, f64::max)
}

#[test]
fn true_voigt_stress_regions_hold_where_measured_to_hold() {
    for (name, rows) in groups() {
        for j in 0..4 {
            let missed = KNOWN_MISSES.contains(&(name.as_str(), j));
            let r = worst_ratio(&rows, j);
            if missed {
                assert!(
                    r > 1.0,
                    "{name} col {j} now within the bound ({r:e}); shrink KNOWN_MISSES"
                );
            } else {
                assert!(r <= 1.0, "{name} col {j}: {r:e} times the 1e-12 bound");
            }
        }
    }
}

/// `(params, x, expected jacobian)` of one scan row.
type ScanRow = ([f64; 4], f64, [f64; 4]);

const SCAN: &str = include_str!("data/kernel_jacobian_voigt_scan.csv");

/// Scan rows grouped by `gamma/sigma`, each as `(params, x, expected)`.
fn scan_groups() -> Vec<Vec<ScanRow>> {
    let mut out: Vec<Vec<ScanRow>> = Vec::new();
    let mut last = f64::NAN;
    for l in SCAN.lines().skip(1) {
        let f: Vec<f64> = l.split(',').map(|v| v.parse().unwrap()).collect();
        if f[0] != last {
            out.push(Vec::new());
            last = f[0];
        }
        out.last_mut()
            .unwrap()
            .push(([f[2], f[3], f[4], f[5]], f[1], [f[6], f[7], f[8], f[9]]));
    }
    out
}

/// Evaluate a subset through the public API; returns `(inside, worst bound ratio)`.
fn run(rows: &[ScanRow]) -> (bool, f64) {
    use spectrafit_models::jacobian_api::kernel_jacobian;
    let p = rows[0].0;
    let params = ["amplitude", "center", "sigma", "gamma"]
        .iter()
        .map(|n| n.to_string())
        .zip(p)
        .collect();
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

/// Subsets a caller might evaluate: everything; only points at or beyond a given
/// reach; the near-center points plus one point at the given reach.
fn subsets(rows: &[ScanRow]) -> Vec<Vec<ScanRow>> {
    let sigma = rows[0].0[2];
    let d = |r: &ScanRow| (r.1 / sigma).abs();
    let mut out = vec![rows.to_vec()];
    for dmin in [0.01, 0.5, 1.0, 4.0] {
        out.push(rows.iter().filter(|r| d(r) >= dmin).cloned().collect());
    }
    for reach in [1.0, 2.0, 4.0, 8.0] {
        out.push(
            rows.iter()
                .filter(|r| d(r) <= 1e-3 || (d(r) - reach).abs() < 1e-12)
                .cloned()
                .collect(),
        );
    }
    out
}

#[test]
fn every_scan_set_inside_the_domain_holds_the_bound() {
    let mut inside_sets = 0;
    for rows in scan_groups() {
        let ratio = rows[0].0[3] / rows[0].0[2];
        for set in subsets(&rows) {
            let (inside, worst) = run(&set);
            if inside {
                inside_sets += 1;
                assert!(
                    worst <= 1.0,
                    "gamma/sigma {ratio:e}: {worst:e} times the bound inside the domain"
                );
            }
        }
    }
    assert!(
        inside_sets > 100,
        "domain covers only {inside_sets} scan sets"
    );
}

/// Ratio at and below which the scan was measured to stay within 0.25 of the bound.
const MEASURED_CLEAN_UP_TO: f64 = 4.22;

#[test]
fn the_ratio_edges_follow_the_measured_margins() {
    use spectrafit_models::jacobian_api::{TRUE_VOIGT_RATIO_MAX, TRUE_VOIGT_RATIO_MIN};
    let mut seen = Vec::new();
    let mut miss_between_6_5_and_9 = false;
    for rows in scan_groups() {
        let ratio = rows[0].0[3] / rows[0].0[2];
        let (inside, worst) = run(&rows);
        seen.push(ratio);
        if ratio <= MEASURED_CLEAN_UP_TO {
            assert!(
                worst <= 0.25,
                "gamma/sigma {ratio:e}: {worst:e} of the bound"
            );
        }
        if (6.5..=9.0).contains(&ratio) {
            miss_between_6_5_and_9 |= worst > 1.0;
        }
        assert_eq!(
            inside,
            (TRUE_VOIGT_RATIO_MIN..=TRUE_VOIGT_RATIO_MAX).contains(&ratio),
            "gamma/sigma {ratio:e}"
        );
        if ratio > MEASURED_CLEAN_UP_TO {
            assert!(!inside, "gamma/sigma {ratio:e} must be outside");
        }
    }
    for edge in [0.0, 1e-12, 1e-9, 1e-6, 1e-4, 4.0] {
        assert!(seen.contains(&edge), "scan lacks gamma/sigma {edge:e}");
    }
    assert!(
        miss_between_6_5_and_9,
        "no scan ratio in 6.5..=9 exceeds the bound"
    );
    const { assert!(TRUE_VOIGT_RATIO_MAX <= MEASURED_CLEAN_UP_TO) };
}

#[test]
fn gamma_zero_matches_the_one_sided_mpmath_derivative() {
    let zero: Vec<ScanRow> = scan_groups()
        .into_iter()
        .find(|rows| rows[0].0[3] == 0.0)
        .expect("scan has a gamma = 0 group");
    let anchor = zero.iter().map(|r| r.2[3].abs()).fold(0.0, f64::max);
    assert!(
        anchor > 0.1,
        "the right derivative in gamma is {anchor:e}, too small to test"
    );
    let (inside, worst) = run(&zero);
    assert!(worst <= 0.25, "gamma = 0: {worst:e} of the bound");
    assert!(inside, "gamma = 0 is measured to hold and is inside");
}

#[test]
fn stress_groups_with_a_miss_are_flagged_outside() {
    use spectrafit_models::jacobian_api::kernel_jacobian;
    for (name, rows) in groups() {
        let p = rows[0].0;
        let params = ["amplitude", "center", "sigma", "gamma"]
            .iter()
            .map(|n| n.to_string())
            .zip(p)
            .collect();
        let xs: Vec<f64> = rows.iter().map(|r| r.2).collect();
        let inside = kernel_jacobian("true_voigt", &params, &xs)
            .unwrap()
            .validity
            .unwrap()
            .inside;
        let missed = (2..4).any(|j| KNOWN_MISSES.contains(&(name.as_str(), j)));
        assert!(
            !(missed && inside),
            "{name} misses the bound but is flagged inside"
        );
    }
}

#[test]
fn validity_is_only_reported_for_true_voigt() {
    use spectrafit_models::jacobian_api::kernel_jacobian;
    let p = [("amplitude", 1.0), ("center", 0.0), ("sigma", 0.5)]
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect();
    assert!(kernel_jacobian("gaussian", &p, &[0.0])
        .unwrap()
        .validity
        .is_none());
}
