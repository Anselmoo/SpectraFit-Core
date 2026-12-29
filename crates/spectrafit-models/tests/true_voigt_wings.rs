//! `true_voigt` Jacobian over ±50 widths, entry by entry.
//!
//! `data/true_voigt_wings.csv` (`data/gen_true_voigt_wings.py`) holds mpmath derivatives.
//! In the wings an entry is far below the largest one of its column, so an error there is only seen
//! relative to the entry itself. An error of 1e-6 of the largest entry, about that of a rational
//! approximation of the profile, has to fail the same check.

use spectrafit_models::{model_from_str, Partials};

const CSV: &str = include_str!("data/true_voigt_wings.csv");
/// The relative tolerance of an analytic derivative.
const RTOL_ANALYTIC: f64 = 1e-5;

/// Position, parameters and expected derivatives of one row.
type Row = (f64, [f64; 4], [f64; 4]);

fn rows() -> Vec<Row> {
    let row = |line: &str| {
        let cells: Vec<&str> = line.split(',').collect();
        let n = |i: usize| cells[i].parse::<f64>().expect("a number");
        (
            n(2),
            std::array::from_fn(|j| n(4 + j)),
            std::array::from_fn(|j| n(11 + j)),
        )
    };
    CSV.lines().skip(1).map(row).collect()
}

/// The largest error relative to the entry. `1e-9` of the largest entry of the column is allowed on top, for the
/// derivatives that pass through 0.
fn worst(jacobian: impl Fn(f64, &[f64; 4]) -> [f64; 4]) -> f64 {
    let rows: Vec<Row> = rows()
        .into_iter()
        .filter(|(x, p, _)| (x - p[1]).abs() <= 50.0 * p[2] * (1.0 + 1e-12))
        .collect();
    assert_eq!(rows.len(), 2 * 45);
    let mut worst = 0.0_f64;
    for j in 0..4 {
        let largest = rows.iter().fold(0.0_f64, |m, r| m.max(r.2[j].abs()));
        for (x, p, want) in &rows {
            let error = (jacobian(*x, p)[j] - want[j]).abs() - 1e-9 * largest;
            worst = worst.max(error.max(0.0) / want[j].abs().max(f64::MIN_POSITIVE));
        }
    }
    worst
}

#[test]
fn jacobian_parity_true_voigt_to_fifty_sigma() {
    let kernel = model_from_str("true_voigt").expect("a kernel");
    let exact = worst(|x, p| {
        let mut out = [0.0; 4];
        kernel.jacobian_into(&[x], p, &mut Partials::all(&mut out));
        out
    });
    assert!(exact <= RTOL_ANALYTIC, "{exact:e}");
    // Far below the bound, so that the bound does not hide an error of its own size.
    assert!(exact <= 1e-11, "{exact:e}");
    let largest = |j: usize| rows().iter().fold(0.0_f64, |m, r| m.max(r.2[j].abs()));
    for j in 0..4 {
        let planted = 1e-6 * largest(j);
        let wrong = worst(|x, p| {
            let mut out = [0.0; 4];
            kernel.jacobian_into(&[x], p, &mut Partials::all(&mut out));
            out[j] += planted;
            out
        });
        assert!(wrong > 10.0 * RTOL_ANALYTIC, "column {j}: {wrong:e}");
    }
}
