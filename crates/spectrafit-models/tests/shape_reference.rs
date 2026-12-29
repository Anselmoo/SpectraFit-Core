//! Kernels against committed tables of 50-digit values and derivatives.
//!
//! The tables come from the generators `data/gen_*_reference.py`, which write down each formula
//! on their own and differentiate it with mpmath. A value is compared with its own
//! size. So is a derivative, but with no less than [`SMALL`] of the largest one of its column in
//! the set: where a column crosses 0 the rounding of `x − c` alone is larger than any relative bound.

use spectrafit_models::exp_conv_exp::{ExpConvExp, ExpConvExpStep};
use spectrafit_models::exp_gaussian_forms::{ExpGaussianLeft, ExpGaussianStep};
use spectrafit_models::gaussian2d_corr::Gaussian2DCorr;
use spectrafit_models::hill::Hill;
use spectrafit_models::irf_exp::IrfExp;
use spectrafit_models::logarithmic::Logarithmic;
use spectrafit_models::sinusoid::Sinusoid;
use spectrafit_models::{pci::PciApprox, Model};

const CLOSED_FORMS: &str = include_str!("data/closed_form_reference.csv");

/// Part of the largest derivative of a column below which entries are compared with that part.
const SMALL: f64 = 1e-3;

struct Row {
    set: usize,
    x: Vec<f64>,
    params: Vec<f64>,
    value: f64,
    jacobian: Vec<f64>,
}

fn rows(table: &str, kind: &str) -> Vec<Row> {
    let numbers = |cells: &[&str]| -> Vec<f64> {
        let filled = cells.iter().filter(|c| !c.is_empty());
        filled.map(|c| c.parse().expect("a number")).collect()
    };
    let lines = table.lines().skip(1).map(|l| l.split(',').collect());
    lines
        .filter(|cells: &Vec<&str>| cells[0] == kind)
        .map(|cells| Row {
            set: cells[1].parse().expect("a set"),
            x: numbers(&cells[2..4]),
            params: numbers(&cells[4..10]),
            value: numbers(&cells[10..11])[0],
            jacobian: numbers(&cells[11..]),
        })
        .collect()
}

/// Largest relative error of the values and of the derivatives over all sets of `kind`.
fn worst(table: &str, kind: &str, model: &dyn Model) -> (f64, f64) {
    let rows = rows(table, kind);
    assert!(rows.len() >= 40, "{kind}: {} rows", rows.len());
    let relative = |got: f64, want: f64, size: f64| {
        let error = (got - want).abs() / size;
        // Equal numbers of size 0, such as both sides of a curve before its onset.
        if got == want {
            0.0
        } else if error.is_nan() {
            f64::INFINITY
        } else {
            error
        }
    };
    let mut worst = (0.0_f64, 0.0_f64);
    for row in &rows {
        let value = model.eval(&row.x, &row.params);
        worst.0 = worst.0.max(relative(value, row.value, row.value.abs()));
        for (j, got) in model.jacobian(&row.x, &row.params).into_iter().enumerate() {
            let set = rows.iter().filter(|r| r.set == row.set);
            let column = set.fold(0.0_f64, |m, r| m.max(r.jacobian[j].abs()));
            let want = row.jacobian[j];
            let error = relative(got, want, want.abs().max(SMALL * column));
            if error > 1e-13 {
                println!(
                    "{kind} {:?} at {:?}, {j}: {error:.1e}, {got:e} for {want:e}",
                    row.params, row.x
                );
            }
            worst.1 = worst.1.max(error);
        }
    }
    println!("{kind}: value {:.1e}, derivatives {:.1e}", worst.0, worst.1);
    worst
}

#[test]
fn pci_matches_mpmath() {
    let table = include_str!("data/pci_reference.csv");
    assert_eq!(rows(table, "pci_approx").len(), 6 * 41);
    let (value, jacobian) = worst(table, "pci_approx", &PciApprox);
    assert!(value <= 1e-14 && jacobian <= 1e-12);
}

#[test]
fn convolved_decays_match_mpmath() {
    let table = include_str!("data/exp_conv_reference.csv");
    let (value, jacobian) = worst(table, "exp_conv_exp", &ExpConvExp);
    assert!(value <= 1e-13 && jacobian <= 1e-12);
    let (value, jacobian) = worst(table, "exp_conv_exp_step", &ExpConvExpStep);
    assert!(value <= 1e-13 && jacobian <= 1e-12);
}

#[test]
fn exponentially_modified_gaussians_match_mpmath() {
    let table = include_str!("data/exp_conv_reference.csv");
    let (value, jacobian) = worst(table, "exp_gaussian_left", &ExpGaussianLeft);
    assert!(value <= 1e-13 && jacobian <= 1e-12);
    let (value, jacobian) = worst(table, "exp_gaussian_step", &ExpGaussianStep);
    assert!(value <= 1e-13 && jacobian <= 1e-12);
}

#[test]
fn hill_matches_mpmath() {
    let (value, jacobian) = worst(CLOSED_FORMS, "hill", &Hill);
    assert!(value <= 1e-13 && jacobian <= 1e-12);
}

#[test]
fn logarithmic_matches_mpmath() {
    let (value, jacobian) = worst(CLOSED_FORMS, "logarithmic", &Logarithmic);
    assert!(value <= 1e-14 && jacobian <= 1e-14);
}

#[test]
fn sinusoid_matches_mpmath() {
    let (value, jacobian) = worst(CLOSED_FORMS, "sinusoid", &Sinusoid);
    assert!(value <= 1e-14 && jacobian <= 1e-13);
}

#[test]
fn correlated_gaussian_matches_mpmath() {
    let (value, jacobian) = worst(CLOSED_FORMS, "gaussian2d_corr", &Gaussian2DCorr);
    assert!(value <= 1e-14 && jacobian <= 1e-13);
}

/// Times from 1e-3 to 1e3 lifetimes after the onset and before it, widths from 1e-3 to 100 lifetimes.
/// Where the exponential of the textbook form overflows, and where `1 − erf` in place of `erfc` has no digit left,
/// the value keeps twelve.
#[test]
fn irf_exp_vs_mpmath() {
    let table = include_str!("data/irf_exp_reference.csv");
    let rows = rows(table, "irf_exp");
    let after = rows.iter().filter(|r| r.x[0] > 0.0).count();
    assert_eq!(after, 500);
    let mut compared = 0;
    let mut worst = 0.0_f64;
    for row in rows.iter().filter(|r| r.value > 1e-280) {
        let value = IrfExp.eval(&row.x, &row.params);
        worst = worst.max((value / row.value - 1.0).abs());
        compared += 1;
    }
    println!("irf_exp: {worst:.1e} over {compared} points");
    assert!(compared > 700);
    assert!(worst <= 1e-12, "{worst:e}");
}

/// The derivatives, where the value is above 1e-280.
#[test]
fn irf_exp_derivatives_vs_mpmath() {
    let rows = rows(include_str!("data/irf_exp_reference.csv"), "irf_exp");
    let mut worst = 0.0_f64;
    for row in rows.iter().filter(|r| r.value > 1e-280) {
        let got = IrfExp.jacobian(&row.x, &row.params);
        for (j, (got, want)) in got.iter().zip(&row.jacobian).enumerate() {
            let set = rows.iter().filter(|r| r.set == row.set);
            let column = set.fold(0.0_f64, |m, r| m.max(r.jacobian[j].abs()));
            let error = (got - want).abs() / want.abs().max(SMALL * column);
            assert!(
                error <= 1e-12,
                "{j} {:?} {:?}: {got:e} {want:e}",
                row.params,
                row.x
            );
            worst = worst.max(error);
        }
    }
    println!("irf_exp: derivatives {worst:.1e}");
}
