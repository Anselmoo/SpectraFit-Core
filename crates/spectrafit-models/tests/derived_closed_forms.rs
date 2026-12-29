//! Derived quantities of the peak kernels against the mpmath reference.
//!
//! `tests/data/derived_reference.csv` is written by
//! `tests/data/gen_derived_reference.py` (mpmath, 50 digits) from the kernel
//! definitions alone: height as the kernel at its centre, area by quadrature,
//! FWHM by a root search on the half maximum, gradients by mpmath
//! differentiation. Bounds: value relative 1e-11, gradient relative 1e-8
//! (absolute 1e-8 times the largest gradient entry for entries that are zero
//! in exact arithmetic).

use spectrafit_models::derived::{derived, PeakKernel, Quantity};

const CSV: &str = include_str!("data/derived_reference.csv");

fn kernel(name: &str) -> PeakKernel {
    match name {
        "gaussian" => PeakKernel::Gaussian,
        "lorentzian" => PeakKernel::Lorentzian,
        "pseudo_voigt" => PeakKernel::PseudoVoigt,
        "true_voigt" => PeakKernel::TrueVoigt,
        other => panic!("unknown kernel {other}"),
    }
}

fn quantity(name: &str) -> Quantity {
    match name {
        "area" => Quantity::Area,
        "fwhm" => Quantity::Fwhm,
        "height" => Quantity::Height,
        other => panic!("unknown quantity {other}"),
    }
}

fn floats(field: &str) -> Vec<f64> {
    field
        .split(';')
        .map(|v| v.parse::<f64>().expect("float"))
        .collect()
}

#[test]
fn derived_closed_forms_match_the_mpmath_reference() {
    let mut rows = 0usize;
    let mut kernels = std::collections::BTreeSet::new();
    for line in CSV.lines().skip(1) {
        let cols: Vec<&str> = line.split(',').collect();
        assert_eq!(cols.len(), 5, "row {line}");
        let k = kernel(cols[0]);
        let q = quantity(cols[1]);
        let params = floats(cols[2]);
        let want_value: f64 = cols[3].parse().expect("value");
        let want_grad = floats(cols[4]);

        let got = derived(k, q, &params).unwrap_or_else(|| panic!("no value for {line}"));
        assert!(
            got.kinks().is_empty(),
            "{line}: reference points are smooth"
        );
        let rel = (got.value - want_value).abs() / want_value.abs();
        assert!(
            rel <= 1e-11,
            "{} {} {:?}: value {} vs {} (rel {rel:e})",
            cols[0],
            cols[1],
            params,
            got.value,
            want_value
        );
        let scale = want_grad.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
        for (i, (g, w)) in got.gradient.iter().zip(&want_grad).enumerate() {
            let err = (g - w).abs();
            assert!(
                err <= 1e-8 * w.abs() || err <= 1e-8 * scale && w.abs() <= 1e-8 * scale,
                "{} {} {:?}: d/d{} {g} vs {w}",
                cols[0],
                cols[1],
                params,
                k.parameter_names()[i]
            );
        }
        rows += 1;
        kernels.insert(cols[0].to_string());
    }
    // 4 kernels x 5 parameter sets x 3 quantities.
    assert_eq!(rows, 60);
    assert_eq!(kernels.len(), 4);
}
