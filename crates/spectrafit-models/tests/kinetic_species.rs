//! `kinetic_species` against populations that were integrated at 40 digits, against differences and at the
//! schemes it refuses.

use spectrafit_models::kinetic_species::Scheme;
use spectrafit_models::{kernel, KernelArgs, Model};
use spectrafit_types::ModelTypeStr;

fn scheme(species: usize, steps: &[(usize, Option<usize>)]) -> Box<dyn Model> {
    let args = KernelArgs::with_scheme(Scheme::new(species, steps.to_vec()));
    kernel(&ModelTypeStr::KineticSpecies, &args).expect("a kernel")
}

/// A turns into B with the rate 1 and B into C with rates from 1e-2 to 1e-12, observed until C has formed.
#[test]
fn sequential_decay_vs_matrix_exponential() {
    let model = scheme(3, &[(0, Some(1)), (1, Some(2))]);
    let table = include_str!("data/kinetic_reference.csv");
    let mut worst = 0.0_f64;
    let mut slowest = f64::INFINITY;
    let mut rows = 0;
    for line in table.lines().skip(1) {
        let cells: Vec<f64> = line
            .split(',')
            .map(|c| c.parse().expect("a number"))
            .collect();
        let (k2, t) = (cells[0], cells[1]);
        slowest = slowest.min(k2);
        for species in 0..3 {
            let mut params = vec![0.0; 3];
            params[species] = 1.0;
            params.extend([1.0, k2, 1.0, 0.0, 0.0, 0.4, 0.1]);
            let error = (model.eval(&[t], &params) - cells[2 + species]).abs();
            assert!(error <= 1e-12, "k2 = {k2:e}, t = {t}, {species}: {error:e}");
            worst = worst.max(error);
            rows += 1;
        }
    }
    println!("{rows} populations: {worst:.1e}");
    assert_eq!(rows, 13 * 12 * 3);
    assert!((slowest / 1e-12 - 1.0).abs() < 1e-9);
}

/// Every column by a central difference with a step of 1e-6 of the parameter, as a vector over the times.
fn worst_column(model: &dyn Model, params: &[f64], times: &[f64]) -> f64 {
    let mut worst = 0.0_f64;
    for (j, name) in model.param_names().iter().enumerate() {
        if !(name.starts_with("k_") || name == "center" || name == "sigma") {
            continue;
        }
        let step = 1e-6 * params[j].abs();
        assert!(step > 0.0, "{name}");
        let at = |value: f64| {
            let mut p = params.to_vec();
            p[j] = value;
            let mut out = vec![0.0; times.len()];
            model.eval_slice_into(times, &p, &mut out);
            out
        };
        let (up, down) = (at(params[j] + step), at(params[j] - step));
        let width = (params[j] + step) - (params[j] - step);
        let (mut off, mut size) = (0.0, 0.0);
        for (i, t) in times.iter().enumerate() {
            let exact = model.jacobian(&[*t], params)[j];
            off += (exact - (up[i] - down[i]) / width).powi(2);
            size += exact * exact;
        }
        let error = f64::sqrt(off / size);
        println!("{name}: {error:.1e}");
        worst = worst.max(error);
    }
    worst
}

#[test]
fn rates_time_zero_and_width_match_a_central_difference() {
    let times: Vec<f64> = (0..200).map(|i| -1.0 + 0.05 * f64::from(i)).collect();
    // In a row, with a branch and a loss.
    let row = scheme(3, &[(0, Some(1)), (1, Some(2)), (0, None), (2, None)]);
    let params = [
        1.0, 2.5, -0.8, 0.3, 2.0, 0.7, 0.05, 1.0, 0.0, 0.2, 0.4, 0.15,
    ];
    assert!(worst_column(row.as_ref(), &params, &times) <= 1e-5);
    // With a way back, which goes through the general eigenvalue problem.
    let back = scheme(2, &[(0, Some(1)), (1, Some(0)), (1, None)]);
    let params = [1.0, 2.5, 2.0, 0.6, 0.3, 1.0, 0.1, 0.4, 0.15];
    assert!(worst_column(back.as_ref(), &params, &times) <= 1e-5);
    // Two species side by side with the same rate, or almost, fed by nobody.
    let side = scheme(2, &[(0, None), (1, None)]);
    for rate in [0.7, 0.7 + 1e-9, 0.7 + 1e-5, 0.7 + 1e-3] {
        let params = [1.0, 2.5, 0.7, rate, 1.0, 0.4, 0.4, 0.15];
        assert!(
            worst_column(side.as_ref(), &params, &times) <= 1e-5,
            "{rate}"
        );
    }
}

/// For rates around 1e-12 the slopes by the first are those of a rate of 0: what has passed through B, `t − 1 + exp(−t)`,
/// is in C and missing in B. The two modes differ by 1e-12, where their quotient has four digits.
#[test]
fn the_slope_by_a_very_slow_rate_keeps_its_digits() {
    let model = scheme(3, &[(0, Some(1)), (1, Some(2)), (2, None)]);
    for t in [0.5_f64, 1.0, 3.0, 20.0] {
        let passed = t - 1.0 + (-t).exp();
        for (amplitudes, want) in [([0.0, 1.0, 0.0], -passed), ([0.0, 0.0, 1.0], passed)] {
            let rest = [1.0, 1e-12, 2e-12, 1.0, 0.0, 0.0, 0.0, 0.0];
            let slope = model.jacobian(&[t], &[&amplitudes[..], &rest].concat())[4];
            assert!((slope / want - 1.0).abs() < 1e-9, "{t}: {slope} {want}");
        }
    }
}

/// Two species that exchange reach the ratio of the rates, and what does not leave stays.
#[test]
fn an_equilibrium_is_reached() {
    let model = scheme(2, &[(0, Some(1)), (1, Some(0))]);
    let rates = [2.0, 0.5, 1.0, 0.0, 0.0, 0.1];
    let of = |a: f64, b: f64, t: f64| model.eval(&[t], &[&[a, b][..], &rates].concat());
    assert!((of(1.0, 0.0, 60.0) - 0.2).abs() < 1e-14);
    assert!((of(0.0, 1.0, 60.0) - 0.8).abs() < 1e-14);
    for t in [1.0, 2.0, 7.0] {
        assert!((of(1.0, 1.0, t) - 1.0).abs() < 1e-14);
    }
}

/// The same rate twice in a row, and three species in a circle: no number, neither a value nor a derivative.
#[test]
fn schemes_without_real_modes_are_refused() {
    let row = scheme(2, &[(0, Some(1)), (1, None)]);
    let circle = scheme(3, &[(0, Some(1)), (1, Some(2)), (2, Some(0))]);
    // The off-diagonal rates of opposite sign make K = [[-1, -2], [2, -1]].
    let turning = scheme(2, &[(0, None), (0, Some(1)), (1, None), (1, Some(0))]);
    let cases: [(&dyn Model, Vec<f64>); 3] = [
        (row.as_ref(), vec![1.0, 1.0, 0.7, 0.7, 1.0, 0.0, 0.0, 0.1]),
        (
            circle.as_ref(),
            vec![1.0, 1.0, 1.0, 0.7, 0.7, 0.7, 1.0, 0.0, 0.0, 0.0, 0.1],
        ),
        (
            turning.as_ref(),
            vec![1.0, 1.0, -1.0, 2.0, 3.0, -2.0, 1.0, 0.0, 0.0, 0.1],
        ),
    ];
    for (model, params) in cases {
        let refusal = model.check(&[0.5], &params).expect_err("refused");
        assert_eq!(refusal.kind(), "kinetic_not_diagonalisable");
        assert!(refusal.is_about_values());
        assert!(model.eval(&[0.5], &params).is_nan());
        assert!(model.jacobian(&[0.5], &params).iter().all(|v| v.is_nan()));
    }
}
