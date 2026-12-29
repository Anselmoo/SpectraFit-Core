//! `A + A -> B` against its closed form.

mod common;

use common::{second_order_exact, SecondOrder};
use spectrafit_ode::{solve, solve_with_sensitivities, OdeOptions};

const TIMES: [f64; 9] = [0.0, 1e-3, 0.03, 0.4, 1.0, 5.0, 20.0, 100.0, 1000.0];

#[test]
fn second_order_closed_form() {
    // A falls to 2e-5, so the absolute part has to stay far below 1e-15 for the
    // relative tolerance to be the one that counts.
    let options = OdeOptions::new(1e-10, vec![1e-17]);
    // For k = 0.7 and k = 30 every sensitivity is below 1, so 1e-8 is an absolute
    // bound there. For k = 0.05, dA/dk grows to 20 and the bound grows with it.
    let (mut worst_state, mut worst_sensitivity) = (0.0_f64, 0.0_f64);
    for (k, a0) in [(0.7, 1.3), (0.05, 2.0), (30.0, 0.5)] {
        let joint = solve_with_sensitivities(&SecondOrder, &[k, a0], &TIMES, &options).unwrap();
        let plain = solve(&SecondOrder, &[k, a0], &TIMES, &options).unwrap();
        for (i, t) in TIMES.into_iter().enumerate() {
            let [y, dk, da0] = second_order_exact(t, k, a0);
            for species in 0..2 {
                for found in [joint.state(i)[species], plain.state(i)[species]] {
                    let error = (found - y[species]).abs();
                    assert!(
                        error <= 1e-8 * y[species].abs(),
                        "t={t} k={k} species {species}: {found} against {}",
                        y[species]
                    );
                    worst_state = worst_state.max(error / y[species].abs().max(f64::MIN_POSITIVE));
                }
                for (j, exact) in [dk, da0].into_iter().enumerate() {
                    let found = joint.sensitivity(i, j)[species];
                    let error = (found - exact[species]).abs();
                    assert!(
                        error <= 1e-8 * exact[species].abs().max(1.0),
                        "t={t} k={k} species {species} parameter {j}: {found} against {}",
                        exact[species]
                    );
                    worst_sensitivity =
                        worst_sensitivity.max(error / exact[species].abs().max(1.0));
                }
            }
        }
    }
    println!(
        "largest errors: state {worst_state:.1e} relative, sensitivity {worst_sensitivity:.1e}"
    );
}

/// At `k = 0` nothing reacts, but the derivative by `k` is `-2 A(0)² t`.
#[test]
fn a_parameter_at_zero_has_its_true_sensitivity() {
    let options = OdeOptions::new(1e-10, vec![1e-13]);
    let solution = solve_with_sensitivities(&SecondOrder, &[0.0, 1.5], &[2.0], &options).unwrap();
    assert!((solution.state(0)[0] - 1.5).abs() <= 1e-12);
    assert!((solution.sensitivity(0, 0)[0] + 9.0).abs() <= 1e-8);
    assert!((solution.sensitivity(0, 0)[1] - 4.5).abs() <= 1e-8);
}

/// The same reaction with the time in units of 1e-15 and of 1e15.
#[test]
fn the_time_unit_does_not_matter() {
    let options = OdeOptions::new(1e-10, vec![1e-13]);
    for unit in [1e-15, 1e15] {
        let k = 0.7 / unit;
        let times = [0.5 * unit, 3.0 * unit, 40.0 * unit];
        let solution = solve_with_sensitivities(&SecondOrder, &[k, 1.3], &times, &options).unwrap();
        for (i, t) in times.into_iter().enumerate() {
            let [y, dk, _] = second_order_exact(t, k, 1.3);
            assert!(
                (solution.state(i)[0] - y[0]).abs() <= 1e-8 * y[0],
                "unit {unit}"
            );
            let error = k * (solution.sensitivity(i, 0)[0] - dk[0]).abs();
            assert!(error <= 1e-8, "unit {unit}: {error}");
        }
    }
}
