//! Input checks, output times and failures.

mod common;

use common::{second_order_exact, SecondOrder};
use spectrafit_ode::{solve, solve_with_sensitivities, OdeError, OdeOptions, OdeSystem};

fn options() -> OdeOptions {
    OdeOptions::new(1e-8, vec![1e-10])
}

/// One state with a given right-hand side and no parameters.
struct Scalar<F: Fn(f64, f64) -> f64, J: Fn(f64, f64) -> f64> {
    start: f64,
    rate: F,
    slope: J,
}

impl<F: Fn(f64, f64) -> f64, J: Fn(f64, f64) -> f64> OdeSystem for Scalar<F, J> {
    fn n_states(&self) -> usize {
        1
    }
    fn n_parameters(&self) -> usize {
        0
    }
    fn rhs(&self, t: f64, y: &[f64], _p: &[f64], out: &mut [f64]) {
        out[0] = (self.rate)(t, y[0]);
    }
    fn state_jacobian_mul(&self, t: f64, y: &[f64], _p: &[f64], v: &[f64], out: &mut [f64]) {
        out[0] = (self.slope)(t, y[0]) * v[0];
    }
    fn parameter_jacobian_mul(&self, _: f64, _: &[f64], _: &[f64], _: &[f64], _: &mut [f64]) {}
    fn initial_state(&self, _p: &[f64], out: &mut [f64]) {
        out[0] = self.start;
    }
    fn initial_state_jacobian_mul(&self, _: &[f64], _: &[f64], _: &mut [f64]) {}
}

#[test]
fn wrong_input_is_refused() {
    let p = [0.7, 1.3];
    let with = |change: fn(&mut OdeOptions)| {
        let mut o = options();
        change(&mut o);
        o
    };
    let just_after = [5.0_f64.next_up()];
    let cases: Vec<(&[f64], &[f64], OdeOptions, &str)> = vec![
        (&[0.7], &[1.0], options(), "1 parameters given"),
        (&[f64::NAN, 1.3], &[1.0], options(), "a parameter is NaN"),
        (&p, &[f64::INFINITY], options(), "an output time is inf"),
        (&p, &[-1.0, 1.0], options(), "lies before t0"),
        (&p, &[2.0, 1.0], options(), "1 follows 2"),
        (&p, &[1.0], with(|o| o.rtol = 0.0), "rtol is 0"),
        (&p, &[1.0], with(|o| o.rtol = f64::NAN), "rtol is NaN"),
        (&p, &[1.0], with(|o| o.atol = vec![0.0]), "atol holds 0"),
        (&p, &[1.0], with(|o| o.atol = vec![]), "atol has 0 values"),
        (
            &p,
            &[1.0],
            with(|o| o.atol = vec![1e-9; 3]),
            "expected 1 or 2",
        ),
        (&p, &[1.0], with(|o| o.t0 = f64::NAN), "t0 is NaN"),
        (
            &p,
            &[1.0],
            with(|o| o.parameter_scales = Some(vec![1.0])),
            "parameter_scales has 1 values",
        ),
        (
            &p,
            &[1.0],
            with(|o| o.parameter_scales = Some(vec![1.0, 0.0])),
            "parameter_scales holds 0",
        ),
        (&p, &just_after, with(|o| o.t0 = 5.0), "too close to t0"),
    ];
    for (parameters, times, options, expected) in cases {
        for solver in [solve, solve_with_sensitivities] {
            match solver(&SecondOrder, parameters, times, &options) {
                Err(OdeError::InvalidInput(what)) => {
                    assert!(what.contains(expected), "{what} does not say {expected}");
                }
                other => panic!("{expected}: {other:?}"),
            }
        }
    }
}

#[test]
fn output_at_the_start_repeated_and_absent() {
    let mut o = options();
    o.t0 = 5.0;
    let times = [5.0, 5.0, 6.0, 6.0, 7.5];
    let solution = solve_with_sensitivities(&SecondOrder, &[0.7, 1.3], &times, &o).unwrap();
    assert_eq!(solution.state(0), [1.3, 0.0]);
    assert_eq!(solution.state(1), solution.state(0));
    assert_eq!(solution.sensitivity(1, 0), [0.0, 0.0]);
    assert_eq!(solution.sensitivity(1, 1), [1.0, 0.0]);
    assert_eq!(solution.state(2), solution.state(3));
    let [y, dk, _] = second_order_exact(2.5, 0.7, 1.3);
    assert!((solution.state(4)[0] - y[0]).abs() <= 1e-6);
    assert!((solution.sensitivity(4, 0)[1] - dk[1]).abs() <= 1e-6);

    let start_only = solve(&SecondOrder, &[0.7, 1.3], &[5.0], &o).unwrap();
    assert_eq!((start_only.state(0)[0], start_only.steps()), (1.3, 0));
    assert!(!start_only.has_sensitivities());
    assert_eq!(
        solve(&SecondOrder, &[0.7, 1.3], &[], &o).unwrap().steps(),
        0
    );
}

#[test]
fn two_equal_calls_give_equal_bits() {
    let run = || solve_with_sensitivities(&SecondOrder, &[0.7, 1.3], &[0.1, 1.0, 9.0], &options());
    assert_eq!(run().unwrap(), run().unwrap());
}

#[test]
fn a_system_without_parameters_or_without_motion_is_solved() {
    let decay = Scalar {
        start: 2.0,
        rate: |t, y| -2.0 * t * y,
        slope: |t, _| -2.0 * t,
    };
    let solution = solve_with_sensitivities(&decay, &[], &[1.5], &options()).unwrap();
    assert!((solution.state(0)[0] - 2.0 * (-2.25_f64).exp()).abs() <= 1e-6);
    assert!(solution.has_sensitivities());

    let rest = Scalar {
        start: 0.0,
        rate: |_, _| 0.0,
        slope: |_, _| 0.0,
    };
    assert_eq!(
        solve(&rest, &[], &[1e4], &options()).unwrap().state(0),
        [0.0]
    );
}

#[test]
fn a_value_that_is_not_finite_is_named_with_its_time() {
    let broken = Scalar {
        start: 1.0,
        rate: |t, y| if t < 1.0 { -y } else { f64::NAN },
        slope: |_, _| -1.0,
    };
    match solve(&broken, &[], &[2.0], &options()) {
        Err(OdeError::NotFinite { time }) => assert!((1.0..=2.0).contains(&time), "{time}"),
        other => panic!("{other:?}"),
    }
    let start = Scalar {
        start: f64::INFINITY,
        rate: |_, y| -y,
        slope: |_, _| -1.0,
    };
    assert_eq!(
        solve(&start, &[], &[2.0], &options()),
        Err(OdeError::NotFinite { time: 0.0 })
    );
}

/// `y' = y²`, `y(0) = 1` has a pole at `t = 1`.
#[test]
fn a_solution_that_ends_in_a_pole_is_an_error() {
    let pole = Scalar {
        start: 1.0,
        rate: |_, y| y * y,
        slope: |_, y| 2.0 * y,
    };
    let before = solve(&pole, &[], &[0.5], &options()).unwrap();
    assert!((before.state(0)[0] - 2.0).abs() <= 1e-5);
    match solve(&pole, &[], &[2.0], &options()) {
        Err(OdeError::Integration(what)) => assert!(what.contains("t = "), "{what}"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn the_step_limit_is_an_error_that_says_how_far_it_came() {
    let mut o = options();
    o.max_steps = 5;
    match solve(&SecondOrder, &[0.7, 1.3], &[100.0], &o) {
        Err(OdeError::TooManySteps { time, steps: 5 }) => assert!(time > 0.0 && time < 100.0),
        other => panic!("{other:?}"),
    }
}

/// Van der Pol's oscillator with `mu = 1000`: long slow stretches with jumps
/// between them, at each of which the Newton iteration fails a few times. The
/// expected values are those on which SciPy's LSODA and Radau agree to nine digits.
struct VanDerPol;

impl OdeSystem for VanDerPol {
    fn n_states(&self) -> usize {
        2
    }
    fn n_parameters(&self) -> usize {
        1
    }
    fn rhs(&self, _t: f64, y: &[f64], p: &[f64], out: &mut [f64]) {
        out[0] = y[1];
        out[1] = p[0] * (1.0 - y[0] * y[0]) * y[1] - y[0];
    }
    fn state_jacobian_mul(&self, _t: f64, y: &[f64], p: &[f64], v: &[f64], out: &mut [f64]) {
        out[0] = v[1];
        out[1] = (-2.0 * p[0] * y[0] * y[1] - 1.0) * v[0] + p[0] * (1.0 - y[0] * y[0]) * v[1];
    }
    fn parameter_jacobian_mul(&self, _t: f64, y: &[f64], _p: &[f64], v: &[f64], out: &mut [f64]) {
        // out[0] stays at the zero it arrives with.
        out[1] = (1.0 - y[0] * y[0]) * y[1] * v[0];
    }
    fn initial_state(&self, _p: &[f64], out: &mut [f64]) {
        out[0] = 2.0;
    }
    fn initial_state_jacobian_mul(&self, _: &[f64], _: &[f64], _: &mut [f64]) {}
}

#[test]
fn a_long_solve_with_many_jumps_is_not_cut_short() {
    let solution = solve(&VanDerPol, &[1000.0], &[2000.0, 40000.0], &options()).unwrap();
    let relative = |found: f64, expected: f64| (found / expected - 1.0).abs();
    assert!(relative(solution.state(0)[0], 1.706_167_732) <= 1e-6);
    assert!(relative(solution.state(0)[1], -8.928_097_01e-4) <= 1e-6);
    // Errors in the phase add up over about 50 jumps.
    assert!(relative(solution.state(1)[0], -1.649_239_218) <= 1e-4);
}

#[test]
fn the_derivative_through_a_slow_stretch_is_right() {
    let solution = solve_with_sensitivities(&VanDerPol, &[1000.0], &[500.0], &options()).unwrap();
    let relative = |found: f64, expected: f64| (found / expected - 1.0).abs();
    assert!(relative(solution.sensitivity(0, 0)[0], 5.151_944_81e-4) <= 1e-5);
    assert!(relative(solution.sensitivity(0, 0)[1], 1.791_903_97e-6) <= 1e-5);
}

/// `y1' = -p y1`; `y2` rests at 3 and its equations write nothing.
struct OneRests;

impl OdeSystem for OneRests {
    fn n_states(&self) -> usize {
        2
    }
    fn n_parameters(&self) -> usize {
        1
    }
    fn rhs(&self, _t: f64, y: &[f64], p: &[f64], out: &mut [f64]) {
        assert_eq!(out, [0.0, 0.0]);
        out[0] = -p[0] * y[0];
    }
    fn state_jacobian_mul(&self, _t: f64, _y: &[f64], p: &[f64], v: &[f64], out: &mut [f64]) {
        assert_eq!(out, [0.0, 0.0]);
        out[0] = -p[0] * v[0];
    }
    fn parameter_jacobian_mul(&self, _t: f64, y: &[f64], _p: &[f64], v: &[f64], out: &mut [f64]) {
        assert_eq!(out, [0.0, 0.0]);
        out[0] = -y[0] * v[0];
    }
    fn initial_state(&self, _p: &[f64], out: &mut [f64]) {
        out.copy_from_slice(&[1.0, 3.0]);
    }
    fn initial_state_jacobian_mul(&self, _: &[f64], _: &[f64], _: &mut [f64]) {}
}

#[test]
fn an_entry_that_is_not_written_counts_as_zero() {
    let solution = solve_with_sensitivities(&OneRests, &[0.5], &[4.0], &options()).unwrap();
    assert!((solution.state(0)[0] - (-2.0_f64).exp()).abs() <= 1e-6);
    assert!((solution.state(0)[1] - 3.0).abs() <= 1e-12);
    assert!((solution.sensitivity(0, 0)[0] + 4.0 * (-2.0_f64).exp()).abs() <= 1e-6);
    assert_eq!(solution.sensitivity(0, 0)[1], 0.0);
}
