//! Derivatives by parameters far below their usual size.

mod common;

use common::{second_order_exact, SecondOrder};
use spectrafit_ode::{solve_with_sensitivities, OdeOptions, OdeSystem};

const SMALL: [f64; 5] = [0.0, 1e-20, 1e-12, -1e-9, 1e-4];

fn options() -> OdeOptions {
    OdeOptions::new(1e-8, vec![1e-10])
}

#[test]
fn a_small_rate_has_its_true_sensitivity() {
    for k in SMALL {
        let solution = solve_with_sensitivities(&SecondOrder, &[k, 1.3], &[1.0], &options());
        let solution = solution.unwrap();
        let [_, dk, da0] = second_order_exact(1.0, k, 1.3);
        for species in 0..2 {
            for (j, exact) in [dk, da0].into_iter().enumerate() {
                let found = solution.sensitivity(0, j)[species];
                assert!(
                    (found - exact[species]).abs() <= 1e-6,
                    "k={k} species {species} parameter {j}: {found} against {}",
                    exact[species]
                );
            }
        }
    }
}

/// `y' = -p0 y + p1 sin(t / unit)`, `y(0) = 0`: linear in the amplitude `p1`.
struct Driven {
    unit: f64,
}

/// `∂y/∂p1` of [`Driven`] for `unit = 1`.
fn driven_exact(rate: f64, t: f64) -> f64 {
    (rate * t.sin() - t.cos() + (-rate * t).exp()) / (rate * rate + 1.0)
}

impl OdeSystem for Driven {
    fn n_states(&self) -> usize {
        1
    }
    fn n_parameters(&self) -> usize {
        2
    }
    fn rhs(&self, t: f64, y: &[f64], p: &[f64], out: &mut [f64]) {
        out[0] = -p[0] * y[0] + p[1] * (t / self.unit).sin();
    }
    fn state_jacobian_mul(&self, _t: f64, _y: &[f64], p: &[f64], v: &[f64], out: &mut [f64]) {
        out[0] = -p[0] * v[0];
    }
    fn parameter_jacobian_mul(&self, t: f64, y: &[f64], _p: &[f64], v: &[f64], out: &mut [f64]) {
        out[0] = -y[0] * v[0] + (t / self.unit).sin() * v[1];
    }
    fn initial_state(&self, _p: &[f64], _out: &mut [f64]) {}
    fn initial_state_jacobian_mul(&self, _p: &[f64], _v: &[f64], _out: &mut [f64]) {}
}

#[test]
fn a_small_amplitude_has_its_true_sensitivity() {
    let (rate, t) = (0.5_f64, 200.0_f64);
    let exact = driven_exact(rate, t);
    let system = Driven { unit: 1.0 };
    for amplitude in SMALL {
        let solution = solve_with_sensitivities(&system, &[rate, amplitude], &[t], &options());
        let found = solution.unwrap().sensitivity(0, 1)[0];
        assert!(
            (found - exact).abs() <= 1e-6,
            "p1={amplitude}: {found} against {exact}"
        );
    }
}

/// With the time in units of 1e-15, the amplitude is about 1e15 and `∂y/∂p1` about
/// 1e-15, far below `atol`. Only the caller knows this when the amplitude is zero.
#[test]
fn a_given_scale_controls_an_amplitude_far_below_its_usual_size() {
    let (unit, rate, t) = (1e-15, 0.5, 200.0);
    let system = Driven { unit };
    let exact = driven_exact(rate, t);
    let mut options = options();
    let mut error = |scales: Option<Vec<f64>>, amplitude: f64| {
        options.parameter_scales = scales;
        let p = [rate / unit, amplitude];
        let solution = solve_with_sensitivities(&system, &p, &[t * unit], &options).unwrap();
        (solution.sensitivity(0, 1)[0] / unit - exact).abs()
    };
    for amplitude in [0.0, 1.0, 1e6] {
        let given = error(Some(vec![1.0 / unit; 2]), amplitude);
        assert!(given <= 1e-6, "p1={amplitude}: {given:.1e}");
    }
    // The documented limit of the default.
    assert!(error(None, 0.0) >= 1e-3);
}

/// [`Driven`] with a state Jacobian that is 10 % too large.
struct Approximate(Driven);

impl OdeSystem for Approximate {
    fn n_states(&self) -> usize {
        1
    }
    fn n_parameters(&self) -> usize {
        2
    }
    fn rhs(&self, t: f64, y: &[f64], p: &[f64], out: &mut [f64]) {
        self.0.rhs(t, y, p, out);
    }
    fn state_jacobian_mul(&self, _t: f64, _y: &[f64], p: &[f64], v: &[f64], out: &mut [f64]) {
        out[0] = -1.1 * p[0] * v[0];
    }
    fn parameter_jacobian_mul(&self, t: f64, y: &[f64], p: &[f64], v: &[f64], out: &mut [f64]) {
        self.0.parameter_jacobian_mul(t, y, p, v, out);
    }
    fn initial_state(&self, _p: &[f64], _out: &mut [f64]) {}
    fn initial_state_jacobian_mul(&self, _p: &[f64], _v: &[f64], _out: &mut [f64]) {}
}

/// The limit that the documentation of [`OdeSystem`] names.
#[test]
fn an_approximate_state_jacobian_keeps_the_state_and_spoils_the_sensitivity() {
    let p = [0.5, 2.0];
    let exact = solve_with_sensitivities(&Driven { unit: 1.0 }, &p, &[7.0], &options()).unwrap();
    let approximate = Approximate(Driven { unit: 1.0 });
    let found = solve_with_sensitivities(&approximate, &p, &[7.0], &options()).unwrap();
    assert!((found.state(0)[0] - exact.state(0)[0]).abs() <= 1e-6);
    assert!((found.sensitivity(0, 1)[0] - exact.sensitivity(0, 1)[0]).abs() >= 1e-3);
}
