//! Systems shared by the integration tests.

use spectrafit_ode::OdeSystem;

/// `A + A -> B` with `dA/dt = -2 k A²`, `dB/dt = k A²`; parameters `k` and `A(0)`.
pub struct SecondOrder;

impl OdeSystem for SecondOrder {
    fn n_states(&self) -> usize {
        2
    }
    fn n_parameters(&self) -> usize {
        2
    }
    fn rhs(&self, _t: f64, y: &[f64], p: &[f64], out: &mut [f64]) {
        let rate = p[0] * y[0] * y[0];
        out[0] = -2.0 * rate;
        out[1] = rate;
    }
    fn state_jacobian_mul(&self, _t: f64, y: &[f64], p: &[f64], v: &[f64], out: &mut [f64]) {
        let rate = 2.0 * p[0] * y[0] * v[0];
        out[0] = -2.0 * rate;
        out[1] = rate;
    }
    fn parameter_jacobian_mul(&self, _t: f64, y: &[f64], _p: &[f64], v: &[f64], out: &mut [f64]) {
        let rate = y[0] * y[0] * v[0];
        out[0] = -2.0 * rate;
        out[1] = rate;
    }
    fn initial_state(&self, p: &[f64], out: &mut [f64]) {
        out[0] = p[1];
    }
    fn initial_state_jacobian_mul(&self, _p: &[f64], v: &[f64], out: &mut [f64]) {
        out[0] = v[1];
    }
}

/// Closed form of [`SecondOrder`]: `[A, B]`, `∂/∂k` and `∂/∂A(0)` at time `t`.
pub fn second_order_exact(t: f64, k: f64, a0: f64) -> [[f64; 2]; 3] {
    let d = 1.0 + 2.0 * k * a0 * t;
    let dk = -2.0 * a0 * a0 * t / (d * d);
    let da0 = 1.0 / (d * d);
    [
        [a0 / d, k * a0 * a0 * t / d],
        [dk, -0.5 * dk],
        [da0, 0.5 * (1.0 - da0)],
    ]
}
