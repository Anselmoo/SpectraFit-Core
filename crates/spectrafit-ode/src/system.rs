//! The equations of an initial value problem.

/// A system `dy/dt = f(t, y, p)` with the initial state `y0(p)`.
///
/// Every derivative is given as a product with a vector, so a sparse Jacobian
/// needs no matrix. Every `out` arrives filled with zeros. The slices have the
/// lengths [`n_states`](OdeSystem::n_states) (`y`, every `out`, and the `v` of
/// the state Jacobian) and [`n_parameters`](OdeSystem::n_parameters) (`p` and
/// the `v` of the two parameter products).
///
/// All derivatives must be exact; the integrator does not notice a wrong one.
/// For [`solve_with_sensitivities`](crate::solve_with_sensitivities) every one of
/// them, the state Jacobian included, is part of the equations of the
/// sensitivities, so an approximate one gives wrong sensitivities while the states
/// stay right. Only in [`solve`](crate::solve), where the state Jacobian serves the
/// Newton iteration alone, does an error in it cost steps and not accuracy.
pub trait OdeSystem {
    /// Number of components of `y`.
    fn n_states(&self) -> usize;

    /// Number of components of `p`.
    fn n_parameters(&self) -> usize;

    /// Writes `f(t, y, p)`.
    fn rhs(&self, t: f64, y: &[f64], p: &[f64], out: &mut [f64]);

    /// Writes `∂f/∂y · v`.
    fn state_jacobian_mul(&self, t: f64, y: &[f64], p: &[f64], v: &[f64], out: &mut [f64]);

    /// Writes `∂f/∂p · v`.
    fn parameter_jacobian_mul(&self, t: f64, y: &[f64], p: &[f64], v: &[f64], out: &mut [f64]);

    /// Writes `y0(p)`.
    fn initial_state(&self, p: &[f64], out: &mut [f64]);

    /// Writes `∂y0/∂p · v`.
    fn initial_state_jacobian_mul(&self, p: &[f64], v: &[f64], out: &mut [f64]);
}
