//! spectrafit-ode — stiff initial value problems with forward sensitivities.
//!
//! Solves `dy/dt = f(t, y, p)`, `y(t0) = y0(p)` for a system given as an
//! [`OdeSystem`] and returns `y` at the times asked for ([`solve`]), or `y`
//! together with the derivatives `∂y/∂p` ([`solve_with_sensitivities`]). The
//! derivatives come from the variational equations, integrated with the state
//! and under the same error control, not from finite differences.
//!
//! The integrator is the variable-order BDF method (orders 1 to 5) of the
//! [`diffsol`](https://doi.org/10.21105/joss.09384) crate, in the variant of
//! [Shampine and Reichelt](https://doi.org/10.1137/S1064827594276424), with dense
//! linear algebra. It is meant for stiff systems of a few states. Types of
//! `diffsol` do not appear in this API.
//!
//! The crate is not part of the default Python wheel: `spectrafit-core` links it
//! only when its cargo feature `ode` is on.
//!
//! ```
//! use spectrafit_ode::{solve_with_sensitivities, OdeOptions, OdeSystem};
//!
//! /// First-order decay `dy/dt = -k y`, `y(0) = 1`, with the one parameter `k`.
//! struct Decay;
//!
//! impl OdeSystem for Decay {
//!     fn n_states(&self) -> usize { 1 }
//!     fn n_parameters(&self) -> usize { 1 }
//!     fn rhs(&self, _t: f64, y: &[f64], p: &[f64], out: &mut [f64]) {
//!         out[0] = -p[0] * y[0];
//!     }
//!     fn state_jacobian_mul(&self, _t: f64, _y: &[f64], p: &[f64], v: &[f64], out: &mut [f64]) {
//!         out[0] = -p[0] * v[0];
//!     }
//!     fn parameter_jacobian_mul(&self, _t: f64, y: &[f64], _p: &[f64], v: &[f64], out: &mut [f64]) {
//!         out[0] = -y[0] * v[0];
//!     }
//!     fn initial_state(&self, _p: &[f64], out: &mut [f64]) { out[0] = 1.0; }
//!     fn initial_state_jacobian_mul(&self, _p: &[f64], _v: &[f64], _out: &mut [f64]) {}
//! }
//!
//! let options = OdeOptions::new(1e-8, vec![1e-10]);
//! let solution = solve_with_sensitivities(&Decay, &[0.5], &[0.0, 2.0], &options)?;
//! assert!((solution.state(1)[0] - (-1.0_f64).exp()).abs() < 1e-6);
//! assert!((solution.sensitivity(1, 0)[0] + 2.0 * (-1.0_f64).exp()).abs() < 1e-6);
//! # Ok::<(), spectrafit_ode::OdeError>(())
//! ```
#![warn(missing_docs)]

mod error;
mod options;
mod solution;
mod solve;
mod system;

pub use error::OdeError;
pub use options::OdeOptions;
pub use solution::OdeSolution;
pub use solve::{solve, solve_with_sensitivities, SOLVER_ID};
pub use system::OdeSystem;
