//! spectrafit-levenberg-marquardt — the Levenberg–Marquardt family of solvers.
//!
//! This crate is one *method* on the graph-agnostic
//! [`spectrafit-trust-region`](spectrafit_trust_region) framework: it owns the
//! classic LM outer loop (Nielsen `λ/ν` damping, gain-ratio acceptance, a
//! monotone damping matrix — per-column Moré by default, see [`Damping`]) and
//! the regime-adaptive damped Gauss–Newton step (normal-equations + Cholesky,
//! or thin-SVD secular), and layers opt-in variants on the same loop:
//!
//! * **`trf`** — Coleman–Li bound-distance scaling folded into the damping
//!   ([`StrategyConfig::bound_scaling`]).
//! * **isotropic damping** — one scalar for every column instead of Moré's
//!   per-column scaling ([`StrategyConfig::damping`]; no solver string
//!   selects it, see [`Damping`]).
//! * **geodesic** — Transtrum/Sethna second-order acceleration
//!   ([`StrategyConfig::geodesic`]).
//!
//! The shared problem contract ([`TrustRegionProblem`]) and outcome types
//! ([`Report`], [`Termination`]) live in the framework crate and are re-exported
//! here, so a consumer needs only a `spectrafit-levenberg-marquardt` dependency
//! for the full LM API surface.
#![warn(missing_docs)]

mod driver;
mod error;
mod linear_model;
mod problem;
mod state;
mod step;

pub use driver::{
    at_bound, init, minimize, postprocess, step, terminate, Damping, LmRun, RmsFraction,
    StrategyConfig, AT_BOUND_REL, BOUNDARY_FRACTION, BOUNDARY_RELEASE,
};
pub use error::{DampingError, ResumeError, StepError};
pub use problem::TrustRegionProblem;
pub use state::{resume, LmState};
pub use step::{factorize, select_regime, StepFactor, StepKind, StepOutput};

// Re-export the framework outcome types so downstream consumers depend only on
// this crate for the full LM API surface.
pub use spectrafit_trust_region::{
    ArrowBlock, ArrowMatrix, NormalEquations, Progress, Report, StepOutcome, Termination,
};

#[cfg(test)]
mod tests;
