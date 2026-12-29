//! spectrafit-solver — fitting engine with LM, lm-legacy (parity oracle), TRF,
//! geodesic, dogleg, Newton-CG, IRLS, DE, VarPro, NNLS, and auto routing.
//!
//! Public API:
//!   - [`fit`] — dispatch to the appropriate solver based on `FitOptionsSpec.solver`
//!   - [`check_bounds`] — reject a parameter whose `min` exceeds its `max`
//!   - [`check_request`] — the checks of versions, graph and data shape before a fit
//!   - [`fit_batch`] — one independent fit per spectrum, in one call
//!   - [`fit_batch_aligned`] — the same with a start for the shift of a curve, per spectrum
//!   - [`fit_multistart`] — one fit per start point, in one call
//!   - [`bands`] — standard errors of a fitted curve for its confidence and prediction bands
//!   - [`MAX_JACOBIAN_PAYLOAD_BYTES`] — the largest Jacobian a result carries
//!   - [`profile_interval`] — the confidence interval of a parameter from the profile of χ²
//!   - [`t_ppf`], [`f_ppf`], [`chi2_ppf`] — quantiles for confidence intervals
//!   - [`SolverError`] — solver-layer error type (boundary-crossing failures)
#![warn(missing_docs)]

// Modules are private: the crate's entire public surface is the curated
// `pub use` list below (house rule 26). Previously these were `pub mod`, which
// let a consumer reach solver internals — `LmProblem`, the post-fit assembly,
// the DE/IRLS drivers — directly, bypassing this list. Nothing outside the
// crate ever did; `spectrafit_solver::fit` is the only external reference.
mod align;
mod bands;
mod batch;
mod block_arrow;
mod bounds;
mod covariance;
mod derived;
mod describe;
mod dispatch;
mod error;
mod finite_difference;
mod flat_region;
mod free_parameters;
mod global;
mod irls;
mod jacobian_storage;
mod leverage;
mod linear;
mod lm_problem;
mod lost_dataset;
mod lost_peak;
mod mask;
mod minima;
mod multistart;
mod noise;
mod noise_scale;
mod poisson;
mod poorly_determined;
mod postfit;
mod profile_interval;
mod quantiles;
mod rejecting_tie;
mod relation_corners;
mod relations;
mod resolution;
mod rng;
mod robust_noise;
mod row_blocks;
mod search_options;
mod shared;
mod table_end;
mod tied_limits;
mod tied_stderr;

#[cfg(test)]
mod allocation_tests;
#[cfg(test)]
mod fd_pools_tests;
#[cfg(test)]
mod irls_boundary_rule_tests;
#[cfg(test)]
mod jacobian_mode_tests;
#[cfg(test)]
#[path = "../../spectrafit-levenberg-marquardt/tests/common/recorded.rs"]
mod recorded;
#[cfg(test)]
mod tied_jacobian_tests;
#[cfg(test)]
#[path = "../../spectrafit-levenberg-marquardt/tests/common/trajectory.rs"]
mod trajectory;

pub use align::fit_batch_aligned;
pub use bands::{bands, BandsRequest};
pub use batch::fit_batch;
pub use bounds::{check_request, fit};
pub use describe::{describe, DataShape};
pub use error::SolverError;
pub use leverage::MAX_JACOBIAN_PAYLOAD_BYTES;
pub use multistart::{fit_multistart, multistart_free_keys, with_free_values, MultistartOutcome};
pub use profile_interval::{profile_interval, ProfileEnd, ProfileInterval};
pub use quantiles::{chi2_ppf, f_ppf, t_ppf};
pub use spectrafit_graph::check_bounds;
