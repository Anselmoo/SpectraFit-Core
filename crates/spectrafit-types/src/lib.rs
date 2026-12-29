//! spectrafit-types — shared IR types and error variants for the spectrafit workspace.
#![warn(missing_docs)]

/// A graph read so that all its problems can be listed.
pub mod describe;
/// Error variants for the spectrafit engine.
pub mod error;
/// The JSON Schema of the wire types and its hash.
#[cfg(feature = "schema")]
pub mod json_schema;
/// The covariance of correlated noise, its factor and what it does to residuals.
pub mod noise;
/// Object-only decoding of the input structs (no positional arrays).
mod object_only;
/// Strict decoding of a name-keyed parameter object (duplicate keys rejected).
pub mod params;
/// Supported wire schema versions and their check.
pub mod schema;
/// The statistics of a fit, shared by every solver.
pub mod statistics;
/// Core type definitions for graphs, parameters, measurements, and results.
pub mod types;
/// The envelope of a stored payload, the hashes of the wire schemas and the migrations.
pub mod wire;

// Explicit named re-exports (workspace convention: 10 of 11 crates do this).
// A glob here made the public surface of the crate that owns the model wire
// format unreviewable — see house rule 9. The list below is derived from
// rustdoc's `all.html`, NOT from a `^pub` grep: `ModelTypeStr` is generated
// inside the `model_manifest!` macro and does not match such a grep, so a
// hand-assembled list silently drops the single source of truth for the serde
// wire string. Regenerate with `cargo doc -p spectrafit-types --no-deps`.
pub use describe::NamedGraph;
pub use error::{CoreError, InputError, SpecErrorKind};
pub use params::parse_unique_param_map;
pub use schema::{
    check_schema_version, check_schema_versions, peek_measurement_schema_versions,
    peek_schema_version, EXTENDED_INPUT_SCHEMA_VERSION, INPUT_SCHEMA_VERSION,
    RESULT_SCHEMA_VERSION, SUPPORTED_SCHEMA_VERSIONS,
};
pub use statistics::{
    dataset_slices, deviance, poisson_level, FitStatistics, NoiseModel, LEAST_POISSON_VARIANCE,
};
pub use types::{
    poisson_deviance, residual_sum_of_squares, BandedNoiseSpec, BandsSpec, BoundSide,
    BroadenKernel, BudgetSpec, DatasetSliceSpec, DeUpdate, DerivedQuantitySpec, DescriptionSpec,
    EnergyAxis, ExprEdge, FitGraphSpec, FitOptionsSpec, FitResultSpec, FoldPoint, GlobalAlgorithm,
    HiddenVariable, IterationRecord, JacobianMode, JacobianStorage, MeasurementInput,
    MeasurementSpec, ModelNodeSpec, ModelTypeStr, NoiseModelKind, NoiseScaleMode, NoiseSpec,
    NoiseSpecKind, NonFinitePolicy, ObjectiveKind, OdeSolveSpec, OperatorGrid, OperatorKind,
    OperatorRunSpec, OperatorSpec, ParameterResultSpec, ParameterSpec, ParameterStderrReason,
    ProblemSpec, QuantileFamily, RegularisationSpec, RelationKind, RelationResultSpec,
    RelationSpec, ResultWarningKind, ResultWarningSpec, RngAlgorithm, RngRecordSpec,
    SearchMinimumSpec, StationaritySpec, StderrMethod, StderrReason, TableSpec, TerminationKind,
    TerminationReason,
};
pub use wire::{
    migrated_payload, open_payload, schema_hashes, Migration, MigrationStep, WireType, MIGRATIONS,
    WIRE_MAGIC, WIRE_MAJOR,
};
