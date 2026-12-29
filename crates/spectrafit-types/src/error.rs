use thiserror::Error;

/// Top-level error type for the spectrafit workspace.
#[derive(Error, Debug)]
pub enum CoreError {
    /// JSON serialisation or deserialisation failed.
    #[error("parse error: {0}")]
    Parse(#[from] serde_json::Error),
    /// A runtime evaluation, compilation, or solver error occurred.
    #[error("evaluation error: {0}")]
    Eval(String),
    /// The solver failed to converge or encountered a numerical issue.
    #[error("solver error: {0}")]
    Solver(String),
    /// The measurement data are invalid (see [`InputError`]).
    #[error("input error: {0}")]
    Input(InputError),
    /// The specification (graph, options or array layout) is invalid, with a
    /// machine-readable kind and, where known, the node and parameter.
    ///
    /// `message` is the complete display text. Errors that moved here from
    /// [`CoreError::Eval`] keep their `"evaluation error: "` prefix, so the
    /// text a caller sees does not change.
    #[error("{message}")]
    Spec {
        /// What is wrong.
        kind: SpecErrorKind,
        /// Id of the node concerned, if known.
        node: Option<String>,
        /// Name of the parameter concerned, if known.
        param: Option<String>,
        /// The complete display text.
        message: String,
    },
    /// A point at which a `reference` node has no value, because its position on the axis
    /// of the table, `x − shift`, lies outside the table.
    #[error(
        "{}the point {index} {} outside the table{}: x - shift = {position}, \
         the table covers {low} to {high}",
        .dataset.map_or(String::new(), |d| format!("dataset {d}: ")),
        if *.by_operator {
            format!("needs, through an operator, the curve at x = {x}, which lies")
        } else {
            format!("(x = {x}) lies")
        },
        .node.as_ref().map_or(String::new(), |n| format!(" of '{n}'"))
    )]
    OutOfTable {
        /// The first such point, counted from 0 in its dataset.
        index: usize,
        /// The dataset, where there are several.
        dataset: Option<usize>,
        /// Id of the node.
        node: Option<String>,
        /// The coordinate of the point, or the one an operator reads for it.
        x: f64,
        /// Its position on the axis of the table.
        position: f64,
        /// The first position of the table.
        low: f64,
        /// The last position of the table.
        high: f64,
        /// Whether the point itself is on the table, and an operator reads the curve beside it.
        by_operator: bool,
    },
    /// A result with everything the options ask for would be too large.
    #[error(
        "the Jacobian asked for with return_jacobian has {bytes} bytes, and a result carries at most \
         {limit}; fit fewer points at a time, or leave return_jacobian out"
    )]
    PayloadTooLarge {
        /// Its size, 8 bytes for each number.
        bytes: usize,
        /// The largest size.
        limit: usize,
    },
}

impl CoreError {
    /// An invalid-specification error without a node or parameter.
    pub fn spec(kind: SpecErrorKind, message: impl Into<String>) -> Self {
        CoreError::Spec {
            kind,
            node: None,
            param: None,
            message: message.into(),
        }
    }

    /// This error as one of the node `id`: a [`CoreError::Spec`] without a node gets it, also in
    /// front of its message. Any other error stays as it is.
    #[must_use]
    pub fn at_node(self, id: &str) -> Self {
        match self {
            CoreError::Spec {
                kind,
                node: None,
                param,
                message,
            } => CoreError::Spec {
                kind,
                node: Some(id.to_owned()),
                param,
                message: format!("node '{id}': {message}"),
            },
            other => other,
        }
    }

    /// Whether a model has no value with these parameters, though it may have one with others: a point
    /// lies outside a table, the rates of a kinetic scheme give no sum of decays, or rate equations were not solved. A fit that
    /// started well takes another step then.
    #[must_use]
    pub fn is_about_values(&self) -> bool {
        matches!(
            self,
            CoreError::OutOfTable { .. }
                | CoreError::Spec {
                    kind: SpecErrorKind::KineticNotDiagonalisable | SpecErrorKind::OdeNotSolved,
                    ..
                }
        )
    }

    /// This error of a fit of one dataset as the one of dataset `index` in a list of such fits. Only the
    /// number in the message changes; an error that names no dataset stays as it is.
    #[must_use]
    pub fn in_dataset(self, index: usize) -> Self {
        match self {
            CoreError::Input(e) => CoreError::Input(e.in_dataset(index)),
            other => other,
        }
    }

    /// The node and the parameter the error is about, where they are known.
    #[must_use]
    pub fn place(&self) -> (Option<&str>, Option<&str>) {
        match self {
            CoreError::Spec { node, param, .. } => (node.as_deref(), param.as_deref()),
            CoreError::OutOfTable { node, .. } => (node.as_deref(), None),
            _ => (None, None),
        }
    }

    /// Machine-readable kind of the error, as a snake_case string.
    ///
    /// `"parse"`, `"eval"` and `"solver"` for the string variants, the
    /// [`InputError::kind`] for input errors and the [`SpecErrorKind::as_str`]
    /// for specification errors, `"out_of_table"` for [`CoreError::OutOfTable`] and
    /// `"payload_too_large"` for [`CoreError::PayloadTooLarge`]. Values are not renamed without a deprecation.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            CoreError::Parse(_) => "parse",
            CoreError::Eval(_) => "eval",
            CoreError::Solver(_) => "solver",
            CoreError::Input(e) => e.kind(),
            CoreError::Spec { kind, .. } => kind.as_str(),
            CoreError::OutOfTable { .. } => "out_of_table",
            CoreError::PayloadTooLarge { .. } => "payload_too_large",
        }
    }
}

/// What is wrong with an invalid specification ([`CoreError::Spec`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SpecErrorKind {
    /// A node lacks a parameter its model requires.
    MissingParameter,
    /// Two nodes share one id.
    DuplicateNodeId,
    /// The model type is not known.
    UnknownModelType,
    /// The tied-parameter expressions form a cycle.
    Cycle,
    /// Two tied-parameter expressions set the same parameter.
    DuplicateExprTarget,
    /// A node's `dataset_index` is past the last dataset.
    DatasetIndexOutOfRange,
    /// The nodes of one graph have different numbers of coordinate dimensions,
    /// or the points of a dataset have another number than the nodes.
    DimensionalityMismatch,
    /// The solver name is not known.
    UnrecognisedSolver,
    /// An option or argument value is outside its allowed range.
    InvalidOption,
    /// The requested solver cannot fit this graph or honour these options.
    UnsupportedBySolver,
    /// Array lengths, dataset sizes or coordinate counts do not agree.
    ShapeMismatch,
    /// An input array is not contiguous in memory.
    NonContiguousArray,
    /// A parameter's `min` exceeds its `max`, or either is NaN.
    InvalidBounds,
    /// A node id, parameter name or tie target is not an identifier
    /// (`^[A-Za-z_][A-Za-z0-9_]*$`).
    InvalidIdentifier,
    /// A `schema_version` is not in [`crate::SUPPORTED_SCHEMA_VERSIONS`].
    UnsupportedSchemaVersion,
    /// A tie (an `expr_edges` entry or a `Parameter.expr`) cannot be
    /// evaluated at the initial parameter values: it divides by zero, or its
    /// value is infinite or not a number.
    TieEvaluationFailed,
    /// A node has a parameter that its model does not have.
    UnknownParameter,
    /// A tie sets a parameter that does not exist.
    UnknownTieTarget,
    /// The expression of a tie refers to a parameter that does not exist.
    UnknownTieReference,
    /// The expression of a tie or of a derived quantity does not parse.
    InvalidExpression,
    /// A derived quantity refers to something that is neither a parameter nor a
    /// derived quantity of the graph.
    UnknownDerivedName,
    /// Derived quantities depend on each other in a circle.
    DerivedCycle,
    /// A `scale` is not a positive finite number, or the start of a solver that
    /// uses it is infinite in its units.
    InvalidScale,
    /// A parameter's `value` is NaN or infinite.
    NonFiniteValue,
    /// A node refers to a shared parameter that the graph does not have.
    UnknownSharedParameter,
    /// A shared parameter that no node uses, or a parameter of a node that is shared and has a value
    /// or a tie of its own too.
    InvalidSharedParameter,
    /// The table of a `reference` node is missing or cannot be used, or another node has one.
    InvalidTable,
    /// An operator lacks an option or has one it cannot use, or its inputs cannot be used.
    InvalidOperator,
    /// The rates of a `kinetic_species` node give no sum of real decays: two species in a row have
    /// the same rate, or a loop oscillates.
    KineticNotDiagonalisable,
    /// The rate equations of a `kinetic_ode` node were not solved up to the last point: a population
    /// grows without limit, or the solver found no step that keeps the tolerances.
    OdeNotSolved,
    /// A relation names a parameter that does not exist.
    UnknownRelationParameter,
    /// The relations put a parameter above itself, directly or through others.
    RelationCycle,
    /// A relation has limits that cannot be used, contradicts a value or a bound, or cannot be kept together with
    /// the bounds of its parameters.
    InvalidRelation,
    /// A node needs a part of the engine that this build leaves out.
    FeatureNotBuilt,
    /// A payload has the key `magic` of an envelope, and the rest is not an envelope.
    InvalidEnvelope,
    /// The `wire_major` of an envelope is not [`crate::WIRE_MAJOR`].
    UnsupportedWireMajor,
    /// The `schema_hash` of an envelope is not one this build knows.
    UnknownSchemaHash,
    /// This build knows the `schema_hash` of an envelope, but cannot bring such a payload to its own schema.
    UnmigratableSchema,
    /// The curve gives the counts of a Poisson fit no likelihood, at the start and after a least-squares fit
    /// from it: it is below 0 somewhere, or 0 where there are counts.
    CurveNotPositive,
    /// `jacobian_mode="chunked"` for a graph with a node of a single dataset.
    ChunkedUnsupportedScoped,
    /// `jacobian_mode="chunked"` for so many free parameters that the step is taken from singular values, which
    /// need all rows.
    ChunkedUnsupportedSvd,
    /// `jacobian_mode="block_arrow"` for a graph whose parameters do not each belong to one dataset or to all.
    BlockArrowUnsupported,
    /// The result has no covariance, not one of every free parameter, or one on an unknown noise level.
    NoCovariance,
    /// The graph of a fit has no node.
    EmptyGraph,
}

impl SpecErrorKind {
    /// The snake_case name used on the Python exception's `kind` attribute.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            SpecErrorKind::MissingParameter => "missing_parameter",
            SpecErrorKind::DuplicateNodeId => "duplicate_node_id",
            SpecErrorKind::UnknownModelType => "unknown_model_type",
            SpecErrorKind::Cycle => "cycle",
            SpecErrorKind::DuplicateExprTarget => "duplicate_expr_target",
            SpecErrorKind::DatasetIndexOutOfRange => "dataset_index_out_of_range",
            SpecErrorKind::DimensionalityMismatch => "dimensionality_mismatch",
            SpecErrorKind::UnrecognisedSolver => "unrecognised_solver",
            SpecErrorKind::InvalidOption => "invalid_option",
            SpecErrorKind::UnsupportedBySolver => "unsupported_by_solver",
            SpecErrorKind::ShapeMismatch => "shape_mismatch",
            SpecErrorKind::NonContiguousArray => "non_contiguous_array",
            SpecErrorKind::InvalidBounds => "invalid_bounds",
            SpecErrorKind::InvalidIdentifier => "invalid_identifier",
            SpecErrorKind::UnsupportedSchemaVersion => "unsupported_schema_version",
            SpecErrorKind::TieEvaluationFailed => "tie_evaluation_failed",
            SpecErrorKind::UnknownParameter => "unknown_parameter",
            SpecErrorKind::UnknownTieTarget => "unknown_tie_target",
            SpecErrorKind::UnknownTieReference => "unknown_tie_reference",
            SpecErrorKind::InvalidExpression => "invalid_expression",
            SpecErrorKind::UnknownDerivedName => "unknown_derived_name",
            SpecErrorKind::DerivedCycle => "derived_cycle",
            SpecErrorKind::InvalidScale => "invalid_scale",
            SpecErrorKind::NonFiniteValue => "non_finite_value",
            SpecErrorKind::UnknownSharedParameter => "unknown_shared_parameter",
            SpecErrorKind::InvalidSharedParameter => "invalid_shared_parameter",
            SpecErrorKind::InvalidTable => "invalid_table",
            SpecErrorKind::InvalidOperator => "invalid_operator",
            SpecErrorKind::KineticNotDiagonalisable => "kinetic_not_diagonalisable",
            SpecErrorKind::OdeNotSolved => "ode_not_solved",
            SpecErrorKind::UnknownRelationParameter => "unknown_relation_parameter",
            SpecErrorKind::RelationCycle => "relation_cycle",
            SpecErrorKind::InvalidRelation => "invalid_relation",
            SpecErrorKind::FeatureNotBuilt => "feature_not_built",
            SpecErrorKind::InvalidEnvelope => "invalid_envelope",
            SpecErrorKind::UnsupportedWireMajor => "unsupported_wire_major",
            SpecErrorKind::UnknownSchemaHash => "unknown_schema_hash",
            SpecErrorKind::UnmigratableSchema => "unmigratable_schema",
            SpecErrorKind::CurveNotPositive => "curve_not_positive",
            SpecErrorKind::ChunkedUnsupportedScoped => "chunked_unsupported_scoped",
            SpecErrorKind::ChunkedUnsupportedSvd => "chunked_unsupported_svd",
            SpecErrorKind::BlockArrowUnsupported => "block_arrow_unsupported",
            SpecErrorKind::NoCovariance => "no_covariance",
            SpecErrorKind::EmptyGraph => "empty_graph",
        }
    }
}

/// A typed problem with the measurement data of a fit request, naming the
/// dataset (0-based, in request order) and, where it applies, the point.
#[derive(Error, Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum InputError {
    /// A non-finite value in `x`, `y` or `sigma`, masked or not.
    #[error("dataset {dataset}: {field}[{index}] is not finite")]
    NonFiniteInput {
        /// Dataset index.
        dataset: usize,
        /// Point index.
        index: usize,
        /// `"x"`, `"y"` or `"sigma"`, or `"noise.diagonals"` where `index` is that of the diagonal.
        field: &'static str,
    },
    /// `sigma` does not have one entry per point.
    #[error("dataset {dataset}: sigma has {got} entries, expected {expected}")]
    SigmaLengthMismatch {
        /// Dataset index.
        dataset: usize,
        /// Number of points.
        expected: usize,
        /// Length of `sigma`.
        got: usize,
    },
    /// `mask` does not have one entry per point.
    #[error("dataset {dataset}: mask has {got} entries, expected {expected}")]
    MaskLengthMismatch {
        /// Dataset index.
        dataset: usize,
        /// Number of points.
        expected: usize,
        /// Length of `mask`.
        got: usize,
    },
    /// `sigma <= 0` at a point the fit uses.
    #[error("dataset {dataset}: sigma[{index}] is not positive")]
    NonPositiveSigma {
        /// Dataset index.
        dataset: usize,
        /// Point index.
        index: usize,
    },
    /// A `y` that is below 0 or not a whole number at a point a Poisson fit uses.
    #[error(
        "dataset {dataset}: y[{index}] is not a count; objective = \"poisson\" needs whole numbers of at least 0, \
         as they were counted, without a background subtracted and without scaling"
    )]
    NotACount {
        /// Dataset index.
        dataset: usize,
        /// Point index.
        index: usize,
    },
    /// The dataset has no points at all.
    #[error(
        "dataset {dataset}: it has no points, and a fit needs at least one in every dataset; check how the \
         data were read or cut, or leave this dataset out"
    )]
    EmptyDataset {
        /// Dataset index.
        dataset: usize,
    },
    /// Every point of the dataset is masked.
    #[error("dataset {dataset}: every point is masked")]
    NoUsedPoints {
        /// Dataset index.
        dataset: usize,
    },
    /// `nonfinite = "mask"` is reserved and not supported.
    #[error("dataset {dataset}: nonfinite = \"mask\" is not supported; non-finite values are an error, masked or not")]
    NonFiniteMaskUnsupported {
        /// Dataset index.
        dataset: usize,
    },
    /// A masked dataset reached a solver entry that does not apply masks;
    /// masks are applied by `spectrafit_solver::fit`.
    #[error(
        "dataset {dataset}: the mask is applied by fit(); this entry point needs mask-free data"
    )]
    MaskNotApplied {
        /// Dataset index.
        dataset: usize,
    },
    /// The fit leaves a dataset without `sigma` too few points to estimate its
    /// noise scale from.
    #[error(
        "dataset {dataset}: its noise scale cannot be estimated, the fit leaves {spare} spare \
         points and at least 2 are needed; give its sigma, more points or fewer free parameters"
    )]
    TooFewSparePoints {
        /// Dataset index.
        dataset: usize,
        /// The spare points, rounded down to two decimals.
        spare: String,
    },
    /// The fit reproduces a dataset without `sigma` exactly, so that its noise
    /// scale is zero and would give it all the weight.
    #[error(
        "dataset {dataset}: its noise scale cannot be estimated, the fit reproduces its points \
         exactly; give its sigma"
    )]
    ExactFit {
        /// Dataset index.
        dataset: usize,
    },
    /// A robust fit goes through more than half of the points of a dataset without `sigma`, so
    /// that its robust noise scale is zero and would give it all the weight.
    #[error(
        "dataset {dataset}: its noise scale cannot be estimated, the robust fit goes through more than half \
         of its points; give its sigma"
    )]
    ExactRobustFit {
        /// Dataset index.
        dataset: usize,
    },
    /// An operator needs points at equal steps.
    #[error(
        "dataset {dataset}: {}; an operator needs at least two points at equal steps: interpolate \
         the data onto such points",
        uneven(*index)
    )]
    NonUniformGrid {
        /// Dataset index.
        dataset: usize,
        /// The first point after another step, 0 for a dataset with one point.
        index: usize,
    },
    /// A dataset has both `sigma` and `noise`.
    #[error(
        "dataset {dataset}: sigma and noise exclude each other; the variances of the points are \
         noise.diagonals[0]"
    )]
    NoiseAndSigmaExclusive {
        /// Dataset index.
        dataset: usize,
    },
    /// `noise.diagonals` does not have `bandwidth + 1` entries, or one of them has another length than
    /// the diagonal of the covariance matrix it stands for.
    #[error(
        "dataset {dataset}: {} has {got} entries, expected {expected}",
        diagonals_or_one(*diagonal)
    )]
    NoiseLengthMismatch {
        /// Dataset index.
        dataset: usize,
        /// The diagonal, `None` when their number is wrong.
        diagonal: Option<usize>,
        /// The length it should have.
        expected: usize,
        /// The length it has.
        got: usize,
    },
    /// Some datasets have `noise` and this one has neither `noise` nor `sigma`.
    #[error(
        "dataset {dataset}: it has neither sigma nor noise, while another dataset has noise; give \
         its sigma"
    )]
    NoiseMissing {
        /// Dataset index.
        dataset: usize,
    },
    /// The covariance matrix in `noise` is not positive definite over the points the fit uses.
    #[error(
        "dataset {dataset}: the covariance matrix in noise is not positive definite, which shows at \
         point {index}; its variances are too small for its covariances"
    )]
    NotPositiveDefinite {
        /// Dataset index.
        dataset: usize,
        /// The first point at which the factorisation fails.
        index: usize,
    },
    /// The covariance matrix in `noise` is too close to a singular one.
    #[error(
        "dataset {dataset}: the covariance matrix in noise is ill-conditioned (the condition number of \
         its correlation matrix is at least {kappa}, the largest allowed is 1e12): neighbouring points \
         say almost the same, as after smoothing; fit the data before that step, or every few points"
    )]
    IllConditioned {
        /// Dataset index.
        dataset: usize,
        /// The condition number, with two digits.
        kappa: String,
    },
}

/// What a length of a noise specification belongs to: the list of diagonals, or one of them.
fn diagonals_or_one(diagonal: Option<usize>) -> String {
    diagonal.map_or("noise.diagonals".to_owned(), |d| {
        format!("noise.diagonals[{d}]")
    })
}

/// What is wrong with the steps of a dataset, by the `index` of [`InputError::NonUniformGrid`].
fn uneven(index: usize) -> String {
    match index {
        0 => "it has one point".to_owned(),
        i => format!("the step to x[{i}] differs from the mean step"),
    }
}

impl InputError {
    /// This error with `index` as the number of its dataset.
    #[must_use]
    pub fn in_dataset(mut self, index: usize) -> Self {
        match &mut self {
            InputError::NonFiniteInput { dataset, .. }
            | InputError::SigmaLengthMismatch { dataset, .. }
            | InputError::MaskLengthMismatch { dataset, .. }
            | InputError::NonPositiveSigma { dataset, .. }
            | InputError::NotACount { dataset, .. }
            | InputError::EmptyDataset { dataset }
            | InputError::NoUsedPoints { dataset }
            | InputError::NonFiniteMaskUnsupported { dataset }
            | InputError::MaskNotApplied { dataset }
            | InputError::TooFewSparePoints { dataset, .. }
            | InputError::ExactFit { dataset }
            | InputError::ExactRobustFit { dataset }
            | InputError::NonUniformGrid { dataset, .. }
            | InputError::NoiseAndSigmaExclusive { dataset }
            | InputError::NoiseLengthMismatch { dataset, .. }
            | InputError::NoiseMissing { dataset }
            | InputError::NotPositiveDefinite { dataset, .. }
            | InputError::IllConditioned { dataset, .. } => *dataset = index,
        }
        self
    }

    /// Machine-readable kind of the error, as a snake_case string.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            InputError::NonFiniteInput { .. } => "non_finite_input",
            InputError::SigmaLengthMismatch { .. } => "sigma_length_mismatch",
            InputError::MaskLengthMismatch { .. } => "mask_length_mismatch",
            InputError::NonPositiveSigma { .. } => "non_positive_sigma",
            InputError::NotACount { .. } => "not_a_count",
            InputError::EmptyDataset { .. } => "empty_data",
            InputError::NoUsedPoints { .. } => "no_used_points",
            InputError::NonFiniteMaskUnsupported { .. } => "non_finite_mask_unsupported",
            InputError::MaskNotApplied { .. } => "mask_not_applied",
            InputError::TooFewSparePoints { .. } => "too_few_spare_points",
            InputError::ExactFit { .. } | InputError::ExactRobustFit { .. } => "exact_fit",
            InputError::NonUniformGrid { .. } => "non_uniform_grid",
            InputError::NoiseAndSigmaExclusive { .. } => "noise_and_sigma_exclusive",
            InputError::NoiseLengthMismatch { .. } => "noise_length_mismatch",
            InputError::NoiseMissing { .. } => "noise_missing",
            InputError::NotPositiveDefinite { .. } => "not_positive_definite",
            InputError::IllConditioned { .. } => "ill_conditioned",
        }
    }
}

impl From<InputError> for CoreError {
    fn from(value: InputError) -> Self {
        CoreError::Input(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    fn assert_is_error<E: Error + 'static>() {}

    #[test]
    fn core_error_implements_std_error() {
        assert_is_error::<CoreError>();
    }

    #[test]
    fn core_error_display_renders() {
        let err = CoreError::Eval("test evaluation failure".to_string());
        let msg = format!("{err}");
        assert_eq!(msg, "evaluation error: test evaluation failure");
    }

    #[test]
    fn core_error_solver_display_renders() {
        let err = CoreError::Solver("did not converge".to_string());
        let msg = format!("{err}");
        assert_eq!(msg, "solver error: did not converge");
    }

    #[test]
    fn input_error_names_dataset_index_and_field() {
        let err: CoreError = InputError::NonFiniteInput {
            dataset: 1,
            index: 3,
            field: "x",
        }
        .into();
        assert_eq!(
            err.to_string(),
            "input error: dataset 1: x[3] is not finite"
        );
        let err = CoreError::from(InputError::NonPositiveSigma {
            dataset: 0,
            index: 7,
        });
        assert_eq!(
            err.to_string(),
            "input error: dataset 0: sigma[7] is not positive"
        );
    }

    #[test]
    fn spec_error_displays_its_message_unchanged() {
        let err = CoreError::Spec {
            kind: SpecErrorKind::MissingParameter,
            node: Some("g1".into()),
            param: Some("sigma".into()),
            message: "evaluation error: node 'g1' is missing required parameter 'sigma'".into(),
        };
        assert_eq!(
            err.to_string(),
            "evaluation error: node 'g1' is missing required parameter 'sigma'"
        );
        assert_eq!(err.kind(), "missing_parameter");
        let err = CoreError::spec(SpecErrorKind::ShapeMismatch, "n_dims must be >= 1");
        assert_eq!(err.to_string(), "n_dims must be >= 1");
        assert_eq!(err.kind(), "shape_mismatch");
    }

    #[test]
    fn every_kind_is_snake_case_and_distinct() {
        let kinds = [
            SpecErrorKind::MissingParameter,
            SpecErrorKind::DuplicateNodeId,
            SpecErrorKind::UnknownModelType,
            SpecErrorKind::Cycle,
            SpecErrorKind::DuplicateExprTarget,
            SpecErrorKind::DatasetIndexOutOfRange,
            SpecErrorKind::DimensionalityMismatch,
            SpecErrorKind::UnrecognisedSolver,
            SpecErrorKind::InvalidOption,
            SpecErrorKind::UnsupportedBySolver,
            SpecErrorKind::ShapeMismatch,
            SpecErrorKind::NonContiguousArray,
            SpecErrorKind::InvalidBounds,
            SpecErrorKind::InvalidIdentifier,
            SpecErrorKind::UnsupportedSchemaVersion,
            SpecErrorKind::TieEvaluationFailed,
            SpecErrorKind::UnknownParameter,
            SpecErrorKind::UnknownTieTarget,
            SpecErrorKind::UnknownTieReference,
            SpecErrorKind::InvalidExpression,
            SpecErrorKind::InvalidScale,
            SpecErrorKind::NonFiniteValue,
            SpecErrorKind::InvalidTable,
            SpecErrorKind::InvalidOperator,
            SpecErrorKind::KineticNotDiagonalisable,
            SpecErrorKind::ChunkedUnsupportedScoped,
            SpecErrorKind::ChunkedUnsupportedSvd,
            SpecErrorKind::BlockArrowUnsupported,
            SpecErrorKind::NoCovariance,
            SpecErrorKind::EmptyGraph,
        ];
        let mut names: Vec<&str> = kinds.iter().map(|k| k.as_str()).collect();
        let input = [
            InputError::NonFiniteInput {
                dataset: 0,
                index: 0,
                field: "x",
            },
            InputError::SigmaLengthMismatch {
                dataset: 0,
                expected: 1,
                got: 2,
            },
            InputError::MaskLengthMismatch {
                dataset: 0,
                expected: 1,
                got: 2,
            },
            InputError::NonPositiveSigma {
                dataset: 0,
                index: 0,
            },
            InputError::EmptyDataset { dataset: 0 },
            InputError::NoUsedPoints { dataset: 0 },
            InputError::NonFiniteMaskUnsupported { dataset: 0 },
            InputError::MaskNotApplied { dataset: 0 },
            InputError::TooFewSparePoints {
                dataset: 0,
                spare: "1.99".into(),
            },
            InputError::ExactFit { dataset: 0 },
            InputError::NonUniformGrid {
                dataset: 0,
                index: 1,
            },
            InputError::NoiseAndSigmaExclusive { dataset: 0 },
            InputError::NoiseLengthMismatch {
                dataset: 0,
                diagonal: None,
                expected: 1,
                got: 2,
            },
            InputError::NoiseMissing { dataset: 0 },
            InputError::NotPositiveDefinite {
                dataset: 0,
                index: 1,
            },
            InputError::IllConditioned {
                dataset: 0,
                kappa: "1.0e13".into(),
            },
        ];
        names.extend(input.iter().map(InputError::kind));
        for error in &input {
            let moved = CoreError::from(error.clone()).in_dataset(12);
            assert_eq!(moved.kind(), error.kind());
            let expected = error.to_string().replacen("dataset 0:", "dataset 12:", 1);
            assert_eq!(moved.to_string(), format!("input error: {expected}"));
            assert!(expected.starts_with("dataset 12: "), "{expected}");
        }
        names.extend(["parse", "eval", "solver", "out_of_table"]);
        for n in &names {
            assert!(n.chars().all(|c| c.is_ascii_lowercase() || c == '_'), "{n}");
        }
        let n = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), n, "duplicate kind name");
        assert_eq!(CoreError::Eval(String::new()).kind(), "eval");
        assert_eq!(CoreError::Solver(String::new()).kind(), "solver");
        assert_eq!(
            CoreError::from(input[3].clone()).kind(),
            "non_positive_sigma"
        );
    }

    #[test]
    fn core_error_parse_has_source() {
        let json_err = serde_json::from_str::<serde_json::Value>("not json").unwrap_err();
        let err = CoreError::Parse(json_err);
        assert!(err.source().is_some());
    }
}
