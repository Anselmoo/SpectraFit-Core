use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;

use crate::object_only::object_only;

// ---------------------------------------------------------------------------
// Helper: deserialise null → NEG_INFINITY (for min bound)
// ---------------------------------------------------------------------------
fn deser_min<'de, D>(d: D) -> Result<f64, D::Error>
where
    D: Deserializer<'de>,
{
    let opt: Option<f64> = Option::deserialize(d)?;
    Ok(opt.unwrap_or(f64::NEG_INFINITY))
}

// ---------------------------------------------------------------------------
// Helper: deserialise null → INFINITY (for max bound)
// ---------------------------------------------------------------------------
fn deser_max<'de, D>(d: D) -> Result<f64, D::Error>
where
    D: Deserializer<'de>,
{
    let opt: Option<f64> = Option::deserialize(d)?;
    Ok(opt.unwrap_or(f64::INFINITY))
}

// ---------------------------------------------------------------------------
// Helper: deserialise null → NaN (a fit statistic that is not finite)
// ---------------------------------------------------------------------------
fn deser_stat<'de, D>(d: D) -> Result<f64, D::Error>
where
    D: Deserializer<'de>,
{
    let opt: Option<f64> = Option::deserialize(d)?;
    Ok(opt.unwrap_or(f64::NAN))
}

/// The value of a statistic a stored result does not carry.
fn missing_stat() -> f64 {
    f64::NAN
}

fn null_to_nan(values: Vec<Option<f64>>) -> Vec<f64> {
    values.into_iter().map(|v| v.unwrap_or(f64::NAN)).collect()
}

/// An array whose `null` entries (not finite) read back as `NaN`.
fn deser_values<'de, D>(d: D) -> Result<Vec<f64>, D::Error>
where
    D: Deserializer<'de>,
{
    Vec::deserialize(d).map(null_to_nan)
}

/// The arrays of [`deser_values`], by name.
fn deser_named_values<'de, D>(d: D) -> Result<BTreeMap<String, Vec<f64>>, D::Error>
where
    D: Deserializer<'de>,
{
    let named: BTreeMap<String, Vec<Option<f64>>> = BTreeMap::deserialize(d)?;
    Ok(named
        .into_iter()
        .map(|(name, values)| (name, null_to_nan(values)))
        .collect())
}

/// A covariance whose `null` entries (not finite) read back as `NaN`.
fn deser_cov<'de, D>(d: D) -> Result<Option<Vec<Vec<f64>>>, D::Error>
where
    D: Deserializer<'de>,
{
    let opt: Option<Vec<Vec<Option<f64>>>> = Option::deserialize(d)?;
    Ok(opt.map(|rows| rows.into_iter().map(null_to_nan).collect()))
}

// ---------------------------------------------------------------------------
// Helper: serialise ±inf → null
// ---------------------------------------------------------------------------
fn ser_bound<S>(value: &f64, s: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    if value.is_infinite() {
        s.serialize_none()
    } else {
        s.serialize_some(value)
    }
}

// ---------------------------------------------------------------------------
// ParameterSpec — mirrors Python Parameter schema
// ---------------------------------------------------------------------------

/// A single model parameter with its initial value, bounds, and vary flag.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct ParameterSpec {
    /// Initial (or fixed) parameter value.
    pub value: f64,
    #[serde(deserialize_with = "deser_min", serialize_with = "ser_bound")]
    /// Lower bound; `null` in JSON deserialises to `NEG_INFINITY`.
    pub min: f64,
    #[serde(deserialize_with = "deser_max", serialize_with = "ser_bound")]
    /// Upper bound; `null` in JSON deserialises to `INFINITY`.
    ///
    /// The solvers keep a free parameter within `min` and `max`. For a tied one the two are a check of the
    /// final value: a fit that would succeed with a value outside is refused.
    pub max: f64,
    /// Whether this parameter is optimised (`true`) or held fixed (`false`).
    pub vary: bool,
    #[serde(default)]
    /// Optional symbolic expression tying this parameter to others;
    /// re-evaluated on every solver iteration (dependency-ordered), so the
    /// model always sees the current tied value.
    pub expr: Option<String>,
    #[serde(default)]
    /// Positive scale factor for the solver's working variable: the
    /// optimiser iterates on `value / scale` so parameters of very different
    /// magnitude are conditioned alike. Does not change the reported
    /// physical value.
    pub scale: Option<f64>,
}

// ---------------------------------------------------------------------------
// ModelTypeStr — string enum matching Python ModelType values
// ---------------------------------------------------------------------------

/// Stable string enum for model kernel selection.
///
/// The `snake_case` serde representation is the wire format used in JSON
/// `FitGraphSpec` payloads and Python bindings.
/// Declarative single-source manifest for every model kernel's **type
/// identity**: the enum variant + its canonical `snake_case` wire string. From
/// this ONE table the macro generates the [`ModelTypeStr`] enum (with the serde
/// rename pinned per variant), [`ModelTypeStr::as_str`], the derived
/// [`ModelTypeStr::VARIANT_COUNT`], and the [`ModelTypeStr::ALL`] enumeration.
///
/// Adding / renaming / removing a model's identity is therefore a single edit
/// here, not the previously hand-duplicated set of an enum variant + an `as_str`
/// arm + a hand-typed `VARIANT_COUNT` + several all-variants lists in downstream
/// crates. Those lists could (and did) silently drift — the `spectrafit-varpro`
/// `all_variants` guard once went 4 variants stale — precisely because each was
/// a separate hand-list. Now they iterate [`ModelTypeStr::ALL`] instead.
///
/// **Scope (deliberate):** the manifest carries ONLY type identity. The formula, the
/// derivative rule and the linear columns of a type belong to its kernel in `spectrafit-models`.
macro_rules! model_manifest {
    (
        $(
            $(#[$attr:meta])*
            $variant:ident => $wire:literal
        ),+ $(,)?
    ) => {
        /// Stable string enum for model kernel selection.
        ///
        /// The `snake_case` serde representation is the wire format used in JSON
        /// `FitGraphSpec` payloads and Python bindings. Each variant's wire
        /// string is pinned explicitly (generated from the manifest), so the
        /// serde rename and [`ModelTypeStr::as_str`] are byte-identical by
        /// construction and cannot drift.
        #[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
        pub enum ModelTypeStr {
            $(
                $(#[$attr])*
                #[serde(rename = $wire)]
                $variant,
            )+
        }

        impl ModelTypeStr {
            /// Every variant, in declaration order — the single enumeration
            /// source. Downstream all-variants lists (the parity guard, the
            /// varpro classifier list) iterate THIS rather than re-listing the
            /// variants, so they cannot silently drift from the enum.
            pub const ALL: &'static [ModelTypeStr] = &[ $( ModelTypeStr::$variant ),+ ];

            /// Total number of variants — derived from [`ALL`](Self::ALL),
            /// never hand-typed.
            pub const VARIANT_COUNT: usize = ModelTypeStr::ALL.len();

            /// Canonical wire-format string for this model type.
            ///
            /// One canonical table for the whole workspace — previously
            /// duplicated (byte-identical) in `spectrafit-graph::compiler` and
            /// `spectrafit-varpro::lib`. Generated from the manifest, so it is
            /// byte-identical to the serde `rename` on each variant (pinned by
            /// `model_type_as_str_matches_serde_wire_for_every_variant`).
            #[must_use]
            pub fn as_str(&self) -> &'static str {
                match self {
                    $( ModelTypeStr::$variant => $wire, )+
                }
            }

            /// The model type with the wire string `wire`, `None` for an unknown one.
            #[must_use]
            pub fn from_wire(wire: &str) -> Option<Self> {
                match wire {
                    $( $wire => Some(ModelTypeStr::$variant), )+
                    _ => None,
                }
            }
        }
    };
}

model_manifest! {
    /// Gaussian peak: `A · exp(−(x−c)² / (2σ²))`.
    Gaussian => "gaussian",
    /// Axis-aligned 2-D Gaussian peak (n_dims == 2):
    /// `A · exp(−(x−cₓ)²/(2σₓ²) − (y−c_y)²/(2σ_y²))`.
    Gaussian2D => "gaussian2d",
    /// Axis-aligned N-D Gaussian peak (parametric dimensionality). `D` is
    /// inferred from the node's indexed `center_<i>` parameters (there is no
    /// `n_dims` field); params are indexed `center_0..center_{D-1}` /
    /// `sigma_0..sigma_{D-1}`.
    GaussianNd => "gaussian_nd",
    /// Lorentzian (Cauchy) peak: `A · γ² / ((x−c)² + γ²)`.
    Lorentzian => "lorentzian",
    /// Voigt profile: convolution of Gaussian and Lorentzian.
    Voigt => "voigt",
    /// Constant offset: `c`.
    Constant => "constant",
    /// Linear baseline: `m·x + b`.
    Linear => "linear",
    /// Quadratic bowl: `A·(x−c)² + b`.
    Quadratic => "quadratic",
    /// Quadratic background in coefficient form about a fixed `x0`:
    /// `c0 + c1·(x − x0) + c2·(x − x0)²`. `x0` may not vary.
    Polynomial2 => "polynomial2",
    /// Chebyshev series `Σ cₖ·Tₖ(u)`, `u` in −1 to 1 between the fixed `x_min` and `x_max`. It has as many
    /// terms as the node has parameters `c<k>`.
    Chebyshev => "chebyshev",
    /// Cubic spline `Σ cᵢ·Bᵢ(x)` with the fixed knots `t0 < t1 < …`: as many as the node has
    /// parameters `t<j>`, and two coefficients more than knots.
    BSpline => "bspline",
    /// Cubic polynomial surface (n_dims == 2) `Σ_{i+j ≤ 3} c_i_j·Tᵢ(u)·Tⱼ(v)` in Chebyshev polynomials, `u` and
    /// `v` in −1 to 1 on the fixed rectangle `x_min`, `x_max`, `y_min`, `y_max`.
    Poly2D => "poly2d",
    /// Arctangent step function.
    ArctanStep => "arctan_step",
    /// Hyperbolic tangent step function.
    TanhStep => "tanh_step",
    /// Complementary error function step.
    ErfcStep => "erfc_step",
    /// Pseudo-Voigt: linear combination `η·L + (1−η)·G`.
    PseudoVoigt => "pseudo_voigt",
    /// Fano resonance lineshape.
    Fano => "fano",
    /// Double-exponential decay: `A1·exp(-λ1·x) + A2·exp(-λ2·x)`.
    DoubleExponential => "double_exponential",
    /// True Voigt profile (Gaussian ⊗ Lorentzian) via the Faddeeva function.
    TrueVoigt => "true_voigt",
    /// Skewed Gaussian: error-function-modulated asymmetric peak.
    SkewedGaussian => "skewed_gaussian",
    /// Exponentially-modified Gaussian (asymmetric tailing peak).
    ExpGaussian => "exp_gaussian",
    /// Doniach–Šunjić asymmetric core-level lineshape (XPS).
    DoniachSunjic => "doniach_sunjic",
    /// Log-normal peak: `A · exp(−(ln(x/c))² / (2σ²))` for `x > 0`, else `0`.
    LogNormal => "log_normal",
    /// Pearson VII peak: `A / [1 + ((x−c)/σ)²·(2^{1/m}−1)]^m`.
    Pearson7 => "pearson7",
    /// Split (asymmetric) Gaussian: different width on each side of the center.
    SplitGaussian => "split_gaussian",
    /// Moffat peak.
    Moffat => "moffat",
    /// Student's-t peak.
    StudentsT => "students_t",
    /// Split Pearson VII (split width + exponent each side).
    SplitPearson7 => "split_pearson7",
    /// Breit-Wigner-Fano resonance.
    BreitWigner => "breit_wigner",
    /// Asymmetric IR band (Gaussian × logistic sigmoid).
    AsymIr => "asym_ir",
    /// Driven damped harmonic-oscillator IR absorption.
    HarmonicIr => "harmonic_ir",
    /// Tauc optical band-gap edge: `A·((x−e_gap)·H(x−e_gap))^p`.
    Tauc => "tauc",
    /// Cauchy refractive-index dispersion: `a + b/x² + c/x⁴`.
    CauchyDispersion => "cauchy_dispersion",
    /// Kohlrausch–Williams–Watts stretched exponential: `A·exp(−(x/τ)^β)`.
    Kww => "kww",
    /// Saturating exponential (BoxBOD): `amplitude · (1 − exp(−rate · x))`.
    SaturatingExponential => "saturating_exponential",
    /// Power-law saturation (Misra1b): `amplitude · (1 − (1 + rate·x/2)^(−2))`.
    PowerSaturation => "power_saturation",
    /// Power-law with offset (Bennett5): `amplitude · (offset + x)^(−1/shape)`.
    PowerLawOffset => "power_law_offset",
    /// Kowalik–Osborne rational function (MGH09):
    /// `amplitude · (x² + num_lin·x) / (x² + den_lin·x + den_const)`.
    Mgh09Rational => "mgh09_rational",
    /// Rational cubic over cubic with the denominator constant pinned at 1
    /// (Kirby2, Hahn1, Thurber):
    /// `(a0 + a1·x + a2·x² + a3·x³) / (1 + b1·x + b2·x² + b3·x³)`.
    RationalCubic => "rational_cubic",
    /// Generalised logistic / Richards curve (Rat42, Rat43):
    /// `amplitude / (1 + exp(shift − rate·x))^(1/shape)`.
    GeneralisedLogistic => "generalised_logistic",
    /// Exponential over a line (Chwirut1, Chwirut2):
    /// `exp(−rate·x) / (den_const + den_lin·x)`.
    ExpOverLinear => "exp_over_linear",
    /// Line after post-collision interaction, area `A`:
    /// `(A/σ)·S/sinh(πS)·exp(2S·arctan u)/(1 + u²)` with `u = (x−c)/σ`.
    PciApprox => "pci_approx",
    /// Two convolved exponential decays with onset `c`, area `A`:
    /// `A·λ₁λ₂/(λ₂−λ₁)·(exp(−λ₁u) − exp(−λ₂u))` for `u = x−c ≥ 0`, else 0.
    ExpConvExp => "exp_conv_exp",
    /// Exponentially-modified Gaussian with its tail to low `x`.
    ExpGaussianLeft => "exp_gaussian_left",
    /// Exponential decay convolved with a Gaussian instrument response:
    /// `(A/2)·exp(σ²/(2τ²) − (t − t₀)/τ)·erfc((σ/τ − (t − t₀)/σ)/√2)`.
    IrfExp => "irf_exp",
    /// Species that turn into each other by first-order steps, convolved with a Gaussian instrument
    /// response: `Σᵢ Aᵢ·nᵢ(t − t₀)` with `dn/dt = K·n`. The steps follow from the names
    /// `k_<i>_<j>` and `k_<i>` of its rates.
    KineticSpecies => "kinetic_species",
    /// Reactions of any order between several species, from the numerical solution of their rate
    /// equations. Needs a build with the cargo feature `ode`.
    KineticOde => "kinetic_ode",
    /// Integral of `exp_conv_exp`: a step from 0 to `A` with onset `c`.
    ExpConvExpStep => "exp_conv_exp_step",
    /// Integral of `exp_gaussian`: a step from 0 to `A`.
    ExpGaussianStep => "exp_gaussian_step",
    /// Hill curve: `A/(1 + (x_half/x)^n)` for `x > 0`, its limit at 0 for `x ≤ 0`.
    Hill => "hill",
    /// Shifted natural logarithm: `A·ln(x + x_off)`, NaN for `x + x_off ≤ 0`.
    Logarithmic => "logarithmic",
    /// Measured reference curve `R` of the node's table, scaled and moved: `A·R(x − shift)`.
    Reference => "reference",
    /// Sine wave: `A·sin(ω·x + φ)`.
    Sinusoid => "sinusoid",
    /// 2-D Gaussian peak with correlated axes (n_dims == 2), `|ρ| < 1`:
    /// `A·exp(−(a² − 2ρ·a·b + b²)/(2(1−ρ²)))`, `a = (x−cₓ)/σₓ`, `b = (y−c_y)/σ_y`.
    Gaussian2DCorr => "gaussian2d_corr",
}

impl ModelTypeStr {
    /// Whether the parameter `name` is a constant of the model: the caller gives it, and no fit
    /// may change it.
    #[must_use]
    pub fn is_constant(&self, name: &str) -> bool {
        match self {
            // A shift of x0 is a change of c0 and c1.
            ModelTypeStr::Polynomial2 => name == "x0",
            // Another domain is other coefficients for the same curve.
            ModelTypeStr::Chebyshev => matches!(name, "x_min" | "x_max"),
            ModelTypeStr::BSpline => is_numbered(name, "t"),
            ModelTypeStr::Poly2D => matches!(name, "x_min" | "x_max" | "y_min" | "y_max"),
            // The tolerances of the solver of the equations.
            ModelTypeStr::KineticOde => matches!(name, "rtol" | "atol"),
            _ => false,
        }
    }
}

/// Whether `name` is `prefix` followed by a number.
#[must_use]
pub fn is_numbered(name: &str, prefix: &str) -> bool {
    name.strip_prefix(prefix)
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

// ---------------------------------------------------------------------------
// ModelNodeSpec
// ---------------------------------------------------------------------------

/// A single model node in the fit graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct ModelNodeSpec {
    /// Unique node identifier (e.g. `"g1"`, `"peak"`).
    pub id: String,
    /// Kernel type selecting which model function to evaluate.
    pub model_type: ModelTypeStr,
    /// Parameter map: key = parameter name (e.g. `"amplitude"`), in key
    /// order, so iteration and serialisation are deterministic.
    pub parameters: BTreeMap<String, ParameterSpec>,
    /// Dataset (slice) scope for global analysis. `None` (the default, and the
    /// only value that matters for single-dataset fits) means the node is
    /// **global** — it contributes to every dataset/slice. `Some(i)` makes the
    /// node **local** to slice `i`: in a multi-dataset fit it contributes only to
    /// dataset `i`'s (contiguous) points, and its Jacobian columns are zero for
    /// every other slice. This is the primitive behind simultaneous global
    /// analysis (shared global shapes + per-slice local amplitudes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_index: Option<usize>,
    /// Parameters of this node that are shared parameters of the graph: parameter name to its
    /// name in [`FitGraphSpec::parameters`]. Such a parameter is not in
    /// [`parameters`](Self::parameters) too. Left out of the JSON when empty.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub shared: BTreeMap<String, String>,
    /// The measured curve of a `reference` node, which needs one; no other node takes one. A graph
    /// that has a table is written with the `schema_version` `"0.2"`; the field is left out
    /// when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub table: Option<TableSpec>,
}

impl ModelNodeSpec {
    /// Whether there are values of its parameters at which the model has none
    /// ([`CoreError::is_about_values`](crate::CoreError::is_about_values)): it reads a table that ends, its rates have to
    /// give a sum of decays, or its rate equations have to be solved.
    #[must_use]
    pub fn may_lack_a_value(&self) -> bool {
        self.table.is_some()
            || matches!(
                self.model_type,
                ModelTypeStr::KineticSpecies | ModelTypeStr::KineticOde
            )
    }
}

/// A curve known at points: the reference spectrum of a `reference` node.
///
/// Between the points it is the monotone cubic interpolant of Fritsch and Butland, the one of
/// `scipy.interpolate.PchipInterpolator`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct TableSpec {
    /// The positions, finite and strictly increasing, at least two.
    pub x: Vec<f64>,
    /// The value at each position, finite.
    pub y: Vec<f64>,
    /// Whether the curve goes on outside the positions, as the cubic of the first or last interval. By
    /// default (`false`) a point there is an error, [`CoreError::OutOfTable`](crate::CoreError).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub extrapolate: bool,
}

// ---------------------------------------------------------------------------
// ExprEdge
// ---------------------------------------------------------------------------

/// A directed expression edge that constrains one parameter to a formula.
///
/// `expr_edges` ARE supported: `fit()` compiles them into a cycle-checked tied-
/// parameter plan that is applied each solver iteration (the target parameter is
/// driven by the expression instead of varied freely).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct ExprEdge {
    /// Id of the node whose parameter is constrained.
    pub target_node: String,
    /// Name of the constrained parameter within `target_node`.
    pub target_param: String,
    /// Symbolic expression referencing other node parameters.
    pub expression: String,
}

// ---------------------------------------------------------------------------
// OperatorSpec
// ---------------------------------------------------------------------------

/// What an operator makes of the curves of its inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperatorKind {
    /// The convolution with a kernel of area 1. It takes the place of its inputs in the model.
    Broaden,
    /// The Shirley background of the inputs, `k · ∫ f` over all energies with a smaller loss. It
    /// is added to them. Parameter: `k`.
    Shirley,
    /// The Tougaard background of the inputs with the universal cross section
    /// `b·T / (c + T²)²` of the energy loss `T`. It is added to them. Parameters: `b`, `c`.
    Tougaard,
}

impl OperatorKind {
    /// The name on the wire.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Broaden => "broaden",
            Self::Shirley => "shirley",
            Self::Tougaard => "tougaard",
        }
    }
}

/// The kernel of a [`OperatorKind::Broaden`] operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BroadenKernel {
    /// A Gaussian; `sigma` is its standard deviation.
    Gaussian,
    /// A Lorentzian; `gamma` is its half width at half maximum.
    Lorentzian,
    /// The convolution of both, with `sigma` and `gamma`.
    Voigt,
    /// The values of [`OperatorSpec::table`]; no parameter.
    Tabulated,
}

/// Which way the energy runs along `x`, and so on which side of a line its electrons that lost
/// energy appear.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnergyAxis {
    /// Kinetic energy: the background of a line lies below it.
    Kinetic,
    /// Binding energy: the background of a line lies above it.
    Binding,
}

/// An operator on the summed curve of its inputs: a broadening or an active background.
///
/// Every dataset is treated on its own. The points of a dataset must have one coordinate and equal
/// steps; masked points count for this, so that a mask leaves the operator as it is.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct OperatorSpec {
    /// Unique identifier, also among the nodes: its parameters are called `"id.name"`.
    pub id: String,
    /// What the operator does.
    pub kind: OperatorKind,
    /// The ids of the nodes and operators whose sum it acts on.
    pub inputs: Vec<String>,
    /// The kernel of a `broaden`, which needs one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel: Option<BroadenKernel>,
    /// The values of a `tabulated` kernel at equal steps: an odd number of them with the
    /// centre in the middle, the later ones for a shift to larger `x`. They are divided by their sum.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub table: Option<Vec<f64>>,
    /// The step of [`table`](Self::table) in units of `x`. It must be the step of the data.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub table_step: Option<f64>,
    /// How far a kernel with parameters reaches to each side, in units of `x`. Without it, the
    /// length of the dataset, or 8 `sigma` for a Gaussian whose `sigma` is fixed or has an upper
    /// bound, if that is shorter. It does not change during a fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<f64>,
    /// The direction of the energy, which a background needs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy_axis: Option<EnergyAxis>,
    /// Parameter map, as in [`ModelNodeSpec::parameters`].
    #[serde(default)]
    pub parameters: BTreeMap<String, ParameterSpec>,
    /// The parameters that are shared ones of the graph, as in [`ModelNodeSpec::shared`].
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub shared: BTreeMap<String, String>,
    /// The points of each dataset, set once from the data before anything is evaluated. Not part of
    /// the wire format.
    #[serde(skip)]
    pub grids: Vec<OperatorGrid>,
}

/// The equally spaced points of one dataset, `start + i·step`, and the reach of a kernel on them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OperatorGrid {
    /// The smallest coordinate.
    pub start: f64,
    /// The distance of neighbours, positive.
    pub step: f64,
    /// The number of points, masked ones included.
    pub n_points: usize,
    /// The number of steps the kernel of a `broaden` reaches to each side.
    pub half_width: usize,
    /// Whether every coordinate is a point of the grid to rounding.
    pub aligned: bool,
    /// How many lattices an evaluation may take for coordinates that lie beside the grid by at most
    /// 1/256 of a step; 0 for all others. Set to 0, every point is evaluated for itself.
    pub lattices: usize,
}

// ---------------------------------------------------------------------------
// RelationSpec
// ---------------------------------------------------------------------------

/// What a relation bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelationKind {
    /// `parameter - reference`.
    Gap,
    /// `parameter / reference`.
    Ratio,
}

impl RelationKind {
    /// The name on the wire.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            RelationKind::Gap => "gap",
            RelationKind::Ratio => "ratio",
        }
    }
}

/// Bounds on the difference or on the ratio of two parameters, which hold at every step of a fit.
///
/// `{"kind": "gap", "parameter": "b.center", "reference": "a.center", "min": 0.0, "max": null}` keeps
/// the centre of `b` at or above that of `a`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct RelationSpec {
    /// A difference or a ratio.
    pub kind: RelationKind,
    /// The parameter that is compared, as `"node.param"` or by the name of a shared parameter.
    pub parameter: String,
    /// The parameter it is compared with.
    pub reference: String,
    /// The smallest difference or ratio; `null` for a difference without a lower limit.
    #[serde(deserialize_with = "deser_min", serialize_with = "ser_bound")]
    pub min: f64,
    /// The largest difference or ratio; `null` for none.
    #[serde(deserialize_with = "deser_max", serialize_with = "ser_bound")]
    pub max: f64,
    /// The variable a solver fits in place of one of the two parameters, set by the engine. Not part of
    /// the wire format.
    #[serde(skip)]
    pub hidden: Option<HiddenVariable>,
}

/// The variable a solver fits in place of a parameter that a relation bounds: one more set of
/// parameters, with one entry.
#[derive(Debug, Clone)]
pub struct HiddenVariable {
    /// The id of the set, one that no node and no operator has.
    pub id: String,
    /// The variable, by its name.
    pub parameters: BTreeMap<String, ParameterSpec>,
}

// ---------------------------------------------------------------------------
// FitGraphSpec
// ---------------------------------------------------------------------------

/// A directed acyclic graph specifying the model topology for a fit.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct FitGraphSpec {
    /// Schema version string (e.g. `"0.1"`).
    pub schema_version: String,
    /// Ordered list of model nodes.
    pub nodes: Vec<ModelNodeSpec>,
    #[serde(default)]
    /// Directed expression edges. Compiled into a cycle-checked tied-parameter
    /// plan and evaluated each solver iteration.
    pub expr_edges: Vec<ExprEdge>,
    /// Quantities to calculate from the fitted parameters, by name:
    /// `{"ratio": "a.amplitude / b.amplitude"}`. An expression has the grammar of a
    /// tie, and can refer to another derived quantity by its name. They have no part in
    /// the fit; the result holds them in [`FitResultSpec::derived`]. A graph that has
    /// some is written with the `schema_version` `"0.2"`; the field is left out when
    /// empty.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub derived: BTreeMap<String, String>,
    /// Parameters that several nodes share, by name. A node refers to one in
    /// [`ModelNodeSpec::shared`], and a fit has one value, one column of the Jacobian and one
    /// standard error for it, whatever the number of nodes. Every other parameter stays in its node and
    /// is called `"node.param"`; a name here is an identifier, so it has no dot and cannot
    /// be mistaken for one. A graph that has some is written with the `schema_version`
    /// `"0.2"`; the field is left out when empty.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub parameters: BTreeMap<String, ParameterSpec>,
    /// Operators on the curves of nodes: a convolution, or a background that follows the peaks. A
    /// graph that has some is written with the `schema_version` `"0.2"`; the field is left
    /// out when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub operators: Vec<OperatorSpec>,
    /// Bounds on the difference or the ratio of two parameters, such as an order of two centres. A graph
    /// that has some is written with the `schema_version` `"0.2"`; the field is left out when
    /// empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub relations: Vec<RelationSpec>,
}

impl FitGraphSpec {
    /// The hidden variables of the relations, in their order: none in a graph as a caller states it.
    pub fn hidden_variables(&self) -> impl Iterator<Item = &HiddenVariable> {
        self.relations.iter().filter_map(|r| r.hidden.as_ref())
    }

    /// The id and the parameters of every node, then of every operator and then of every hidden
    /// variable, in their order.
    pub fn parameter_sets(&self) -> impl Iterator<Item = (&str, &BTreeMap<String, ParameterSpec>)> {
        let nodes = self.nodes.iter().map(|n| (n.id.as_str(), &n.parameters));
        let operators = self.operators.iter();
        let hidden = self.hidden_variables();
        nodes
            .chain(operators.map(|o| (o.id.as_str(), &o.parameters)))
            .chain(hidden.map(|h| (h.id.as_str(), &h.parameters)))
    }

    /// The entry of [`parameter_sets`](Self::parameter_sets) at `index`.
    #[must_use]
    pub fn parameter_set(&self, index: usize) -> Option<(&str, &BTreeMap<String, ParameterSpec>)> {
        match self.nodes.get(index) {
            Some(node) => Some((&node.id, &node.parameters)),
            None => {
                let index = index - self.nodes.len();
                if let Some(operator) = self.operators.get(index) {
                    return Some((&operator.id, &operator.parameters));
                }
                let hidden = self.hidden_variables().nth(index - self.operators.len())?;
                Some((&hidden.id, &hidden.parameters))
            }
        }
    }

    /// Whether some parameter of a node or operator has an expression of its own.
    #[must_use]
    pub fn has_parameter_expr(&self) -> bool {
        self.parameter_sets()
            .any(|(_, all)| all.values().any(|p| p.expr.is_some()))
    }

    /// [`parameter_sets`](Self::parameter_sets), to change the parameters.
    pub fn parameter_sets_mut(
        &mut self,
    ) -> impl Iterator<Item = (&str, &mut BTreeMap<String, ParameterSpec>)> {
        let nodes = self.nodes.iter_mut();
        let operators = self.operators.iter_mut();
        let hidden = self.relations.iter_mut().filter_map(|r| r.hidden.as_mut());
        nodes
            .map(|n| (n.id.as_str(), &mut n.parameters))
            .chain(operators.map(|o| (o.id.as_str(), &mut o.parameters)))
            .chain(hidden.map(|h| (h.id.as_str(), &mut h.parameters)))
    }

    /// Whether the graph uses a field that
    /// [`INPUT_SCHEMA_VERSION`](crate::INPUT_SCHEMA_VERSION) does not have.
    #[must_use]
    pub fn is_extended(&self) -> bool {
        !(self.derived.is_empty()
            && self.parameters.is_empty()
            && self.operators.is_empty()
            && self.relations.is_empty())
            || self.nodes.iter().any(|node| node.table.is_some())
    }
}

// ---------------------------------------------------------------------------
// MeasurementSpec
// ---------------------------------------------------------------------------

/// A single measurement dataset for fitting.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct MeasurementSpec {
    #[serde(default)]
    /// Schema version (optional, may be `None`).
    pub schema_version: Option<String>,
    /// Independent coordinates on the wire as an `(N, D)` array: one row per
    /// data point, `D` columns for a `D`-dimensional fit. The Python
    /// `MeasurementData` model promotes a flat length-`N` list to `(N, 1)`
    /// before serialising; this type requires the nested form. The PyO3
    /// boundary (`transpose_x_for_solver` in `spectrafit-core`) transposes
    /// this into the solver's dims×points layout before fitting.
    pub x: Vec<Vec<f64>>,
    /// Observed y-values, one per point.
    pub y: Vec<f64>,
    #[serde(default)]
    /// Per-point standard deviations for weighted fitting.  `None` → uniform
    /// weight of 1.
    pub sigma: Option<Vec<f64>>,
    #[serde(default)]
    /// Optional label for display in multi-dataset fit reports.
    pub label: Option<String>,
    /// Optional per-point mask, one entry per point; `true` leaves the point
    /// out of the fit. A masked fit equals the fit of the data with those
    /// points deleted, for every scalar and every used point; the per-point
    /// arrays of the result keep all `N` points (masked points get the model
    /// value there). Every value must still be finite, masked or not.
    /// `serde(default)`, omitted from the JSON when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask: Option<Vec<bool>>,
    /// Policy for non-finite values: only `error` (the default, also when
    /// `None`) is supported; `mask` is reserved and refused with a typed
    /// error. `serde(default)`, omitted from the JSON when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nonfinite: Option<NonFinitePolicy>,
    /// The covariance of the noise when that of neighbouring points is correlated ([`NoiseSpec`]), in
    /// place of `sigma`; a dataset has one or the other. The fit then minimises `rᵀ Σ⁻¹ r`.
    /// `serde(default)`, omitted from the JSON when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise: Option<NoiseSpec>,
}

/// The noise of a dataset beyond a standard deviation per point. On the wire it is a [`BandedNoiseSpec`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(from = "BandedNoiseSpec", into = "BandedNoiseSpec")]
pub enum NoiseSpec {
    /// A covariance matrix `Σ` with entries only near its diagonal, `Σ[i][j] = 0` for
    /// `|i − j| > bandwidth`, as interpolation onto another grid leaves it.
    Banded {
        /// The largest distance of two correlated points.
        bandwidth: usize,
        /// `diagonals[d][i]` is `Σ[i + d][i]`: the variances first, then the covariances of points one
        /// apart, and so on up to `bandwidth`; `N − d` values each.
        diagonals: Vec<Vec<f64>>,
    },
}

/// [`NoiseSpec`] as it is written in JSON:
/// `{"kind": "banded", "bandwidth": 1, "diagonals": [[…], […]]}`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct BandedNoiseSpec {
    /// Which kind of noise this is.
    pub kind: NoiseSpecKind,
    /// The largest distance of two correlated points.
    pub bandwidth: usize,
    /// The diagonals of the covariance matrix, `bandwidth + 1` of them, as in [`NoiseSpec::Banded`].
    pub diagonals: Vec<Vec<f64>>,
}

/// The kinds of [`NoiseSpec`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum NoiseSpecKind {
    /// [`NoiseSpec::Banded`].
    Banded,
}

impl From<BandedNoiseSpec> for NoiseSpec {
    fn from(wire: BandedNoiseSpec) -> Self {
        match wire.kind {
            NoiseSpecKind::Banded => NoiseSpec::Banded {
                bandwidth: wire.bandwidth,
                diagonals: wire.diagonals,
            },
        }
    }
}

impl From<NoiseSpec> for BandedNoiseSpec {
    fn from(noise: NoiseSpec) -> Self {
        match noise {
            NoiseSpec::Banded {
                bandwidth,
                diagonals,
            } => BandedNoiseSpec {
                kind: NoiseSpecKind::Banded,
                bandwidth,
                diagonals,
            },
        }
    }
}

/// What a fit does with a non-finite `x`, `y` or `sigma` value.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum NonFinitePolicy {
    /// A non-finite value is an input error naming dataset, index and field.
    Error,
    /// Reserved: mask non-finite points automatically. Refused today.
    Mask,
}

object_only!(
    OperatorSpec,
    RelationSpec,
    ParameterSpec,
    ModelNodeSpec,
    TableSpec,
    ExprEdge,
    FitGraphSpec,
    MeasurementSpec,
    BandedNoiseSpec,
    FitOptionsSpec,
);

// ---------------------------------------------------------------------------
// MeasurementInput — accepts single object or JSON array
// ---------------------------------------------------------------------------

/// Either a single `MeasurementSpec` (a JSON object) or a JSON array of them.
///
/// Serialised untagged. Deserialised by a visitor that dispatches on the JSON
/// shape (object or array) instead of trying each variant: an untagged enum
/// would replace the inner error (for example an unknown field) with "did not
/// match any variant" and lose its position.
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum MeasurementInput {
    /// A single measurement.
    Single(MeasurementSpec),
    /// Multiple measurements (multi-dataset fit).
    Multi(Vec<MeasurementSpec>),
}

impl<'de> Deserialize<'de> for MeasurementInput {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ShapeVisitor;

        impl<'de> serde::de::Visitor<'de> for ShapeVisitor {
            type Value = MeasurementInput;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a measurement object or an array of measurement objects")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                map: A,
            ) -> Result<Self::Value, A::Error> {
                <MeasurementSpec as Deserialize>::deserialize(
                    serde::de::value::MapAccessDeserializer::new(map),
                )
                .map(MeasurementInput::Single)
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                seq: A,
            ) -> Result<Self::Value, A::Error> {
                Vec::<MeasurementSpec>::deserialize(serde::de::value::SeqAccessDeserializer::new(
                    seq,
                ))
                .map(MeasurementInput::Multi)
            }
        }

        deserializer.deserialize_any(ShapeVisitor)
    }
}

impl MeasurementInput {
    /// Consume self and return a `Vec<MeasurementSpec>`, wrapping a single
    /// measurement in a one-element vec if necessary.
    #[must_use]
    pub fn into_vec(self) -> Vec<MeasurementSpec> {
        match self {
            MeasurementInput::Single(s) => vec![s],
            MeasurementInput::Multi(v) => v,
        }
    }
}

// ---------------------------------------------------------------------------
// JacobianMode
// ---------------------------------------------------------------------------

/// Which Jacobian the LM-family solvers use (`FitOptionsSpec.jacobian`).
///
/// `Analytic` (the default) uses each kernel's own Jacobian through the graph
/// executor. `FiniteDifference` replaces it, for every kernel, with the
/// graph-level forward difference of the weighted residual vector (one full
/// residual evaluation per free parameter);
/// the forward-difference formula is Nocedal & Wright, *Numerical
/// Optimization*, 2nd ed., §8.1, eq. (8.1). It exists to measure how much of
/// the solver's speed comes from the analytic Jacobians.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum JacobianMode {
    /// Per-kernel Jacobians (the default).
    #[default]
    Analytic,
    /// Graph-level forward-difference Jacobian for every kernel.
    FiniteDifference,
}

/// How much of the Jacobian a fit holds at a time ([`FitOptionsSpec::jacobian_mode`]).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum JacobianStorage {
    /// All of it, one row for each point and one column for each free parameter.
    #[default]
    Dense,
    /// The rows of 4096 points. The normal equations and a triangular factor of the size of the parameters are
    /// put together from them, so the memory grows with the points and not with points times parameters.
    Chunked,
    /// The rows as in `Chunked`, and only the columns of the parameters that act on them, for a joint fit in which
    /// each free parameter belongs to one dataset or to all. The step eliminates the parameters of one dataset after the
    /// other.
    BlockArrow,
}

impl JacobianStorage {
    /// Whether this is the default.
    #[must_use]
    pub fn is_dense(&self) -> bool {
        *self == Self::Dense
    }

    /// The name on the wire.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::Chunked => "chunked",
            Self::BlockArrow => "block_arrow",
        }
    }
}

// ---------------------------------------------------------------------------
// FitOptionsSpec
// ---------------------------------------------------------------------------

/// Solver configuration for a fit call.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct FitOptionsSpec {
    #[serde(default)]
    /// Schema version (optional).
    pub schema_version: Option<String>,
    /// Solver name, one of: `"lm"` (default), `"lm-legacy"`, `"trf"`,
    /// `"geodesic"`, `"dogleg"`, `"newton-cg"`,
    /// `"irls"`/`"irls:huber"`/`"irls:bisquare"`/`"irls:cauchy"`, `"global"`,
    /// `"varpro"`, or `"auto"`.
    pub solver: String,
    /// Solver patience. The function-evaluation budget is
    /// `max_iterations × (n_free + 1)`; the LM family stops with
    /// `max_iterations` termination when it is exhausted. `"irls"` gives this
    /// budget to each of its reweighting passes (up to 100, and one that may
    /// confirm the last), and the Poisson objective to each of its passes (up to 200). A fit that estimates a noise scale per dataset gives each
    /// of its passes at most this budget, and all of them together 20 times the one of
    /// `max(max_iterations, 200)`, where evaluations of the Jacobian count too. `varpro` without
    /// bounds has a fixed limit of its own per pass, whatever `max_iterations` says, and all
    /// passes together get 20 times that.
    pub max_iterations: u64,
    /// Convergence tolerance of the deterministic solvers, used for all three
    /// stopping tests of the Levenberg–Marquardt and trust-region drivers:
    /// `ftol` (relative cost decrease), `xtol` (relative step) and `gtol` (the
    /// scale-free MINPACK cosine between the residual vector and each Jacobian
    /// column). Default [`FitOptionsSpec::DEFAULT_TOLERANCE`] (`1e-12`); a
    /// value `<= 0` selects that default as well. `"lm-legacy"` maps it to
    /// MINPACK `lmder1` (`ftol = xtol = tolerance`, `gtol = 0`).
    ///
    /// The differential-evolution stall test of `"global"` reads the default
    /// as its former default threshold `1e-8` (the wire carries no "unset"
    /// state, so an explicit `1e-12` reads the same); any other positive
    /// value passes through, and a value `<= 0` keeps its own `1e-7`.
    pub tolerance: f64,
    /// Initial trust-region radius `Δ` for the Dogleg / Newton-CG solvers.
    /// `None` (or omitted) keeps the library default (0.0 → problem-derived).
    /// `serde(default)` so payloads predating this field still deserialize.
    #[serde(default)]
    pub delta0: Option<f64>,
    /// Hard upper bound on the trust-region radius `Δ` for Dogleg / Newton-CG.
    /// `None` keeps the library default (1e3).
    #[serde(default)]
    pub max_delta: Option<f64>,
    /// Step-acceptance threshold for Dogleg / Newton-CG (accept when `ρ > eta`).
    /// `None` keeps the library default (1e-4). A probability-like ratio, so
    /// it is bounded to `[0, 0.25)`: the trust-region driver
    /// (`spectrafit-trust-region::TrustRegionConfig::eta`) only shrinks `Δ`
    /// when `ρ < 0.25`, so an `eta >= 0.25` would open a band in which a step
    /// is rejected without shrinking the radius, and the solver could spin
    /// to `max_nfev` instead of failing cleanly. `spectrafit-solver::dispatch`
    /// rejects `eta >= 0.25` (or non-finite / negative `eta`) with
    /// `SolverError::InvalidEta` before it reaches the driver — the driver's
    /// own `debug_assert!(eta < 0.25)` compiles out of release builds, so it
    /// is not itself the enforcement.
    #[serde(default)]
    pub eta: Option<f64>,
    /// Jacobian source for the LM-family solvers (`"analytic"` default,
    /// `"finite_difference"` to force the graph-level forward difference for
    /// every kernel). `serde(default)` so payloads predating this field still
    /// deserialize as analytic. VarPro cannot honour the forced mode and
    /// rejects it; `solver="auto"` then does not route to VarPro.
    #[serde(default)]
    pub jacobian: JacobianMode,
    /// Seed of the random-number generator of the stochastic solvers
    /// (`"global"`). `None` draws a seed from operating-system entropy; the
    /// result records it with `rng.seed_drawn = true`, and the same request
    /// with that seed replays the fit. Ignored by the deterministic solvers.
    /// `serde(default)` so payloads predating this field still deserialize;
    /// omitted from the JSON when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Whether datasets without `sigma` share one noise level (`"common"`, the
    /// default) or have one each (`"per_dataset"`), for a request in which no dataset
    /// carries `sigma`. Beside datasets with `sigma` every other one always has its
    /// own. No effect on a single dataset or with
    /// `sigma` on every dataset. `serde(default)`.
    #[serde(default)]
    pub noise_scale: NoiseScaleMode,
    /// Limits of the whole call, in place of the patience of `max_iterations` (see
    /// [`BudgetSpec`]). `serde(default)`; omitted from the JSON when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<BudgetSpec>,
    /// Weight `λ` of the penalty `λ·Σ c²` that `"varpro"` adds to the χ² it minimises, over every free
    /// parameter `c` it solves for linearly. Finite and above 0. `"auto"` takes `"varpro"` with it, and every
    /// other solver refuses it. The result says so in [`FitResultSpec::regularisation`]. `None`, the
    /// default, adds nothing and is left out of the JSON.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ridge: Option<f64>,
    /// Whether the result carries the leverage of every point ([`FitResultSpec::leverage`]). Refused together
    /// with a ridge. Left out of the JSON when `false`, the default.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub return_leverage: bool,
    /// Whether the result carries the weighted Jacobian ([`FitResultSpec::jacobian`]). One above
    /// `MAX_JACOBIAN_PAYLOAD_BYTES` of `spectrafit-solver` is refused before the fit
    /// ([`CoreError::PayloadTooLarge`](crate::CoreError::PayloadTooLarge)). Left out of the JSON when
    /// `false`, the default.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub return_jacobian: bool,
    /// How much of the Jacobian the fit holds at a time ([`JacobianStorage`]). `"lm"`, `"trf"` and `"auto"` take a value
    /// other than the default, for a graph and options that need no more than that; everything else is
    /// refused. Left out of the JSON when it is dense, the default.
    #[serde(default, skip_serializing_if = "JacobianStorage::is_dense")]
    pub jacobian_mode: JacobianStorage,
    /// What the fit minimises ([`ObjectiveKind`]). Left out of the JSON when it is least squares, the
    /// default.
    #[serde(default, skip_serializing_if = "ObjectiveKind::is_least_squares")]
    pub objective: ObjectiveKind,
    /// When a better trial of the search of `"global"` replaces its candidate ([`DeUpdate`]). Every other
    /// solver refuses a value other than the default, which is left out of the JSON.
    #[serde(default, skip_serializing_if = "DeUpdate::is_immediate")]
    pub de_update: DeUpdate,
    /// The first population of the search of `"global"` in place of a drawn one (the start values of the graph are
    /// refined besides, as one more candidate): a row for each candidate with
    /// a value for each free parameter, in the order of [`FitResultSpec::covariance_param_order`]. The rows
    /// are used as they are, so each lies within the bounds of the parameters, and there are at least
    /// 4. Refused for a graph with relations and by every other solver. `None`, the default, is left out of the
    /// JSON.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub de_init: Option<Vec<Vec<f64>>>,
    /// The most distinct minima of `"global"` the result lists ([`FitResultSpec::minima`]), at least 1. Up to
    /// 12 the fit is the same as without it; above that so many candidates are refined. Every other
    /// solver refuses it. `None`, the default, lists none and is left out of the JSON.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub de_refine_top_k: Option<u64>,
}

/// When a better trial of the differential evolution of `"global"` replaces its candidate
/// ([`FitOptionsSpec::de_update`]).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DeUpdate {
    /// At once, so later trials of the same generation are made from it. One candidate is evaluated
    /// after the other.
    #[default]
    Immediate,
    /// After the generation: all its trials are made from the population before it, evaluated in parallel
    /// and compared once. The result is the same with any number of threads.
    Generational,
}

impl DeUpdate {
    /// Whether this is the default.
    #[must_use]
    pub fn is_immediate(&self) -> bool {
        *self == Self::Immediate
    }
}

/// One accepted step of a Levenberg-Marquardt solve ([`FitResultSpec::iterations`]).
///
/// The step goes from the point of the entry with the same index in the histories to the next. Its
/// norm and the gradient are in the variables of the solver, the free parameters divided by their
/// `scale`. A value beyond the range of `f64` is written as `null` and reads back as NaN.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct IterationRecord {
    /// The cost `½‖r‖²` at the point the step starts from.
    #[serde(deserialize_with = "deser_stat")]
    pub cost: f64,
    /// The gradient norm `‖Jᵀr‖_∞` there.
    #[serde(deserialize_with = "deser_stat")]
    pub gradient_norm: f64,
    /// The Euclidean norm of the step as it was taken, after bounds.
    #[serde(deserialize_with = "deser_stat")]
    pub step_norm: f64,
    /// The damping `λ` the step was solved with.
    #[serde(deserialize_with = "deser_stat")]
    pub lambda: f64,
    /// The gain ratio: the decrease of the cost over the one the linear model predicts.
    #[serde(deserialize_with = "deser_stat")]
    pub rho: f64,
    /// How often `λ` was raised before, each time for a trial that failed.
    pub rejected_trials: u64,
}

/// One of the minima a global search found ([`FitResultSpec::minima`]).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SearchMinimumSpec {
    /// The value of each free parameter, by its key in [`FitResultSpec::parameters`].
    pub parameters: BTreeMap<String, f64>,
    /// χ² there, as [`FitResultSpec::chi2`].
    #[serde(deserialize_with = "deser_stat")]
    pub chi2: f64,
}

/// The search behind a result of `"global"` ([`FitResultSpec::global_algorithm`]).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum GlobalAlgorithm {
    /// Differential evolution, a random base, one difference and binomial crossover, with
    /// [`DeUpdate::Immediate`].
    #[serde(rename = "de/rand/1/bin")]
    DeRand1Bin,
    /// The same with [`DeUpdate::Generational`].
    #[serde(rename = "de/rand/1/bin;generational")]
    DeRand1BinGenerational,
}

impl From<DeUpdate> for GlobalAlgorithm {
    fn from(update: DeUpdate) -> Self {
        match update {
            DeUpdate::Immediate => Self::DeRand1Bin,
            DeUpdate::Generational => Self::DeRand1BinGenerational,
        }
    }
}

/// What a fit minimises ([`FitOptionsSpec::objective`]).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ObjectiveKind {
    /// The sum of the squared residuals, over the noise levels where there are any.
    #[default]
    LeastSquares,
    /// The deviance of counts that follow a Poisson distribution around the curve
    /// ([`poisson_deviance`]). Every `y` is a count, and no dataset carries `sigma`. For the solvers `lm`,
    /// `lm-legacy`, `trf`, `geodesic`, `dogleg`, `newton-cg` and `auto`.
    Poisson,
}

impl ObjectiveKind {
    /// Whether this is the default.
    #[must_use]
    pub fn is_least_squares(&self) -> bool {
        *self == Self::LeastSquares
    }
}

/// What one fit may spend, over all its passes ([`FitOptionsSpec::budget`]).
///
/// A fit that reaches a limit before it converged ends with the termination
/// `budget_exhausted` at the best point it has. Every solver keeps to both limits: `irls`,
/// the passes of the Poisson objective, the passes over estimated noise scales and the restart of an under-resolved peak share
/// one budget, and `global` divides it between its search and its refinements.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct BudgetSpec {
    /// Most accepted steps, the count of [`FitResultSpec::n_iter`]. `lm-legacy` counts
    /// evaluations there, so for it this limits evaluations. For `global` it limits the
    /// generations of the search and the steps of each refinement. At least 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iter: Option<u64>,
    /// Most evaluations of the model over the data, the count of
    /// [`FitResultSpec::n_func_evals`], the start included. Evaluations a
    /// finite-difference Jacobian makes are not counted there or here. At least 1.
    /// `None` keeps the limit `max_iterations × (n_free + 1)`, with `max_iter`
    /// for `max_iterations` when it is larger.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_nfev: Option<u64>,
}

/// The penalty of a fit ([`FitResultSpec::regularisation`]).
///
/// A penalised estimate is biased towards zero by an amount that the data do not tell, so such a result has
/// neither standard errors nor a covariance. Its χ² and the statistics from it leave the
/// penalty out, and `dof` counts every free parameter in full.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct RegularisationSpec {
    /// The weight of [`FitOptionsSpec::ridge`].
    pub ridge: f64,
}

impl BudgetSpec {
    /// What is left after `evaluations` and `steps`; `None` when a limit is reached.
    #[must_use]
    pub fn after(&self, evaluations: u64, steps: u64) -> Option<Self> {
        let left = |limit: Option<u64>, used: u64| match limit {
            Some(n) if n <= used => Err(()),
            Some(n) => Ok(Some(n - used)),
            None => Ok(None),
        };
        Some(Self {
            max_iter: left(self.max_iter, steps).ok()?,
            max_nfev: left(self.max_nfev, evaluations).ok()?,
        })
    }
}

/// Which datasets without `sigma` share a noise level
/// ([`FitOptionsSpec::noise_scale`]).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum NoiseScaleMode {
    /// All of them share one, estimated from the residuals of all points.
    #[default]
    Common,
    /// Each has its own, estimated from its residuals, and the fit weights each
    /// dataset by it.
    PerDataset,
}

impl FitOptionsSpec {
    /// Default convergence tolerance of the deterministic solvers, also used
    /// when [`tolerance`](Self::tolerance) is not positive.
    ///
    /// `1e-12` rather than the earlier `1e-8`: with the scale-free `gtol` test
    /// every NIST StRD nonlinear problem of the audit set but Lanczos1 (whose
    /// certified RSS lies below double precision) reaches parameter and RSS
    /// LRE 6 and standard-error LRE 4 on the `lm`, `trf` and `auto` solvers at
    /// default settings, at a median fit time within 1.25 times the earlier
    /// default.
    pub const DEFAULT_TOLERANCE: f64 = 1e-12;

    /// Most evaluations of the model one run over `n_free` parameters may make:
    /// `max_nfev` of the [`budget`](Self::budget), else
    /// `max(max_iterations, max_iter) × (n_free + 1)`.
    #[must_use]
    pub fn max_evaluations(&self, n_free: usize) -> usize {
        let size = |n: u64| usize::try_from(n).unwrap_or(usize::MAX);
        let budget = self.budget.unwrap_or_default();
        match budget.max_nfev {
            Some(n) => size(n),
            None => size(self.max_iterations.max(budget.max_iter.unwrap_or(0)).max(1))
                .saturating_mul(n_free + 1),
        }
    }

    /// Most accepted steps of one run: `max_iter` of the [`budget`](Self::budget).
    #[must_use]
    pub fn max_steps(&self) -> usize {
        let limit = self.budget.and_then(|b| b.max_iter);
        limit.map_or(usize::MAX, |n| usize::try_from(n).unwrap_or(usize::MAX))
    }

    /// The tolerance the deterministic solvers use: [`tolerance`](Self::tolerance)
    /// when it is positive, else [`DEFAULT_TOLERANCE`](Self::DEFAULT_TOLERANCE).
    pub fn effective_tolerance(&self) -> f64 {
        if self.tolerance > 0.0 {
            self.tolerance
        } else {
            Self::DEFAULT_TOLERANCE
        }
    }
}

impl Default for FitOptionsSpec {
    /// Matches the Python `FitOptions()` defaults — `solver="lm"`,
    /// `max_iterations=200`, `tolerance=1e-12`, `jacobian="analytic"`, and
    /// `None` for every optional knob.
    /// Future struct literals should use `..Default::default()` so a new field
    /// doesn't ripple through every test fixture and call site.
    fn default() -> Self {
        Self {
            schema_version: None,
            solver: "lm".to_string(),
            max_iterations: 200,
            tolerance: Self::DEFAULT_TOLERANCE,
            delta0: None,
            max_delta: None,
            eta: None,
            jacobian: JacobianMode::Analytic,
            seed: None,
            noise_scale: NoiseScaleMode::Common,
            budget: None,
            ridge: None,
            return_leverage: false,
            return_jacobian: false,
            jacobian_mode: JacobianStorage::Dense,
            objective: ObjectiveKind::LeastSquares,
            de_update: DeUpdate::Immediate,
            de_init: None,
            de_refine_top_k: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Output types
// ---------------------------------------------------------------------------

/// Stable, serialisable reason why the LM solver stopped.
///
/// Replaces `format!("{:?}", report.termination)` so downstream code can
/// match on exact string keys without parsing opaque debug output.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TerminationReason {
    /// Residuals reached machine precision — cost is effectively zero.
    ResidualsZero,
    /// Gradient became orthogonal to residuals — a local minimum was reached.
    Orthogonal,
    /// Converged within the specified function or parameter tolerance.
    Converged,
    /// Maximum number of iterations reached without meeting convergence criteria.
    MaxIterations,
    /// No improvement possible — Jacobian is singular or near-singular.
    NoImprovementPossible,
    /// Problem has no free parameters.
    NoParameters,
    /// Problem produced no residuals.
    NoResiduals,
    /// Jacobian or residual dimension mismatch.
    WrongDimensions,
    /// Numerical instability (NaN/Inf in residuals or Jacobian).
    NumericalError,
    /// Solver was cancelled from within the problem implementation.
    UserCancelled,
}

impl TerminationReason {
    /// Stable snake_case key for use as the `FitResultSpec.message` field.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            TerminationReason::ResidualsZero => "residuals_zero",
            TerminationReason::Orthogonal => "orthogonal",
            TerminationReason::Converged => "converged",
            TerminationReason::MaxIterations => "max_iterations",
            TerminationReason::NoImprovementPossible => "no_improvement_possible",
            TerminationReason::NoParameters => "no_parameters",
            TerminationReason::NoResiduals => "no_residuals",
            TerminationReason::WrongDimensions => "wrong_dimensions",
            TerminationReason::NumericalError => "numerical_error",
            TerminationReason::UserCancelled => "user_cancelled",
        }
    }

    /// Whether this reason indicates a successful solve.
    #[must_use]
    pub fn was_successful(&self) -> bool {
        matches!(
            self,
            TerminationReason::ResidualsZero
                | TerminationReason::Orthogonal
                | TerminationReason::Converged
        )
    }
}

/// What the reported χ², reduced χ², AIC and BIC assume about the noise, one
/// of a closed set of seven keys. It depends on the `sigma` and `noise` of the request and on
/// [`FitOptionsSpec::noise_scale`] and [`FitOptionsSpec::objective`], and not on the solver; the
/// robust weights of `irls` are not a σ.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum NoiseModelKind {
    /// Every dataset carries `sigma`: χ² is `Σ((ŷ − y)/σ)²` and the deviance
    /// of AIC and BIC is χ² itself.
    KnownSigma,
    /// No dataset carries `sigma`: χ² is the residual sum of squares and the
    /// noise level is estimated from it, one for all datasets.
    ScaleFromResiduals,
    /// Read from stored results only, no solver writes it: a fit with `irls` where some datasets
    /// carry `sigma` and some do not, with no scale estimated for the others. The statistics are
    /// those of [`ScaleFromResiduals`](Self::ScaleFromResiduals), while the fit weighted the
    /// datasets that carry `sigma` (σ = 1 for the others). Today such a fit is
    /// [`PartialSigmaScaled`](Self::PartialSigmaScaled) with every solver.
    PartialSigma,
    /// Some datasets carry `sigma`, and each of the others has a noise scale
    /// estimated from its residuals ([`DatasetSliceSpec::noise_scale`]). χ² is
    /// `Σ((ŷ − y)/σ)²` over the datasets that carry `sigma` only: for the others it
    /// equals their redundancy by construction (with `irls` up to the outliers) and says nothing about the fit.
    PartialSigmaScaled,
    /// No dataset carries `sigma`, and the request asked for one scale per dataset
    /// ([`NoiseScaleMode::PerDataset`]). χ² is the residual sum of squares.
    ScalePerDataset,
    /// The fit minimised the deviance of counts ([`ObjectiveKind::Poisson`]): the variance of a point is the
    /// curve itself. χ² is that deviance ([`poisson_deviance`]) and the deviance of AIC and BIC, and
    /// the covariance is the inverse of the Fisher information at the solution, which needs no scale.
    Poisson,
    /// At least one dataset carries the covariance `Σ` of correlated noise ([`NoiseSpec::Banded`]), and each
    /// of the others `sigma`. χ² is `rᵀ Σ⁻¹ r` for the residuals `r`, formed as the sum of squares of `L⁻¹ r`
    /// with the Cholesky factor `Σ = L Lᵀ`, and the deviance of AIC and BIC is χ² itself. A dataset whose
    /// bandwidth is 0 counts as one with `sigma`.
    Banded,
}

impl NoiseModelKind {
    /// Every variant, in declaration order.
    pub const ALL: [NoiseModelKind; 7] = [
        NoiseModelKind::KnownSigma,
        NoiseModelKind::ScaleFromResiduals,
        NoiseModelKind::PartialSigma,
        NoiseModelKind::PartialSigmaScaled,
        NoiseModelKind::ScalePerDataset,
        NoiseModelKind::Poisson,
        NoiseModelKind::Banded,
    ];

    /// Whether the request gives the noise of at least one dataset, by `sigma` or by a covariance.
    #[must_use]
    pub fn has_given_sigma(self) -> bool {
        match self {
            NoiseModelKind::KnownSigma
            | NoiseModelKind::PartialSigma
            | NoiseModelKind::PartialSigmaScaled
            | NoiseModelKind::Banded => true,
            NoiseModelKind::ScaleFromResiduals
            | NoiseModelKind::ScalePerDataset
            | NoiseModelKind::Poisson => false,
        }
    }

    /// The snake_case wire key.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            NoiseModelKind::KnownSigma => "known_sigma",
            NoiseModelKind::ScaleFromResiduals => "scale_from_residuals",
            NoiseModelKind::PartialSigma => "partial_sigma",
            NoiseModelKind::PartialSigmaScaled => "partial_sigma_scaled",
            NoiseModelKind::ScalePerDataset => "scale_per_dataset",
            NoiseModelKind::Poisson => "poisson",
            NoiseModelKind::Banded => "banded",
        }
    }

    /// Whether datasets without `sigma` have a noise scale of their own,
    /// estimated from their residuals.
    #[must_use]
    pub fn has_estimated_scales(self) -> bool {
        match self {
            NoiseModelKind::PartialSigmaScaled | NoiseModelKind::ScalePerDataset => true,
            NoiseModelKind::KnownSigma
            | NoiseModelKind::ScaleFromResiduals
            | NoiseModelKind::PartialSigma
            | NoiseModelKind::Poisson
            | NoiseModelKind::Banded => false,
        }
    }

    /// The noise model of a fit without estimated scales: by which of
    /// `datasets`, the caller's own, carry `sigma` or `noise`.
    #[must_use]
    pub fn of(datasets: &[MeasurementSpec]) -> Self {
        if datasets.iter().any(|ds| ds.noise.is_some()) {
            return NoiseModelKind::Banded;
        }
        let with_sigma = datasets.iter().filter(|ds| ds.sigma.is_some()).count();
        match with_sigma {
            0 => NoiseModelKind::ScaleFromResiduals,
            n if n == datasets.len() => NoiseModelKind::KnownSigma,
            _ => NoiseModelKind::PartialSigma,
        }
    }

    /// χ² of `best_fit` (over all `datasets` in order) under this noise
    /// model: `Σ((ŷ − y)/σ)²` over the datasets that carry `sigma` for
    /// [`KnownSigma`](Self::KnownSigma) and
    /// [`PartialSigmaScaled`](Self::PartialSigmaScaled), [`poisson_deviance`] for
    /// [`Poisson`](Self::Poisson), [`whitened_sum_of_squares`](crate::noise::whitened_sum_of_squares) for
    /// [`Banded`](Self::Banded), else [`residual_sum_of_squares`].
    #[must_use]
    pub fn chi2(self, datasets: &[MeasurementSpec], best_fit: &[f64]) -> f64 {
        match self {
            NoiseModelKind::KnownSigma | NoiseModelKind::PartialSigmaScaled => {
                let sigma = datasets.iter().flat_map(|ds| {
                    (0..ds.y.len()).map(|i| ds.sigma.as_ref().and_then(|s| s.get(i)))
                });
                residuals(datasets, best_fit)
                    .zip(sigma)
                    .filter_map(|(r, s)| s.map(|s| (r / s).powi(2)))
                    .sum()
            }
            NoiseModelKind::ScaleFromResiduals
            | NoiseModelKind::PartialSigma
            | NoiseModelKind::ScalePerDataset => residual_sum_of_squares(datasets, best_fit),
            NoiseModelKind::Poisson => {
                let counts = datasets.iter().flat_map(|ds| ds.y.iter().copied());
                poisson_deviance(counts, best_fit)
            }
            NoiseModelKind::Banded => {
                crate::noise::whitened_sum_of_squares(datasets, residuals(datasets, best_fit))
            }
        }
    }
}

/// The deviance of `counts` under a Poisson distribution with the means `curve`,
/// `2 Σ (m − y + y ln(y/m))` with `0 ln 0 = 0`: the statistic of W. Cash, Astrophys. J. 228,
/// 939–947 (1979), `2 Σ (m − y ln m)`, less its value for a curve that passes through every count. It is
/// at least 0, and a bin without counts adds `2m`.
///
/// `+∞` where the counts are impossible: a mean below 0, or of 0 in a bin with counts. NaN with a
/// NaN in the curve.
#[must_use]
pub fn poisson_deviance(counts: impl Iterator<Item = f64>, curve: &[f64]) -> f64 {
    let term = |(y, &m): (f64, &f64)| {
        if m.is_nan() {
            return f64::NAN;
        }
        if m < 0.0 || (m == 0.0 && y > 0.0) {
            return f64::INFINITY;
        }
        if y == 0.0 {
            return m;
        }
        let excess = (m - y) / y;
        // Close to the count the two terms of the other form cancel.
        if excess.abs() < 0.5 {
            y * (excess - excess.ln_1p())
        } else {
            m - y + y * (y / m).ln()
        }
    };
    2.0 * counts.zip(curve).map(term).sum::<f64>()
}

/// `Σ(ŷ − y)²` of `best_fit` over all `datasets` in order, in the units of `y`
/// squared; their `sigma` is not read.
#[must_use]
pub fn residual_sum_of_squares(datasets: &[MeasurementSpec], best_fit: &[f64]) -> f64 {
    residuals(datasets, best_fit).map(|r| r.powi(2)).sum()
}

/// `ŷ − y` per point, over all `datasets` in order.
fn residuals<'a>(
    datasets: &'a [MeasurementSpec],
    best_fit: &'a [f64],
) -> impl Iterator<Item = f64> + 'a {
    best_fit
        .iter()
        .zip(datasets.iter().flat_map(|ds| &ds.y))
        .map(|(pred, obs)| pred - obs)
}

/// Typed reason a fit's solver stopped, one of a closed set of ten keys.
///
/// `FitResultSpec.message` keeps the solver's own key (and the post-fit guard
/// text that can replace it); this enum is the stable, typed form of the stop
/// reason of the solver run that produced the result (for `irls` the last
/// outer pass, for `global` the LM refinement). It is independent of the
/// post-fit guards and of the stationarity gate: a `converged_xtol` stop at a
/// non-stationary end point keeps `converged_xtol` here and reports the gate in
/// [`FitResultSpec::stationarity`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TerminationKind {
    /// The gradient (orthogonality) test fired.
    ConvergedGtol,
    /// The relative cost-reduction test fired.
    ConvergedFtol,
    /// The relative step-size test fired.
    ConvergedXtol,
    /// The residuals are zero to machine precision.
    ResidualsZero,
    /// No step the cost can resolve was left at a first-order stationary point
    /// (the Levenberg–Marquardt stop at the rounding floor).
    ConvergedAtFloor,
    /// The function-evaluation budget (`max_iterations`) ran out.
    BudgetExhausted,
    /// The solver stopped for a structural reason without any convergence
    /// test (no parameters, no residuals, a dimension mismatch, or a
    /// cancelled evaluation), or where the model reacts to no free parameter,
    /// so that there was no direction to go.
    NotConverged,
    /// A residual or Jacobian evaluation was not finite.
    NumericalError,
    /// No step reduced the cost any further, at a point not known to be a
    /// minimum.
    NoImprovement,
    /// The caller ended the run before the solver did. No function of the Python package does so today.
    Cancelled,
}

impl TerminationKind {
    /// Every variant, in declaration order.
    pub const ALL: [TerminationKind; 10] = [
        TerminationKind::ConvergedGtol,
        TerminationKind::ConvergedFtol,
        TerminationKind::ConvergedXtol,
        TerminationKind::ResidualsZero,
        TerminationKind::ConvergedAtFloor,
        TerminationKind::BudgetExhausted,
        TerminationKind::NotConverged,
        TerminationKind::NumericalError,
        TerminationKind::NoImprovement,
        TerminationKind::Cancelled,
    ];

    /// The snake_case wire key.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            TerminationKind::ConvergedGtol => "converged_gtol",
            TerminationKind::ConvergedFtol => "converged_ftol",
            TerminationKind::ConvergedXtol => "converged_xtol",
            TerminationKind::ResidualsZero => "residuals_zero",
            TerminationKind::ConvergedAtFloor => "converged_at_floor",
            TerminationKind::BudgetExhausted => "budget_exhausted",
            TerminationKind::NotConverged => "not_converged",
            TerminationKind::NumericalError => "numerical_error",
            TerminationKind::NoImprovement => "no_improvement",
            TerminationKind::Cancelled => "cancelled",
        }
    }
}

/// Kind of a [`ResultWarningSpec`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ResultWarningKind {
    /// `n_points_used − n_free < 1`, so `dof` was clamped to 1 and the
    /// reduced statistics are not meaningful.
    DofClamped,
    /// At least one free parameter ends on a finite bound (see
    /// [`ParameterResultSpec::at_bound`]). The bound is binding: the fit is
    /// the best one inside the box, the parameter on the bound has no
    /// standard error, and every other uncertainty is conditional on it.
    ParameterAtBound,
    /// The data do not determine some free parameters at working precision:
    /// a column of the weighted Jacobian is zero; or the parameter has a
    /// share above rounding level (`2⁻⁴²` for an analytic Jacobian, `2⁻²⁶` for
    /// a finite-difference one, which includes any free column of a kernel
    /// whose Jacobian is its own central difference) in a null direction of
    /// the column-equilibrated
    /// weighted Jacobian, one whose singular value is at most
    /// `2¹⁰·p·ε·s_max` (`p` free parameters off their bounds and with a
    /// non-zero column; for a finite-difference Jacobian, whose own error is
    /// larger, squared singular value at most `p·ε·s_max²`); or its
    /// standard error is finite but exceeds
    /// `2²⁶ = 1/√ε` times the largest of `|value|`, `|start|` and
    /// `Parameter.scale` (1 when unset). Examples: a collapsed peak, a peak
    /// whose tail barely reaches the data, a shape parameter where the
    /// model is clipped, or two collinear components. A nearly collinear
    /// basis that double precision still resolves, such as raw monomials on
    /// an offset axis, keeps its standard errors.
    /// The parameters of the first two kinds have no standard error and a
    /// `NaN` row and column in the covariance, which is reported on the
    /// identifiable subspace; every other parameter keeps its standard
    /// error. The message names exactly the parameters of the three kinds,
    /// in parameter order.
    ParameterUnidentified,
    /// The covariance cannot be computed for a numerical reason: the
    /// weighted Jacobian at the solution is not finite (or its
    /// decomposition fails), the solver stopped with `numerical_error`, or
    /// a free parameter off its bounds has no finite standard error
    /// otherwise (without σ, the χ² that scales the covariance is not
    /// finite; for `irls` without σ, the fit is exact: its robust (MAD)
    /// scale is at most `1e-12·(max y − min y)`, so it vanishes against the
    /// spread of the data, or at most `1e-6` times the RMS of the residuals,
    /// so it vanishes against the residuals (the exact-fit property,
    /// Rousseeuw and Leroy 1987), and then the message says so and names
    /// every free parameter off its bounds).
    /// The message names every free parameter off its bounds in the first
    /// two cases (on a `numerical_error` stop the end point is not a fit),
    /// the parameters without a finite standard error in the third. A
    /// result never carries both this and
    /// [`ResultWarningKind::ParameterUnidentified`].
    CovarianceIllConditioned,
    /// A free parameter off its bounds has a finite standard error larger
    /// than its own size, so the data leave its value open by more than that.
    ///
    /// The size of a position, a width or a shape is the length the kernel
    /// states for it at the solution (`Model::feature_scales`), for a position the width of
    /// the feature. The size of a parameter the curve is linear in (a height,
    /// an offset, a slope, a coefficient) comes from the data, never from its value,
    /// since a height of 0 can be known precisely: the range of `y` over
    /// the change of the curve per unit of the parameter (`Model::linear_reach`).
    /// Only points the fit used count, of the datasets the node sees; with several
    /// datasets the largest size holds. A parameter whose size is not a
    /// positive finite number, as with data of no range, is not judged.
    ///
    /// The threshold of 1 is a convention. The standard errors stay reported, unless
    /// the end point is not stationary: those are withheld (see
    /// [`FitResultSpec::covariance`]) after they were judged here,
    /// and `success` does not depend on this warning. A parameter another
    /// warning of the result names is not named again. The message gives the ratio of
    /// each parameter and, when the result has a covariance, the parameter it is
    /// most correlated with if that correlation is at least 0.9.
    ParameterPoorlyDetermined,
    /// The noise level behind the standard errors is not well known, in a fit that
    /// estimates a scale per dataset. Either a dataset without `sigma` leaves fewer
    /// than 10 spare points ([`DatasetSliceSpec::redundancy`]), so that its scale is
    /// uncertain and tends to come out too small; or the given `sigma` are too small
    /// for the misfit, with χ² above 4 per degree of freedom over the datasets that carry
    /// them, so that the others are weighted down and the standard errors are too
    /// small. One warning for each of the two.
    ///
    /// The message names the datasets by their index in the request. The parameters
    /// are the free ones off their bounds that act on those datasets, directly or
    /// through a tie. The standard errors stay reported, and `success` does not
    /// depend on this warning.
    NoiseScaleUncertain,
    /// At least one relation of the graph is active ([`RelationResultSpec::active`]): the best fit
    /// lies on its limit. The two parameters move together there, so the standard errors are
    /// conditional on the relation, and the difference or ratio has none. The parameters are
    /// those of the active relations.
    RelationActive,
    /// The covariance of the correlated noise ([`NoiseSpec`]) is ill-conditioned: the condition number of
    /// its correlation matrix is above 1e8. Some combinations of neighbouring points then count as almost
    /// free of noise, so a small error of the covariance or of the model there changes the fit a lot, and
    /// the standard errors with it. The fit is refused above 1e12. The warning names no
    /// parameter, and `success` does not depend on it.
    NoiseIllConditioned,
    /// At least one dataset of a joint fit has no model: every node states another one in its `dataset_index`. The
    /// curve there is 0, so the points tell nothing about any parameter and still count in the statistics. The message
    /// names the datasets by their index in the request. The warning names no parameter, and
    /// `success` does not depend on it.
    DatasetWithoutModel,
}

/// A typed warning about a fit result.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResultWarningSpec {
    /// What the warning is about.
    pub kind: ResultWarningKind,
    /// Human-readable detail (counts involved); not a stable key.
    pub message: String,
    /// The parameters the warning names, as keys of
    /// [`FitResultSpec::parameters`] and in the order of the message. Empty for a
    /// warning about the whole fit, and for a result stored without this field.
    #[serde(default)]
    pub parameters: Vec<String>,
}

impl ResultWarningSpec {
    /// The warning for a clamped `dof`, or `None` when `n_points − n_free ≥ 1`
    /// (`n_points` here is the number of points the fit used).
    #[must_use]
    pub fn dof_clamped(n_points: usize, n_free: usize) -> Option<Self> {
        ((n_points as i64) - (n_free as i64) < 1).then(|| Self {
            kind: ResultWarningKind::DofClamped,
            message: format!("dof clamped to 1: {n_points} points used, {n_free} free parameters"),
            parameters: Vec::new(),
        })
    }

    /// The warning for datasets that no node of the graph describes, naming them by `indices`, or `None`
    /// when there is none.
    #[must_use]
    pub fn datasets_without_model(indices: &[usize]) -> Option<Self> {
        let (datasets, verb) = match indices.len() {
            0 => return None,
            1 => ("dataset", "has"),
            _ => ("datasets", "have"),
        };
        let named: Vec<String> = indices.iter().map(usize::to_string).collect();
        Some(Self {
            kind: ResultWarningKind::DatasetWithoutModel,
            message: format!(
                "{datasets} {} {verb} no model: every node is for another dataset, so the curve there is 0 and \
                 the points still count in the statistics",
                named.join(", ")
            ),
            parameters: Vec::new(),
        })
    }

    /// The warning for free parameters that end on a bound, naming them
    /// (`keys` in key order), or `None` when there is none.
    #[must_use]
    pub fn parameters_at_bound(keys: &[&str]) -> Option<Self> {
        (!keys.is_empty()).then(|| Self {
            kind: ResultWarningKind::ParameterAtBound,
            message: format!(
                "parameters at a bound: {}; the bound is binding, these parameters have no \
                 standard error, and the other uncertainties are conditional on them",
                keys.join(", ")
            ),
            parameters: owned(keys),
        })
    }

    /// The warning for active relations, `None` when there is none.
    #[must_use]
    pub fn relations_active(relations: &[RelationResultSpec]) -> Option<Self> {
        let active: Vec<_> = relations.iter().filter(|r| r.active.is_some()).collect();
        let mut keys: Vec<&str> = Vec::new();
        for key in active.iter().flat_map(|r| [&r.parameter, &r.reference]) {
            if !keys.contains(&key.as_str()) {
                keys.push(key);
            }
        }
        let describe = |r: &&RelationResultSpec| {
            let sign = match r.kind {
                RelationKind::Gap => '-',
                RelationKind::Ratio => '/',
            };
            let (limit, of) = match r.active {
                Some(BoundSide::Upper) => ("max", r.max),
                _ => ("min", r.min),
            };
            let of = of.unwrap_or(f64::NAN);
            format!("{} {sign} {} ({limit} {of})", r.parameter, r.reference)
        };
        let text: Vec<String> = active.iter().map(describe).collect();
        (!active.is_empty()).then(|| Self {
            kind: ResultWarningKind::RelationActive,
            message: format!(
                "relations at a limit: {}; the limit is binding, the difference or ratio has no \
                 standard error, and the other uncertainties are conditional on it",
                text.join(", ")
            ),
            parameters: owned(&keys),
        })
    }

    /// The warning for free parameters the data do not determine, naming
    /// them (`keys`), or `None` when there is none.
    #[must_use]
    pub fn parameters_unidentified(keys: &[&str]) -> Option<Self> {
        (!keys.is_empty()).then(|| Self {
            kind: ResultWarningKind::ParameterUnidentified,
            message: format!(
                "parameters not determined by the data at working precision: {}; their \
                 standard errors are missing or carry no correct digit",
                keys.join(", ")
            ),
            parameters: owned(keys),
        })
    }

    /// The `covariance_ill_conditioned` warning of an exact robust (`irls`)
    /// fit without σ: its robust scale vanishes against the spread of the
    /// data (the MAD scale is at most `1e-12·(max y − min y)`) or against the
    /// residuals (at most `1e-6` times their RMS); the exact-fit property,
    /// Rousseeuw and Leroy 1987. It names the free parameters off their
    /// bounds whose standard errors are withheld (`keys`), or is `None` when
    /// there is none.
    #[must_use]
    pub fn robust_scale_collapsed(keys: &[&str]) -> Option<Self> {
        (!keys.is_empty()).then(|| Self {
            kind: ResultWarningKind::CovarianceIllConditioned,
            message: format!(
                "exact fit: the robust scale vanishes against the spread of the data or of \
                 the residuals, so no robust covariance exists: {}; their standard errors \
                 are withheld",
                keys.join(", ")
            ),
            parameters: owned(keys),
        })
    }

    /// The warning for free parameters whose covariance cannot be computed
    /// to working precision, naming them (`keys`), or `None` when there is
    /// none.
    #[must_use]
    pub fn covariance_ill_conditioned(keys: &[&str]) -> Option<Self> {
        (!keys.is_empty()).then(|| Self {
            kind: ResultWarningKind::CovarianceIllConditioned,
            message: format!(
                "the covariance cannot be computed to working precision: {}; their \
                 standard errors are missing or not reliable",
                keys.join(", ")
            ),
            parameters: owned(keys),
        })
    }
}

fn owned(keys: &[&str]) -> Vec<String> {
    keys.iter().map(|k| (*k).to_string()).collect()
}

/// The finite bound a free parameter ends on.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BoundSide {
    /// On `min`.
    Lower,
    /// On `max`.
    Upper,
}

impl BoundSide {
    /// Relative tolerance of "on a bound": `value` is on the finite bound `b`
    /// when `|value − b| ≤ AT_BOUND_REL · max(|b|, 1)`. The same rule the
    /// solvers use to hold a parameter at a bound and the stationarity test
    /// uses to recognise one.
    pub const AT_BOUND_REL: f64 = 1e-12;

    /// The bound `value` is on, if any (`Lower` when `min = max`).
    #[must_use]
    pub fn of(value: f64, min: f64, max: f64) -> Option<Self> {
        let on =
            |b: f64| b.is_finite() && (value - b).abs() <= Self::AT_BOUND_REL * b.abs().max(1.0);
        if on(min) {
            Some(Self::Lower)
        } else if on(max) {
            Some(Self::Upper)
        } else {
            None
        }
    }
}

/// Why a parameter has no standard error ([`ParameterResultSpec::stderr_reason`]).
///
/// A free parameter states `at_bound` or `relation_active`, else `not_stationary` when the
/// errors of the whole result are withheld at its end point. A tied parameter without a
/// standard error always states one of the three `tied_*` reasons, grouped by
/// what the user can do; when several apply, the first in this order is
/// reported: `tied_non_finite_variance` for a tie that cannot be evaluated,
/// then `tied_no_free_dependency`, `tied_source_without_stderr`, and
/// `tied_non_finite_variance` for the propagation itself.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ParameterStderrReason {
    /// The parameter ends on a bound ([`ParameterResultSpec::at_bound`]).
    /// Its sampling distribution is cut off at the bound, so a symmetric
    /// standard error would misdescribe it.
    AtBound,
    /// The tie depends on no free parameter (only on fixed parameters and
    /// numbers), or its gradient over every free parameter is exactly zero
    /// at the fit: it is a constant, with no uncertainty to propagate. Free a
    /// source parameter if the tied value should carry one.
    TiedNoFreeDependency,
    /// A free parameter the tie depends on has no standard error: it ends on
    /// a bound, it has none of its own (for example it is unidentified), or
    /// the result has no covariance. Fix the source parameter (widen its
    /// bound, constrain it, or improve the data); the tie then propagates its
    /// standard error.
    TiedSourceWithoutStderr,
    /// The tie cannot be evaluated at the fitted values, or the propagated
    /// variance `gᵀ C g` (a needed covariance entry, the variance or its
    /// root) is not finite or negative. Rewrite the tie or rescale the
    /// parameters it depends on.
    TiedNonFiniteVariance,
    /// The parameter is held by an active relation to a parameter that does not vary or is on
    /// its own bound ([`RelationResultSpec::active`]), so it is as fixed as that one.
    RelationActive,
    /// The parameter is free, and [`FitResultSpec::stationarity`] does not show the end point to
    /// be a minimum, which a standard error would describe: the fit stopped on the way, or the
    /// check of its end point failed. Fit again from the returned values, or from another start.
    /// Errors missing at a minimum do not have this reason, for example those of a parameter
    /// the data do not determine or of a penalised fit; a penalised fit that did not end at its
    /// minimum has it like any other.
    NotStationary,
}

/// How a parameter's `stderr` was obtained ([`ParameterResultSpec::stderr_method`]).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum StderrMethod {
    /// Delta method through the analytic gradient of the tie expression with
    /// respect to the free parameters, chained through other ties, with the
    /// full covariance (cross terms included).
    DeltaMethodAnalytic,
}

/// Random-number generator algorithm of a stochastic solver.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RngAlgorithm {
    /// 64-bit linear congruential generator with Knuth's MMIX constants,
    /// `[0, 1)` from the upper 53 bits (`spectrafit-solver::rng`).
    #[serde(rename = "lcg64_mmix_v1")]
    Lcg64MmixV1,
}

/// The random-number stream a stochastic fit used, enough to reproduce it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RngRecordSpec {
    /// Generator algorithm.
    pub algorithm: RngAlgorithm,
    /// Seed the generator started from.
    pub seed: u64,
    /// Number of values drawn during the fit.
    pub draws: u64,
    /// `true` when the options carried no seed and `seed` was drawn from
    /// operating-system entropy; `false` when the options gave it.
    pub seed_drawn: bool,
}

/// The stationarity test the LM-family post-fit applies to the end point,
/// as it was evaluated for this result.
///
/// The measure is the Gauss-Newton predicted decrease of the weighted RSS
/// relative to the RSS, over the parameters not held at an active bound
/// (`gauss_newton_decrease` in `spectrafit-solver::postfit`). It is the
/// engine's own verdict, reported next to `success`; it does not replace a
/// caller's own check.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StationaritySpec {
    /// Gauss-Newton predicted decrease relative to the RSS. `None` when the
    /// measure could not be computed (a non-finite residual or Jacobian, a
    /// shape mismatch or a failed SVD) and when a free parameter lies outside
    /// its `[min, max]` box; such an end point is not stationary.
    #[serde(default)]
    pub gn_decrease_rel: Option<f64>,
    /// The threshold the measure is compared with (`1e-6`).
    pub tolerance: f64,
    /// Whether the weighted RSS is at round-off level relative to `Σ(y/σ)²`,
    /// which counts as stationary whatever the measure. Always `false` when a
    /// free parameter lies outside its box: a point outside the box is never
    /// stationary.
    pub zero_residual: bool,
    /// `gn_decrease_rel <= tolerance` or `zero_residual`.
    pub stationary: bool,
}

/// Serialise ±inf → null for result output (used in ParameterResultSpec)
fn ser_opt_bound<S>(value: &Option<f64>, s: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    match value {
        Some(v) if v.is_infinite() => s.serialize_none(),
        other => other.serialize(s),
    }
}

/// Per-parameter result including fitted value, standard error, and bounds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParameterResultSpec {
    /// The key of the parameter: `"node_id.param_name"`, or the name of a shared parameter.
    pub name: String,
    /// Fitted (or fixed) parameter value.
    pub value: f64,
    #[serde(serialize_with = "ser_opt_bound", default)]
    /// Lower bound of the request (`None` → unbounded). The internal search
    /// box of `solver = "global"` is not reported.
    pub min: Option<f64>,
    #[serde(serialize_with = "ser_opt_bound", default)]
    /// Upper bound of the request (`None` → unbounded). The internal search
    /// box of `solver = "global"` is not reported.
    pub max: Option<f64>,
    /// Whether this parameter was free (`true`) or fixed (`false`).
    pub vary: bool,
    #[serde(default)]
    /// Expression string if this parameter was expression-constrained.
    pub expr: Option<String>,
    #[serde(default)]
    /// Echo of the input [`ParameterSpec::scale`]: the solver's
    /// working-variable scaling, which does not change the reported
    /// physical value. `None` when no scaling was applied.
    pub scale: Option<f64>,
    #[serde(default)]
    /// 1-σ standard error from the covariance of the fit (`None` if
    /// unavailable): taken from the same SVD of the column-equilibrated
    /// weighted Jacobian as the covariance, so it is reported when finite
    /// even if its variance is beyond the range of `f64` (that entry of the
    /// covariance is then `NaN`). `None` for a parameter whose column is
    /// zero or that lies in a null direction of the Jacobian (see
    /// [`ResultWarningKind::ParameterUnidentified`]); the parameters outside
    /// the null space keep theirs, from the covariance on the identifiable
    /// subspace. `None` for every parameter when the Jacobian is not finite. For the other free parameters
    /// of a fit with a parameter on a bound it is conditional on that
    /// parameter staying there. `None` for every parameter of a fit whose end
    /// point is not stationary (see [`FitResultSpec::covariance`]).
    pub stderr: Option<f64>,
    /// The finite bound of the request a free parameter ends on (within
    /// [`BoundSide::AT_BOUND_REL`]). `None`, and omitted from the JSON, for a
    /// parameter inside its box and for every fixed or tied parameter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at_bound: Option<BoundSide>,
    /// Why `stderr` is `None`, for the reasons a result states: `at_bound`
    /// exactly when `at_bound` is set; `not_stationary` for any other free parameter that no
    /// relation holds, exactly when the end point is not stationary; for a tied parameter, one of the
    /// `tied_*` reasons of [`ParameterStderrReason`] exactly when its `stderr`
    /// is `None`. `None`, and omitted from the JSON, whenever `stderr` is
    /// reported, and for a fixed parameter. Also `None` for a free parameter whose `stderr` is
    /// missing for another cause: a warning of the result then names it, or `regularisation` is set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stderr_reason: Option<ParameterStderrReason>,
    /// How `stderr` was obtained when it is not read off the covariance:
    /// `delta_method_analytic` for a tied parameter, whose standard error is
    /// propagated from the free parameters through the exact gradient of its
    /// tie (`stderr² = gᵀ C g`). `None`, and omitted from the JSON, for a free
    /// parameter (its own covariance entry) and whenever `stderr` is `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stderr_method: Option<StderrMethod>,
}

impl ParameterResultSpec {
    /// Whether the fit ended with this free parameter held: on a bound, or by an active relation.
    /// The covariance leaves out what it adds.
    #[must_use]
    pub fn is_held(&self) -> bool {
        self.at_bound.is_some() || self.stderr_reason == Some(ParameterStderrReason::RelationActive)
    }
}

/// Per-dataset statistics for a multi-dataset fit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetSliceSpec {
    /// Optional dataset label from `MeasurementSpec`.
    pub label: Option<String>,
    /// Number of data points in this dataset (masked points included).
    pub n_points: usize,
    /// Number of points of this dataset used by the fit (`n_points` minus the
    /// masked points; equal to `n_points` without a mask). Set on every slice
    /// the engine returns; `Option` only so that JSON written before it was
    /// always set still reads (as `None`), and omitted from the JSON then.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_points_used: Option<usize>,
    /// The request mask of this dataset, one entry per point (`true` = left
    /// out of the fit; all `false` for a dataset without a mask). Set on
    /// every slice of a request that masks at least one point, `None` (and
    /// omitted from the JSON) otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask: Option<Vec<bool>>,
    /// Best-fit model values at each point. At a masked point it is the model
    /// evaluated there, which may be non-finite (written as `null` in the
    /// JSON; see [`FitResultSpec::best_fit`]).
    #[serde(deserialize_with = "deser_values")]
    pub best_fit: Vec<f64>,
    /// Residuals `y − ŷ` at each point; non-finite (`null`) where `best_fit`
    /// is.
    #[serde(deserialize_with = "deser_values")]
    pub residuals: Vec<f64>,
    /// χ² of this dataset slice by the rule of [`FitResultSpec::chi2`], so the
    /// slices add up to it. NaN (`null` in the JSON) when the
    /// model is not finite at a point of this slice the fit used, which only
    /// a failed fit reports (see [`FitResultSpec::chi2`]).
    ///
    /// With [`NoiseModelKind::PartialSigmaScaled`] only the slices that carry `sigma`
    /// add up to it; for the others it is `rss/noise_scale²`, the redundancy by
    /// construction.
    #[serde(deserialize_with = "deser_stat")]
    pub chi2: f64,
    /// The noise scale of this dataset, estimated from its residuals as
    /// `√(rss/redundancy)`, in the units of `y`: the σ the fit gave each of its
    /// points. `None` (and omitted from the JSON) when the dataset carries `sigma`
    /// or the fit estimates no scale per dataset
    /// ([`NoiseModelKind::has_estimated_scales`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise_scale: Option<f64>,
    /// Spare points of this dataset: its used points less the sum of their leverages
    /// in the weighted fit, parameters on a bound counted like free ones. Over all
    /// datasets they add up to the points less the rank of the fit. Set for every
    /// dataset of a fit that estimates scales, `None` (and omitted) otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub redundancy: Option<f64>,
    /// `Σ(ŷ − y)²` over the used points of this dataset. Set like
    /// [`redundancy`](Self::redundancy).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rss: Option<f64>,
}

/// A quantity derived from the fitted parameters after the fit (height, area
/// or FWHM of a peak node), with its delta-method standard error.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DerivedQuantitySpec {
    /// Value at the fitted parameters (always finite).
    pub value: f64,
    /// 1-σ standard error `sqrt(∇qᵀ C ∇q)` over the free parameters, from the
    /// returned `covariance` with its cross terms. `None` exactly when
    /// `stderr_reason` is set; see [`StderrReason`] for every case.
    #[serde(default)]
    pub stderr: Option<f64>,
    /// Why `stderr` is `None`; `None` (and omitted from the JSON) when a
    /// standard error is reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stderr_reason: Option<StderrReason>,
    /// The fold point nearest to this quantity's fit, among the free
    /// parameters it depends on that have a fold (see [`FoldPoint`]); set
    /// together with `fold_distance_se`, whether the standard error is
    /// reported or withheld. `None` (and omitted from the JSON) when the
    /// quantity has no free fold parameter, the result has no covariance, or
    /// a free fold parameter's variance is not a finite positive number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fold: Option<FoldPoint>,
    /// Distance of the parameter named by `fold` to its fold point in its own
    /// standard errors, `d/sqrt(C_pp)` with `d` = `|σ|`, `|γ|`, or the
    /// pseudo-Voigt fraction's distance `η` or `1 − η` to the nearer end of
    /// `[0, 1]` (negative only for a fraction outside `[0, 1]`): the smallest
    /// over the quantity's free fold parameters. Always finite. It
    /// is a report; the withholding is decided on the distance itself
    /// (`d < k·sqrt(C_pp)` with `k` =
    /// [`FitResultSpec::derived_fold_margin_se`]), so a value within an ulp
    /// of `k` can sit on either side of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fold_distance_se: Option<f64>,
}

/// A fold point of a peak kernel as implemented: a parameter value at which
/// a derived quantity has no derivative (the kernel enters through `|σ|` or
/// `|γ|`, or clamps the pseudo-Voigt fraction to `[0, 1]`). Named by the wire
/// parameter and the point.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FoldPoint {
    /// `sigma = 0` (every peak kernel's width).
    SigmaZero,
    /// The pseudo-Voigt `fraction = 0` (pure Gaussian end).
    FractionZero,
    /// The pseudo-Voigt `fraction = 1` (pure Lorentzian end).
    FractionOne,
    /// The true-Voigt `gamma = 0` (Gaussian limit).
    GammaZero,
}

/// Why a derived quantity has no standard error. When several apply, the
/// first in this order is reported.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum StderrReason {
    /// The fit reported `success = false`: the value is kept, no uncertainty
    /// is reported for any derived quantity. Not used for a fit (other than
    /// `irls`) that spent its evaluation budget at a stationary end point which
    /// the off-domain, degenerate-fit, finiteness and resolution checks accept:
    /// its derived quantities keep their standard errors, unless a reason below
    /// applies. A result of the restart for an under-resolved peak is not exempt.
    FitFailed,
    /// The result has no covariance matrix.
    NoCovariance,
    /// A parameter the quantity depends on is tied by an expression (the
    /// tie's chain rule is not applied).
    TiedDependency,
    /// A free parameter the quantity depends on ends on a bound
    /// ([`ParameterResultSpec::at_bound`]); its own standard error is
    /// withheld, and so is that of every quantity that depends on it.
    AtBound,
    /// A free parameter the quantity depends on lies at, beyond, or within
    /// `k` of its own standard errors `sqrt(C_pp)` of a fold point of the
    /// kernel (see [`FoldPoint`]), where the delta method does not hold; `k`
    /// is recorded in [`FitResultSpec::derived_fold_margin_se`].
    NearFold,
    /// No parameter the quantity depends on is free.
    NoFreeDependency,
    /// A needed covariance entry is not finite, a needed variance is
    /// negative, or the quadratic form is negative or not finite.
    NonFiniteVariance,
}

/// A relation of the graph at the fitted values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelationResultSpec {
    /// A difference or a ratio.
    pub kind: RelationKind,
    /// The parameter that is compared, as a key of [`FitResultSpec::parameters`].
    pub parameter: String,
    /// The parameter it is compared with.
    pub reference: String,
    /// The lower limit of the request (`None`: there is none).
    #[serde(serialize_with = "ser_opt_bound", default)]
    pub min: Option<f64>,
    /// The upper limit of the request (`None`: there is none).
    #[serde(serialize_with = "ser_opt_bound", default)]
    pub max: Option<f64>,
    /// `parameter - reference` or `parameter / reference` at the fitted values. `None` for a ratio
    /// to 0.
    #[serde(default)]
    pub value: Option<f64>,
    /// Its standard error, `sqrt(gᵀ C g)` with the covariance `C` of the result. `None` for an active
    /// relation, for two held parameters, and where one of the parameters has none.
    #[serde(default)]
    pub stderr: Option<f64>,
    /// The limit that holds the fit back, `None` when the optimum lies between the limits.
    #[serde(default)]
    pub active: Option<BoundSide>,
}

/// How an operator was evaluated on one dataset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OperatorRunSpec {
    /// The id of the operator.
    pub operator: String,
    /// The index of the dataset.
    pub dataset: usize,
    /// `"direct"` for a sum over the kernel, `"fft"` for the same sum by Fourier transform,
    /// `"cumulative"` for a running integral, and `"pointwise"` when the steps of the data are
    /// equal within the limit but a point lies more than 1/256 of a step beside the even grid, so that
    /// every point has a sum of its own.
    pub path: String,
    /// The number of points of the kernel.
    pub kernel_points: usize,
    /// The step of the data.
    pub step: f64,
    /// How far the kernel of a `broaden` reaches to each side, in units of `x`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<f64>,
}

/// The solver behind the curve of a `kinetic_ode` node and its tolerances.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OdeSolveSpec {
    /// The id of the node.
    pub node: String,
    /// The solver of the equations.
    pub solver: String,
    /// The relative tolerance of a step.
    pub rtol: f64,
    /// The absolute tolerance of a step, in the unit of a population.
    pub atol: f64,
}

/// Full result from a fit call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FitResultSpec {
    /// Schema version of the result: [`RESULT_SCHEMA_VERSION`](crate::RESULT_SCHEMA_VERSION)
    /// on every result this build returns. Reading a version outside
    /// [`SUPPORTED_SCHEMA_VERSIONS`](crate::SUPPORTED_SCHEMA_VERSIONS) is an error.
    #[serde(deserialize_with = "crate::schema::deser_result_version")]
    pub schema_version: String,
    /// Per-parameter results keyed by `"node_id.param_name"`, a shared parameter by its name in
    /// [`FitGraphSpec::parameters`], in key order
    /// (serialised in that order, independent of thread count or process).
    pub parameters: BTreeMap<String, ParameterResultSpec>,
    /// The places of each shared parameter in the graph, as `"node_id.param_name"` in the order of
    /// the nodes. Left out of the JSON when the graph shares none.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub shared_parameters: BTreeMap<String, Vec<String>>,
    /// How each operator of the graph was evaluated on each dataset. Left out of the JSON when the
    /// graph has none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub operators: Vec<OperatorRunSpec>,
    /// The solver and the tolerances of each `kinetic_ode` node. Left out of the JSON when the
    /// graph has none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ode_solves: Vec<OdeSolveSpec>,
    /// The relations of the graph at the fitted values, in its order. Left out of the JSON when the graph
    /// has none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub relations: Vec<RelationResultSpec>,
    /// The penalty the fit minimised besides χ². Left out of the JSON when there was none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regularisation: Option<RegularisationSpec>,
    /// Full covariance matrix for the free parameters (row-major, optional),
    /// rows and columns in `covariance_param_order`: `(J_wᵀJ_w)⁻¹` with σ,
    /// `(JᵀJ)⁻¹·RSS/dof` without, and for `irls` without σ Huber's robust
    /// covariance `K²·s²·[Σψ²/dof]/[Σψ'/n]²·(JᵀJ)⁻¹` (robust scale `s`,
    /// standardised residuals `u = r/s`), computed from a thin SVD of the
    /// column-equilibrated Jacobian, its rows divided by σ when σ is given
    /// (the Gram matrix is never inverted). `None` for `irls` without σ when
    /// the fit is exact (its robust scale vanishes against the spread of `y`
    /// or against the RMS of the residuals).
    /// When the Jacobian is rank-deficient it is
    /// the covariance on the identifiable subspace (the pseudo-inverse with the null
    /// singular directions dropped): the rows and columns of a parameter in
    /// the null space, and any entry beyond the range of `f64`, are `NaN`,
    /// written as `null` and read back as `NaN`. `None` when no free
    /// parameter has a finite variance. When free parameters end on a bound it is the
    /// covariance conditional on them: it is computed over the other free
    /// parameters, and the rows and columns of the parameters on a bound
    /// are zero.
    ///
    /// Also `None`, together with every standard error, when
    /// [`stationarity`](Self::stationarity) says that the end point is not
    /// stationary: both describe a minimum. That includes a fit stopped by its
    /// evaluation budget before it got there. The free parameters then state
    /// [`ParameterStderrReason::NotStationary`], unless they have a reason of their own.
    #[serde(default, deserialize_with = "deser_cov")]
    pub covariance: Option<Vec<Vec<f64>>>,
    /// Total χ² over the points the fit used: `Σ((ŷ − y)/σ)²` when every
    /// dataset carries `sigma`, the same sum over those that do for
    /// [`NoiseModelKind::PartialSigmaScaled`], the deviance for [`NoiseModelKind::Poisson`]
    /// ([`poisson_deviance`]), `rᵀ Σ⁻¹ r` for [`NoiseModelKind::Banded`], else `Σ(ŷ − y)²`, the same number as
    /// [`rss`](Self::rss); [`noise_model`](Self::noise_model) says which. For
    /// `irls` σ is the caller's `sigma`, never the robust weights.
    ///
    /// NaN, written as `null` in the JSON, when it is not finite: the model
    /// is NaN or ±∞ at a point the fit used, e.g. a start at which it is not
    /// defined (`termination = numerical_error`). `reduced_chi2`,
    /// `r_squared`, `aic` and `bic` are then NaN (`null`) too, and `success`
    /// is false. No other value stands in for a statistic that does not
    /// exist.
    #[serde(deserialize_with = "deser_stat")]
    pub chi2: f64,
    /// Residual sum of squares `Σ(ŷ − y)²` over the points the fit used, with
    /// and without `sigma`, in the units of `y` squared. NaN (`null`) when not
    /// finite, as `chi2`, and in a result stored without it: its `chi2` is
    /// this number.
    #[serde(default = "missing_stat", deserialize_with = "deser_stat")]
    pub rss: f64,
    /// What `chi2`, `reduced_chi2`, `aic` and `bic` assume about the noise
    /// (see [`NoiseModelKind`]). Set by every solver path; `None` (and omitted
    /// from the JSON) only in a result stored without it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise_model: Option<NoiseModelKind>,
    /// The bandwidth of the covariance of the noise ([`NoiseSpec::Banded`]), the largest one of all datasets.
    /// Set for [`NoiseModelKind::Banded`] only, and left out of the JSON otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bandwidth: Option<usize>,
    /// A lower bound of the condition number of the correlation matrix of the noise over the points used, the
    /// largest one of all datasets ([`correlation_condition`](crate::noise::correlation_condition)). At least
    /// 1. Set as [`bandwidth`](Self::bandwidth).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kappa_lower_bound: Option<f64>,
    /// Reduced χ² = χ² / DOF; NaN (`null`) when not finite, as `chi2`. For
    /// [`NoiseModelKind::PartialSigmaScaled`] the divisor is the redundancy of the
    /// datasets that carry `sigma`, at least 1, and not `dof`.
    #[serde(deserialize_with = "deser_stat")]
    pub reduced_chi2: f64,
    /// Variance of the noise estimated from the residuals, `rss/(n_points_used − n_free)`,
    /// in the units of `y` squared: the square of the residual standard deviation. Set
    /// where no dataset carries `sigma` ([`NoiseModelKind::ScaleFromResiduals`],
    /// [`NoiseModelKind::ScalePerDataset`]) and more points than free parameters were
    /// used; `null` otherwise, when `rss` is not finite, and in a result stored
    /// without it.
    #[serde(default)]
    pub residual_variance: Option<f64>,
    /// Coefficient of determination R² ∈ [−∞, 1], `1 − rss/Σ(y − ȳ)²` with
    /// and without `sigma`; NaN (`null`) when not finite, as `rss`. For data that
    /// are constant to rounding it is 1 when the curve meets them to rounding and 0 otherwise.
    #[serde(deserialize_with = "deser_stat")]
    pub r_squared: f64,
    /// Degrees of freedom `n_points_used − n_free`, clamped to a minimum of 1
    /// so the reduced statistics stay finite (with a `dof_clamped` warning
    /// when the clamp applies).
    pub dof: i64,
    /// Akaike Information Criterion: deviance `+ 2 · n_free`. The deviance is
    /// `χ²` for [`NoiseModelKind::KnownSigma`], [`NoiseModelKind::Banded`] and [`NoiseModelKind::Poisson`] and
    /// `n · ln(rss / n)`,
    /// `n = n_points_used`, otherwise, from every solver. With estimated scales per
    /// dataset it is the sum of these terms over the datasets. An estimated noise
    /// level is not counted in `n_free`, and constants of the data and `sigma` are
    /// left out, so compare only results of the same data and the same noise
    /// model. NaN (`null`) when not finite, as `chi2`.
    #[serde(deserialize_with = "deser_stat")]
    pub aic: f64,
    /// Bayesian Information Criterion: the deviance of [`aic`](Self::aic)
    /// `+ n_free · ln(n)`, `n = n_points_used`. NaN (`null`) when not finite,
    /// as `chi2`.
    #[serde(deserialize_with = "deser_stat")]
    pub bic: f64,
    /// The statistics of this result that do not exist (NaN, `null` in the JSON), in the order
    /// `chi2`, `reduced_chi2`, `aic`, `bic`, `r_squared`, `rss`
    /// ([`unavailable_statistics`](Self::unavailable_statistics)). Omitted from the
    /// JSON when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics_unavailable: Vec<String>,
    /// Accepted solver iterations for the faer-native solvers; for
    /// `lm-legacy` the number of function evaluations (that engine does not
    /// expose iterations). `varpro` reports 0 (its engine does not expose
    /// iterations either).
    pub n_iter: u64,
    /// Number of residual function calls (None if not tracked by this solver).
    #[serde(default)]
    pub n_func_evals: Option<u64>,
    /// Number of Jacobian calls (None if not tracked by this solver).
    #[serde(default)]
    pub n_jac_evals: Option<u64>,
    /// Whether the fit ended successfully. For the LM-family path (`lm`,
    /// `lm-legacy`, `trf`, `geodesic`, `dogleg`, `newton-cg`, `auto` when it
    /// does not route to VarPro, and the LM refinement of `global` and of each
    /// `irls` pass) this needs both a convergence test or a
    /// `no_improvement_possible` stop and a stationary end point (a
    /// `max_iterations` stop is never a success): the Gauss-Newton predicted decrease of the weighted RSS, over the
    /// parameters not held at an active bound, is at most 1e-6 of the RSS
    /// (`stationarity_gate` in `spectrafit-solver::postfit`). A weighted
    /// RSS at round-off level, ≤ ε·Σ(y/σ)² with ε = `f64::EPSILON`, also
    /// counts as stationary: the relative measure is undefined at zero
    /// residual. The off-domain, degenerate-fit, lost-dataset and finiteness guards can still
    /// set it to false. VarPro results pass the same gate.
    ///
    /// For `irls` the weights of that RSS are recomputed from the returned
    /// residuals, so a success is stationary for the robust problem and not
    /// only for the last reweighted pass. When the reweighting stops at its
    /// cap of 100 passes before the weights settle, the end point of the pass
    /// before the last must be stationary in the same sense too, or one more
    /// pass from the returned point must end stationary as well. A fit refused
    /// by either test has `success = false` with the `message` and
    /// `termination` of its last pass. The last pass must also be a success by
    /// itself, at the weights it was solved with; if only that fails,
    /// `stationarity.stationary` can be `true` next to `success = false`.
    pub success: bool,
    /// Stable termination-reason key, not free text — one of the strings
    /// produced by `TerminationReason::as_str` / `faer_termination_str`
    /// (e.g. `converged_ftol`, `converged_xtol`, `converged_gtol`,
    /// `converged` for lm-legacy, `max_iterations`,
    /// `no_improvement_possible`, `residuals_zero`, `numerical_error`).
    ///
    /// Two post-fit forms replace the key, both
    /// applied by `apply_postfit_guards` in `spectrafit-solver::postfit`:
    /// - An originally-unbounded free parameter that escaped the
    ///   data-derived domain replaces the key entirely with
    ///   `diverged_off_domain (<key>=<val> escaped data domain [...])`, e.g.
    ///   `diverged_off_domain (p1.amplitude=1.234e5 escaped data domain
    ///   [-3.900e0, 7.800e0])`, and downgrades the result to
    ///   `success=false`.
    /// - A post-fit guard that detects a collapsed fit (r² ≤ 1e-6 with a
    ///   near-zero amplitude/height; r² < -1e-6 where the model is linear in
    ///   everything that moves), or a peak below 1 % of the data at every
    ///   sample (r² ≤ 1e-6), replaces the key with a
    ///   `degenerate_fit (…)` string carrying the guard's reason, e.g.
    ///   `degenerate_fit (r2=-1.234e0 < 0, peak amplitude collapsed)`.
    ///
    /// These two read the points of all datasets together. A joint fit is judged for each dataset too: where the curve is no
    /// better than a constant (r² of the dataset ≤ 1e-6) and the residuals are no noise, because neighbouring
    /// ones agree, the key is replaced with `lost_dataset (dataset <index> '<label>': r2=<value>, …)`, which names every
    /// such dataset, and `success` is false. That takes about 20 points. A lost peak in a dataset with a background of its own is
    /// mostly not found, since the peak ends as a dip beside its line and the curve is better than a constant: a success
    /// does not say that every peak was found. A dataset of noise around a constant is not lost,
    /// nor is one that has only heights and levels of its own while the other datasets determine the rest.
    ///
    /// A trial point at which a tie cannot be evaluated costs `+∞` and is
    /// rejected; the fit goes on, and the termination states why it ended.
    /// A budget spent while the last trial was rejected at the tie keeps
    /// `budget_exhausted` with the message `max_iterations (the last trial
    /// was rejected: the tie of '<target>' cannot be evaluated: <cause>)`. A
    /// fit left without an evaluable step (the step collapsed with the trials
    /// near the accepted point failing, or the tie having no derivative there:
    /// it can be evaluated on neither side of the point, or its derivative
    /// overflows) ends with `termination = numerical_error` and
    /// the message `tie_evaluation_failed: the tie of '<target>' cannot be
    /// evaluated: <cause>; no evaluable step remained`, e.g. with the cause
    /// `expr division by zero` or `its value is infinite`. Both have
    /// `success=false`. Every solver reports its last accepted point; only
    /// `lm-legacy` can report a rejected trial with finite values when it stops
    /// with a numerical error. When a tie without a division overflows at every trial
    /// near the accepted point, `lm-legacy` ends in the same way. The other solvers
    /// can end so too, as when the parameter is at 0 or with a finite-difference Jacobian,
    /// or they can end when the step no longer moves a parameter, with `termination =
    /// no_improvement`, `success=false` and the message `no_improvement_possible;
    /// tie_not_evaluable (at least one trial step was rejected: the tie of '<target>' cannot
    /// be evaluated: <cause>)`. Both name the tie. The note says that a tie had no value at one
    /// or more of the steps tried since the last accepted one, which need not be the only
    /// reason for the end; it names the last such tie and comes after any other note. It is
    /// added only after the key `no_improvement_possible`. An
    /// `irls` fit whose next pass cannot start because of a tie keeps the values
    /// of the last completed pass, with a `tie_evaluation_failed` message that ends with
    /// the message of that pass.
    ///
    /// The stationarity gate keeps the key: a `no_improvement_possible` stop at
    /// a stationary end point reports `success=true` with its own key (e.g.
    /// `no_improvement_possible`), and a convergence test at a non-stationary
    /// end point reports `success=false` with its own key (e.g.
    /// `converged_xtol`). r² never decides `success`.
    ///
    /// When the data do not determine all free parameters
    /// ([`numerical_rank`](Self::numerical_rank)), any of these messages is followed by
    /// `; rank_deficient (numerical rank <r> of <p> free parameters)`, whatever `success`
    /// is: the key is the text before the first `;`. Not after a `numerical_error`, whose
    /// end point says nothing about the data.
    ///
    /// A fit that failed with a tied parameter outside its own `min` or `max` has
    /// `; tied_outside_limits (<key>=<val> is outside its max of <limit>)` after its message. One that would
    /// have succeeded is an error instead and has no result.
    ///
    /// Match on the `diverged_off_domain` / `degenerate_fit` / `lost_dataset` /
    /// `tie_evaluation_failed` prefix rather than the whole string — the rest
    /// is diagnostic text, not a stable key.
    pub message: String,
    /// Best-fit model values at each data point.
    ///
    /// Masked points: every per-point array (`best_fit`, `residuals`,
    /// `init_fit`, `components`, the slices' arrays) keeps one entry per point,
    /// and at a masked point holds the model evaluated there (the residual is
    /// `y − ŷ`). Where the model is not defined at a masked `x` (e.g.
    /// `power_law_offset` at `x + offset <= 0`) the value is non-finite and
    /// the JSON carries `null`. That leaves the fit unchanged: it runs on the
    /// used points only, and no scalar of the result (chi2, statistics,
    /// covariance, derived quantities, stationarity) reads a masked point.
    /// Components sum to `best_fit` wherever all of them are finite.
    #[serde(deserialize_with = "deser_values")]
    pub best_fit: Vec<f64>,
    /// Residuals `y − ŷ` at each data point (non-finite, `null`, where
    /// `best_fit` is; see [`best_fit`](Self::best_fit)).
    #[serde(deserialize_with = "deser_values")]
    pub residuals: Vec<f64>,
    /// Model values evaluated at the initial parameter guess (may be
    /// non-finite, `null`, at a masked point; see
    /// [`best_fit`](Self::best_fit)).
    #[serde(deserialize_with = "deser_values")]
    pub init_fit: Vec<f64>,
    /// Per-node component curves keyed by node id, in key order (may be
    /// non-finite, `null`, at a masked point; see
    /// [`best_fit`](Self::best_fit)).
    #[serde(deserialize_with = "deser_named_values")]
    pub components: BTreeMap<String, Vec<f64>>,
    #[serde(default)]
    /// Per-dataset statistics for multi-dataset fits (`None` for single-dataset).
    pub dataset_slices: Option<Vec<DatasetSliceSpec>>,
    /// Condition number of `JᵀJ` at the solution, `κ(J)²`: the square of the ratio of
    /// the largest to the smallest singular value of the Jacobian the optimiser steps
    /// on, computed from `J` and exact to about `κ(J)·ε`. Large values (≫ 1) flag an
    /// ill-conditioned problem where parameters are poorly determined. `None` when `J`
    /// is rank-deficient at working precision or not finite, and for `varpro`. Unlike
    /// [`numerical_rank`](Self::numerical_rank) it depends on the size of the columns of
    /// `J`, so on the units of the parameters: where the sizes differ by a factor of about
    /// 1e14 it is `None` at full rank too.
    ///
    /// `#[serde(default)]` keeps old JSON (without this field) deserialising to
    /// `None` for back-compat.
    #[serde(default)]
    pub condition_number: Option<f64>,
    /// Numerical rank of the weighted Jacobian at the end point: how many of the free
    /// parameters, or combinations of them, the data determine. Equal to the number of
    /// free parameters (the length of
    /// [`covariance_param_order`](Self::covariance_param_order)) when they determine
    /// all; below it `message` ends with `; rank_deficient (…)`.
    ///
    /// Each column of the Jacobian is scaled to unit length first, so the rank does not
    /// depend on the units of the parameters. With `k` columns a singular value of at
    /// most `2¹⁰·k·ε` times the largest one (`√(k·ε)` with
    /// `jacobian = "finite_difference"`) counts as zero. A parameter that ends on a bound
    /// counts as determined, by its bound, and its column takes no part.
    ///
    /// `None` without a free parameter, when the Jacobian is not finite, and in a result
    /// stored without it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numerical_rank: Option<u64>,
    /// Number of differential-evolution generations completed before the LM
    /// refinement on the `solver="global"` path. `None` for direct LM and
    /// other solvers. Surfaces the DE search effort that `n_iter` — which
    /// counts only the post-DE refinement iterations — would otherwise hide
    /// (a global fit can legitimately report `n_iter=0` after DE did the work).
    ///
    /// `#[serde(default)]` keeps old JSON deserialising to `None` for back-compat.
    #[serde(default)]
    pub n_de_generations: Option<u64>,
    /// Per-iteration cost `½‖r‖²` trajectory recorded by the faer LM / trust-region
    /// drivers (index 0 = initial point, last = terminal cost). Empty for solvers
    /// that do not track it (e.g. VarPro, the lm-legacy oracle) — the benchmark
    /// layer reconstructs a labelled proxy in that case. Every entry is finite:
    /// a run that stops on a non-finite cost (`numerical_error`) does not
    /// record it, so one that fails at its start has an empty history.
    ///
    /// Observability only: it does not affect the fit. `#[serde(default)]` keeps
    /// old JSON (without this field) deserialising to an empty vec for back-compat.
    #[serde(default)]
    pub cost_history: Vec<f64>,
    /// Per-iteration gradient infinity-norm `‖Jᵀr‖_∞` recorded alongside each
    /// [`cost_history`](Self::cost_history) entry. Empty when not tracked.
    ///
    /// Each entry is the gradient **at the most recent point where the Jacobian
    /// was evaluated** — the start of that outer iteration — not at the point
    /// whose cost sits at the same index. When the loop stopped after an
    /// accepted step the terminal entry therefore repeats the previous
    /// iteration's gradient; the final entry always equals the driver's
    /// reported final gradient norm
    /// (`spectrafit_trust_region::Report::gradient_norm`), which
    /// `FitResultSpec` does not mirror as a scalar.
    ///
    /// An entry beyond the range of `f64` is written as `null` and reads back as NaN.
    #[serde(default, deserialize_with = "deser_values")]
    pub gradient_norm_history: Vec<f64>,
    /// Per-iteration free-parameter vector `θ` recorded alongside each
    /// [`cost_history`](Self::cost_history) entry (same length and ordering;
    /// the order matches [`covariance_param_order`](Self::covariance_param_order)
    /// when present, else the solver's free-parameter order). This is the raw
    /// material for the convergence-to-truth metric `dₖ = ‖(θₖ − θ_true)/s‖₂` on
    /// synthetic cases. Empty for solvers that do not track it (only the faer LM
    /// driver records it today). Observability only — it does not affect the fit.
    /// `#[serde(default)]` keeps old JSON deserialising to an empty vec.
    #[serde(default)]
    pub params_history: Vec<Vec<f64>>,
    /// One record per accepted step of the Levenberg-Marquardt drivers (`lm`, `trf`, `geodesic`,
    /// and `auto` where it takes one of them): entry `i` belongs to step `i + 1` and starts at entry `i` of
    /// [`cost_history`](Self::cost_history). Like that history it is of the last solve, where a fit makes several: the
    /// final pass of `irls`, the refinement behind the result of `global`, the last round of an estimated noise
    /// scale. There are as many records as `n_iter` counts. Left out of the JSON when empty, as for every other
    /// solver, for `objective="poisson"` and for a fit without an accepted step.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub iterations: Vec<IterationRecord>,
    /// Ordered list of free-parameter names that index the rows and columns of
    /// [`covariance`](Self::covariance). `covariance[i][j]` is the covariance
    /// between `covariance_param_order[i]` and `covariance_param_order[j]`.
    ///
    /// This field makes the covariance matrix unambiguously addressable: a
    /// consumer that wants `cov("g.amplitude", "g.sigma")` looks up
    /// `idx_a = covariance_param_order.index("g.amplitude")` and
    /// `idx_s = covariance_param_order.index("g.sigma")`, then reads
    /// `covariance[idx_a][idx_s]`. The order is the solver's free-parameter
    /// order, which need not be the key order of `parameters`.
    ///
    /// `#[serde(default)]` keeps old JSON (without this field) deserialising to
    /// an empty `Vec` for back-compat.
    #[serde(default)]
    pub covariance_param_order: Vec<String>,
    /// Derived quantities of every `gaussian`, `lorentzian`, `pseudo_voigt`
    /// and `true_voigt` node, keyed `"<node_id>.<quantity>"` with quantity one
    /// of `area`, `fwhm`, `height`, and every quantity of
    /// [`FitGraphSpec::derived`], keyed by its name (see `spectrafit_models::derived` for the
    /// formulas and the pseudo-Voigt width convention). Computed once per fit
    /// from the final parameters and `covariance`. A quantity that is not
    /// finite has no entry; nodes of other kernels have none.
    ///
    /// Omitted from the JSON when empty; `#[serde(default)]` reads old JSON
    /// without it as empty.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub derived: BTreeMap<String, DerivedQuantitySpec>,
    /// The near-fold margin `k` the standard errors in `derived` were
    /// withheld with: a free fold parameter within `k` of its own standard
    /// errors of its fold point withholds the quantity's standard error
    /// (`near_fold`). A declared test level, fixed in the engine (2.5). Set
    /// exactly when `derived` is not empty; omitted from the JSON when
    /// `None`, and `#[serde(default)]` reads old JSON without it as `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derived_fold_margin_se: Option<f64>,
    /// Typed stop reason of the solver run behind this result (see
    /// [`TerminationKind`]). Set by every solver path. `#[serde(default)]`
    /// reads old JSON without it as `None`; omitted from the JSON when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub termination: Option<TerminationKind>,
    /// The stationarity test of the LM-family post-fit as evaluated for this
    /// result (see [`StationaritySpec`]). `None` for fits without a free
    /// parameter. For `irls` it is measured at the weights recomputed from the
    /// returned residuals. When the reweighting stopped at its pass cap and
    /// this end point or the one of the pass before it is not stationary, the
    /// record is that of the non-stationary one, of both the one with the
    /// larger measure, so `stationary` is then `false`. A fit that one more
    /// pass confirmed keeps the record of the returned end point.
    /// `#[serde(default)]` reads old JSON without it as `None`; omitted from the
    /// JSON when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stationarity: Option<StationaritySpec>,
    /// The random-number stream of a stochastic solver (`"global"`): algorithm,
    /// seed, number of draws and whether the seed was drawn. `None` for
    /// the deterministic solvers. `#[serde(default)]` reads old JSON without it
    /// as `None`; omitted from the JSON when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rng: Option<RngRecordSpec>,
    /// The search of `solver="global"` that led to this result ([`GlobalAlgorithm`]); its random numbers
    /// are those of [`rng`](Self::rng). `None`, and left out of the JSON, for every other solver, for a fit without a free
    /// parameter, and in a result stored without it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub global_algorithm: Option<GlobalAlgorithm>,
    /// The distinct minima the refinements of `solver="global"` ended in, at most
    /// [`FitOptionsSpec::de_refine_top_k`] of them. The first is this result, the others follow by the value of
    /// what the fit minimises. Left out of the JSON when the options do not ask for them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub minima: Vec<SearchMinimumSpec>,
    /// Number of data points over all datasets, masked points included (the
    /// length of the per-point arrays). Set on every result the engine
    /// returns, masked request or not; `Option` only so that JSON written
    /// before it was always set still reads (as `None`), and omitted from the
    /// JSON then.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_points: Option<usize>,
    /// Number of data points the fit used (`n_points` minus the masked
    /// points; equal to `n_points` without a mask); `dof`, `chi2`, `aic` and
    /// `bic` are over these points, and `dof = max(n_points_used − n_free, 1)`.
    /// Set whenever `n_points` is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_points_used: Option<usize>,
    /// The request mask over all datasets in order, one entry per point
    /// (`true` = left out of the fit; `false` for every point of a dataset
    /// without a mask), echoed so that a stored result says exactly where its
    /// per-point arrays may be non-finite. Set only when the request masks at
    /// least one point (then `n_points_used < n_points`). A request without a
    /// mask, or whose masks are all `false`, has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask: Option<Vec<bool>>,
    /// The leverage `h_i` of every point over all datasets in order, the diagonal of
    /// `J_w(J_wᵀJ_w)⁺J_wᵀ` with [`jacobian`](Self::jacobian) as `J_w`. They add up to
    /// [`numerical_rank`](Self::numerical_rank), except that a parameter on a bound counts by its column here
    /// and not by its bound. Zero at a masked point.
    ///
    /// Set only when [`FitOptionsSpec::return_leverage`] asks for it and the Jacobian is finite; omitted
    /// from the JSON otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leverage: Option<Vec<f64>>,
    /// The derivatives `∂ŷ_i/∂θ_c / σ_i` at the parameters of the result, one row per point over all
    /// datasets in order and one column per entry of
    /// [`covariance_param_order`](Self::covariance_param_order), ties included. `σ_i` is the given
    /// `sigma`, for [`NoiseModelKind::Poisson`] the root of the curve, else the estimated scale of the dataset
    /// ([`DatasetSliceSpec::noise_scale`]), else 1; the robust weights of `irls` are not in it. The row
    /// of a masked point is zero.
    ///
    /// Set only when [`FitOptionsSpec::return_jacobian`] asks for it and every derivative is finite;
    /// omitted from the JSON otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jacobian: Option<Vec<Vec<f64>>>,
    /// Typed warnings about this result (e.g. a clamped `dof`). Omitted from
    /// the JSON when empty; `#[serde(default)]` reads old JSON as empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<ResultWarningSpec>,
}

impl FitResultSpec {
    /// The names of the statistics that are not finite, in the order of
    /// [`diagnostics_unavailable`](Self::diagnostics_unavailable).
    #[must_use]
    pub fn unavailable_statistics(&self) -> Vec<String> {
        [
            ("chi2", self.chi2),
            ("reduced_chi2", self.reduced_chi2),
            ("aic", self.aic),
            ("bic", self.bic),
            ("r_squared", self.r_squared),
            ("rss", self.rss),
        ]
        .into_iter()
        .filter(|(_, value)| !value.is_finite())
        .map(|(name, _)| name.to_owned())
        .collect()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// BandsSpec
// ---------------------------------------------------------------------------

/// The distribution whose quantile gives the half-width of a band.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum QuantileFamily {
    /// The standard normal distribution: the noise level is known.
    Normal,
    /// Student's t distribution with the `dof` of the result: it was estimated from the residuals.
    T,
}

/// A fitted curve with the standard errors for its bands. A band is `curve ± factor·σ` with one of the two.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct BandsSpec {
    /// The probability of the band.
    pub level: f64,
    /// The distribution of [`factor`](Self::factor).
    pub quantile: QuantileFamily,
    /// The two-sided quantile at [`level`](Self::level): the half-width in standard errors.
    pub factor: f64,
    /// Degrees of freedom of the fit ([`FitResultSpec::dof`]).
    pub dof: i64,
    /// Whether the covariance rests on a noise level estimated from the residuals, and not on a
    /// given `sigma` alone.
    pub covariance_scaled: bool,
    /// The curve at each point.
    #[serde(deserialize_with = "deser_values")]
    pub curve: Vec<f64>,
    /// The standard error of the curve at each point; not a number where it does not exist.
    #[serde(deserialize_with = "deser_values")]
    pub sigma_f: Vec<f64>,
    /// That of a new measurement at each point, `None` when its noise level is not known.
    pub sigma_prediction: Option<Vec<f64>>,
}

// ---------------------------------------------------------------------------
// DescriptionSpec
// ---------------------------------------------------------------------------

/// One problem of a request, as a caller corrects it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ProblemSpec {
    /// The key of the problem ([`SpecErrorKind::as_str`](crate::SpecErrorKind::as_str)).
    pub kind: String,
    /// The id of the node it is about, if it is about one.
    pub node: Option<String>,
    /// The name of the parameter it is about, if it is about one.
    pub param: Option<String>,
    /// What is wrong, for a person.
    pub message: String,
}

/// What a fit of a graph would do, worked out from the shape of its data alone.
///
/// With [`problems`](Self::problems) the request cannot be fitted, and every other field is
/// empty or `None`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct DescriptionSpec {
    /// Why the request cannot be fitted; empty when it can.
    pub problems: Vec<ProblemSpec>,
    /// The solver that would run, a value of `FitOptionsSpec.solver` other than `auto`.
    pub solver: Option<String>,
    /// Why this solver runs.
    pub solver_reason: Option<String>,
    /// How the Jacobian would be computed.
    pub jacobian_kind: Option<JacobianMode>,
    /// Why it would be computed like that.
    pub jacobian_reason: Option<String>,
    /// The free parameters in the order of `FitResultSpec.covariance_param_order`.
    pub free_order: Vec<String>,
    /// Points less free parameters, at least 1, as `FitResultSpec.dof`.
    pub dof: Option<i64>,
    /// Coordinates per point the models read; `None` for a graph without nodes.
    pub n_dims: Option<usize>,
    /// Points over all datasets.
    pub n_points: Option<usize>,
    /// What the statistics of the result would assume about the noise.
    pub noise_model: Option<NoiseModelKind>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parameter_spec_null_min_max() {
        let json = r#"{"value":1.0,"min":null,"max":null,"vary":true}"#;
        let p: ParameterSpec = serde_json::from_str(json).unwrap();
        assert!(
            p.min.is_infinite() && p.min < 0.0,
            "min should be NEG_INFINITY"
        );
        assert!(p.max.is_infinite() && p.max > 0.0, "max should be INFINITY");
    }

    #[test]
    fn parameter_spec_finite_bounds() {
        let json = r#"{"value":1.0,"min":0.0,"max":10.0,"vary":true}"#;
        let p: ParameterSpec = serde_json::from_str(json).unwrap();
        assert_eq!(p.min, 0.0);
        assert_eq!(p.max, 10.0);
    }

    #[test]
    fn parameter_spec_roundtrip_inf_as_null() {
        let p = ParameterSpec {
            value: 1.0,
            min: f64::NEG_INFINITY,
            max: f64::INFINITY,
            vary: true,
            expr: None,
            scale: None,
        };
        let json = serde_json::to_string(&p).unwrap();
        assert!(
            json.contains("\"min\":null"),
            "min should serialise as null"
        );
        assert!(
            json.contains("\"max\":null"),
            "max should serialise as null"
        );
    }

    #[test]
    fn model_type_str_roundtrip() {
        let json = r#""gaussian""#;
        let mt: ModelTypeStr = serde_json::from_str(json).unwrap();
        assert_eq!(mt, ModelTypeStr::Gaussian);
        let out = serde_json::to_string(&mt).unwrap();
        assert_eq!(out, r#""gaussian""#);
    }

    /// `ModelTypeStr::as_str()` returns the canonical wire-format string and
    /// must agree with serde's serialization for every variant. The two duplicate
    /// `model_type_to_str` match tables in `spectrafit-graph::compiler` and
    /// `spectrafit-varpro::lib` collapse into a single call to this method, so
    /// adding a new variant must update one match arm here (not three across
    /// crates) — and this test catches drift between `as_str` and the serde
    /// rename automatically. Anti-regression for the Vista-platform audit's
    /// "ModelTypeStr drift risk" seam.
    #[test]
    fn model_type_as_str_matches_serde_wire_for_every_variant() {
        // Iterate the single enumeration source generated by `model_manifest!`
        // (`ModelTypeStr::ALL`). There is no hand-maintained variant list here
        // to drift — a new manifest row joins `ALL` automatically, and
        // `VARIANT_COUNT == ALL.len()` by construction.
        for variant in ModelTypeStr::ALL {
            let wire = serde_json::to_string(variant).unwrap();
            let trimmed = wire.trim_matches('"');
            assert_eq!(
                variant.as_str(),
                trimmed,
                "as_str() must equal the serde wire format for {variant:?}",
            );
        }
    }

    #[test]
    fn measurement_input_single() {
        let json = r#"{"x":[[0.0,1.0]],"y":[2.0,3.0]}"#;
        let input: MeasurementInput = serde_json::from_str(json).unwrap();
        let v = input.into_vec();
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].y.len(), 2);
    }

    #[test]
    fn measurement_input_multi() {
        let json = r#"[{"x":[[0.0]],"y":[1.0]},{"x":[[2.0]],"y":[3.0]}]"#;
        let input: MeasurementInput = serde_json::from_str(json).unwrap();
        let v = input.into_vec();
        assert_eq!(v.len(), 2);
    }

    /// Build a minimal, valid `FitResultSpec` for serde tests.
    fn minimal_fit_result(condition_number: Option<f64>) -> FitResultSpec {
        FitResultSpec {
            operators: Default::default(),
            ode_solves: Default::default(),
            relations: Default::default(),
            shared_parameters: Default::default(),
            leverage: None,
            jacobian: None,
            global_algorithm: None,
            bandwidth: None,
            kappa_lower_bound: None,
            minima: Vec::new(),
            regularisation: None,
            schema_version: "0.1".into(),
            parameters: BTreeMap::new(),
            covariance: None,
            chi2: 0.0,
            rss: 0.0,
            noise_model: None,
            reduced_chi2: 0.0,
            residual_variance: None,
            r_squared: 1.0,
            dof: 1,
            aic: 0.0,
            bic: 0.0,
            diagnostics_unavailable: Vec::new(),
            n_iter: 0,
            n_func_evals: None,
            n_jac_evals: None,
            success: true,
            message: "converged".into(),
            best_fit: vec![],
            residuals: vec![],
            init_fit: vec![],
            components: BTreeMap::new(),
            dataset_slices: None,
            condition_number,
            numerical_rank: None,
            n_de_generations: None,
            cost_history: Vec::new(),
            gradient_norm_history: Vec::new(),
            params_history: Vec::new(),
            iterations: Vec::new(),
            covariance_param_order: Vec::new(),
            derived: BTreeMap::new(),
            derived_fold_margin_se: None,
            termination: None,
            stationarity: None,
            rng: None,
            n_points: None,
            n_points_used: None,
            mask: None,
            warnings: Vec::new(),
        }
    }

    fn dataset(y: &[f64], sigma: Option<&[f64]>) -> MeasurementSpec {
        MeasurementSpec {
            schema_version: None,
            x: vec![vec![0.0; y.len()]],
            y: y.to_vec(),
            sigma: sigma.map(<[f64]>::to_vec),
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        }
    }

    /// | datasets with σ | model |
    /// |---|---|
    /// | none (or no dataset) | `scale_from_residuals` |
    /// | some | `partial_sigma` |
    /// | all | `known_sigma` |
    #[test]
    fn noise_model_follows_which_datasets_carry_sigma() {
        use NoiseModelKind as N;
        let with = || dataset(&[1.0], Some(&[0.5]));
        let without = || dataset(&[1.0], None);
        for (datasets, want) in [
            (vec![], N::ScaleFromResiduals),
            (vec![without()], N::ScaleFromResiduals),
            (vec![without(), without()], N::ScaleFromResiduals),
            (vec![with(), without()], N::PartialSigma),
            (vec![without(), with()], N::PartialSigma),
            (vec![with(), with(), without()], N::PartialSigma),
            (vec![with()], N::KnownSigma),
            (vec![with(), with()], N::KnownSigma),
        ] {
            assert_eq!(N::of(&datasets), want, "{} datasets", datasets.len());
        }
    }

    #[test]
    fn noise_model_wire_strings_round_trip() {
        for kind in NoiseModelKind::ALL {
            let json = serde_json::to_string(&kind).unwrap();
            assert_eq!(json, format!("\"{}\"", kind.as_str()));
            assert_eq!(serde_json::from_str::<NoiseModelKind>(&json).unwrap(), kind);
        }
        assert!(serde_json::from_str::<NoiseModelKind>("\"sigma\"").is_err());
    }

    /// Residuals 1, −2 and 4 with σ 0.5, 1 and 8: the weighted terms are 4, 4
    /// and 0.25. Only a σ known at every point weights the sum.
    #[test]
    fn chi2_is_weighted_for_a_known_sigma_only() {
        let datasets = [
            dataset(&[1.0, 4.0], Some(&[0.5, 1.0])),
            dataset(&[0.0], Some(&[8.0])),
        ];
        let best_fit = [2.0, 2.0, 4.0];
        assert_eq!(residual_sum_of_squares(&datasets, &best_fit), 21.0);
        assert_eq!(NoiseModelKind::KnownSigma.chi2(&datasets, &best_fit), 8.25);
        for kind in [
            NoiseModelKind::ScaleFromResiduals,
            NoiseModelKind::PartialSigma,
        ] {
            assert_eq!(kind.chi2(&datasets, &best_fit), 21.0);
        }
    }

    /// A result stored without `rss` and `noise_model` still loads; a `null`
    /// RSS reads as NaN, like the other statistics.
    #[test]
    fn a_result_without_rss_and_noise_model_still_loads() {
        let mut stored = serde_json::to_value(minimal_fit_result(None)).unwrap();
        stored["rss"] = serde_json::Value::Null;
        let back: FitResultSpec = serde_json::from_value(stored.clone()).unwrap();
        assert!(back.rss.is_nan());
        stored.as_object_mut().unwrap().remove("rss");
        let back: FitResultSpec = serde_json::from_value(stored).unwrap();
        assert!(back.rss.is_nan());
        assert_eq!(back.noise_model, None);
    }

    /// Every kind that names parameters lists them in `parameters`, in the order
    /// of its message, and the message is the text of the earlier releases.
    #[test]
    fn warnings_list_the_parameters_their_message_names() {
        let keys = ["b.center", "a.sigma"];
        for (warning, message) in [
            (
                ResultWarningSpec::parameters_at_bound(&keys),
                "parameters at a bound: b.center, a.sigma; the bound is binding, these parameters \
                 have no standard error, and the other uncertainties are conditional on them",
            ),
            (
                ResultWarningSpec::parameters_unidentified(&keys),
                "parameters not determined by the data at working precision: b.center, a.sigma; \
                 their standard errors are missing or carry no correct digit",
            ),
            (
                ResultWarningSpec::robust_scale_collapsed(&keys),
                "exact fit: the robust scale vanishes against the spread of the data or of the \
                 residuals, so no robust covariance exists: b.center, a.sigma; their standard \
                 errors are withheld",
            ),
            (
                ResultWarningSpec::covariance_ill_conditioned(&keys),
                "the covariance cannot be computed to working precision: b.center, a.sigma; \
                 their standard errors are missing or not reliable",
            ),
        ] {
            let warning = warning.expect("two parameters");
            assert_eq!(warning.message, message);
            assert_eq!(warning.parameters, keys);
        }
        let clamped = ResultWarningSpec::dof_clamped(3, 3).expect("clamped");
        assert!(clamped.parameters.is_empty());
    }

    #[test]
    fn a_warning_stored_without_parameters_still_loads() {
        let stored = r#"{"kind":"parameter_poorly_determined","message":"m"}"#;
        let warning: ResultWarningSpec = serde_json::from_str(stored).unwrap();
        assert_eq!(warning.kind, ResultWarningKind::ParameterPoorlyDetermined);
        assert!(warning.parameters.is_empty());
        let json = serde_json::to_string(&warning).unwrap();
        assert!(
            json.ends_with(r#""message":"m","parameters":[]}"#),
            "{json}"
        );
    }

    #[test]
    fn parameters_unidentified_warning_names_the_keys() {
        assert!(ResultWarningSpec::parameters_unidentified(&[]).is_none());
        let w =
            ResultWarningSpec::parameters_unidentified(&["b.center", "b.sigma"]).expect("named");
        assert_eq!(w.kind, ResultWarningKind::ParameterUnidentified);
        assert!(w.message.contains("b.center, b.sigma"), "{}", w.message);
        let json = serde_json::to_string(&w).unwrap();
        assert!(
            json.contains("\"kind\":\"parameter_unidentified\""),
            "{json}"
        );
        let back: ResultWarningSpec = serde_json::from_str(&json).unwrap();
        assert_eq!(back, w);
    }

    #[test]
    fn robust_scale_collapsed_warning_names_the_scale_and_the_keys() {
        assert!(ResultWarningSpec::robust_scale_collapsed(&[]).is_none());
        let w =
            ResultWarningSpec::robust_scale_collapsed(&["g.amplitude", "g.center"]).expect("named");
        assert_eq!(w.kind, ResultWarningKind::CovarianceIllConditioned);
        assert!(
            w.message.starts_with(
                "exact fit: the robust scale vanishes against the spread of the data or of the \
                 residuals, so no robust covariance exists: "
            ),
            "{}",
            w.message
        );
        assert!(
            w.message.contains(": g.amplitude, g.center;"),
            "{}",
            w.message
        );
    }

    #[test]
    fn covariance_ill_conditioned_warning_names_the_keys() {
        assert!(ResultWarningSpec::covariance_ill_conditioned(&[]).is_none());
        let w = ResultWarningSpec::covariance_ill_conditioned(&["g.amplitude", "bg.slope"])
            .expect("named");
        assert_eq!(w.kind, ResultWarningKind::CovarianceIllConditioned);
        assert!(
            w.message.contains(": g.amplitude, bg.slope;"),
            "{}",
            w.message
        );
        let json = serde_json::to_string(&w).unwrap();
        assert!(
            json.contains("\"kind\":\"covariance_ill_conditioned\""),
            "{json}"
        );
        let back: ResultWarningSpec = serde_json::from_str(&json).unwrap();
        assert_eq!(back, w);
    }

    /// A covariance on the identifiable subspace has `NaN` rows and columns:
    /// they are written as `null` and read back as `NaN`, every other entry
    /// unchanged; a missing or `null` covariance reads as `None`.
    #[test]
    fn covariance_null_entries_round_trip_as_nan() {
        let mut r = minimal_fit_result(None);
        r.covariance = Some(vec![vec![0.25, f64::NAN], vec![f64::NAN, f64::NAN]]);
        let json = serde_json::to_string(&r).unwrap();
        assert!(
            json.contains("\"covariance\":[[0.25,null],[null,null]]"),
            "{json}"
        );
        let back: FitResultSpec = serde_json::from_str(&json).unwrap();
        let cov = back.covariance.expect("covariance");
        assert_eq!(cov[0][0], 0.25);
        assert!(cov[0][1].is_nan() && cov[1][0].is_nan() && cov[1][1].is_nan());
        r.covariance = None;
        let json = serde_json::to_string(&r).unwrap();
        let back: FitResultSpec = serde_json::from_str(&json).unwrap();
        assert!(back.covariance.is_none());
        let mut v: serde_json::Value = serde_json::from_str(&json).unwrap();
        v.as_object_mut().unwrap().remove("covariance");
        let back: FitResultSpec = serde_json::from_value(v).unwrap();
        assert!(back.covariance.is_none());
    }

    #[test]
    fn dof_clamped_warning_only_below_one_dof() {
        assert!(ResultWarningSpec::dof_clamped(4, 3).is_none());
        let w = ResultWarningSpec::dof_clamped(3, 3).expect("clamped");
        assert_eq!(w.kind, ResultWarningKind::DofClamped);
        assert!(w.message.contains("3 points used"), "{}", w.message);
        assert!(ResultWarningSpec::dof_clamped(0, 2).is_some());
        let json = serde_json::to_string(&w).unwrap();
        assert!(json.contains("\"kind\":\"dof_clamped\""), "{json}");
        let mut r = minimal_fit_result(None);
        assert!(!serde_json::to_string(&r).unwrap().contains("warnings"));
        r.warnings = vec![w.clone()];
        let back: FitResultSpec =
            serde_json::from_str(&serde_json::to_string(&r).unwrap()).unwrap();
        assert_eq!(back.warnings, vec![w]);
    }

    /// `condition_number` round-trips through JSON when present.
    #[test]
    fn fit_result_condition_number_roundtrip_some() {
        let r = minimal_fit_result(Some(42.5));
        let json = serde_json::to_string(&r).unwrap();
        assert!(
            json.contains("\"condition_number\":42.5"),
            "condition_number should serialise: {json}"
        );
        let back: FitResultSpec = serde_json::from_str(&json).unwrap();
        assert_eq!(back.condition_number, Some(42.5));
    }

    /// Back-compat: JSON without a `condition_number` key deserialises to `None`.
    #[test]
    fn fit_result_condition_number_roundtrip_back_compat() {
        // Serialise a result whose condition_number is None, then strip nothing:
        // a None still emits `"condition_number":null`, so also test legacy JSON
        // that omits the key entirely.
        let r = minimal_fit_result(None);
        let json = serde_json::to_string(&r).unwrap();
        let back: FitResultSpec = serde_json::from_str(&json).unwrap();
        assert_eq!(back.condition_number, None);

        // Legacy JSON produced before the field existed: key absent entirely.
        let legacy = r#"{
            "schema_version":"0.1","parameters":{},"covariance":null,
            "chi2":0.0,"reduced_chi2":0.0,"r_squared":1.0,"dof":1,
            "aic":0.0,"bic":0.0,"n_iter":0,"success":true,"message":"converged",
            "best_fit":[],"residuals":[],"init_fit":[],"components":{}
        }"#;
        let back_legacy: FitResultSpec = serde_json::from_str(legacy).unwrap();
        assert_eq!(
            back_legacy.condition_number, None,
            "legacy JSON without the field must default to None"
        );
        assert!(
            back_legacy.covariance_param_order.is_empty(),
            "legacy JSON without covariance_param_order must default to empty vec"
        );
    }

    /// `covariance_param_order` is populated in current JSON and round-trips.
    #[test]
    fn fit_result_null_statistics_read_as_nan() {
        // A fit that stopped on a non-finite model writes its statistics as
        // `null`; they read back as NaN, and a number still reads as itself.
        let json = r#"{
            "schema_version":"0.1","parameters":{},"covariance":null,
            "chi2":null,"reduced_chi2":null,"r_squared":null,"dof":1,
            "aic":null,"bic":2.5,"n_iter":0,"success":false,"message":"numerical_error",
            "best_fit":[],"residuals":[],"init_fit":[],"components":{},
            "dataset_slices":[{"label":null,"n_points":0,"best_fit":[],"residuals":[],"chi2":null}]
        }"#;
        let back: FitResultSpec = serde_json::from_str(json).unwrap();
        for v in [back.chi2, back.reduced_chi2, back.r_squared, back.aic] {
            assert!(v.is_nan(), "null must read as NaN, got {v}");
        }
        assert_eq!(back.bic, 2.5);
        // And NaN is written as null again.
        let text = serde_json::to_string(&back).unwrap();
        assert!(text.contains("\"chi2\":null"), "{text}");
        assert!(text.contains("\"bic\":2.5"), "{text}");
        assert!(back.dataset_slices.expect("slices")[0].chi2.is_nan());
    }

    /// An array value that is not finite is written as `null` and reads back as NaN; the finite
    /// ones beside it are unchanged. Anything else in its place is still refused.
    #[test]
    fn fit_result_null_array_values_read_as_nan() {
        let json = r#"{
            "schema_version":"0.2","parameters":{},"covariance":null,
            "chi2":1.0,"reduced_chi2":1.0,"r_squared":0.5,"dof":1,
            "aic":1.0,"bic":2.5,"n_iter":1,"success":true,"message":"converged",
            "best_fit":[null,1.5],"residuals":[null,2.5],"init_fit":[null,3.5],
            "components":{"m":[null,4.5]},"gradient_norm_history":[null,5.5],
            "dataset_slices":[{"label":null,"n_points":2,"best_fit":[null,6.5],
                               "residuals":[null,7.5],"chi2":1.0}]
        }"#;
        let back: FitResultSpec = serde_json::from_str(json).unwrap();
        let slice = &back.dataset_slices.as_ref().expect("slices")[0];
        for (values, second) in [
            (&back.best_fit, 1.5),
            (&back.residuals, 2.5),
            (&back.init_fit, 3.5),
            (&back.components["m"], 4.5),
            (&back.gradient_norm_history, 5.5),
            (&slice.best_fit, 6.5),
            (&slice.residuals, 7.5),
        ] {
            assert!(values[0].is_nan(), "null must read as NaN, got {values:?}");
            assert_eq!(values[1..], [second]);
        }
        let text = serde_json::to_string(&back).unwrap();
        assert_eq!(text.matches("[null,").count(), 7, "{text}");

        let wrong = json.replacen("[null,1.5]", "[\"1\",1.5]", 1);
        assert!(serde_json::from_str::<FitResultSpec>(&wrong).is_err());
        let missing = json.replacen("\"best_fit\":[null,1.5],", "", 1);
        let e = serde_json::from_str::<FitResultSpec>(&missing).unwrap_err();
        assert!(e.to_string().contains("missing field `best_fit`"), "{e}");
    }

    #[test]
    fn fit_result_covariance_param_order_roundtrip() {
        let mut r = minimal_fit_result(None);
        r.covariance_param_order = vec!["g.amplitude".into(), "g.sigma".into()];
        let json = serde_json::to_string(&r).unwrap();
        assert!(
            json.contains("\"covariance_param_order\":[\"g.amplitude\",\"g.sigma\"]"),
            "covariance_param_order should serialise as ordered array: {json}"
        );
        let back: FitResultSpec = serde_json::from_str(&json).unwrap();
        assert_eq!(back.covariance_param_order, vec!["g.amplitude", "g.sigma"]);
    }

    /// Every `TerminationKind` serialises to its `as_str` key; the ten keys
    /// are distinct and an unknown key is rejected.
    #[test]
    fn termination_kind_wire_keys_are_the_closed_set() {
        let mut keys = std::collections::BTreeSet::new();
        for kind in TerminationKind::ALL {
            let wire = serde_json::to_string(&kind).unwrap();
            assert_eq!(wire.trim_matches('"'), kind.as_str());
            let back: TerminationKind = serde_json::from_str(&wire).unwrap();
            assert_eq!(back, kind);
            keys.insert(kind.as_str());
        }
        let expected: std::collections::BTreeSet<&str> = [
            "converged_gtol",
            "converged_ftol",
            "converged_xtol",
            "residuals_zero",
            "converged_at_floor",
            "budget_exhausted",
            "not_converged",
            "numerical_error",
            "no_improvement",
            "cancelled",
        ]
        .into_iter()
        .collect();
        assert_eq!(keys, expected);
        assert!(serde_json::from_str::<TerminationKind>("\"max_iterations\"").is_err());
    }

    /// `termination` and `stationarity` are omitted when `None`, round-trip
    /// when set, and old JSON without them reads as `None`.
    #[test]
    fn fit_result_termination_and_stationarity_roundtrip() {
        let mut r = minimal_fit_result(None);
        let json = serde_json::to_string(&r).unwrap();
        assert!(!json.contains("termination") && !json.contains("stationarity"));
        r.termination = Some(TerminationKind::BudgetExhausted);
        r.stationarity = Some(StationaritySpec {
            gn_decrease_rel: None,
            tolerance: 1e-6,
            zero_residual: false,
            stationary: false,
        });
        let json = serde_json::to_string(&r).unwrap();
        assert!(
            json.contains("\"termination\":\"budget_exhausted\""),
            "{json}"
        );
        assert!(json.contains("\"gn_decrease_rel\":null"), "{json}");
        let back: FitResultSpec = serde_json::from_str(&json).unwrap();
        assert_eq!(back.termination, r.termination);
        assert_eq!(back.stationarity, r.stationarity);
    }

    // ── FitOptionsSpec.jacobian ───────────────────────────────────────────────

    /// A payload written before the `jacobian` field existed still
    /// deserializes, and the missing field means the analytic Jacobian.
    #[test]
    fn fit_options_without_jacobian_field_defaults_to_analytic() {
        let json = r#"{"solver":"lm","max_iterations":200,"tolerance":1e-8}"#;
        let opts: FitOptionsSpec = serde_json::from_str(json).unwrap();
        assert_eq!(opts.jacobian, JacobianMode::Analytic);
    }

    /// The default tolerance is 1e-12; a positive tolerance is used as given,
    /// a zero, negative or NaN one falls back to the default.
    #[test]
    fn the_effective_tolerance_falls_back_to_the_default() {
        assert_eq!(FitOptionsSpec::DEFAULT_TOLERANCE, 1e-12);
        assert_eq!(FitOptionsSpec::default().tolerance, 1e-12);
        let with = |tolerance: f64| FitOptionsSpec {
            tolerance,
            ..FitOptionsSpec::default()
        };
        assert_eq!(with(1e-6).effective_tolerance(), 1e-6);
        assert_eq!(
            with(f64::MIN_POSITIVE).effective_tolerance(),
            f64::MIN_POSITIVE
        );
        for t in [0.0, -1e-6, f64::NAN] {
            assert_eq!(with(t).effective_tolerance(), 1e-12, "{t}");
        }
    }

    /// `FitOptionsSpec::default()` (the Rust mirror of `FitOptions()`) is analytic.
    #[test]
    fn fit_options_default_is_analytic() {
        assert_eq!(FitOptionsSpec::default().jacobian, JacobianMode::Analytic);
        assert_eq!(JacobianMode::default(), JacobianMode::Analytic);
    }

    /// Both modes serialise to their snake_case wire strings and round-trip.
    #[test]
    fn fit_options_jacobian_round_trips_both_modes() {
        for (mode, wire) in [
            (JacobianMode::Analytic, "analytic"),
            (JacobianMode::FiniteDifference, "finite_difference"),
        ] {
            let opts = FitOptionsSpec {
                jacobian: mode,
                ..FitOptionsSpec::default()
            };
            let json = serde_json::to_string(&opts).unwrap();
            assert!(
                json.contains(&format!("\"jacobian\":\"{wire}\"")),
                "jacobian must serialise as {wire}: {json}"
            );
            let back: FitOptionsSpec = serde_json::from_str(&json).unwrap();
            assert_eq!(back.jacobian, mode);
        }
    }

    /// An unknown mode string is rejected instead of silently meaning analytic.
    #[test]
    fn fit_options_unknown_jacobian_mode_is_rejected() {
        let json = r#"{"solver":"lm","max_iterations":200,"tolerance":1e-8,"jacobian":"numeric"}"#;
        assert!(serde_json::from_str::<FitOptionsSpec>(json).is_err());
    }
}
