//! spectrafit-models — analytical model kernels with exact Jacobians.
#![warn(missing_docs)]

pub(crate) mod faddeeva;
pub(crate) mod math_backend;

/// Asymmetric IR band (Gaussian × logistic sigmoid).
pub mod asym_ir;
/// Baselines of a spectrum that need no model of its peaks.
pub mod baselines;
/// Backgrounds that are linear in every coefficient: Chebyshev series, cubic B-splines and
/// a polynomial surface.
pub mod basis;
/// Breit-Wigner-Fano resonance.
pub mod breit_wigner;
/// Cauchy refractive-index dispersion (`a + b/x² + c/x⁴`).
pub mod cauchy_dispersion;
/// Glitches of a spectrum: points far off the median of their neighbours.
pub mod deglitch;
/// Derived peak quantities (height, area, FWHM) with gradients.
pub mod derived;
/// Doniach–Šunjić asymmetric core-level lineshape (XPS).
pub mod doniach;
/// Hermitian eigen-decomposition with derivatives that hold at degenerate levels.
pub mod eigh;
/// Exponentially-modified Gaussian (asymmetric tailing peak).
pub mod emg;
/// Exponential decay convolved with a second one, and its integral.
pub mod exp_conv_exp;
/// The exponentially-modified Gaussian with a tail to low `x`, and the integral of `emg`.
pub mod exp_gaussian_forms;
/// Exponential over a line (NIST StRD Chwirut1, Chwirut2):
/// `exp(−rate·x) / (den_const + den_lin·x)`.
pub mod exp_over_linear;
/// Exponential decay and double-exponential models.
pub mod exponential;
/// Fano resonance lineshape model.
pub mod fano;
/// Gaussian peak model with exact Jacobian.
pub mod gaussian;
/// Axis-aligned 2-D Gaussian peak model (n_dims == 2).
pub mod gaussian2d;
/// 2-D Gaussian with correlated axes.
pub mod gaussian2d_corr;
/// Axis-aligned N-D Gaussian peak model (parametric dimensionality).
pub mod gaussian_nd;
/// Generalised logistic / Richards curve (NIST StRD Rat42, Rat43):
/// `amplitude / (1 + exp(shift − rate·x))^(1/shape)`.
pub mod generalised_logistic;
/// Driven damped harmonic-oscillator IR absorption.
pub mod harmonic_ir;
/// Hill curve, a sigmoid over the logarithm of `x`.
pub mod hill;
/// Exponential decay behind a Gaussian instrument response.
pub mod irf_exp;
/// Name-keyed exact Jacobian of one kernel (`kernel_jacobian`).
pub mod jacobian_api;
/// Kinetics of any reaction order, from the numerical solution of the rate equations.
pub mod kinetic_ode;
/// First-order kinetics of several species behind a Gaussian instrument response.
pub mod kinetic_species;
/// Kohlrausch–Williams–Watts stretched exponential (`A·exp(−(x/τ)^β)`).
pub mod kww;
/// Log-normal peak (`A·exp(−(ln(x/c))²/(2σ²))` for x > 0).
pub mod log_normal;
/// Shifted natural logarithm.
pub mod logarithmic;
/// Lorentzian (Cauchy) peak model with exact Jacobian.
pub mod lorentzian;
/// Kowalik–Osborne rational function (NIST StRD MGH09):
/// `amplitude · (x² + num_lin·x) / (x² + den_lin·x + den_const)`.
pub mod mgh09_rational;
/// Moffat peak (`A / (((x−c)/σ)²+1)^β`).
pub mod moffat;
mod numdiff;
/// Which partial derivatives are asked for.
mod partials;
/// Lorentzian made asymmetric by post-collision interaction (`pci_approx`).
pub mod pci;
/// Pearson VII peak (`A / [1 + ((x−c)/σ)²·(2^{1/m}−1)]^m`).
pub mod pearson7;
/// Constant, linear and quadratic polynomial baseline models.
pub mod polynomial;
/// Power-law with offset: `amplitude · (offset + x)^(−1/shape)` (Bennett5 model).
pub mod power_law_offset;
/// Power-law saturation: `amplitude · (1 − (1 + rate·x/2)^(−2))` (Misra1b model).
pub mod power_saturation;
/// What the graph executor evaluates: the closed set of node kinds.
pub mod primitive;
/// Pseudo-Voigt (Gaussian/Lorentzian mixture) model.
pub mod pseudo_voigt;
/// Rational cubic over cubic, denominator constant pinned at 1 (NIST StRD
/// Kirby2, Hahn1, Thurber): `(a0+a1x+a2x²+a3x³) / (1+b1x+b2x²+b3x³)`.
pub mod rational_cubic;
mod reach;
/// A measured curve, scaled and moved.
pub mod reference;
/// Saturating exponential: `amplitude · (1 − exp(−rate · x))` (BoxBOD model).
pub mod saturating_exponential;
/// Sine wave.
pub mod sinusoid;
/// Skewed Gaussian (error-function-modulated asymmetry).
pub mod skewed_gaussian;
/// Split (asymmetric) Gaussian — different width each side (a.k.a. bi-Gaussian).
pub mod split_gaussian;
/// Split Pearson VII (split width + exponent each side).
pub mod split_pearson7;
/// Step-function models: arctan, tanh, and erfc variants.
pub mod step;
/// Student's-t peak (`A / (1+((x−c)/σ)²/ν)^((ν+1)/2)`).
pub mod students_t;
/// Tauc optical band-gap edge (`A·((x−e_gap)·H(x−e_gap))^p`).
pub mod tauc;
/// Jacobian-vector-product check for kernel tests (feature `testing`; the
/// crate's own unit tests always build it).
#[cfg(any(test, feature = "testing"))]
pub mod testing;
/// The test kit is part of the crate with the feature `testing`:
/// ```
/// use spectrafit_models::testing::{check_jvp, JvpCheck};
/// let gaussian = spectrafit_models::model_from_str("gaussian").unwrap();
/// let points = [vec![0.3], vec![1.0]];
/// assert!(check_jvp(gaussian.as_ref(), &points, &[2.0, 0.0, 1.0], &JvpCheck::default()).passed());
/// ```
#[cfg(all(doctest, feature = "testing"))]
mod check_jvp_exported {}
/// The test kit is no part of the crate without the feature `testing`:
/// ```compile_fail,E0432
/// use spectrafit_models::testing::check_jvp;
/// ```
#[cfg(all(doctest, not(feature = "testing")))]
mod check_jvp_exported {}
/// Pseudo-Voigt linear-mixture model (the `voigt`/`pseudo_voigt` key).
pub mod voigt;
/// True Voigt profile via the Faddeeva function (Gaussian ⊗ Lorentzian).
pub mod voigt_true;

pub use numdiff::{finite_difference, forward_step};
pub use partials::{Partials, Tangent};

use std::sync::Arc;

use crate::kinetic_ode::Network;
use crate::kinetic_species::Scheme;
use crate::reference::Table;
use spectrafit_types::{CoreError, ModelTypeStr};

/// Where the derivatives of a kernel come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DerivativeRule {
    /// A formula, accurate to rounding.
    Exact,
    /// Differences of the curve ([`finite_difference`]), accurate to about 1e-10.
    Difference,
}

impl DerivativeRule {
    /// The name in reports: `"analytic"` or `"finite_difference"`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "analytic",
            Self::Difference => "finite_difference",
        }
    }
}

/// A place where a curve is not smooth, see [`Model::breaks`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Break {
    /// Its coordinate.
    pub at: f64,
    /// Whether the slope grows without a bound beside it, as that of a square root does.
    pub steep: bool,
}

impl Break {
    /// A jump or a kink with a bounded slope on both sides.
    #[must_use]
    pub fn plain(at: f64) -> Self {
        Self { at, steep: false }
    }

    /// The start at `at` of a curve that grows with this `power` of the distance. Below 2 the slope of
    /// the curve or of a derivative has no bound there.
    #[must_use]
    pub fn of_power(at: f64, power: f64) -> Self {
        let smooth = power >= 2.0;
        Self { at, steep: !smooth }
    }
}

/// Core model trait implemented by every built-in kernel.
///
/// Convention: `x` is a coordinate slice.
/// - 1-D models expect `x.len() == 1` (i.e. `x[0]` is the scalar coordinate).
/// - n-D models declare `n_dims() > 1`.
pub trait Model: Send + Sync {
    /// Evaluate the model at coordinate `x` with the given `params`.
    ///
    /// # Preconditions
    ///
    /// Implementations index `params` and `x` by raw position and assume the
    /// caller has already validated arity (this keeps the per-point evaluation
    /// branch-free on the hot path). The caller MUST guarantee:
    /// - `params.len() == self.param_names().len()`
    /// - `x.len() >= self.n_dims()`
    ///
    /// # Panics
    ///
    /// Panics (index-out-of-bounds) if `params.len() < self.param_names().len()`
    /// or `x.len() < self.n_dims()`. Because the pyo3 binding crate calls these
    /// kernels on the hot path, a panic here would unwind across the FFI
    /// boundary — validate param/coordinate arity at graph-compile time so the
    /// kernel is only ever invoked well-formed.
    fn eval(&self, x: &[f64], params: &[f64]) -> f64;

    /// Hand every `∂f/∂p_j` at `x` to [`out.set(j, …)`](Partials::set), in the order of
    /// [`param_names`](Model::param_names). `out` knows which of them are asked for, and only
    /// those are computed.
    ///
    /// Every built-in kernel gives its exact derivative, accurate to rounding. Where the model
    /// is 0 for every parameter value, outside its domain, the derivative is 0; where it is NaN, so is
    /// every derivative. A kernel with two
    /// sides takes the side at its centre that [`eval`](Model::eval) takes. A kernel
    /// without a formula calls [`finite_difference`] here.
    ///
    /// # Preconditions / Panics
    ///
    /// Same arity contract as [`eval`](Model::eval), and `out` must have
    /// `param_names().len()` slots. A short one panics with an index-out-of-bounds.
    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>);

    /// All partials of [`jacobian_into`](Model::jacobian_into) in a new vector.
    ///
    /// No kernel overrides this, so that a kernel has one derivative and not two.
    fn jacobian(&self, x: &[f64], params: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; params.len()];
        self.jacobian_into(x, params, &mut Partials::all(&mut out));
        out
    }

    /// One length per parameter: the change of the parameter over which the curve changes.
    ///
    /// It is the width for a position or a width, and the parameter's own size for a
    /// height, a rate or an exponent, derived from `params` alone. The finite
    /// differences of [`finite_difference`] and `testing::check_jvp` take their
    /// step from it, and a fit measures the standard error of a parameter against it, except for
    /// the parameters [`linear_reach`](Model::linear_reach) lists.
    ///
    /// There is no default, so a kernel that states no lengths does not compile:
    ///
    /// ```compile_fail,E0046
    /// struct Line;
    /// impl spectrafit_models::Model for Line {
    ///     fn eval(&self, x: &[f64], p: &[f64]) -> f64 {
    ///         p[0] * x[0]
    ///     }
    ///     fn jacobian_into(&self, x: &[f64], _p: &[f64], out: &mut spectrafit_models::Partials<'_>) {
    ///         out.set(0, || x[0]);
    ///     }
    ///     fn linear_reach(&self, _p: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
    ///         vec![None]
    ///     }
    ///     fn derivative_rule(&self) -> spectrafit_models::DerivativeRule {
    ///         spectrafit_models::DerivativeRule::Exact
    ///     }
    ///     fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
    ///         vec!["slope".into()]
    ///     }
    /// }
    /// ```
    fn feature_scales(&self, params: &[f64]) -> Vec<f64>;

    /// For every parameter the curve is linear in (a height, an offset, a slope, a coefficient),
    /// how far the curve changes per unit of it; `None` for every other parameter.
    ///
    /// The value of such a parameter is no measure of its size, since 0 is an ordinary value.
    /// The range of the data divided by this number is one: 1 for a height, so that the
    /// size is the range of `y`, and the length of `axis` for a slope. `axis` holds the first
    /// coordinate of the data points.
    ///
    /// A feature that has a position is taken to lie on the axis, wherever `params` puts it.
    /// Its column in the Jacobian says how well the data see it and vanishes for a peak
    /// far outside, so a size made from it would grow with the standard error it has to be compared
    /// with. Only a kernel without a position of its own reads its column on `axis`.
    ///
    /// There is no default, so that a new kernel has to decide.
    fn linear_reach(&self, params: &[f64], axis: &[f64]) -> Vec<Option<f64>>;

    /// Where [`jacobian_into`](Model::jacobian_into) takes the derivatives from.
    ///
    /// There is no default: an author who falls back to differences has to say so.
    fn derivative_rule(&self) -> DerivativeRule;

    /// The parameters variable projection solves for, as positions in
    /// [`param_names`](Model::param_names); `None` keeps the kernel away from that solver.
    ///
    /// The curve has to be `Σ c_i · φ_i(x; other parameters)` over these positions, without a
    /// further term, so that it is 0 where they all are. Each of them has a reach in
    /// [`linear_reach`](Model::linear_reach). Naming them changes which solver `"auto"` takes,
    /// which is why a kernel is only offered once that was measured.
    fn varpro_columns(&self) -> Option<Vec<usize>> {
        None
    }

    /// The coordinate at which the curve jumps from 0 to a height, for a kernel with such an onset.
    ///
    /// There the curve has its height, so that a measurement that starts at the onset is described
    /// from its first point on. A sum over equally spaced points, such as a convolution, is only right
    /// to second order in their distance when it counts such a point by half, the mean of both
    /// sides; the operators of a graph do so.
    fn onset(&self, params: &[f64]) -> Option<f64> {
        let _ = params;
        None
    }

    /// The coordinates at which the curve, or its derivative over a parameter with an entry in
    /// `moves`, has a jump or a kink. The default is the [`onset`](Model::onset).
    ///
    /// Between two of them a curve on points that are moved by a small shift is smooth in that shift,
    /// which the operators of a graph use for points that are equally spaced up to their rounding. A kink
    /// of the slope in `x` alone does not count.
    fn breaks(&self, params: &[f64], moves: &[bool]) -> Vec<Break> {
        let _ = moves;
        self.onset(params).map(Break::plain).into_iter().collect()
    }

    /// Batch evaluation of a 1-D model: fill `out[i] = eval([xs[i]], params)`.
    ///
    /// **Only called when `n_dims() == 1`.**
    ///
    /// Default: per-point loop calling `eval()`.  Override to hoist
    /// loop-invariant constants (e.g. precompute `1/(2σ²)` once) and let LLVM
    /// eliminate redundant arithmetic across the slice.
    #[inline]
    fn eval_slice_into(&self, xs: &[f64], params: &[f64], out: &mut [f64]) {
        debug_assert_eq!(xs.len(), out.len());
        for (xi, slot) in xs.iter().zip(out.iter_mut()) {
            *slot = self.eval(std::slice::from_ref(xi), params);
        }
    }

    /// Whether the curve can be evaluated with `params` at all of `coords`, coordinates in
    /// point-major order.
    ///
    /// Asked before these points are evaluated or differentiated, so that [`eval`](Model::eval)
    /// needs no way to fail at a single point. A kernel that can be evaluated anywhere keeps
    /// the default; one that reads a table refuses a coordinate outside it here.
    ///
    /// # Errors
    /// [`CoreError::Eval`] that says what is outside of what.
    fn check(&self, coords: &[f64], params: &[f64]) -> Result<(), CoreError> {
        let _ = (coords, params);
        Ok(())
    }

    /// Batch Jacobian for a 1-D model: write `d(model)/d(params[j])` at `xs[i]` to
    /// `out[i * params.len() + j]` for every `j` with [`Tangent::Unit`]. `tangents` has one
    /// entry per parameter; the columns of the others keep what they hold.
    ///
    /// **Only called when `n_dims() == 1`.**
    ///
    /// Default: per-point loop calling `jacobian_into()`.  Override to hoist
    /// invariants (avoids recomputing `σ²` and the `exp()` argument for every
    /// point call).
    #[inline]
    fn jac_slice_into(&self, xs: &[f64], params: &[f64], tangents: &[Tangent], out: &mut [f64]) {
        debug_assert_eq!(xs.len() * tangents.len(), out.len());
        let rows = out.chunks_exact_mut(tangents.len().max(1));
        let tangents = partials::some_only(tangents);
        for (x, out) in xs.iter().zip(rows) {
            let x = std::slice::from_ref(x);
            self.jacobian_into(x, params, &mut Partials { tangents, out });
        }
    }

    /// Whether [`eval_slice_into`](Model::eval_slice_into) and
    /// [`jac_slice_into`](Model::jac_slice_into) give the bits of [`eval`](Model::eval) and
    /// [`jacobian_into`](Model::jacobian_into) at every point, whatever the other points of the slice.
    ///
    /// Where a caller asks for the points one by one, a kernel that says so is still given the slice,
    /// which spares it the work that is the same for every point. The default is the safe answer.
    fn slice_is_pointwise(&self) -> bool {
        false
    }

    /// Ordered parameter names, matching the layout expected by `eval` and `jacobian`.
    ///
    /// Returns an owned `Vec` of `Cow<'static, str>` so that runtime-generated
    /// models (e.g. `GaussianND{d}` with dynamic `center_0..center_{d-1}`) can
    /// produce their parameter names without requiring compile-time-static slices.
    /// For all built-in kernels with static names, every element is
    /// `Cow::Borrowed(&'static str)` — zero extra heap allocation.
    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>>;

    /// Number of coordinate dimensions consumed from `x`.  Defaults to 1.
    fn n_dims(&self) -> usize {
        1
    }
}

/// Canonical list of every model-type string [`model_from_str`] can construct.
///
/// **Derived from the single source of truth** — the
/// `model_manifest!`-generated `spectrafit_types::ModelTypeStr::ALL`, mapped
/// through `as_str()`. There is no second hand-maintained list to drift: adding
/// a model is one manifest row in `spectrafit-types` and one arm of [`kernel`].
///
/// Every entry has a [`kernel`], since that match covers every variant. Order follows
/// `ModelTypeStr::ALL` (consumers iterate it as a set, not by position).
pub fn all_model_types() -> &'static [&'static str] {
    use std::sync::LazyLock;
    static ALL: LazyLock<Vec<&'static str>> =
        LazyLock::new(|| ModelTypeStr::ALL.iter().map(|m| m.as_str()).collect());
    ALL.as_slice()
}

/// What a kernel needs beyond its type: everything a node states besides its parameters'
/// values.
///
/// A new kind of kernel adds its field here (the number of coordinates, a degree, a table) and
/// reads it in its arm of [`kernel`]; the callers that pass
/// `KernelArgs { ..KernelArgs::default() }` stay as they are.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct KernelArgs {
    /// Number of coordinates of a point, for a kernel without a fixed one.
    pub n_dims: Option<usize>,
    /// The curve of a [`ModelTypeStr::Reference`]. Without one its kernel is that of a built-in example,
    /// for code that builds every kernel by its name.
    pub table: Option<Arc<Table>>,
    /// The number of coefficients of a [`ModelTypeStr::Chebyshev`] and of knots of a
    /// [`ModelTypeStr::BSpline`]. Without it the kernel has 3.
    pub terms: Option<usize>,
    /// The steps between the species of a [`ModelTypeStr::KineticSpecies`]. Without them one species
    /// turns into a second, which decays.
    pub scheme: Option<Scheme>,
    /// The reactions of a [`ModelTypeStr::KineticOde`]. Without them one species turns into a second, of
    /// which two vanish together.
    pub network: Option<Network>,
}

impl KernelArgs {
    /// The arguments of a kernel whose points have `n_dims` coordinates.
    #[must_use]
    pub fn with_dims(n_dims: Option<usize>) -> Self {
        Self {
            n_dims,
            ..Self::default()
        }
    }

    /// The arguments of a kernel with `terms` coefficients or knots.
    #[must_use]
    pub fn with_terms(terms: usize) -> Self {
        Self {
            terms: Some(terms),
            ..Self::default()
        }
    }

    /// The arguments of a kernel with the kinetic `scheme`.
    #[must_use]
    pub fn with_scheme(scheme: Scheme) -> Self {
        Self {
            scheme: Some(scheme),
            ..Self::default()
        }
    }

    /// The arguments of a kernel with the reactions of `network`.
    #[must_use]
    pub fn with_network(network: Network) -> Self {
        Self {
            network: Some(network),
            ..Self::default()
        }
    }

    /// The arguments of a kernel that reads `table`.
    #[must_use]
    pub fn with_table(table: Table) -> Self {
        Self {
            table: Some(Arc::new(table)),
            ..Self::default()
        }
    }
}

/// The kernel of a model type: the one place where a type and its formula meet.
///
/// The match has no catch-all arm, so a type without a kernel does not compile.
///
/// # Errors
/// [`CoreError::Eval`] when `args` lacks what the kernel needs: the number of coordinates
/// of [`ModelTypeStr::GaussianNd`].
pub fn kernel(model_type: &ModelTypeStr, args: &KernelArgs) -> Result<Box<dyn Model>, CoreError> {
    Ok(match model_type {
        ModelTypeStr::Gaussian => Box::new(crate::gaussian::Gaussian),
        ModelTypeStr::Gaussian2D => Box::new(crate::gaussian2d::Gaussian2D),
        ModelTypeStr::GaussianNd => {
            let n_dims = args.n_dims.ok_or_else(|| {
                let kind = model_type.as_str();
                CoreError::Eval(format!("'{kind}' needs its number of coordinates"))
            })?;
            Box::new(crate::gaussian_nd::GaussianND::new(n_dims))
        }
        ModelTypeStr::Lorentzian => Box::new(crate::lorentzian::Lorentzian),
        ModelTypeStr::Voigt => Box::new(crate::voigt::Voigt),
        ModelTypeStr::Constant => Box::new(crate::polynomial::Constant),
        ModelTypeStr::Linear => Box::new(crate::polynomial::Linear),
        ModelTypeStr::Quadratic => Box::new(crate::polynomial::Quadratic),
        ModelTypeStr::Polynomial2 => Box::new(crate::polynomial::Polynomial2),
        ModelTypeStr::Chebyshev => Box::new(crate::basis::Chebyshev::new(args.terms.unwrap_or(3))),
        ModelTypeStr::BSpline => Box::new(crate::basis::BSpline::new(args.terms.unwrap_or(3))),
        ModelTypeStr::Poly2D => Box::new(crate::basis::Poly2D),
        ModelTypeStr::ArctanStep => Box::new(crate::step::ArctanStep),
        ModelTypeStr::TanhStep => Box::new(crate::step::TanhStep),
        ModelTypeStr::ErfcStep => Box::new(crate::step::ErfcStep),
        ModelTypeStr::PseudoVoigt => Box::new(crate::pseudo_voigt::PseudoVoigt),
        ModelTypeStr::Fano => Box::new(crate::fano::Fano),
        ModelTypeStr::DoubleExponential => Box::new(crate::exponential::DoubleExponential),
        ModelTypeStr::TrueVoigt => Box::new(crate::voigt_true::TrueVoigt),
        ModelTypeStr::SkewedGaussian => Box::new(crate::skewed_gaussian::SkewedGaussian),
        ModelTypeStr::ExpGaussian => Box::new(crate::emg::ExpGaussian),
        ModelTypeStr::DoniachSunjic => Box::new(crate::doniach::DoniachSunjic),
        ModelTypeStr::LogNormal => Box::new(crate::log_normal::LogNormal),
        ModelTypeStr::Pearson7 => Box::new(crate::pearson7::Pearson7),
        ModelTypeStr::SplitGaussian => Box::new(crate::split_gaussian::SplitGaussian),
        ModelTypeStr::Moffat => Box::new(crate::moffat::Moffat),
        ModelTypeStr::StudentsT => Box::new(crate::students_t::StudentsT),
        ModelTypeStr::SplitPearson7 => Box::new(crate::split_pearson7::SplitPearson7),
        ModelTypeStr::BreitWigner => Box::new(crate::breit_wigner::BreitWigner),
        ModelTypeStr::AsymIr => Box::new(crate::asym_ir::AsymIr),
        ModelTypeStr::HarmonicIr => Box::new(crate::harmonic_ir::HarmonicIr),
        ModelTypeStr::Tauc => Box::new(crate::tauc::Tauc),
        ModelTypeStr::CauchyDispersion => Box::new(crate::cauchy_dispersion::CauchyDispersion),
        ModelTypeStr::Kww => Box::new(crate::kww::Kww),
        ModelTypeStr::SaturatingExponential => {
            Box::new(crate::saturating_exponential::SaturatingExponential)
        }
        ModelTypeStr::PowerSaturation => Box::new(crate::power_saturation::PowerSaturation),
        ModelTypeStr::PowerLawOffset => Box::new(crate::power_law_offset::PowerLawOffset),
        ModelTypeStr::Mgh09Rational => Box::new(crate::mgh09_rational::Mgh09Rational),
        ModelTypeStr::RationalCubic => Box::new(crate::rational_cubic::RationalCubic),
        ModelTypeStr::GeneralisedLogistic => {
            Box::new(crate::generalised_logistic::GeneralisedLogistic)
        }
        ModelTypeStr::ExpOverLinear => Box::new(crate::exp_over_linear::ExpOverLinear),
        ModelTypeStr::PciApprox => Box::new(crate::pci::PciApprox),
        ModelTypeStr::ExpConvExp => Box::new(crate::exp_conv_exp::ExpConvExp),
        ModelTypeStr::KineticSpecies => {
            let scheme = args.scheme.clone().unwrap_or_default();
            Box::new(crate::kinetic_species::KineticSpecies::new(scheme))
        }
        ModelTypeStr::KineticOde => {
            let network = args.network.clone().unwrap_or_default();
            Box::new(crate::kinetic_ode::KineticOde::new(network))
        }
        ModelTypeStr::IrfExp => Box::new(crate::irf_exp::IrfExp),
        ModelTypeStr::ExpGaussianLeft => Box::new(crate::exp_gaussian_forms::ExpGaussianLeft),
        ModelTypeStr::ExpConvExpStep => Box::new(crate::exp_conv_exp::ExpConvExpStep),
        ModelTypeStr::ExpGaussianStep => Box::new(crate::exp_gaussian_forms::ExpGaussianStep),
        ModelTypeStr::Hill => Box::new(crate::hill::Hill),
        ModelTypeStr::Logarithmic => Box::new(crate::logarithmic::Logarithmic),
        ModelTypeStr::Reference => {
            Box::new(crate::reference::Reference::or_example(args.table.as_ref()))
        }
        ModelTypeStr::Sinusoid => Box::new(crate::sinusoid::Sinusoid),
        ModelTypeStr::Gaussian2DCorr => Box::new(crate::gaussian2d_corr::Gaussian2DCorr),
    })
}

/// [`kernel`] by wire string. `None` for an unknown type and for a kernel that needs `n_dims`
/// without one.
pub fn model_from_str_with_dims(model_type: &str, n_dims: Option<usize>) -> Option<Box<dyn Model>> {
    let model_type = ModelTypeStr::from_wire(model_type)?;
    kernel(&model_type, &KernelArgs::with_dims(n_dims)).ok()
}

/// [`kernel`] by wire string, `None` for an unknown type.
///
/// A kernel without a fixed number of coordinates is built for one.
pub fn model_from_str(model_type: &str) -> Option<Box<dyn Model>> {
    model_from_str_with_dims(model_type, Some(1))
}
