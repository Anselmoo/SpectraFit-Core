//! Derived peak quantities: height, area and full width at half maximum.
//!
//! Each function returns the quantity of the kernel **as implemented** in this
//! crate together with its gradient with respect to the kernel parameters, in
//! the kernel's parameter order. The gradient feeds the delta method
//! `σ_q² = ∇qᵀ C ∇q` applied by the solver to the returned covariance.
//!
//! | kernel | height | area | FWHM |
//! |---|---|---|---|
//! | `gaussian` `[A, c, σ]` | `A` | `A·|σ|·√(2π)` | `2·√(2 ln 2)·|σ|` |
//! | `lorentzian` `[A, c, σ]` | `A` | `A·π·|σ|` | `2·|σ|` |
//! | `pseudo_voigt` `[A, c, σ, η]` | `A` | `A·|σ|·(η·π + (1 − η)·√(2π))` | `2·|σ|·u(η)` |
//! | `true_voigt` `[A, c, σ, γ]` | `A` | `A·σ·√(2π) / Re w(i·y)` | `2·√2·σ·u(y)` |
//!
//! **Pseudo-Voigt width convention.** `pseudo_voigt` mixes a Gaussian and a
//! Lorentzian that share **one** width parameter `σ`: `G = exp(−x²/(2σ²))`
//! (FWHM `2·√(2 ln 2)·σ`) and `L = 1/(1 + x²/σ²)` (FWHM `2·σ`), with the
//! fraction `η` clamped to `[0, 1]` exactly as the kernel clamps it. The FWHM
//! reported here is the exact full width at half maximum of that mixture,
//! `2·|σ|·u(η)`, where `u ∈ [1, √(2 ln 2)]` is the root of
//! `η/(1 + u²) + (1 − η)·exp(−u²/2) = 1/2`; it is not the sum or any
//! interpolation of the two component widths.
//!
//! **True Voigt.** `σ` is the Gaussian standard deviation and `γ` the
//! Lorentzian HWHM; with `y = |γ|/(σ√2)` the FWHM is `2·√2·σ·u(y)` where `u`
//! is the positive root of `Re w(u + i·y) = Re w(i·y)/2` (exact, no
//! Olivero-Longbothum approximation), bracketed by the bounds
//! `max(f_G, f_L) <= f_V <= f_G + f_L` of the component widths.
//! The area is the closed form of the convolution integral divided by the
//! kernel's peak normalisation `Re w(i·y)`. With `σ = 0` the Lorentzian limit
//! (`2|γ|`, `A·π·|γ|`) is returned; with `σ < 0` the kernel is a Gaussian of
//! `|σ|` when `γ = 0` and no line shape otherwise, so area and FWHM are then
//! not returned.
//!
//! Roots are bracketed and polished by a safeguarded Newton iteration; the
//! FWHM gradient follows from the implicit-function theorem at the root.
//!
//! **Fold points.** [`Derived::folds`] lists, for every parameter in which
//! the kernel as implemented folds, the signed distance of the given point to
//! its nearest fold: `|σ|` for the width `σ` (through `|σ|`), `min(η, 1 − η)`
//! for the pseudo-Voigt fraction (the clamp to `[0, 1]`; negative outside),
//! and `|γ|` for the true-Voigt `γ` (through `|γ|`), each with the fold point
//! it is measured to ([`Fold::point`]). A distance `<= 0` is a
//! point without a derivative in that parameter (the gradient entry is
//! one-sided there); a small positive distance is a point where the
//! linearisation behind a delta-method uncertainty does not hold, and the
//! caller compares it with the parameter's own standard error. A quantity
//! that is not finite at a parameter point is not returned at all (`None`).

use crate::faddeeva;
pub use spectrafit_types::FoldPoint;

/// The kernels that have derived quantities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeakKernel {
    /// `A·exp(−(x − c)²/(2σ²))`, parameters `[amplitude, center, sigma]`.
    Gaussian,
    /// `A/(1 + ((x − c)/σ)²)`, parameters `[amplitude, center, sigma]`.
    Lorentzian,
    /// Clamped-fraction pseudo-Voigt, parameters
    /// `[amplitude, center, sigma, fraction]`.
    PseudoVoigt,
    /// Faddeeva-based Voigt with peak height `A`, parameters
    /// `[amplitude, center, sigma, gamma]`.
    TrueVoigt,
}

impl PeakKernel {
    /// Parameter names in kernel order (the order of [`Derived::gradient`]).
    #[must_use]
    pub fn parameter_names(self) -> &'static [&'static str] {
        match self {
            Self::Gaussian | Self::Lorentzian => &["amplitude", "center", "sigma"],
            Self::PseudoVoigt => &["amplitude", "center", "sigma", "fraction"],
            Self::TrueVoigt => &["amplitude", "center", "sigma", "gamma"],
        }
    }
}

/// Which derived quantity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Quantity {
    /// Integral of the kernel over the real line.
    Area,
    /// Full width at half maximum.
    Fwhm,
    /// Peak value at `x = c`.
    Height,
}

impl Quantity {
    /// All quantities, in name order.
    pub const ALL: [Self; 3] = [Self::Area, Self::Fwhm, Self::Height];

    /// Stable lower-case name (`area`, `fwhm`, `height`).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Area => "area",
            Self::Fwhm => "fwhm",
            Self::Height => "height",
        }
    }
}

/// A derived quantity and its gradient.
#[derive(Debug, Clone, PartialEq)]
pub struct Derived {
    /// Value of the quantity (finite).
    pub value: f64,
    /// `∂q/∂p` for every kernel parameter, in [`PeakKernel::parameter_names`]
    /// order.
    pub gradient: Vec<f64>,
    /// Every kernel parameter the quantity folds in, with the signed distance
    /// of this point to its nearest fold (see the module documentation).
    pub folds: Vec<Fold>,
}

/// A parameter in which a derived quantity folds, and how far the point is
/// from the fold.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fold {
    /// Kernel-parameter index, in [`PeakKernel::parameter_names`] order.
    pub index: usize,
    /// Signed distance to the nearest fold in parameter units: `<= 0` at or
    /// beyond it (no derivative there), `> 0` on the smooth side.
    pub distance: f64,
    /// The fold point `distance` is measured to.
    pub point: FoldPoint,
}

impl Derived {
    /// Kernel-parameter indices in which the quantity has no derivative at
    /// this point (fold distance `<= 0`); the gradient entries there are
    /// one-sided.
    #[must_use]
    pub fn kinks(&self) -> Vec<usize> {
        self.folds
            .iter()
            .filter(|f| f.distance <= 0.0)
            .map(|f| f.index)
            .collect()
    }
}

const SQRT_2PI: f64 = 2.506_628_274_631_000_7;
/// `2·√(2 ln 2)`, the Gaussian FWHM per unit standard deviation.
const GAUSS_FWHM: f64 = 2.354_820_045_030_949_3;
/// `√(2 ln 2)`, the Gaussian half width at half maximum per unit `σ`.
const GAUSS_HWHM: f64 = 1.177_410_022_515_474_7;
/// Iteration cap of every root search (bisection halves the bracket each
/// step, so 200 steps exhaust any f64 bracket).
const MAX_ROOT_STEPS: usize = 200;

fn sign(v: f64) -> f64 {
    if v < 0.0 {
        -1.0
    } else {
        1.0
    }
}

/// The fold of the width `σ` (kernel index 2), which enters through `|σ|`.
fn sigma_fold(s: f64) -> Fold {
    Fold {
        index: 2,
        distance: s.abs(),
        point: FoldPoint::SigmaZero,
    }
}

/// The fold of the true-Voigt `γ` (kernel index 3), which enters through
/// `|γ|`.
fn gamma_fold(g: f64) -> Fold {
    Fold {
        index: 3,
        distance: g.abs(),
        point: FoldPoint::GammaZero,
    }
}

/// The fold of the clamped pseudo-Voigt fraction (kernel index 3): the nearer
/// end of `[0, 1]` (the lower end at `1/2`).
fn fraction_fold(raw: f64) -> Fold {
    let (distance, point) = if raw <= 1.0 - raw {
        (raw, FoldPoint::FractionZero)
    } else {
        (1.0 - raw, FoldPoint::FractionOne)
    };
    Fold {
        index: 3,
        distance,
        point,
    }
}

fn finite(d: Derived) -> Option<Derived> {
    (d.value.is_finite() && d.gradient.iter().all(|g| g.is_finite())).then_some(d)
}

/// Compute `quantity` of `kernel` at `params` (kernel order).
///
/// Returns `None` when `params` has the wrong length or the value or its
/// gradient is not finite at `params`.
#[must_use]
pub fn derived(kernel: PeakKernel, quantity: Quantity, params: &[f64]) -> Option<Derived> {
    if params.len() != kernel.parameter_names().len() {
        return None;
    }
    let d = match (kernel, quantity) {
        (_, Quantity::Height) => {
            let mut gradient = vec![0.0; params.len()];
            gradient[0] = 1.0;
            Derived {
                value: params[0],
                gradient,
                folds: Vec::new(),
            }
        }
        (PeakKernel::Gaussian, Quantity::Area) => {
            let (a, s) = (params[0], params[2]);
            Derived {
                value: a * s.abs() * SQRT_2PI,
                gradient: vec![s.abs() * SQRT_2PI, 0.0, a * sign(s) * SQRT_2PI],
                folds: vec![sigma_fold(s)],
            }
        }
        (PeakKernel::Gaussian, Quantity::Fwhm) => {
            let s = params[2];
            Derived {
                value: GAUSS_FWHM * s.abs(),
                gradient: vec![0.0, 0.0, GAUSS_FWHM * sign(s)],
                folds: vec![sigma_fold(s)],
            }
        }
        (PeakKernel::Lorentzian, Quantity::Area) => {
            let (a, s) = (params[0], params[2]);
            let pi = std::f64::consts::PI;
            Derived {
                value: a * pi * s.abs(),
                gradient: vec![pi * s.abs(), 0.0, a * pi * sign(s)],
                folds: vec![sigma_fold(s)],
            }
        }
        (PeakKernel::Lorentzian, Quantity::Fwhm) => {
            let s = params[2];
            Derived {
                value: 2.0 * s.abs(),
                gradient: vec![0.0, 0.0, 2.0 * sign(s)],
                folds: vec![sigma_fold(s)],
            }
        }
        (PeakKernel::PseudoVoigt, Quantity::Area) => pseudo_voigt_area(params),
        (PeakKernel::PseudoVoigt, Quantity::Fwhm) => pseudo_voigt_fwhm(params)?,
        (PeakKernel::TrueVoigt, Quantity::Area) => true_voigt_area(params)?,
        (PeakKernel::TrueVoigt, Quantity::Fwhm) => true_voigt_fwhm(params)?,
    };
    finite(d)
}

// ---------------------------------------------------------------------------
// Pseudo-Voigt
// ---------------------------------------------------------------------------

/// The kernel's clamped fraction and whether the clamp is differentiable.
fn clamped_fraction(raw: f64) -> (f64, bool) {
    (raw.clamp(0.0, 1.0), raw > 0.0 && raw < 1.0)
}

fn pseudo_voigt_area(params: &[f64]) -> Derived {
    let (a, s, raw) = (params[0], params[2], params[3]);
    let (eta, interior) = clamped_fraction(raw);
    let pi = std::f64::consts::PI;
    let k = eta * pi + (1.0 - eta) * SQRT_2PI;
    let d_eta = if interior {
        a * s.abs() * (pi - SQRT_2PI)
    } else {
        0.0
    };
    Derived {
        value: a * s.abs() * k,
        gradient: vec![s.abs() * k, 0.0, a * sign(s) * k, d_eta],
        folds: vec![sigma_fold(s), fraction_fold(raw)],
    }
}

/// Half-maximum residual of the unit pseudo-Voigt at `u = |x − c|/σ` and its
/// partial derivatives `(h, ∂h/∂u, ∂h/∂η)`.
fn pv_half(u: f64, eta: f64) -> (f64, f64, f64) {
    let l = 1.0 / (1.0 + u * u);
    let g = (-0.5 * u * u).exp();
    let h = eta * l + (1.0 - eta) * g - 0.5;
    let h_u = -2.0 * eta * u * l * l - (1.0 - eta) * u * g;
    let h_eta = l - g;
    (h, h_u, h_eta)
}

/// Root `u(η)` of [`pv_half`] on `[1, √(2 ln 2)]`, where `h` changes sign.
fn pv_root(eta: f64) -> Option<f64> {
    if eta >= 1.0 {
        return Some(1.0);
    }
    if eta <= 0.0 {
        return Some(GAUSS_HWHM);
    }
    bracketed_newton(
        |u| {
            let (h, h_u, _) = pv_half(u, eta);
            (h, h_u)
        },
        1.0,
        GAUSS_HWHM,
    )
}

fn pseudo_voigt_fwhm(params: &[f64]) -> Option<Derived> {
    let (s, raw) = (params[2], params[3]);
    let (eta, interior) = clamped_fraction(raw);
    let u = pv_root(eta)?;
    let du_deta = if interior {
        let (_, h_u, h_eta) = pv_half(u, eta);
        -h_eta / h_u
    } else {
        0.0
    };
    Some(Derived {
        value: 2.0 * s.abs() * u,
        gradient: vec![0.0, 0.0, 2.0 * sign(s) * u, 2.0 * s.abs() * du_deta],
        folds: vec![sigma_fold(s), fraction_fold(raw)],
    })
}

// ---------------------------------------------------------------------------
// True Voigt
// ---------------------------------------------------------------------------

/// `Re w(i·y)` and its derivative in `y` (`= −Im w'(i·y)`).
fn re_w_imag_axis(y: f64) -> (f64, f64) {
    let ((wr, _), (_, dwi)) = faddeeva::w_with_derivative(0.0, y);
    (wr, -dwi)
}

fn true_voigt_area(params: &[f64]) -> Option<Derived> {
    let (a, s, g) = (params[0], params[2], params[3]);
    if s < 0.0 && g == 0.0 {
        // γ = 0: the kernel takes the real-axis branch of w, a Gaussian of |σ|.
        return Some(Derived {
            value: a * s.abs() * SQRT_2PI,
            gradient: vec![s.abs() * SQRT_2PI, 0.0, -a * SQRT_2PI, 0.0],
            folds: vec![sigma_fold(s), gamma_fold(g)],
        });
    }
    if s < 0.0 {
        // The kernel's `1/(σ√2)` turns a negative σ with γ ≠ 0 into a
        // lower-half-plane argument of w: not a Voigt line, no area.
        return None;
    }
    if s == 0.0 {
        // Lorentzian limit of the kernel family: A·π·|γ|; no gradient in σ.
        let pi = std::f64::consts::PI;
        return Some(Derived {
            value: a * pi * g.abs(),
            gradient: vec![pi * g.abs(), 0.0, 0.0, a * pi * sign(g)],
            folds: vec![sigma_fold(s), gamma_fold(g)],
        });
    }
    let y = g.abs() / (s * std::f64::consts::SQRT_2);
    let (e, de_dy) = re_w_imag_axis(y);
    let value = a * s * SQRT_2PI / e;
    // ∂area/∂y = −area·E'(y)/E(y); ∂y/∂σ = −y/σ; ∂y/∂γ = sign(γ)/(σ√2).
    let d_y = -value * de_dy / e;
    Some(Derived {
        value,
        gradient: vec![
            s * SQRT_2PI / e,
            0.0,
            value / s + d_y * (-y / s),
            d_y * sign(g) / (s * std::f64::consts::SQRT_2),
        ],
        folds: vec![sigma_fold(s), gamma_fold(g)],
    })
}

/// `R(u) = Re w(u + i·y) − Re w(i·y)/2` with `∂R/∂u` and `∂R/∂y`.
fn tv_half(u: f64, y: f64, e: f64, de_dy: f64) -> (f64, f64, f64) {
    let ((wr, _), (dwr, dwi)) = faddeeva::w_with_derivative(u, y);
    // Cauchy-Riemann: ∂Re w/∂x = Re w', ∂Re w/∂y = −Im w'.
    (wr - 0.5 * e, dwr, -dwi - 0.5 * de_dy)
}

fn true_voigt_fwhm(params: &[f64]) -> Option<Derived> {
    let (s, g) = (params[2], params[3]);
    if s < 0.0 && g == 0.0 {
        // γ = 0: a Gaussian of |σ| (see `true_voigt_area`).
        return Some(Derived {
            value: GAUSS_FWHM * s.abs(),
            gradient: vec![0.0, 0.0, -GAUSS_FWHM, 0.0],
            folds: vec![sigma_fold(s), gamma_fold(g)],
        });
    }
    if s < 0.0 {
        return None;
    }
    if s == 0.0 {
        // Lorentzian limit: FWHM 2·|γ|; no gradient in σ.
        return Some(Derived {
            value: 2.0 * g.abs(),
            gradient: vec![0.0, 0.0, 0.0, 2.0 * sign(g)],
            folds: vec![sigma_fold(s), gamma_fold(g)],
        });
    }
    let y = g.abs() / (s * std::f64::consts::SQRT_2);
    let (e, de_dy) = re_w_imag_axis(y);
    // The Voigt FWHM lies between the larger component width and the sum of
    // both, max(f_G, f_L) <= f_V <= f_G + f_L; 1 % margins keep both ends
    // strictly on their side of the root. In units of σ√2 (half width).
    let f_l = 2.0 * g.abs();
    let f_g = GAUSS_FWHM * s;
    let to_u = 1.0 / (2.0 * std::f64::consts::SQRT_2 * s);
    let f = |u: f64| {
        let (r, r_u, _) = tv_half(u, y, e, de_dy);
        (r, r_u)
    };
    let u = bracketed_newton(f, 0.99 * f_g.max(f_l) * to_u, 1.01 * (f_g + f_l) * to_u)?;
    let (_, r_u, r_y) = tv_half(u, y, e, de_dy);
    let du_dy = -r_y / r_u;
    let k = 2.0 * std::f64::consts::SQRT_2;
    Some(Derived {
        value: k * s * u,
        // fwhm = 2√2·σ·u(y): ∂/∂σ = 2√2·(u − y·u'), ∂/∂γ = 2·u'·sign(γ).
        gradient: vec![0.0, 0.0, k * (u - y * du_dy), 2.0 * du_dy * sign(g)],
        folds: vec![sigma_fold(s), gamma_fold(g)],
    })
}

// ---------------------------------------------------------------------------
// Root search
// ---------------------------------------------------------------------------

/// Root of a decreasing-through-zero `f` on `[lo, hi]` with `f(lo) > 0 >
/// f(hi)` (either end may be zero): Newton steps from the bracket midpoint,
/// falling back to bisection whenever a step leaves the bracket. Stops when
/// the bracket or the step is at round-off level; `None` when the bracket
/// does not hold a sign change.
fn bracketed_newton(f: impl Fn(f64) -> (f64, f64), lo: f64, hi: f64) -> Option<f64> {
    bracketed_newton_steps(f, lo, hi).map(|(u, _)| u)
}

/// [`bracketed_newton`] with the number of interior evaluations it used.
fn bracketed_newton_steps(
    f: impl Fn(f64) -> (f64, f64),
    mut lo: f64,
    mut hi: f64,
) -> Option<(f64, usize)> {
    let (f_lo, _) = f(lo);
    let (f_hi, _) = f(hi);
    if f_lo == 0.0 {
        return Some((lo, 0));
    }
    if f_hi == 0.0 {
        return Some((hi, 0));
    }
    if !(f_lo > 0.0 && f_hi < 0.0) {
        return None;
    }
    let mut u = 0.5 * (lo + hi);
    for step in 1..=MAX_ROOT_STEPS {
        let (v, dv) = f(u);
        if v == 0.0 {
            return Some((u, step));
        }
        if v > 0.0 {
            lo = u;
        } else {
            hi = u;
        }
        let newton = u - v / dv;
        let next = if newton.is_finite() && newton > lo && newton < hi {
            newton
        } else {
            0.5 * (lo + hi)
        };
        if (next - u).abs() <= 4.0 * f64::EPSILON * u.abs()
            || hi - lo <= 4.0 * f64::EPSILON * u.abs()
        {
            return Some((next, step));
        }
        u = next;
    }
    Some((u, MAX_ROOT_STEPS))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numdiff::{relative_step, representable_step};

    fn rel(a: f64, b: f64) -> f64 {
        (a - b).abs() / b.abs().max(f64::MIN_POSITIVE)
    }

    /// Central difference of `quantity` in parameter `i`, at the lengths of the kernel.
    fn fd(kernel: PeakKernel, q: Quantity, p: &[f64], i: usize) -> f64 {
        let model: &dyn crate::Model = match kernel {
            PeakKernel::Gaussian => &crate::gaussian::Gaussian,
            PeakKernel::Lorentzian => &crate::lorentzian::Lorentzian,
            PeakKernel::PseudoVoigt => &crate::pseudo_voigt::PseudoVoigt,
            PeakKernel::TrueVoigt => &crate::voigt_true::TrueVoigt,
        };
        let h = representable_step(p[i], relative_step() * model.feature_scales(p)[i]);
        let (mut up, mut dn) = (p.to_vec(), p.to_vec());
        up[i] += h;
        dn[i] -= h;
        let fu = derived(kernel, q, &up).expect("up").value;
        let fdn = derived(kernel, q, &dn).expect("down").value;
        (fu - fdn) / (2.0 * h)
    }

    #[test]
    fn gradients_match_central_differences_at_smooth_points() {
        let cases: [(PeakKernel, Vec<f64>); 4] = [
            (PeakKernel::Gaussian, vec![3.0, 0.5, 0.7]),
            (PeakKernel::Lorentzian, vec![2.0, -1.0, 0.4]),
            (PeakKernel::PseudoVoigt, vec![2.5, 0.0, 0.8, 0.35]),
            (PeakKernel::TrueVoigt, vec![1.7, 0.2, 0.6, 0.3]),
        ];
        for (k, p) in &cases {
            for q in Quantity::ALL {
                let d = derived(*k, q, p).expect("derived");
                assert!(d.kinks().is_empty(), "{k:?} {q:?}");
                for (i, &got) in d.gradient.iter().enumerate() {
                    let want = fd(*k, q, p, i);
                    assert!(
                        (got - want).abs() <= 1e-6 * want.abs().max(1.0),
                        "{k:?} {q:?} d/d{}: {got} vs {want}",
                        k.parameter_names()[i]
                    );
                }
            }
        }
    }

    #[test]
    fn half_maximum_holds_at_the_reported_width() {
        // The kernel evaluated at c ± fwhm/2 is half its height.
        use crate::Model;
        let pv = [2.5, 0.3, 0.8, 0.35];
        let w = derived(PeakKernel::PseudoVoigt, Quantity::Fwhm, &pv)
            .expect("pv")
            .value;
        let at = crate::pseudo_voigt::PseudoVoigt.eval(&[pv[1] + 0.5 * w], &pv);
        assert!(rel(at, 0.5 * pv[0]) < 1e-13, "pv half max {at}");
        let tv = [1.7, 0.2, 0.6, 0.3];
        let w = derived(PeakKernel::TrueVoigt, Quantity::Fwhm, &tv)
            .expect("tv")
            .value;
        let at = crate::voigt_true::TrueVoigt.eval(&[tv[1] + 0.5 * w], &tv);
        assert!(rel(at, 0.5 * tv[0]) < 1e-13, "tv half max {at}");
    }

    #[test]
    fn negative_width_gives_a_positive_fwhm_and_area_magnitude() {
        for k in [PeakKernel::Gaussian, PeakKernel::Lorentzian] {
            let pos = derived(k, Quantity::Fwhm, &[2.0, 0.0, 0.5]).expect("pos");
            let neg = derived(k, Quantity::Fwhm, &[2.0, 0.0, -0.5]).expect("neg");
            assert!(neg.value > 0.0);
            assert_eq!(pos.value.to_bits(), neg.value.to_bits());
            assert_eq!(neg.gradient[2], -pos.gradient[2]);
            let pa = derived(k, Quantity::Area, &[2.0, 0.0, 0.5]).expect("pos");
            let na = derived(k, Quantity::Area, &[2.0, 0.0, -0.5]).expect("neg");
            assert_eq!(pa.value.to_bits(), na.value.to_bits());
        }
        let pv = derived(
            PeakKernel::PseudoVoigt,
            Quantity::Fwhm,
            &[2.0, 0.0, -0.5, 0.4],
        )
        .expect("pv");
        assert!(pv.value > 0.0);
    }

    #[test]
    fn fold_points_are_not_smooth() {
        for eta in [0.0, 1.0, -0.2, 1.3] {
            for q in [Quantity::Area, Quantity::Fwhm] {
                let d = derived(PeakKernel::PseudoVoigt, q, &[2.0, 0.0, 0.5, eta]).expect("pv");
                assert_eq!(d.kinks(), [3], "eta {eta} {q:?}");
            }
        }
        for q in [Quantity::Area, Quantity::Fwhm] {
            let d = derived(PeakKernel::TrueVoigt, q, &[2.0, 0.0, 0.5, 0.0]).expect("tv");
            assert_eq!(d.kinks(), [3], "gamma 0 {q:?}");
            let d = derived(PeakKernel::Gaussian, q, &[2.0, 0.0, 0.0]).expect("g");
            assert_eq!(d.kinks(), [2], "sigma 0 {q:?}");
            let d = derived(PeakKernel::Lorentzian, q, &[2.0, 0.0, 0.0]).expect("l");
            assert_eq!(d.kinks(), [2], "sigma 0 {q:?}");
            let d = derived(PeakKernel::PseudoVoigt, q, &[2.0, 0.0, 0.0, 0.0]).expect("pv");
            assert_eq!(d.kinks(), [2, 3], "sigma 0, eta 0 {q:?}");
        }
        // Height is the amplitude everywhere: always smooth.
        let d = derived(
            PeakKernel::TrueVoigt,
            Quantity::Height,
            &[2.0, 0.0, 0.5, 0.0],
        )
        .expect("h");
        assert!(d.kinks().is_empty());
    }

    #[test]
    fn folds_are_signed_distances_to_the_nearest_fold() {
        let at = |k, q, p: &[f64]| -> Vec<(usize, f64)> {
            derived(k, q, p)
                .expect("derived")
                .folds
                .iter()
                .map(|f| (f.index, f.distance))
                .collect()
        };
        for q in [Quantity::Area, Quantity::Fwhm] {
            assert_eq!(at(PeakKernel::Gaussian, q, &[2.0, 0.0, -0.3]), [(2, 0.3)]);
            assert_eq!(at(PeakKernel::Lorentzian, q, &[2.0, 0.0, 0.4]), [(2, 0.4)]);
            // The nearer end of [0, 1]; negative beyond it.
            for (eta, want) in [(0.3, 0.3), (0.75, 0.25), (-0.25, -0.25), (1.25, -0.25)] {
                assert_eq!(
                    at(PeakKernel::PseudoVoigt, q, &[2.0, 0.0, -0.5, eta]),
                    [(2, 0.5), (3, want)],
                    "eta {eta} {q:?}"
                );
            }
            for p in [[2.0, 0.0, 0.6, -0.05], [2.0, 0.0, 0.0, 0.05]] {
                assert_eq!(
                    at(PeakKernel::TrueVoigt, q, &p),
                    [(2, p[2].abs()), (3, 0.05)],
                    "{p:?} {q:?}"
                );
            }
            assert_eq!(
                at(PeakKernel::TrueVoigt, q, &[2.0, 0.0, -0.6, 0.0]),
                [(2, 0.6), (3, 0.0)]
            );
        }
        for k in [PeakKernel::Gaussian, PeakKernel::TrueVoigt] {
            let p = [2.0, 0.0, 0.0, 0.0];
            let p = &p[..k.parameter_names().len()];
            assert!(derived(k, Quantity::Height, p).expect("h").folds.is_empty());
        }
    }

    #[test]
    fn folds_name_their_parameter_and_point() {
        let points = |k, q, p: &[f64]| -> Vec<FoldPoint> {
            derived(k, q, p)
                .expect("derived")
                .folds
                .iter()
                .map(|f| f.point)
                .collect()
        };
        for q in [Quantity::Area, Quantity::Fwhm] {
            for k in [PeakKernel::Gaussian, PeakKernel::Lorentzian] {
                assert_eq!(points(k, q, &[2.0, 0.0, 0.4]), [FoldPoint::SigmaZero]);
            }
            // The lower end up to and including 1/2, the upper end above it,
            // and beyond either end.
            for (eta, end) in [
                (0.3, FoldPoint::FractionZero),
                (0.5, FoldPoint::FractionZero),
                (-0.25, FoldPoint::FractionZero),
                (0.75, FoldPoint::FractionOne),
                (1.25, FoldPoint::FractionOne),
            ] {
                assert_eq!(
                    points(PeakKernel::PseudoVoigt, q, &[2.0, 0.0, 0.5, eta]),
                    [FoldPoint::SigmaZero, end],
                    "eta {eta} {q:?}"
                );
            }
            assert_eq!(
                points(PeakKernel::TrueVoigt, q, &[2.0, 0.0, 0.6, 0.05]),
                [FoldPoint::SigmaZero, FoldPoint::GammaZero]
            );
        }
    }

    #[test]
    fn pseudo_voigt_ends_are_the_pure_widths() {
        let g = derived(
            PeakKernel::PseudoVoigt,
            Quantity::Fwhm,
            &[1.0, 0.0, 0.5, 0.0],
        )
        .expect("g")
        .value;
        assert!(rel(g, GAUSS_FWHM * 0.5) < 1e-15);
        let l = derived(
            PeakKernel::PseudoVoigt,
            Quantity::Fwhm,
            &[1.0, 0.0, 0.5, 1.0],
        )
        .expect("l")
        .value;
        assert_eq!(l, 1.0);
    }

    #[test]
    fn true_voigt_limits() {
        // gamma = 0: the Gaussian FWHM and area.
        let w = derived(PeakKernel::TrueVoigt, Quantity::Fwhm, &[2.0, 0.0, 0.5, 0.0])
            .expect("w")
            .value;
        assert!(rel(w, GAUSS_FWHM * 0.5) < 1e-13, "{w}");
        let a = derived(PeakKernel::TrueVoigt, Quantity::Area, &[2.0, 0.0, 0.5, 0.0])
            .expect("a")
            .value;
        assert!(rel(a, 2.0 * 0.5 * SQRT_2PI) < 1e-14, "{a}");
        // sigma = 0: finite Lorentzian limit, no gradient, no NaN.
        let w = derived(PeakKernel::TrueVoigt, Quantity::Fwhm, &[2.0, 0.0, 0.0, 0.3]).expect("w0");
        assert_eq!(w.value, 0.6);
        assert_eq!(w.kinks(), [2]);
        let a0 = derived(PeakKernel::TrueVoigt, Quantity::Area, &[2.0, 0.0, 0.0, 0.3]).expect("a0");
        assert!(rel(a0.value, 2.0 * std::f64::consts::PI * 0.3) < 1e-15);
        assert_eq!(a0.gradient[0], std::f64::consts::PI * 0.3);
        let w = derived(PeakKernel::TrueVoigt, Quantity::Area, &[2.0, 0.0, 0.0, 0.0]).expect("a00");
        assert_eq!(w.value, 0.0);
        assert_eq!(w.kinks(), [2, 3]);
        // sigma < 0 with gamma = 0 is the Gaussian of |sigma|, as the kernel.
        use crate::Model;
        let neg = [2.0, 0.3, -0.5, 0.0];
        let w = derived(PeakKernel::TrueVoigt, Quantity::Fwhm, &neg).expect("neg w");
        assert!(rel(w.value, GAUSS_FWHM * 0.5) < 1e-15);
        assert_eq!(w.kinks(), [3]);
        let at = crate::voigt_true::TrueVoigt.eval(&[neg[1] + 0.5 * w.value], &neg);
        assert!(rel(at, 1.0) < 1e-13, "kernel half max {at}");
        let a = derived(PeakKernel::TrueVoigt, Quantity::Area, &neg).expect("neg a");
        assert!(rel(a.value, 2.0 * 0.5 * SQRT_2PI) < 1e-15);
        // sigma < 0 with gamma != 0 is not a Voigt line: no width, no area;
        // height stays.
        assert!(derived(
            PeakKernel::TrueVoigt,
            Quantity::Fwhm,
            &[2.0, 0.0, -0.5, 0.3]
        )
        .is_none());
        assert!(derived(
            PeakKernel::TrueVoigt,
            Quantity::Area,
            &[2.0, 0.0, -0.5, 0.3]
        )
        .is_none());
        assert!(derived(
            PeakKernel::TrueVoigt,
            Quantity::Height,
            &[2.0, 0.0, -0.5, 0.3]
        )
        .is_some());
    }

    #[test]
    fn wrong_length_and_non_finite_give_none() {
        assert!(derived(PeakKernel::Gaussian, Quantity::Area, &[1.0, 0.0]).is_none());
        assert!(derived(PeakKernel::Gaussian, Quantity::Area, &[f64::NAN, 0.0, 1.0]).is_none());
        assert!(derived(
            PeakKernel::Lorentzian,
            Quantity::Fwhm,
            &[1.0, 0.0, f64::INFINITY]
        )
        .is_none());
    }

    #[test]
    fn quantity_names_are_the_wire_keys() {
        let names: Vec<&str> = Quantity::ALL.iter().map(|q| q.as_str()).collect();
        assert_eq!(names, ["area", "fwhm", "height"]);
    }

    #[test]
    fn zero_width_takes_the_right_hand_gradient() {
        // sign(0) = +1: at sigma = 0 the (kinked) gradient is the one-sided
        // derivative from sigma > 0.
        assert_eq!(sign(0.0), 1.0);
        assert_eq!(sign(-0.0), 1.0);
        assert_eq!(sign(-1e-300), -1.0);
        let d = derived(PeakKernel::Gaussian, Quantity::Fwhm, &[2.0, 0.0, 0.0]).expect("g");
        assert_eq!(d.gradient[2], GAUSS_FWHM);
    }

    /// A residual and its derivative, as `bracketed_newton` takes it.
    type Residual = Box<dyn Fn(f64) -> (f64, f64)>;

    /// Root by plain bisection to the last representable bracket.
    fn bisect(f: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
        for _ in 0..2000 {
            let mid = 0.5 * (lo + hi);
            if mid <= lo || mid >= hi {
                break;
            }
            if f(mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }

    #[test]
    fn newton_converges_fast_to_the_bisection_root() {
        // The half-maximum residuals of both mixed kernels: Newton must reach
        // the root found by exhaustive bisection within a few ulp, in far
        // fewer evaluations than bisection would need (~50).
        let mut cases: Vec<(Residual, f64, f64)> = Vec::new();
        for eta in [0.05, 0.35, 0.9] {
            cases.push((
                Box::new(move |u| {
                    let (h, h_u, _) = pv_half(u, eta);
                    (h, h_u)
                }),
                1.0,
                GAUSS_HWHM,
            ));
        }
        for (s, g) in [(1.0, 0.001), (0.4, 0.4), (0.01, 10.0)] {
            let y = g / (s * std::f64::consts::SQRT_2);
            let (e, de) = re_w_imag_axis(y);
            let to_u = 1.0 / (2.0 * std::f64::consts::SQRT_2 * s);
            let (fl, fg) = (2.0 * g, GAUSS_FWHM * s);
            cases.push((
                Box::new(move |u| {
                    let (r, r_u, _) = tv_half(u, y, e, de);
                    (r, r_u)
                }),
                0.99 * f64::max(fl, fg) * to_u,
                1.01 * (fl + fg) * to_u,
            ));
        }
        for (i, (f, lo, hi)) in cases.iter().enumerate() {
            let (u, steps) = bracketed_newton_steps(f, *lo, *hi).expect("root");
            let want = bisect(|v| f(v).0, *lo, *hi);
            assert!(
                (u - want).abs() <= 8.0 * f64::EPSILON * want,
                "case {i}: {u} vs {want}"
            );
            assert!(steps <= 12, "case {i}: {steps} steps");
        }
    }

    #[test]
    fn newton_overshoot_falls_back_to_bisection() {
        // -atan(u - 0.3) on [0, 20]: Newton from the midpoint 10 overshoots
        // far outside the bracket, so the bisection fallback must carry it.
        let f = |u: f64| {
            let d = u - 0.3;
            (-d.atan(), -1.0 / (1.0 + d * d))
        };
        let (u, steps) = bracketed_newton_steps(f, 0.0, 20.0).expect("root");
        assert!((u - 0.3).abs() <= 4.0 * f64::EPSILON, "{u}");
        assert!(steps <= 100, "{steps}");
        // A zero derivative makes every Newton step non-finite: pure
        // bisection, which needs many halvings and must still land on 1.
        let (u, steps) = bracketed_newton_steps(|u| (1.0 - u, 0.0), 0.0, 3.0).expect("root");
        assert!((u - 1.0).abs() <= 4.0 * f64::EPSILON, "{u}");
        assert!((40..=MAX_ROOT_STEPS).contains(&steps), "{steps}");
        // A Newton step that lands exactly on an end of the bracket is not
        // taken (the bracket is open): it bisects instead.
        let (u, _) = bracketed_newton_steps(|u| (0.5 - u, -1.0), 0.0, 4.0).expect("root");
        assert_eq!(u, 0.5);
    }

    #[test]
    fn true_voigt_at_zero_width_and_zero_gamma_keeps_both_kinks() {
        for q in [Quantity::Area, Quantity::Fwhm] {
            let d = derived(PeakKernel::TrueVoigt, q, &[2.0, 0.0, 0.0, 0.0]).expect("tv00");
            assert_eq!(d.value, 0.0);
            assert_eq!(d.kinks(), [2, 3], "{q:?}");
        }
    }

    #[test]
    fn root_search_rejects_a_bracket_without_sign_change() {
        assert!(bracketed_newton(|u| (u + 1.0, 1.0), 0.0, 1.0).is_none());
        assert_eq!(bracketed_newton(|u| (1.0 - u, -1.0), 1.0, 2.0), Some(1.0));
        assert_eq!(bracketed_newton(|u| (1.0 - u, -1.0), 0.0, 1.0), Some(1.0));
    }
}
