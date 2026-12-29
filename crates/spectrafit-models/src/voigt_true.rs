use crate::faddeeva::{self, Line};
use crate::numdiff::size_or;
use crate::partials::for_rows;
use crate::{DerivativeRule, Model, Partials, Tangent};

/// True Voigt profile (Gaussian ⊗ Lorentzian) via the Faddeeva function.
///
/// `A · Re[w(z)] / Re[w(z₀)]`, with `z = ((x−c) + iγ)/(σ√2)` and
/// `z₀ = iγ/(σ√2)`, so `amplitude` is the peak height (`A` at `x=c`).
///
/// Parameters (in order): `[amplitude, center, sigma, gamma]`
///
/// - `sigma` is the Gaussian standard deviation, `gamma` the Lorentzian HWHM.
///   `γ→0` ⇒ Gaussian; `σ→0` ⇒ Lorentzian. Distinct from the `voigt`/`pseudo_voigt`
///   key, which is the linear pseudo-Voigt approximation.
pub struct TrueVoigt;

/// The profile at one set of parameters: what is the same for every point.
struct Profile {
    amplitude: f64,
    center: f64,
    /// `1/(σ√2)`
    inv: f64,
    /// `w` along the line `Im z = z_i = γ/(σ√2)`.
    line: Line,
    /// `Re w` at the centre.
    peak: f64,
}

impl Profile {
    fn new(params: &[f64]) -> Self {
        let (amplitude, center, sigma, gamma) = (params[0], params[1], params[2], params[3]);
        let inv = 1.0 / (sigma * std::f64::consts::SQRT_2);
        let zi = gamma.abs() * inv;
        Profile {
            amplitude,
            center,
            inv,
            line: Line::new(zi),
            peak: faddeeva::w(0.0, zi).0,
        }
    }

    fn value(&self, x: f64) -> f64 {
        self.amplitude * self.line.value((x - self.center) * self.inv) / self.peak
    }
}

/// The derivatives of the profile at one set of parameters.
///
/// With the Faddeeva derivative `w'(z)` the Cauchy–Riemann equations give
///
///   `∂Re[w]/∂z_r = Re[w'(z)]`,  `∂Re[w]/∂z_i = −Im[w'(z)]`.
///
/// For the profile `f = A·w_r / p` with `p = Re[w(i·z_i)]` and `q = (∂p/∂z_i)/p`:
///
///   ∂f/∂A = w_r/p
///   ∂f/∂c = −(A/p)·inv·Re w'                                  [∂z_r/∂c = −inv]
///   ∂f/∂σ = −(A/p)/σ·(z_r·Re w' + z_i·(−Im w' − q·w_r))       [∂z/∂σ = −z/σ]
///   ∂f/∂γ = (A/p)·sign(γ)·inv·(−Im w' − q·w_r)                [∂z_i/∂γ = sign(γ)·inv]
///
/// `w` and `w'` are evaluated at full double precision (see the `faddeeva` module), so the
/// Jacobian carries no approximation floor.
struct Slopes {
    profile: Profile,
    zi: f64,
    /// `q`
    peak_slope: f64,
    /// `1/p`
    by_amplitude: f64,
    /// `−(A/p)·inv`
    by_center: f64,
    /// `−(A/p)/σ`
    by_sigma: f64,
    /// `(A/p)·sign(γ)·inv`
    by_gamma: f64,
}

impl Slopes {
    fn new(params: &[f64]) -> Self {
        let (sigma, gamma) = (params[2], params[3]);
        let profile = Profile::new(params);
        let (inv, peak) = (profile.inv, profile.peak);
        let zi = gamma.abs() * inv;
        let (_, (_, im_dw0)) = faddeeva::w_with_derivative(0.0, zi);
        let height = profile.amplitude / peak;
        let sign_gamma = if gamma >= 0.0 { 1.0 } else { -1.0 };
        Slopes {
            zi,
            peak_slope: -im_dw0 / peak,
            by_amplitude: 1.0 / peak,
            by_center: -height * inv,
            by_sigma: -height / sigma,
            by_gamma: height * sign_gamma * inv,
            profile,
        }
    }

    fn partials(&self, x: f64, out: &mut Partials<'_>) {
        let zr = (x - self.profile.center) * self.profile.inv;
        let point = self.profile.line.with_derivative(zr);
        let by_zi = -point.im_dw - self.peak_slope * point.re_w;
        out.set(0, || point.re_w * self.by_amplitude);
        out.set(1, || self.by_center * point.re_dw);
        out.set(2, || self.by_sigma * (zr * point.re_dw + self.zi * by_zi));
        out.set(3, || self.by_gamma * by_zi);
    }
}

impl Model for TrueVoigt {
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        Profile::new(params).value(x[0])
    }

    /// Analytical Jacobian of the true Voigt profile, see [`Slopes`].
    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        Slopes::new(params).partials(x[0], out);
    }

    fn eval_slice_into(&self, xs: &[f64], params: &[f64], out: &mut [f64]) {
        debug_assert_eq!(xs.len(), out.len());
        let profile = Profile::new(params);
        for (x, slot) in xs.iter().zip(out) {
            *slot = profile.value(*x);
        }
    }

    fn jac_slice_into(&self, xs: &[f64], params: &[f64], tangents: &[Tangent], out: &mut [f64]) {
        debug_assert_eq!(xs.len() * tangents.len(), out.len());
        let slopes = Slopes::new(params);
        for_rows::<4, _>(xs.iter(), tangents, out, |&x, out| slopes.partials(x, out));
    }

    /// Every point is calculated by itself, from [`Line`].
    fn slice_is_pointwise(&self) -> bool {
        true
    }

    /// The profile is as wide as both widths together; only `sigma` must stay on its side of 0.
    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        let (a, sigma, gamma) = (params[0], params[2].abs(), params[3].abs());
        vec![size_or(a, 1.0), sigma + gamma, sigma, sigma + gamma]
    }

    fn linear_reach(&self, _params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        vec![Some(1.0), None, None, None]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec![
            "amplitude".into(),
            "center".into(),
            "sigma".into(),
            "gamma".into(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numdiff::difference_errors;
    use approx::assert_relative_eq;

    #[test]
    fn peak_height_is_amplitude() {
        let m = TrueVoigt;
        assert_relative_eq!(m.eval(&[1.5], &[4.0, 1.5, 1.0, 0.7]), 4.0, epsilon = 1e-9);
    }

    #[test]
    fn gamma_to_zero_is_gaussian() {
        // With no Lorentzian width the Voigt is a Gaussian:
        // Re[w((x-c)/(σ√2), 0)] = exp(-(x-c)²/(2σ²)) and Re[w(0)] = 1.
        let m = TrueVoigt;
        let (a, c, sigma) = (3.0, 0.4, 1.3);
        for i in -30..=30 {
            let x = c + f64::from(i) * 0.15;
            let got = m.eval(&[x], &[a, c, sigma, 0.0]);
            let gauss = a * (-0.5 * ((x - c) / sigma) * ((x - c) / sigma)).exp();
            assert_relative_eq!(got, gauss, epsilon = 0.0, max_relative = 1e-14);
        }
    }

    #[test]
    fn sigma_to_zero_is_lorentzian() {
        // For σ ≪ γ the Voigt tends to the Lorentzian γ²/((x-c)² + γ²), with a
        // relative correction of order (σ/γ)²; σ/γ = 1e-4 leaves ~1e-8.
        let m = TrueVoigt;
        let (a, c, gamma) = (2.0, -0.3, 0.8);
        let sigma = 1e-4 * gamma;
        for i in -20..=20 {
            let x = c + f64::from(i) * 0.25;
            let got = m.eval(&[x], &[a, c, sigma, gamma]);
            let lorentz = a * gamma * gamma / ((x - c) * (x - c) + gamma * gamma);
            assert_relative_eq!(got, lorentz, epsilon = 0.0, max_relative = 1e-7);
        }
    }

    /// The bits of a point do not depend on its neighbours, in every region of the plane.
    #[test]
    fn a_slice_has_the_bits_of_its_points() {
        let m = TrueVoigt;
        assert!(m.slice_is_pointwise());
        let xs: Vec<f64> = (-400..400).map(|i| 0.3 + 0.0713 * f64::from(i)).collect();
        for gamma in [0.0, 1e-120, 1e-12, 0.02, 0.9, -0.9, 6.0, 40.0] {
            let p = [2.5, 0.3, 0.8, gamma];
            let mut curve = vec![0.0; xs.len()];
            m.eval_slice_into(&xs, &p, &mut curve);
            let mut all = vec![0.0; 4 * xs.len()];
            m.jac_slice_into(&xs, &p, &[Tangent::Unit; 4], &mut all);
            let mut some = vec![-7.0; 4 * xs.len()];
            let tangents = [Tangent::Zero, Tangent::Unit, Tangent::Zero, Tangent::Unit];
            m.jac_slice_into(&xs, &p, &tangents, &mut some);
            for (i, x) in xs.iter().enumerate() {
                let row = m.jacobian(&[*x], &p);
                assert_eq!(curve[i].to_bits(), m.eval(&[*x], &p).to_bits());
                assert_eq!(all[4 * i..][..4], row[..]);
                assert_eq!(some[4 * i..][..4], [-7.0, row[1], -7.0, row[3]]);
            }
        }
    }

    #[test]
    fn symmetric_about_center() {
        let m = TrueVoigt;
        let p = [2.0, 0.5, 1.1, 0.6];
        assert_relative_eq!(
            m.eval(&[0.5 + 1.3], &p),
            m.eval(&[0.5 - 1.3], &p),
            epsilon = 1e-9
        );
    }

    #[test]
    fn jacobian_matches_central_difference_across_regimes() {
        let m = TrueVoigt;
        let param_sets = [
            [4.0, 0.5, 1.0, 0.7],    // nominal
            [1e-3, 0.0, 0.05, 0.05], // small amplitude, width and Lorentzian HWHM
            [5.0, -2.0, 3.0, -1.2],  // offset centre, wide, negative gamma
            [1.5, 0.3, 0.2, 4.0],    // Lorentzian-dominated: z₀ deep on the imaginary axis
        ];
        for p in param_sets {
            let (center, sigma) = (p[1], p[2]);
            for &mult in &[
                -8.0_f64, -4.0, -2.0, -1.0, -0.1, 0.0, 0.1, 1.0, 2.0, 4.0, 8.0,
            ] {
                let x = center + mult * sigma;
                let errors = difference_errors(&m, &[x], &p);
                assert!(
                    errors.iter().all(|e| *e < 1e-6),
                    "{p:?} at {x:?}: {errors:?}"
                );
            }
        }
    }
}
