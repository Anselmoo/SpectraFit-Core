//! Line shape after post-collision interaction (PCI), in its closed approximate form.

use crate::numdiff::size_or;
use crate::{DerivativeRule, Model, Partials};

/// Lorentzian made asymmetric by the field between the emitted electrons.
///
/// ```text
/// f(x) = (A/σ) · S/sinh(πS) · exp(2S·arctan u) / (1 + u²),   u = (x − c)/σ
/// ```
///
/// Parameters (in order): `[amplitude, center, sigma, asymmetry]`
///
/// - `amplitude` — area of the line, for every asymmetry.
/// - `center` — position of the undisturbed level; the maximum is at `c + S·σ`.
/// - `sigma` — half width at half maximum of the Lorentzian at `S = 0`.
/// - `asymmetry` — `S`. A positive value moves the line to high `x`, a negative one to low `x`;
///   at 0 the line is a Lorentzian of area `A`.
///
/// The form follows from a decay `exp(−t/τ)` with the energy shift growing as `ln t`. It is used
/// for lines well above their threshold; close to it the exact amplitude is needed, which this kernel is not.
///
/// # Numerics
///
/// `sinh(πS)` overflows above `|S| = 226`. With `φ = π/2 − |arctan|`, the angle to the side the
/// line leans to, the product is `2|S|·exp(−2|S|φ)/(1 − exp(−2π|S|))`, where every factor is
/// bounded.
pub struct PciApprox;

/// Below this `|S|` the logarithmic derivative of `S/sinh(πS)` comes from its series.
const SERIES_BELOW: f64 = 0.1;

/// Coefficients of `(coth z − 1/z)/z` in powers of `z²`: `2^{2n}·B_{2n}/(2n)!`, n = 1 to 9.
const COTH_SERIES: [f64; 9] = [
    1.0 / 3.0,
    -1.0 / 45.0,
    2.0 / 945.0,
    -1.0 / 4725.0,
    2.0 / 93555.0,
    -1382.0 / 638_512_875.0,
    4.0 / 18_243_225.0,
    -3617.0 / 162_820_783_125.0,
    87734.0 / 38_979_295_480_125.0,
];

/// The curve and what its derivatives share, at one point.
struct Point {
    /// `(x − c)/|σ|`.
    u: f64,
    /// `1/(1 + u²)`.
    r: f64,
    /// `f/A`.
    unit: f64,
    /// Angle to the side the line leans to, in `(0, π)`.
    phi: f64,
}

impl Point {
    #[inline]
    fn new(x: f64, params: &[f64]) -> Self {
        let (c, sigma, s) = (params[1], params[2].abs(), params[3]);
        let u = (x - c) / sigma;
        let r = 1.0 / (1.0 + u * u);
        let phi = 1.0_f64.atan2(u * 1.0_f64.copysign(s));
        let two_s = 2.0 * s.abs();
        let norm = if s == 0.0 {
            std::f64::consts::FRAC_1_PI
        } else {
            two_s * (-two_s * phi).exp() / -(-two_s * std::f64::consts::PI).exp_m1()
        };
        let unit = norm * r / sigma;
        Self { u, r, unit, phi }
    }

    /// `∂ ln f/∂S`.
    #[inline]
    fn slope_of_asymmetry(&self, s: f64) -> f64 {
        use std::f64::consts::PI;
        if s.abs() < SERIES_BELOW {
            // 1/S − π·coth(πS) + 2·arctan u
            let z = PI * s;
            let series = COTH_SERIES.iter().rev().fold(0.0, |sum, c| sum * z * z + c);
            return 2.0 * self.u.atan() - PI * z * series;
        }
        let size = s.abs();
        let toward = 1.0 / size - 2.0 * PI / (2.0 * PI * size).exp_m1() - 2.0 * self.phi;
        toward.copysign(toward * s)
    }
}

impl Model for PciApprox {
    #[inline]
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        params[0] * Point::new(x[0], params).unit
    }

    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let (a, sigma, s) = (params[0], params[2], params[3]);
        let at = Point::new(x[0], params);
        let (u, r) = (at.u, at.r);
        let f = a * at.unit;
        out.set(0, || at.unit);
        out.set(1, || 2.0 * f * ((u - s) * r) / sigma.abs());
        // (u² − 2Su − 1)/(1 + u²), finite where u² overflows.
        out.set(2, || {
            let shape = if u.abs() < 1e8 {
                (u * u - 2.0 * s * u - 1.0) * r
            } else {
                1.0 - 2.0 * s / u
            };
            f * shape / sigma
        });
        out.set(3, || f * at.slope_of_asymmetry(s));
    }

    /// The asymmetry acts through `exp(2S·arctan u)`, so its length is about 1, and its own size
    /// where that is larger.
    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        let sigma = params[2].abs();
        vec![
            size_or(params[0], 1.0),
            sigma,
            sigma,
            params[3].abs().max(1.0),
        ]
    }

    /// `amplitude` is an area. The line of area 1 is highest at `u = S`.
    fn linear_reach(&self, params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        let at_maximum = [1.0, 0.0, 1.0, params[3]];
        let height = self.eval(&[params[3]], &at_maximum) / params[2].abs();
        vec![Some(height), None, None, None]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec![
            "amplitude".into(),
            "center".into(),
            "sigma".into(),
            "asymmetry".into(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::SplitMix64;

    /// The substitution `x = c + σ·tan t` turns the integral over the real line into one over
    /// `(−π/2, π/2)` with a smooth integrand, and Gauss-Legendre in 40 panels integrates it to rounding.
    #[test]
    fn pci_area_is_the_amplitude() {
        const NODES: [(f64, f64); 3] = [
            (-0.774_596_669_241_483_4, 5.0 / 9.0),
            (0.0, 8.0 / 9.0),
            (0.774_596_669_241_483_4, 5.0 / 9.0),
        ];
        let table = include_str!("../tests/data/pci_area.csv");
        let mut n = 0;
        for line in table.lines().skip(1) {
            let (s, want) = line.split_once(',').expect("two columns");
            let (s, want): (f64, f64) = (s.parse().expect("S"), want.parse().expect("area"));
            let p = [2.5, 0.3, 0.7, s];
            let panels = 400;
            let h = std::f64::consts::PI / f64::from(panels);
            let mut area = 0.0;
            for i in 0..panels {
                let mid = -std::f64::consts::FRAC_PI_2 + (f64::from(i) + 0.5) * h;
                for (node, weight) in NODES {
                    let t = mid + 0.5 * h * node;
                    let x = p[1] + p[2] * t.tan();
                    let cos = t.cos();
                    area += 0.5 * h * weight * PciApprox.eval(&[x], &p) * p[2] / (cos * cos);
                }
            }
            assert!((want - 1.0).abs() < 1e-15, "S = {s}: {want}");
            assert!((area / p[0] - 1.0).abs() < 1e-10, "S = {s}: {area}");
            n += 1;
        }
        assert_eq!(n, 4);
    }

    #[test]
    fn everything_is_finite_for_strong_asymmetry_and_far_from_the_line() {
        let mut draw = SplitMix64(42);
        for _ in 0..10_000 {
            let s = draw.between(-1e3, 1e3);
            let p = [draw.between(0.1, 10.0), draw.between(-5.0, 5.0), 0.7, s];
            let x = [p[1] + draw.between(-1e6, 1e6) * p[2]];
            assert!(PciApprox.eval(&x, &p).is_finite(), "{p:?} at {x:?}");
            let j = PciApprox.jacobian(&x, &p);
            assert!(j.iter().all(|v| v.is_finite()), "{p:?} at {x:?}: {j:?}");
        }
    }

    /// The series and the closed form of the asymmetry derivative meet where one takes over.
    #[test]
    fn the_asymmetry_derivative_is_continuous_at_its_two_switches() {
        let slope = |s: f64| PciApprox.jacobian(&[0.4], &[1.0, 0.0, 1.0, s])[3];
        for s in [SERIES_BELOW, -SERIES_BELOW] {
            let inside = s * (1.0 - 1e-15);
            assert!((slope(s) / slope(inside) - 1.0).abs() < 1e-13, "{s}");
        }
        assert!((slope(1e-300) / slope(0.0) - 1.0).abs() < 1e-15);
        assert!((slope(-1e-300) / slope(0.0) - 1.0).abs() < 1e-15);
    }

    /// Far out `∂f/∂σ·σ/f = 1 − 2S/u` to rounding, and a strong asymmetry still shows in it.
    #[test]
    fn the_width_derivative_far_from_the_line_keeps_its_asymmetry() {
        for u in [-2e8, 0.9e8, 2e8] {
            for s in [-1e3, 1e3] {
                let p = [1.0, 0.0, 1.0, s];
                // At the weak side of a strong asymmetry the curve underflows; it is 0 there.
                let f = PciApprox.eval(&[u], &p);
                if f == 0.0 {
                    continue;
                }
                let shape = PciApprox.jacobian(&[u], &p)[2] / f;
                assert!(
                    (shape - (1.0 - 2.0 * s / u)).abs() < 1e-14,
                    "{u} {s}: {shape}"
                );
            }
        }
        assert!(PciApprox.eval(&[2e8], &[1.0, 0.0, 1.0, 1e3]) > 0.0);
    }

    #[test]
    fn a_negative_width_is_its_size() {
        let (p, n) = ([2.0, 0.3, 0.7, 0.8], [2.0, 0.3, -0.7, 0.8]);
        assert_eq!(PciApprox.eval(&[1.1], &p), PciApprox.eval(&[1.1], &n));
        let (mut want, got) = (
            PciApprox.jacobian(&[1.1], &p),
            PciApprox.jacobian(&[1.1], &n),
        );
        want[2] = -want[2];
        assert_eq!(got, want);
    }
}
