//! Quantiles of the chi-square, F and t distributions, for confidence intervals.
//!
//! The probabilities are incomplete gamma and beta functions. Their leading factor is
//! written with the deviation from Stirling's formula and with `ln(1 + u) − u`, so that nothing large
//! cancels at thousands of degrees of freedom. A quantile solves for the smaller of the two tails,
//! which keeps its digits close to 0 and 1.

use std::f64::consts::PI;

/// Most terms of a series or a continued fraction. Its need grows with the square root of the degrees
/// of freedom.
const MAX_TERMS: usize = 200_000;

/// Most steps of the search for a quantile: Newton needs a few, halving the exponents some hundred.
const MAX_STEPS: usize = 400;

/// `ln(ratio) − u` for `ratio = 1 + u > 0`, without the cancellation near `u = 0`. Both are given
/// because `u` has lost its digits close to a ratio of 0, and the ratio has close to 1.
fn ln_less_deviation(ratio: f64, u: f64) -> f64 {
    if u.abs() > 0.4 {
        return ratio.ln() - u;
    }
    // ln(1 + u) = 2 artanh(r) with r = u/(2 + u), and 2r − u = −r·u.
    let r = u / (2.0 + u);
    let square = r * r;
    let mut power = 2.0 * r * square;
    let mut sum = 0.0;
    let mut odd = 3.0;
    while power.abs() > f64::EPSILON * 1e-3 * (r * u).abs() {
        sum += power / odd;
        power *= square;
        odd += 2.0;
    }
    sum - r * u
}

/// `δ(a)` in `Γ(a) = √(2π) · a^(a − 1/2) · e^(−a) · e^δ(a)`.
fn stirling_deviation(a: f64) -> f64 {
    /// `B_2k / (2k (2k − 1))` for `k` from 1.
    const COEFFICIENTS: [f64; 8] = [
        1.0 / 12.0,
        -1.0 / 360.0,
        1.0 / 1260.0,
        -1.0 / 1680.0,
        1.0 / 1188.0,
        -691.0 / 360_360.0,
        1.0 / 156.0,
        -3617.0 / 122_400.0,
    ];
    // δ(a) − δ(a + 1) = (a + 1/2) ln(1 + 1/a) − 1.
    let mut shift = 0.0;
    let mut a = a;
    while a < 12.0 {
        shift += (a + 0.5) * (1.0 / a).ln_1p() - 1.0;
        a += 1.0;
    }
    let square = 1.0 / (a * a);
    let series = COEFFICIENTS.iter().rev();
    shift + series.fold(0.0, |sum, c| sum * square + c) / a
}

/// The two tails of a distribution at a point, and the density times the point.
#[derive(Debug, Clone, Copy)]
struct Tails {
    lower: f64,
    upper: f64,
    slope: f64,
}

/// The continued fraction `b_0 + a_1/(b_1 + a_2/(b_2 + …))` by the modified method of Lentz.
fn continued_fraction(b_0: f64, term: impl Fn(f64) -> (f64, f64)) -> f64 {
    const TINY: f64 = 1e-300;
    let away = |v: f64| if v.abs() < TINY { TINY } else { v };
    let mut value = away(b_0);
    let mut c = value;
    let mut d = 0.0;
    for m in 1..MAX_TERMS {
        let (a, b) = term(m as f64);
        d = 1.0 / away(b + a * d);
        c = away(b + a / c);
        let factor = c * d;
        value *= factor;
        if (factor - 1.0).abs() < f64::EPSILON {
            return value;
        }
    }
    f64::NAN
}

/// The gamma distribution of shape `a` and scale 1 at `x`: `P(a, x)` and `Q(a, x)`.
fn gamma_tails(a: f64, x: f64) -> Tails {
    let u = (x - a) / a;
    let slope =
        (a / (2.0 * PI)).sqrt() * (a * ln_less_deviation(x / a, u) - stirling_deviation(a)).exp();
    if x < a + 1.0 {
        let mut term = 1.0 / a;
        let mut sum = term;
        let mut n = a;
        while term > sum * f64::EPSILON * 0.1 {
            n += 1.0;
            term *= x / n;
            sum += term;
        }
        let lower = slope * sum;
        Tails {
            lower,
            upper: 1.0 - lower,
            slope,
        }
    } else {
        let b = |m: f64| x + 2.0 * m + 1.0 - a;
        let fraction = continued_fraction(b(0.0), |m| (m * (a - m), b(m)));
        let upper = slope / fraction;
        Tails {
            lower: 1.0 - upper,
            upper,
            slope,
        }
    }
}

/// `I_x(a, b)` by its continued fraction, which converges fast for `x < (a + 1)/(a + b + 2)`, with
/// `y = 1 − x` and `slope = x^a y^b / B(a, b)`.
fn beta_fraction(a: f64, b: f64, x: f64, slope: f64) -> f64 {
    let fraction = continued_fraction(1.0, |m| {
        let half = (m / 2.0).floor();
        let c = if m % 2.0 == 0.0 {
            half * (b - half) * x / ((a + m - 1.0) * (a + m))
        } else {
            -(a + half) * (a + b + half) * x / ((a + m - 1.0) * (a + m))
        };
        (c, 1.0)
    });
    slope / (a * fraction)
}

/// The F distribution with `d1` and `d2` degrees of freedom at `f`.
fn f_tails(d1: f64, d2: f64, f: f64) -> Tails {
    let (a, b) = (0.5 * d1, 0.5 * d2);
    // y belongs to the numerator; both are needed without the difference to 1.
    let ratio = d1 / d2 * f;
    let (y, x) = (ratio / (1.0 + ratio), 1.0 / (1.0 + ratio));
    let e = y * b - x * a;
    let exponent = a * ln_less_deviation(y * (a + b) / a, e / a)
        + b * ln_less_deviation(x * (a + b) / b, -e / b)
        + stirling_deviation(a + b)
        - stirling_deviation(a)
        - stirling_deviation(b);
    let slope = (a / (2.0 * PI) * (b / (a + b))).sqrt() * exponent.exp();
    if y < (a + 1.0) / (a + b + 2.0) {
        let lower = beta_fraction(a, b, y, slope);
        Tails {
            lower,
            upper: 1.0 - lower,
            slope,
        }
    } else {
        let upper = beta_fraction(b, a, x, slope);
        Tails {
            lower: 1.0 - upper,
            upper,
            slope,
        }
    }
}

/// The point at which the tails have the probabilities `lower` and `upper`, from the smaller one, by
/// Newton steps in the logarithms with a bracket around them. `start` is any positive point.
fn solve(tails: impl Fn(f64) -> Tails, lower: f64, upper: f64, start: f64) -> f64 {
    let by_upper = upper < lower;
    let (mut low, mut high) = (0.0_f64, f64::INFINITY);
    let mut x = start;
    for _ in 0..MAX_STEPS {
        let at = tails(x);
        // Above 0 where the point is too high.
        let excess = if by_upper {
            (upper / at.upper).ln()
        } else {
            (at.lower / lower).ln()
        };
        if excess.is_nan() {
            return f64::NAN;
        }
        if excess > 0.0 {
            high = x;
        } else {
            low = x;
        }
        let tail = if by_upper { at.upper } else { at.lower };
        let step = excess * tail / at.slope;
        let next = x * (-step).exp();
        if step.abs() <= 2.0 * f64::EPSILON {
            return next;
        }
        x = if next > low && next < high {
            next
        } else if high.is_infinite() {
            x * 16.0
        } else if low == 0.0 {
            x / 16.0
        } else {
            low.sqrt() * high.sqrt()
        };
        if x == 0.0 || x.is_infinite() || high / low <= 1.0 + 2.0 * f64::EPSILON {
            return x;
        }
    }
    x
}

/// Whether `nu` is a number of degrees of freedom.
fn is_dof(nu: f64) -> bool {
    nu > 0.0 && nu.is_finite()
}

/// The quantile of the F distribution whose tails are `lower` and `upper`.
fn f_quantile(lower: f64, upper: f64, d1: f64, d2: f64) -> f64 {
    solve(|f| f_tails(d1, d2, f), lower, upper, 1.0)
}

/// The value a chi-square variable with `nu` degrees of freedom stays below with probability `p`.
///
/// NaN for `p` outside `[0, 1]` and for `nu` that is not positive and finite.
#[must_use]
pub fn chi2_ppf(p: f64, nu: f64) -> f64 {
    match p {
        _ if !is_dof(nu) => f64::NAN,
        0.0 => 0.0,
        1.0 => f64::INFINITY,
        p if p > 0.0 && p < 1.0 => {
            let a = 0.5 * nu;
            2.0 * solve(|x| gamma_tails(a, x), p, 1.0 - p, a)
        }
        _ => f64::NAN,
    }
}

/// The value an F variable with `d1` and `d2` degrees of freedom (numerator, denominator) stays
/// below with probability `p`.
///
/// NaN for `p` outside `[0, 1]` and for degrees of freedom that are not positive and finite.
#[must_use]
pub fn f_ppf(p: f64, d1: f64, d2: f64) -> f64 {
    match p {
        _ if !is_dof(d1) || !is_dof(d2) => f64::NAN,
        0.0 => 0.0,
        1.0 => f64::INFINITY,
        p if p > 0.0 && p < 1.0 => f_quantile(p, 1.0 - p, d1, d2),
        _ => f64::NAN,
    }
}

/// The value a t variable with `nu` degrees of freedom stays below with probability `p`. Its square
/// is an F variable with 1 and `nu` degrees of freedom.
///
/// NaN for `p` outside `[0, 1]` and for `nu` that is not positive and finite.
#[must_use]
pub fn t_ppf(p: f64, nu: f64) -> f64 {
    match p {
        _ if !is_dof(nu) => f64::NAN,
        0.0 => f64::NEG_INFINITY,
        0.5 => 0.0,
        1.0 => f64::INFINITY,
        p if p > 0.0 && p < 1.0 => {
            let outside = 2.0 * p.min(1.0 - p);
            let inside = (2.0 * p - 1.0).abs();
            f_quantile(inside, outside, 1.0, nu)
                .sqrt()
                .copysign(p - 0.5)
        }
        _ => f64::NAN,
    }
}
