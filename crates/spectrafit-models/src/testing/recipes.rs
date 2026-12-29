//! The parameters and points at which every kernel's Jacobian is checked: one table for
//! the typical and the degenerate point of a kernel.
//!
//! A kernel without an entry in both parts of the table has no [`recipe`], which fails the tests that
//! go through every registered kernel. The file is shared by the unit tests of the
//! crate and by `tests/jacobian_self_consistency.rs`.

/// The width of a degenerate peak; the grid spacing is 0.2.
const NARROW: f64 = 1e-6;

/// Parameters and points of one check.
pub struct Case {
    /// Parameter vector in `param_names()` order.
    pub params: Vec<f64>,
    /// Coordinate samples, one vector of `n_dims()` coordinates per point.
    pub points: Vec<Vec<f64>>,
}

/// The two cases every kernel is checked at.
pub struct Recipe {
    /// Ordinary values: a feature of ordinary width inside the points.
    pub typical: Case,
    /// A point where a wrong derivative hides at ordinary values: a peak far narrower than the grid
    /// with its position on a point of the grid, an asymmetry of 0, or a height of 0.
    pub degenerate: Case,
}

/// The cases of a registered kernel, `None` for a name without an entry in both parts.
pub fn recipe(kind: &str) -> Option<Recipe> {
    Some(Recipe {
        typical: typical(kind)?,
        degenerate: degenerate(kind)?,
    })
}

/// The registered kernels with a recipe: all but `kinetic_ode`.
///
/// Its curve is the result of a solver with a tolerance, which a build may leave out. A difference of two
/// such curves is far coarser than the checks here, so `tests/kinetic_ode.rs` compares it with closed
/// solutions and with differences of tight solves.
pub fn kinds() -> impl Iterator<Item = &'static str> {
    let all = spectrafit_types::ModelTypeStr::ALL.iter();
    all.map(|kind| kind.as_str())
        .filter(|k| *k != "kinetic_ode")
}

/// `n` points on a line from `start` in steps of `step`.
pub fn sweep(start: f64, step: f64, n: u32) -> Vec<Vec<f64>> {
    (0..n).map(|i| vec![start + f64::from(i) * step]).collect()
}

/// 16 points on a square grid from −1 to 0.8, for the kernels of two coordinates.
fn plane() -> Vec<Vec<f64>> {
    (0..16)
        .map(|k| vec![-1.0 + 0.6 * f64::from(k / 4), -1.0 + 0.6 * f64::from(k % 4)])
        .collect()
}

/// Typical values of every registered model, `None` for an unknown one.
///
/// The points stay in the smooth part of each kernel: positive widths, `x > 0` for
/// kernels defined there only, and above the edge of `tauc`.
fn typical(model_type: &str) -> Option<Case> {
    let r = match model_type {
        "gaussian" => Case {
            params: vec![1.5, 0.0, 0.8],
            points: sweep(-2.0, 0.2, 21),
        },
        // model_from_str builds the default 1-D GaussianND, so this recipe is
        // 1-D: [amplitude, center_0, sigma_0]. Higher-D coverage (3-D, 5-D)
        // lives in the kernel unit tests and the solver fit tests.
        "gaussian_nd" => Case {
            params: vec![1.5, 0.0, 0.8],
            points: sweep(-2.0, 0.2, 21),
        },
        "lorentzian" => Case {
            params: vec![1.5, 0.0, 0.8],
            points: sweep(-2.0, 0.2, 21),
        },
        "voigt" => Case {
            // pseudo-Voigt mixture; param order [amplitude, center, sigma, fraction]
            params: vec![1.5, 0.0, 0.8, 0.5],
            points: sweep(-2.0, 0.2, 21),
        },
        "pseudo_voigt" => Case {
            params: vec![1.5, 0.0, 0.8, 0.5],
            points: sweep(-2.0, 0.2, 21),
        },
        "fano" => Case {
            // [amplitude, center, gamma, q]; center off-grid avoids the ε=0 cusp
            params: vec![1.0, 0.1, 0.5, 2.0],
            points: sweep(-2.0, 0.2, 21),
        },
        "constant" => Case {
            params: vec![3.41],
            points: sweep(-2.0, 0.4, 11),
        },
        "linear" => Case {
            // [slope, intercept]
            params: vec![1.42, -0.71],
            points: sweep(-2.0, 0.2, 21),
        },
        "quadratic" => Case {
            // [amplitude, center, offset]
            params: vec![1.5, 0.5, 0.3],
            points: sweep(-2.0, 0.2, 21),
        },
        "polynomial2" => Case {
            // [c0, c1, c2, x0]
            params: vec![1.2, -0.7, 0.35, 0.5],
            points: sweep(-2.0, 0.2, 21),
        },
        "arctan_step" => Case {
            params: vec![2.0, 0.5, 0.8],
            points: sweep(-2.0, 0.2, 21),
        },
        "tanh_step" => Case {
            params: vec![1.5, 0.3, 0.7],
            points: sweep(-2.0, 0.2, 21),
        },
        "erfc_step" => Case {
            // center=0.41 off-grid so no point lands where ∂/∂sigma == 0 exactly
            params: vec![1.5, 0.41, 0.8],
            points: sweep(-2.0, 0.2, 21),
        },
        "double_exponential" => Case {
            // [A1, lam1, A2, lam2]; x is time ≥ 0
            params: vec![2.0, 0.5, 1.0, 1.5],
            points: sweep(0.0, 0.25, 21),
        },
        "cauchy_dispersion" => Case {
            // [a, b, c]; domain x > 0
            params: vec![1.5, 0.3, 0.1],
            points: sweep(0.2, 0.1, 19),
        },
        "gaussian2d" => Case {
            // n-D model: [amplitude, center_x, center_y, sigma_x, sigma_y]
            params: vec![2.0, 0.5, -0.5, 1.0, 1.5],
            points: {
                let mut pts = Vec::new();
                for i in 0..4 {
                    for j in 0..4 {
                        pts.push(vec![-1.0 + (i as f64) * 0.6, -1.0 + (j as f64) * 0.6]);
                    }
                }
                pts
            },
        },

        "log_normal" => Case {
            params: vec![1.5, 1.0, 0.5],
            points: sweep(0.2, 0.2, 20), // x > 0
        },
        "pearson7" => Case {
            // [amplitude, center, sigma, m]
            params: vec![1.5, 0.1, 0.8, 2.5],
            points: sweep(-2.0, 0.2, 21),
        },
        "split_gaussian" => Case {
            // [amplitude, center, sigma_l, sigma_r]; sweep both sides of center
            params: vec![2.0, 0.3, 0.6, 1.0],
            points: sweep(-2.0, 0.2, 21),
        },
        "moffat" => Case {
            // [amplitude, center, sigma, beta]
            params: vec![1.0, 0.0, 0.5, 2.5],
            points: sweep(-2.0, 0.2, 21),
        },
        "students_t" => Case {
            // [amplitude, center, sigma, nu]
            params: vec![1.0, 0.0, 0.5, 3.0],
            points: sweep(-2.0, 0.2, 21),
        },
        "split_pearson7" => Case {
            // [amplitude, center, sigma_l, sigma_r, m_l, m_r]
            params: vec![2.0, 0.3, 0.6, 1.0, 2.0, 3.0],
            points: sweep(-2.0, 0.2, 21),
        },
        "breit_wigner" => Case {
            // [amplitude, center, sigma, q]
            params: vec![2.0, 1.5, 1.0, 1.7],
            points: sweep(-2.0, 0.3, 21),
        },
        "asym_ir" => Case {
            // [amplitude, center, sigma, k]; keep near center to avoid sigmoid clamp
            params: vec![2.0, 1.0, 0.8, 1.0],
            points: sweep(-0.5, 0.2, 16),
        },
        "harmonic_ir" => Case {
            // [amplitude, center, sigma]; sweep around resonance, offset off-grid
            params: vec![1.0, 1.5, 0.5],
            points: sweep(0.3, 0.1, 23),
        },
        "tauc" => Case {
            // [amplitude, e_gap, exponent]; all x > e_gap (smooth side of edge)
            params: vec![1.0, 1.0, 0.5],
            points: sweep(1.2, 0.1, 19),
        },
        "kww" => Case {
            // [amplitude, tau, beta]; x ≥ 0
            params: vec![2.0, 1.0, 0.7],
            points: sweep(0.1, 0.1, 20),
        },

        "true_voigt" => Case {
            // [amplitude, center, sigma, gamma]
            params: vec![1.5, 0.41, 0.8, 0.6],
            points: sweep(-4.0, 0.2, 41),
        },
        "skewed_gaussian" => Case {
            // [amplitude, center, sigma, gamma]
            params: vec![1.5, 0.5, 0.8, 1.5],
            points: sweep(-1.0, 0.15, 21),
        },
        "exp_gaussian" => Case {
            // [amplitude, center, sigma, gamma]
            params: vec![2.0, 0.5, 1.0, 0.8],
            points: sweep(-1.0, 0.275, 21),
        },
        "doniach_sunjic" => Case {
            // [amplitude, center, sigma, gamma]
            params: vec![1.5, 0.1, 0.8, 0.15],
            points: sweep(-2.0, 0.2, 21),
        },

        "saturating_exponential" => Case {
            // [amplitude, rate]; x ≥ 0, rate > 0 keeps exp argument negative
            params: vec![3.0, 0.5],
            points: sweep(0.0, 0.25, 21),
        },

        "power_saturation" => Case {
            // [amplitude, rate]; x ≥ 0, rate > 0; NIST Misra1b domain
            params: vec![338.0, 3.9e-4],
            points: sweep(0.0, 50.0, 21),
        },

        "power_law_offset" => Case {
            // [amplitude, offset, shape]; Bennett5 domain: offset + x > 0.
            // amplitude is negative for Bennett5; offset ≈ 46.7 keeps u > 0
            // for x in [7, 13].  Use certified-neighbourhood params.
            params: vec![-2523.5, 46.74, 0.9322],
            points: sweep(7.0, 13.0, 21),
        },

        "mgh09_rational" => Case {
            // [amplitude, num_lin, den_lin, den_const]; MGH09 domain: D > 0.
            // Use certified-neighbourhood params where discriminant < 0 → D > 0 everywhere.
            // x in [0.0625, 4.0] mirrors the MGH09 data range (positive x only).
            params: vec![
                1.9280693458e-01,
                1.9128232873e-01,
                1.2305650693e-01,
                1.3606233068e-01,
            ],
            points: sweep(0.0625, 4.0, 21),
        },

        "rational_cubic" => Case {
            // [a0, a1, a2, a3, b1, b2, b3] on x in [-4, 8], where D stays in
            // [0.97, 3.19].
            params: vec![1.2, 0.3, 0.15, 0.02, 0.05, 0.02, 0.001],
            points: sweep(-4.0, 0.6, 21),
        },

        "generalised_logistic" => Case {
            // [amplitude, shift, rate, shape] on x in [-4, 8] (sweep takes a
            // STEP, so 0.6 x 20), where 1 + exp(shift − rate·x) runs 1.14 to 17.4.
            params: vec![2.5, 1.2, 0.4, 1.4],
            points: sweep(-4.0, 0.6, 21),
        },

        "exp_over_linear" => Case {
            // [rate, lin_const, lin_slope]; Chwirut2's certified values on its own
            // x range 0.5 to 6 (sweep takes a STEP, so 0.275 x 20), where the
            // denominator runs 0.011 to 0.078 — small but
            // strictly positive, and never near the root at x = -0.425.
            params: vec![1.6657666537e-01, 5.1653291286e-03, 1.2150007096e-02],
            points: sweep(0.5, 0.275, 21),
        },

        "pci_approx" => Case {
            // [amplitude, center, sigma, asymmetry]
            params: vec![1.5, 0.1, 0.8, 0.7],
            points: sweep(-2.0, 0.2, 21),
        },
        // [amplitude, center, lam1, lam2]; the onset lies between two points
        "exp_conv_exp" | "exp_conv_exp_step" => Case {
            params: vec![1.5, 0.1, 1.7, 0.6],
            points: sweep(-1.0, 0.4, 21),
        },
        // [amplitude, center, sigma, gamma]
        "exp_gaussian_left" | "exp_gaussian_step" => Case {
            params: vec![2.0, 0.5, 1.0, 0.8],
            points: sweep(-1.9, 0.275, 21),
        },
        // [amplitude_0, amplitude_1, k_0_1, k_1, population_0, population_1, center, sigma]
        "kinetic_species" => Case {
            params: vec![1.5, -0.7, 1.3, 0.4, 1.0, 0.3, 0.2, 0.3],
            points: sweep(-1.0, 0.4, 21),
        },
        // [amplitude, center, sigma, tau]
        "irf_exp" => Case {
            params: vec![2.0, 0.5, 0.6, 1.7],
            points: sweep(-1.9, 0.375, 21),
        },
        "hill" => Case {
            // [amplitude, x_half, n]; x > 0
            params: vec![2.0, 1.45, 1.8],
            points: sweep(0.2, 0.2, 21),
        },
        "logarithmic" => Case {
            // [amplitude, x_off]; x + x_off > 0
            params: vec![2.0, 0.55],
            points: sweep(0.2, 0.2, 21),
        },
        // [amplitude, shift]; no point comes near one of the table, where the curvature jumps
        "reference" => Case {
            params: vec![1.5, 0.13],
            points: sweep(-2.04, 0.2, 21),
        },
        // [c0, c1, c2, x_min, x_max]; the last points lie outside the domain
        "chebyshev" => Case {
            params: vec![0.7, -1.2, 0.8, -1.9, 1.6],
            points: sweep(-2.0, 0.2, 21),
        },
        // [c0 … c4, t0, t1, t2]; no point on a knot, the outer ones lie outside
        "bspline" => Case {
            params: vec![0.7, -1.2, 0.8, 1.5, 0.3, -1.9, 0.13, 1.7],
            points: sweep(-2.0, 0.2, 21),
        },
        // The coefficients by order, then the rectangle; some points lie outside
        "poly2d" => Case {
            params: vec![
                0.7, -1.2, 0.8, 1.5, 0.3, -0.6, 0.9, 0.4, -1.1, 0.5, -0.9, 0.7, -1.3, 1.6,
            ],
            points: plane(),
        },
        "sinusoid" => Case {
            // [amplitude, omega, phase]
            params: vec![1.2, 3.1, 0.4],
            points: sweep(-1.95, 0.2, 21),
        },
        "gaussian2d_corr" => Case {
            // [amplitude, center_x, center_y, sigma_x, sigma_y, rho]
            params: vec![2.0, 0.5, -0.5, 1.0, 1.5, 0.95],
            points: plane(),
        },

        _ => return None,
    };
    Some(r)
}

/// The degenerate parameters and the points of a kernel, `None` for an unknown one.
///
/// `split_pearson7` takes equal exponents: with unequal ones its second derivative jumps at
/// the centre, and the central difference there is no better than the tolerance.
fn degenerate(kind: &str) -> Option<Case> {
    let line = sweep(-2.0, 0.2, 21);
    let positive = sweep(0.2, 0.2, 20);
    let at = line[10][0];
    let peak = |rest: &[f64]| [&[1.5, at, NARROW], rest].concat();
    let (params, points) = match kind {
        "gaussian" | "lorentzian" | "arctan_step" | "tanh_step" | "erfc_step" => (peak(&[]), line),
        "voigt" | "pseudo_voigt" => (peak(&[0.5]), line),
        "true_voigt" | "skewed_gaussian" | "exp_gaussian" | "doniach_sunjic" => {
            (peak(&[NARROW]), line)
        }
        "fano" => (vec![1.0, at, NARROW, 2.0], line),
        "pearson7" | "moffat" => (peak(&[2.5]), line),
        "students_t" => (peak(&[3.0]), line),
        "breit_wigner" => (peak(&[1.7]), line),
        "asym_ir" => (peak(&[1.0]), line),
        "split_gaussian" => (peak(&[NARROW]), line),
        "split_pearson7" => (peak(&[NARROW, 2.0, 2.0]), line),
        "gaussian2d" | "gaussian_nd" => {
            let points = plane();
            let params = vec![2.0, points[5][0], points[5][1], NARROW, NARROW];
            (params, points)
        }
        "harmonic_ir" => {
            let points = sweep(0.3, 0.1, 23);
            (vec![1.5, points[11][0], NARROW], points)
        }
        "log_normal" => (vec![1.5, 1.0, NARROW], positive),
        "constant" => (vec![0.0], line),
        "linear" => (vec![0.0, -0.71], line),
        "quadratic" => (vec![0.0, at, 0.3], line),
        "polynomial2" => (vec![0.0, -0.4, 0.3, at], line),
        // The domain is far away from 0 in its own length.
        "chebyshev" => (
            vec![0.0, -0.4, 0.0, 7100.0, 7101.0],
            sweep(7100.0, 0.05, 21),
        ),
        // Two knots close to each other.
        "bspline" => (
            vec![0.0, -0.4, 0.0, 0.3, 0.0, -2.0, -1.95, 2.0],
            sweep(-1.9, 0.19, 21),
        ),
        "poly2d" => {
            let points = plane();
            let far = points.iter().map(|p| vec![p[0] + 7100.0, p[1]]);
            let mut params = vec![0.0; 10];
            params[3] = 0.4;
            params.extend([7099.0, 7101.0, -1.0, 1.0]);
            (params, far.collect())
        }
        "rational_cubic" => (vec![0.0, 0.3, 0.15, 0.02, 0.05, 0.02, 0.001], line),
        "generalised_logistic" => (vec![0.0, 1.2, 0.4, 1.4], line),
        "double_exponential" => (vec![0.0, 0.5, 1.0, 1.5], line),
        "tauc" => (vec![0.0, 1.0, 0.5], sweep(1.2, 0.1, 19)),
        "cauchy_dispersion" => (vec![0.0, 0.3, 0.1], positive),
        "kww" => (vec![0.0, 1.0, 0.7], positive),
        "saturating_exponential" => (vec![0.0, 0.5], positive),
        "power_saturation" => (vec![0.0, 3.9e-4], sweep(0.0, 50.0, 21)),
        "power_law_offset" => (vec![0.0, 46.74, 0.9322], sweep(7.0, 13.0, 21)),
        "mgh09_rational" => (vec![0.0, 0.19, 0.12, 0.14], sweep(0.0625, 4.0, 21)),
        "exp_over_linear" => (vec![0.0, 5.165e-3, 1.215e-2], sweep(0.5, 0.275, 21)),
        // The Lorentzian limit.
        "pci_approx" => (vec![1.5, 0.1, 0.8, 0.0], line),
        // Equal rates.
        "exp_conv_exp" | "exp_conv_exp_step" => (vec![1.5, 0.1, 0.8, 0.8], sweep(-1.0, 0.4, 21)),
        "exp_gaussian_left" | "exp_gaussian_step" => (peak(&[NARROW]), line),
        // Rates twelve orders apart and no width.
        "kinetic_species" => (
            vec![1.5, -0.7, 1.0, 1e-12, 1.0, 0.0, 0.1, 0.0],
            sweep(-1.0, 0.4, 21),
        ),
        // No width: the bare decay.
        "irf_exp" => (vec![1.5, 0.1, 0.0, 0.8], sweep(-1.0, 0.4, 21)),
        // No steepness.
        "hill" => (vec![2.0, 1.45, 0.0], positive),
        "logarithmic" => (vec![0.0, 0.55], positive),
        "reference" => (vec![0.0, 0.13], line),
        // No frequency: the curve is a constant.
        "sinusoid" => (vec![1.2, 0.0, 0.4], line),
        "gaussian2d_corr" => (vec![2.0, 0.5, -0.5, 1.0, 1.5, -0.95], plane()),
        _ => return None,
    };
    Some(Case { params, points })
}
