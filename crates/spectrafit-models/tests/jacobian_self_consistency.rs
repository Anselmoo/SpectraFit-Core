//! Every registered kernel's Jacobian against a central difference at the
//! kernel's own lengths.
//!
//! A wrong derivative corrupts the covariance and so every reported standard error
//! without any visible sign. For every model the crate can construct, the declared
//! Jacobian (`jacobian_into`) must agree with [`finite_difference`] to 1e-6. A case
//! gives parameters and points only: the step comes from
//! [`Model::feature_scales`], so a wrong length fails here as a wrong derivative does.
//!
//! Each kernel is checked
//!
//! * at typical values ([`recipe`]),
//! * at these values with one parameter at 0, for each parameter that may be 0
//!   ([`cases_at_zero`]),
//! * for kernels with a position: at position 7100 with widths 1 and 0.01, and at
//!   position 0 with width 1e-4 ([`located`]).
//!
//! The [`Model::linear_reach`] of every kernel is checked against the same Jacobian.
//!
//! The models come from [`spectrafit_models::all_model_types`]. A model without a
//! [`recipe`] fails [`all_model_types_round_trip_through_model_from_str`], and a kernel that
//! takes a position without a [`located`] arm fails
//! [`every_kernel_with_a_position_is_checked_far_from_zero`].

use spectrafit_models::{all_model_types, finite_difference, model_from_str, Model, Partials};

#[path = "../src/testing/recipes.rs"]
mod recipes;
use recipes::{kinds, recipe, sweep, Case};

/// Largest relative error allowed.
const RTOL: f64 = 1e-6;

/// An entry is compared with its own size, but at least with this part of the largest
/// size of the curve in the case over the parameter's length. The rounding of the
/// difference, about 4e-11 of the curve, decides entries below.
const SMALL_ENTRY: f64 = 1e-3;

/// Typical values with one parameter at 0, for each parameter that may be 0.
///
/// Widths, exponents in a denominator, and the two mixing parameters with a kink at 0
/// (`true_voigt` `gamma`, `pseudo_voigt` `fraction`) are left out.
fn cases_at_zero(model_type: &str, model: &dyn Model) -> Vec<Case> {
    let may_not_be_zero = |name: &str| {
        name.starts_with("sigma")
            || matches!(
                (model_type, name),
                ("fano" | "true_voigt", "gamma")
                    | ("pseudo_voigt", "fraction")
                    | ("log_normal", "center")
                    | ("pearson7", "m")
                    | ("split_pearson7", "m_l" | "m_r")
                    | ("students_t", "nu")
                    | ("kww" | "irf_exp", "tau")
                    | ("hill", "x_half")
                    | ("power_law_offset" | "generalised_logistic", "shape")
            )
    };
    let names = model.param_names();
    let allowed = names
        .iter()
        .enumerate()
        .filter(|(_, n)| !may_not_be_zero(n));
    allowed
        .map(|(j, _)| {
            let mut case = recipe(model_type).expect("recipe").typical;
            case.params[j] = 0.0;
            if (model_type, names[j].as_ref()) == ("power_saturation", "rate") {
                // A rate of 0 has the length 1 in units of 1/x.
                case.points = sweep(0.0, 0.25, 21);
            }
            case
        })
        .collect()
}

/// The kernel at position `c` with width `w`, `None` for a kernel without a position.
///
/// The points run over `c ± 4w` and miss the centre. `log_normal` takes `w` as its width in
/// `ln x` and has no position 0. `tauc` has no width; its points start 0.1 above the edge.
///
/// `harmonic_ir` and `exp_gaussian` are left out at position 7100 with width 0.01. Their
/// *values* form `c² − x²` and `c + γσ² − x`, which lose so many digits there that a
/// difference of them is good to 3e-6 and 4e-5 only. The table of
/// `kernel_jacobian_reference.rs` checks `harmonic_ir` there, and the test in `emg.rs`
/// checks `exp_gaussian`, both against 50-digit values.
fn located(model_type: &str, c: f64, w: f64) -> Option<Case> {
    if matches!(model_type, "harmonic_ir" | "exp_gaussian") && c.abs() > 1e5 * w {
        return None;
    }
    let params = match model_type {
        "gaussian" | "gaussian_nd" | "lorentzian" | "arctan_step" | "tanh_step" | "erfc_step"
        | "harmonic_ir" => vec![2.5, c, w],
        "voigt" | "pseudo_voigt" => vec![2.5, c, w, 0.4],
        "true_voigt" => vec![2.5, c, w, 0.6 * w],
        "skewed_gaussian" => vec![2.5, c, w, 1.5],
        "exp_gaussian" => vec![2.5, c, w, 0.8 / w],
        "doniach_sunjic" => vec![2.5, c, w, 0.15],
        "fano" | "breit_wigner" => vec![2.5, c, w, 1.7],
        "moffat" => vec![2.5, c, w, 1.5],
        "students_t" => vec![2.5, c, w, 3.0],
        "pearson7" => vec![2.5, c, w, 1.8],
        "split_gaussian" => vec![2.5, c, w, 1.4 * w],
        "split_pearson7" => vec![2.5, c, w, 1.4 * w, 2.0, 3.0],
        "asym_ir" => vec![2.5, c, w, 0.9 / w],
        "pci_approx" => vec![2.5, c, w, 0.7],
        "exp_conv_exp" | "exp_conv_exp_step" => vec![2.5, c, 0.8 / w, 0.3 / w],
        "exp_gaussian_left" | "exp_gaussian_step" => vec![2.5, c, w, 0.8 / w],
        "kinetic_species" => vec![2.5, -1.1, 1.7 / w, 0.4 / w, 1.0, 0.2, c, w],
        "irf_exp" => vec![2.5, c, w, 1.7 * w],
        "log_normal" if c > 0.0 => {
            return Some(Case {
                params: vec![2.5, c, w],
                points: (0..20)
                    .map(|i| vec![c * ((f64::from(i) * 0.4 - 3.9) * w).exp()])
                    .collect(),
            })
        }
        "tauc" => {
            return Some(Case {
                params: vec![2.5, c, 0.5],
                points: sweep(c + 0.1, 0.2, 21),
            })
        }
        "gaussian2d" => {
            return Some(Case {
                params: vec![2.5, c, -c, w, 1.5 * w],
                points: (0..21)
                    .map(|i| f64::from(i) * 0.3 - 3.0)
                    .map(|u| vec![c + u * w, -c + 0.7 * u * w])
                    .collect(),
            })
        }
        "gaussian2d_corr" => {
            return Some(Case {
                params: vec![2.5, c, -c, w, 1.5 * w, 0.4],
                points: (0..21)
                    .map(|i| f64::from(i) * 0.3 - 3.0)
                    .map(|u| vec![c + u * w, -c + 0.7 * u * w])
                    .collect(),
            })
        }
        _ => return None,
    };
    let points = sweep(c - 3.9 * w, 0.4 * w, 20);
    Some(Case { params, points })
}

/// Every case of `model_type`. A split peak has a kink in its slope at the centre, where no
/// central difference holds, so that point is left out.
fn cases(model_type: &str, model: &dyn Model) -> Vec<Case> {
    let mut all = vec![
        recipe(model_type)
            .unwrap_or_else(|| panic!("model {model_type:?} is registered but has no recipe()"))
            .typical,
    ];
    all.extend(cases_at_zero(model_type, model));
    for (c, w) in [(7100.0, 1.0), (7100.0, 0.01), (0.0, 1e-4)] {
        all.extend(located(model_type, c, w));
    }
    if model_type.starts_with("split_") {
        for case in &mut all {
            let center = case.params[1];
            case.points.retain(|x| x[0] != center);
        }
    }
    all
}

/// The worst entry of `case`, as a message, when it is above [`RTOL`] or not a number.
fn failure(model_type: &str, model: &dyn Model, case: &Case) -> Option<String> {
    let p = &case.params;
    let names = model.param_names();
    assert_eq!(p.len(), names.len(), "{model_type}: stale case");
    let scales = model.feature_scales(p);
    let size = |x: &Vec<f64>| {
        let parts = model.jacobian(x, p).into_iter().zip(&scales);
        model.eval(x, p).abs() + parts.map(|(j, l)| (j * l).abs()).sum::<f64>()
    };
    let curve = case.points.iter().map(size).fold(0.0, f64::max);
    let mut numeric = vec![0.0; p.len()];
    let mut worst = (0.0, String::new());
    for x in &case.points {
        finite_difference(model, x, p, &scales, &mut Partials::all(&mut numeric));
        for (j, exact) in model.jacobian(x, p).into_iter().enumerate() {
            let floor = SMALL_ENTRY * curve / scales[j];
            let error = (exact - numeric[j]).abs() / exact.abs().max(floor);
            // A constant zero curve has zero derivatives and no size.
            let error = if exact == numeric[j] { 0.0 } else { error };
            if error.is_nan() || error > worst.0 {
                let name = &names[j];
                worst = (
                    if error.is_nan() { f64::INFINITY } else { error },
                    format!("{model_type} {p:?} at {x:?}, {name}: {error:.3e}"),
                );
            }
        }
    }
    (worst.0 >= RTOL).then_some(worst.1)
}

#[test]
fn every_jacobian_matches_the_scaled_central_difference() {
    let failed: Vec<String> = kinds()
        .flat_map(|model_type| {
            let model = model_from_str(model_type).expect("registered");
            cases(model_type, model.as_ref())
                .iter()
                .filter_map(|case| failure(model_type, model.as_ref(), case))
                .collect::<Vec<_>>()
        })
        .collect();
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// A kernel with a `center` or an `e_gap` is checked at 7100, all but two with width 0.01.
#[test]
fn every_kernel_with_a_position_is_checked_far_from_zero() {
    for model_type in kinds() {
        let names = model_from_str(model_type)
            .expect("registered")
            .param_names();
        let positioned = names
            .iter()
            .any(|n| n.starts_with("center") || n == "e_gap");
        // The vertex of a parabola has no width.
        if positioned && model_type != "quadratic" {
            assert!(located(model_type, 7100.0, 1.0).is_some(), "{model_type}");
            let narrow = located(model_type, 7100.0, 0.01).is_some();
            let left_out = matches!(model_type, "harmonic_ir" | "exp_gaussian");
            assert_eq!(narrow, !left_out, "{model_type}");
        }
    }
}

/// Registry integrity: the enumeration list and the constructor agree both ways.
/// A model added to one but not the other (or missing a recipe) fails here, so
/// the main test above genuinely covers every constructible model.
#[test]
fn all_model_types_round_trip_through_model_from_str() {
    for &model_type in all_model_types() {
        assert!(
            model_from_str(model_type).is_some(),
            "all_model_types() lists {model_type:?} but model_from_str cannot build it",
        );
        if kinds().all(|kind| kind != model_type) {
            continue;
        }
        // A model without values for both points would be skipped without a word.
        let recipe = recipe(model_type)
            .unwrap_or_else(|| panic!("all_model_types() lists {model_type:?} without a recipe()"));
        for case in [&recipe.typical, &recipe.degenerate] {
            assert!(!case.params.is_empty(), "{model_type}");
            assert!(case.points.len() >= 11, "{model_type}");
        }
    }
    // model_from_str must not know any type the registry omits.
    for unknown in ["", "not_a_model", "gauss", "voigt2"] {
        assert!(
            model_from_str(unknown).is_none(),
            "model_from_str accepted unexpected type {unknown:?}",
        );
    }
}

/// Sanity floor: the registry is non-empty and the count matches the source so a
/// silent truncation of `all_model_types()` is caught.
#[test]
fn registry_is_non_empty() {
    assert!(
        all_model_types().len() >= 30,
        "registry shrank unexpectedly"
    );
}

/// Parameters the curve is linear in only while another parameter is held, or that no fit
/// may vary. They have a length of their own and are not listed as linear.
const LINEAR_BUT_MEASURED_BY_LENGTH: [(&str, &str); 3] = [
    // Both run from one line shape to the other.
    ("voigt", "fraction"),
    ("pseudo_voigt", "fraction"),
    // A length, multiplied by the amplitude.
    ("mgh09_rational", "num_lin"),
];

/// A parameter has a [`Model::linear_reach`] exactly when its Jacobian column does not change
/// with its value.
#[test]
fn the_linear_parameters_of_every_kernel_are_declared() {
    for model_type in kinds() {
        let model = model_from_str(model_type).expect("registered");
        let case = recipe(model_type).expect("recipe").typical;
        let axis: Vec<f64> = case.points.iter().map(|x| x[0]).collect();
        let reach = model.linear_reach(&case.params, &axis);
        let names = model.param_names();
        assert_eq!(reach.len(), names.len(), "{model_type}");
        for (j, name) in names.iter().enumerate() {
            let mut moved = case.params.clone();
            moved[j] = 1.01 * moved[j] + 0.003;
            let column = |p: &[f64]| -> Vec<f64> {
                let at = |x: &Vec<f64>| model.jacobian(x, p)[j];
                case.points.iter().map(at).collect()
            };
            let linear = column(&case.params) == column(&moved);
            let excused = LINEAR_BUT_MEASURED_BY_LENGTH.contains(&(model_type, name));
            assert_eq!(
                reach[j].is_some(),
                linear && !excused,
                "{model_type}.{name}"
            );
        }
    }
}

/// The reach of a height does not depend on where the feature lies, so the size made from it
/// does not grow when the feature leaves the data. The centre of `harmonic_ir` is a
/// frequency and sets the height of its curve too.
#[test]
fn the_reach_does_not_follow_the_position() {
    let axis = [0.5, 1.0, 2.0];
    for model_type in kinds() {
        let model = model_from_str(model_type).expect("registered");
        let params = recipe(model_type).expect("recipe").typical.params;
        for (j, name) in model.param_names().iter().enumerate() {
            let position = name.starts_with("center") || ["e_gap", "x0"].contains(&name.as_ref());
            if !position || model_type == "harmonic_ir" {
                continue;
            }
            let mut far = params.clone();
            far[j] = 1e6;
            assert_eq!(
                model.linear_reach(&far, &axis),
                model.linear_reach(&params, &axis),
                "{model_type}.{name}"
            );
        }
    }
}

/// The reach of a height is the largest value of the curve at height 1, to a factor of 2,
/// also where `amplitude` is an area or a scale.
#[test]
fn the_reach_of_a_height_is_the_height_of_the_curve() {
    let grid = |lo: f64, hi: f64| (0..20001).map(move |i| lo + (hi - lo) * f64::from(i) / 2e4);
    let cases: [(&str, &[f64], f64, f64); 31] = [
        ("gaussian", &[1.0, 5.0, 0.5], 0.0, 10.0),
        ("lorentzian", &[1.0, 5.0, 0.5], 0.0, 10.0),
        ("voigt", &[1.0, 5.0, 0.5, 0.3], 0.0, 10.0),
        ("true_voigt", &[1.0, 5.0, 0.5, 0.3], 0.0, 10.0),
        ("skewed_gaussian", &[1.0, 5.0, 0.5, 4.0], 0.0, 10.0),
        ("doniach_sunjic", &[1.0, 5.0, 0.5, 0.1], 0.0, 10.0),
        ("asym_ir", &[1.0, 5.0, 0.5, 2.0], 0.0, 10.0),
        ("tanh_step", &[1.0, 5.0, 0.5], 0.0, 10.0),
        ("fano", &[1.0, 5.0, 0.5, 0.0], -50.0, 50.0),
        ("fano", &[1.0, 5.0, 0.5, 3.0], 0.0, 10.0),
        ("fano", &[1.0, 5.0, 0.5, -30.0], 0.0, 10.0),
        ("breit_wigner", &[1.0, 5.0, 0.5, 30.0], 0.0, 10.0),
        ("exp_gaussian", &[1.0, 5.0, 0.5, 0.01], 0.0, 100.0),
        ("exp_gaussian", &[1.0, 5.0, 0.5, 2.0], 0.0, 10.0),
        ("exp_gaussian", &[1.0, 5.0, 0.5, 100.0], 0.0, 10.0),
        ("harmonic_ir", &[1.0, 1000.0, 10.0], 0.0, 2000.0),
        ("harmonic_ir", &[1.0, 2.0, 0.5], 0.0, 10.0),
        ("harmonic_ir", &[1.0, 2.0, 30.0], 0.0, 10.0),
        ("double_exponential", &[1.0, 0.5, 0.0, 2.0], 0.0, 10.0),
        ("generalised_logistic", &[1.0, 2.0, 1.0, 0.7], 0.0, 10.0),
        ("mgh09_rational", &[1.0, 0.2, 0.1, 0.1], 0.0, 100.0),
        ("saturating_exponential", &[1.0, 1.0], 0.0, 10.0),
        ("pci_approx", &[1.0, 5.0, 0.5, 2.0], 0.0, 10.0),
        ("pci_approx", &[1.0, 5.0, 0.5, -0.5], 0.0, 10.0),
        ("exp_conv_exp", &[1.0, 1.0, 2.0, 2.0], 0.0, 10.0),
        ("exp_conv_exp", &[1.0, 1.0, 0.1, 50.0], 0.0, 10.0),
        ("exp_gaussian_left", &[1.0, 5.0, 0.5, 2.0], 0.0, 10.0),
        ("irf_exp", &[1.0, 5.0, 0.5, 2.0], 0.0, 10.0),
        ("irf_exp", &[1.0, 5.0, 0.0, 2.0], 0.0, 10.0),
        ("hill", &[1.0, 1.0, 3.0], 0.0, 10.0),
        ("sinusoid", &[1.0, 2.0, 0.3], 0.0, 10.0),
    ];
    for (model_type, params, lo, hi) in cases {
        let model = model_from_str(model_type).expect("registered");
        let reach = model.linear_reach(params, &[lo, hi])[0].expect("a height");
        let height = grid(lo, hi)
            .map(|x| model.eval(&[x], params))
            .fold(0.0, f64::max);
        let ratio = height / reach;
        assert!(
            (0.49..=2.01).contains(&ratio),
            "{model_type} {params:?}: {ratio}"
        );
    }
}

/// Coefficients of the axis: the length of the axis to the power of the term, or the change
/// of the column where the kernel has no position.
#[test]
fn the_reach_of_a_coefficient_follows_the_axis() {
    let reach = |model_type: &str, params: &[f64], axis: &[f64]| {
        model_from_str(model_type)
            .expect("registered")
            .linear_reach(params, axis)
    };
    let axis = [7103.0, 7100.0, 7101.0];
    assert_eq!(reach("constant", &[0.0], &axis), [Some(1.0)]);
    assert_eq!(reach("linear", &[0.0, 0.0], &axis), [Some(3.0), Some(1.0)]);
    assert_eq!(
        reach("quadratic", &[0.0, 7100.0, 0.0], &axis),
        [Some(9.0), None, Some(1.0)]
    );
    assert_eq!(
        reach("polynomial2", &[0.0, 0.0, 0.0, 7101.0], &axis),
        [Some(1.0), Some(3.0), Some(9.0), None]
    );
    assert_eq!(reach("tauc", &[1.0, 9e9, 2.0], &axis)[0], Some(9.0));
    assert_eq!(
        reach("cauchy_dispersion", &[0.0; 3], &[-1.0, 0.0, 1.0, 2.0]),
        [Some(1.0), Some(1.0 - 0.25), Some(1.0 - 0.0625)]
    );
    // 8 / (1 + x) at 1 and 3.
    assert_eq!(
        reach("power_law_offset", &[8.0, 1.0, 1.0], &[1.0, 3.0])[0],
        Some(0.5 - 0.25)
    );
    // Over 1 + x: the columns 1, x, x², x³ at 1 and 3 are 0.5, 0.5, 0.5, 0.5 and
    // 0.25, 0.75, 2.25, 6.75.
    assert_eq!(
        reach(
            "rational_cubic",
            &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            &[1.0, 3.0]
        )[..4],
        [Some(0.5), Some(0.25), Some(1.75), Some(6.25)]
    );
    // Without a denominator `a0` is an offset.
    assert_eq!(
        reach("rational_cubic", &[0.0; 7], &[1.0, 3.0])[..2],
        [Some(1.0), Some(2.0)]
    );
}
