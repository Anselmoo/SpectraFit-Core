//! `kinetic_ode` against closed solutions, against `kinetic_species` and against differences of tight
//! solves. Needs the solver: `cargo test -p spectrafit-models --features ode`.

use spectrafit_models::kinetic_ode::{solves_on_this_thread, KineticOde, Network};
use spectrafit_models::kinetic_species::{KineticSpecies, Scheme};
use spectrafit_models::{Model, Tangent};

/// A model with the reactions `rates` between `species` species.
fn model(species: usize, rates: &[&str]) -> KineticOde {
    let amplitudes: Vec<String> = (0..species).map(|i| format!("amplitude_{i}")).collect();
    let names = amplitudes.iter().map(String::as_str);
    KineticOde::new(Network::from_names(names.chain(rates.iter().copied())))
}

fn curve(model: &KineticOde, xs: &[f64], params: &[f64]) -> Vec<f64> {
    let mut out = vec![f64::NAN; xs.len()];
    model.curve_into(xs, params, &mut out).expect("solved");
    out
}

/// Every column, row-major.
fn columns(model: &KineticOde, xs: &[f64], params: &[f64]) -> Vec<f64> {
    let mut out = vec![f64::NAN; xs.len() * params.len()];
    let every = vec![Tangent::Unit; params.len()];
    let done = model.partials_into(xs, params, &every, &mut out);
    done.expect("solved");
    out
}

fn line(start: f64, step: f64, n: usize) -> Vec<f64> {
    (0..n).map(|i| start + step * i as f64).collect()
}

/// Largest difference of `got` and `want` relative to the largest `want`.
fn worst(got: impl IntoIterator<Item = f64>, want: impl IntoIterator<Item = f64>) -> f64 {
    let pairs: Vec<(f64, f64)> = got.into_iter().zip(want).collect();
    let size = pairs.iter().fold(0.0_f64, |m, (_, w)| m.max(w.abs()));
    let far = |(g, w): &(f64, f64)| (g - w).abs();
    let largest = pairs.iter().map(far).fold(0.0_f64, f64::max);
    assert!(pairs.iter().all(|(g, _)| g.is_finite()));
    if size == 0.0 {
        largest
    } else {
        largest / size
    }
}

/// Two of species 0 give one of species 1: `n₀ = p/(1 + 2kpt)` and `n₁ = (p − n₀)/2`.
#[test]
fn the_dimerisation_has_its_closed_solution() {
    let model = model(2, &["k_0_0_to_1"]);
    let (k, p, center) = (0.7, 1.6, 0.4);
    let params = [2.0, -0.5, k, p, 0.0, center, 1e-10, 1e-13];
    let xs = line(-1.0, 0.23, 60);
    let left = |x: f64| p / (1.0 + 2.0 * k * p * (x - center));
    let value = |x: f64| {
        let n = left(x);
        if x > center {
            2.0 * n - 0.5 * (p - n) / 2.0
        } else {
            0.0
        }
    };
    let want: Vec<f64> = xs.iter().map(|&x| value(x)).collect();
    assert!(worst(curve(&model, &xs, &params), want) < 1e-8);
    // ∂n₀/∂k = −2p·t·(n₀/p)²·p = −2t·n₀²; the signal is 2.25·n₀ − const.
    let got = columns(&model, &xs, &params);
    let column = |j: usize| got.iter().skip(j).step_by(params.len()).copied();
    let after = |x: f64, value: f64| if x > center { value } else { 0.0 };
    let by_rate = |&x: &f64| after(x, -2.25 * 2.0 * (x - center) * left(x).powi(2));
    assert!(worst(column(2), xs.iter().map(by_rate)) < 1e-7);
    // ∂n₀/∂p = (n₀/p)²
    let by_population = |&x: &f64| after(x, 2.25 * (left(x) / p).powi(2) - 0.25);
    assert!(worst(column(3), xs.iter().map(by_population)) < 1e-7);
    let by_center = |&x: &f64| after(x, 2.25 * 2.0 * k * left(x).powi(2));
    assert!(worst(column(5), xs.iter().map(by_center)) < 1e-7);
    // The constants have no derivative.
    assert!(column(6).chain(column(7)).all(|v| v == 0.0));
}

/// A first-order chain is what `kinetic_species` solves in closed form.
#[test]
fn a_first_order_chain_agrees_with_kinetic_species() {
    let rates = ["k_0_1", "k_1_2", "k_2"];
    let scheme = Scheme::from_names(
        ["amplitude_0", "amplitude_1", "amplitude_2"]
            .into_iter()
            .chain(rates),
    );
    let closed = KineticSpecies::new(scheme);
    let solved = model(3, &rates);
    let xs = line(-2.0, 0.13, 300);
    for k in [[1.5, 0.3, 0.02], [40.0, 0.5, 0.05], [0.2, 3.0, 0.0]] {
        // On the point 6 the onset: both have their first value there.
        let start = [1.0, -0.4, 0.7, k[0], k[1], k[2], 1.0, 0.0, 0.0, xs[6]];
        let of_closed = [&start[..], &[0.0]].concat();
        let of_solved = [&start[..], &[1e-10, 1e-13]].concat();
        let mut want = vec![0.0; xs.len()];
        closed.eval_slice_into(&xs, &of_closed, &mut want);
        let got = curve(&solved, &xs, &of_solved);
        // Point by point where the curve has not decayed or passes through 0, too.
        let size = want.iter().fold(0.0_f64, |m, w| m.max(w.abs()));
        for (got, want) in got.iter().zip(&want).filter(|(_, w)| w.abs() > 1e-2 * size) {
            assert!((got / want - 1.0).abs() <= 1e-7, "{k:?}: {got} for {want}");
        }
        let far = worst(got, want);
        println!("{k:?}: value {far:.1e}");
        assert!(far <= 1e-7, "{k:?}: {far:e}");
        let every = [Tangent::Unit; 11];
        let mut want = vec![0.0; xs.len() * 11];
        closed.jac_slice_into(&xs, &of_closed, &every, &mut want);
        let got = columns(&solved, &xs, &of_solved);
        for j in 0..10 {
            let far = worst(
                got.iter().skip(j).step_by(12).copied(),
                want.iter().skip(j).step_by(11).copied(),
            );
            assert!(far <= 1e-7, "{k:?}, column {j}: {far:e}");
        }
    }
}

/// The stiff scheme of Robertson with its 3 reactions, two of them of second order.
fn robertson() -> (KineticOde, Vec<f64>, Vec<f64>) {
    let model = model(3, &["k_0_1", "k_1_1_to_1_2", "k_1_2_to_0_2"]);
    // k_0_1, k_1_1_to_1_2, k_1_2_to_0_2 in the order of the model
    let names = model.param_names();
    let value = |name: &str| match name {
        "amplitude_0" => 1.0,
        "amplitude_1" => 2.0e4,
        "amplitude_2" => -0.6,
        "k_0_1" => 0.04,
        "k_1_1_to_1_2" => 3e7,
        "k_1_2_to_0_2" => 1e4,
        "population_0" => 1.0,
        "rtol" => 1e-10,
        "atol" => 1e-14,
        _ => 0.0,
    };
    let params = names.iter().map(|n| value(n)).collect();
    let xs = (0..60)
        .map(|i| 1e-3 * 10f64.powf(f64::from(i) * 0.1))
        .collect();
    (model, params, xs)
}

/// The columns come from the variational equations: they agree with central differences of tight
/// solves.
#[test]
fn ode_sensitivity_columns_vs_central_difference() {
    let (model, params, xs) = robertson();
    let names = model.param_names();
    let got = columns(&model, &xs, &params);
    for (j, name) in names.iter().enumerate() {
        if name == "rtol" || name == "atol" {
            continue;
        }
        let size = match params[j] {
            0.0 if name.starts_with("population") => 1e-3,
            0.0 => 1.0,
            p => p,
        };
        let step = 1e-3 * size;
        // Two central differences and Richardson's combination of them.
        let central = |step: f64| -> Vec<f64> {
            let at = |sign: f64| {
                let mut moved = params.clone();
                moved[j] += sign * step;
                let n = moved.len();
                (moved[n - 2], moved[n - 1]) = (1e-13, 1e-17);
                curve(&model, &xs, &moved)
            };
            let pairs = at(1.0).into_iter().zip(at(-1.0));
            pairs.map(|(up, down)| (up - down) / (2.0 * step)).collect()
        };
        let (wide, narrow) = (central(step), central(step / 2.0));
        let want = wide.iter().zip(&narrow).map(|(w, n)| (4.0 * n - w) / 3.0);
        // The first points lie less than a step of `center` after the onset.
        let from = if name == "center" { 20 } else { 0 };
        let column = got.iter().skip(j).step_by(names.len()).copied();
        let far = worst(column.skip(from), want.skip(from));
        println!("{name}: {far:.1e}");
        assert!(far <= 1e-5, "{name}: {far:e}");
    }
}

/// One solve gives the curve and one the Jacobian, whatever the number of points and columns.
/// A difference quotient would take one more per column.
#[test]
fn one_solve_gives_a_curve_and_one_its_derivatives() {
    let (model, params, xs) = robertson();
    let before = solves_on_this_thread();
    curve(&model, &xs, &params);
    assert_eq!(solves_on_this_thread() - before, 1);
    columns(&model, &xs, &params);
    assert_eq!(solves_on_this_thread() - before, 2);
}

/// The columns asked for do not depend on the others by more than the tolerance, and the others
/// are not touched.
#[test]
fn a_column_that_nobody_asks_for_is_left_as_it_was() {
    let (model, params, xs) = robertson();
    let full = columns(&model, &xs, &params);
    let n = params.len();
    for asked in [vec![0, 9], vec![3], vec![4, 6], vec![]] {
        let unit = |j| {
            if asked.contains(&j) {
                Tangent::Unit
            } else {
                Tangent::Zero
            }
        };
        let tangents: Vec<Tangent> = (0..n).map(unit).collect();
        let mut out = vec![-7.0; full.len()];
        let done = model.partials_into(&xs, &params, &tangents, &mut out);
        done.expect("solved");
        for j in 0..n {
            let column =
                |all: &[f64]| -> Vec<f64> { all.iter().skip(j).step_by(n).copied().collect() };
            if asked.contains(&j) {
                assert!(worst(column(&out), column(&full)) < 1e-6, "{j}");
            } else {
                assert!(column(&out).iter().all(|v| *v == -7.0), "{j}");
            }
        }
    }
}

/// On time zero the curve is the sum of the starting populations, and so is that of `kinetic_species`. Its
/// derivatives are those of the first moment, and just before it everything is 0.
#[test]
fn the_curve_starts_at_time_zero_with_its_full_height() {
    let rates = ["k_0_1", "k_1"];
    let names = ["amplitude_0", "amplitude_1"].into_iter().chain(rates);
    let closed = KineticSpecies::new(Scheme::from_names(names));
    let solved = model(2, &rates);
    let start = [2.0, -0.5, 1.5, 0.3, 0.8, 0.4, 0.7];
    // The slope of the signal: 2·(−1.5·0.8) − 0.5·(1.5·0.8 − 0.3·0.4).
    let (height, slope) = (1.4, -2.94);
    let first = [0.8, 0.4, 0.0, 0.0, 2.0, -0.5, -slope];
    let xs = [0.7 - 1e-9, 0.7, 2.0];
    let of_closed = [&start[..], &[0.0]].concat();
    let of_solved = [&start[..], &[1e-10, 1e-13]].concat();
    let mut values = vec![0.0; 3];
    closed.eval_slice_into(&xs, &of_closed, &mut values);
    let mut table = vec![0.0; 3 * 8];
    closed.jac_slice_into(&xs, &of_closed, &[Tangent::Unit; 8], &mut table);
    let solved_values = curve(&solved, &xs, &of_solved);
    let solved_table = columns(&solved, &xs, &of_solved);
    for (values, table, width) in [(values, table, 8), (solved_values, solved_table, 9)] {
        assert_eq!(values[0], 0.0);
        assert!((values[1] - height).abs() < 1e-14, "{}", values[1]);
        assert!(table[..width].iter().all(|v| *v == 0.0));
        for (j, want) in first.iter().enumerate() {
            let got = table[width + j];
            assert!((got - want).abs() < 1e-13, "{width}, column {j}: {got}");
        }
    }
    assert_eq!(solved.onset(&of_solved), Some(0.7));
    assert_eq!(closed.onset(&of_closed), Some(0.7));
    let with_response = [&start[..], &[0.1]].concat();
    assert_eq!(closed.onset(&with_response), None);
}

/// The points may come in any order and more than once, before and on the onset too.
#[test]
fn the_order_of_the_points_changes_nothing() {
    let model = model(2, &["k_0_1", "k_1_1_to"]);
    let params = [1.0, 3.0, 0.8, 2.5, 1.0, 0.0, 0.5, 1e-9, 1e-12];
    let sorted = [-3.0, 0.5, 0.5, 0.9, 1.4, 7.0];
    let order = [3, 0, 5, 1, 4, 2];
    let mixed = order.map(|i| sorted[i]);
    let want = curve(&model, &sorted, &params);
    let got = curve(&model, &mixed, &params);
    for (&i, got) in order.iter().zip(&got) {
        assert_eq!(got.to_bits(), want[i].to_bits(), "{i}");
    }
    assert_eq!(want[..3], [0.0, 1.0, 1.0]);
    // All points before the onset: nothing has started.
    assert_eq!(curve(&model, &[-1.0, 0.0], &params), [0.0, 0.0]);
    assert!(columns(&model, &[-1.0, 0.0], &params)
        .iter()
        .all(|v| *v == 0.0));
    assert!(curve(&model, &[], &params).is_empty());
}

/// Picoseconds or seconds, one molecule or 1e20 of them: the same curve and the same columns.
#[test]
fn the_units_change_no_result() {
    let model = model(2, &["k_0_1", "k_1_1_to"]);
    let of = |time: f64, amount: f64| {
        let xs: Vec<f64> = line(-1.0, 0.25, 50).iter().map(|x| x * time).collect();
        // k_1_1_to is 0: a rate the fit starts from has a derivative too.
        let params = [
            1.0 / amount,
            3.0 / amount,
            0.8 / time,
            0.0,
            amount,
            0.0,
            0.1 * time,
            1e-9,
            1e-12 * amount,
        ];
        // The unit of each parameter. The signal has none.
        let units = [
            1.0 / amount,
            1.0 / amount,
            1.0 / time,
            1.0 / (time * amount),
            amount,
            amount,
            time,
        ];
        let got = columns(&model, &xs, &params);
        let column = |(j, unit): (usize, &f64)| -> Vec<f64> {
            got.iter().skip(j).step_by(9).map(|v| v * unit).collect()
        };
        let columns: Vec<Vec<f64>> = units.iter().enumerate().map(column).collect();
        (curve(&model, &xs, &params), columns)
    };
    let (want, want_columns) = of(1.0, 1.0);
    for (time, amount) in [(1e-12, 1.0), (1.0, 1e20), (1e9, 1e-15)] {
        let (got, columns) = of(time, amount);
        assert!(worst(got, want.clone()) < 1e-7, "{time} {amount}");
        for (j, (got, want)) in columns.into_iter().zip(&want_columns).enumerate() {
            let far = worst(got, want.clone());
            assert!(far < 1e-6, "{time} {amount}, column {j}: {far:e}");
        }
    }
}

/// Two that meet become three: the population is infinite at a finite time.
#[test]
fn a_population_without_limit_is_an_error_that_says_so() {
    let model = model(1, &["k_0_0_to_0_0_0"]);
    let params = [1.0, 1.0, 1.0, 0.0, 1e-9, 1e-12];
    let mut out = [7.0; 2];
    // n = 1/(1 − t)
    let error = model.curve_into(&[0.5, 2.0], &params, &mut out);
    let error = error.expect_err("infinite at 1");
    assert_eq!(error.kind(), "ode_not_solved", "{error}");
    assert!(error.is_about_values());
    assert_eq!(out, [7.0; 2]);
    assert!((curve(&model, &[0.5], &params)[0] - 2.0).abs() < 1e-7);
    assert!(model.eval(&[2.0], &params).is_nan());
    // A number that is not finite is an error as well.
    let params = [1.0, f64::INFINITY, 1.0, 0.0, 1e-9, 1e-12];
    let error = model.curve_into(&[0.5], &params, &mut [0.0]);
    assert_eq!(error.expect_err("infinite rate").kind(), "ode_not_solved");
}
