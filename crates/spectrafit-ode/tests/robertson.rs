//! Robertson's stiff kinetics problem against a table from three SciPy programs
//! (`data/gen_robertson.py`).

use spectrafit_ode::{solve, solve_with_sensitivities, OdeOptions, OdeSystem};

const REFERENCE: &str = include_str!("data/robertson_reference.csv");
const RATES: [f64; 3] = [0.04, 3.0e7, 1.0e4];

/// `y1 -> y2` (k1), `2 y2 -> y2 + y3` (k2), `y2 + y3 -> y1 + y3` (k3).
struct Robertson;

impl OdeSystem for Robertson {
    fn n_states(&self) -> usize {
        3
    }
    fn n_parameters(&self) -> usize {
        3
    }
    fn rhs(&self, _t: f64, y: &[f64], p: &[f64], out: &mut [f64]) {
        let (first, slow, fast) = (p[0] * y[0], p[1] * y[1] * y[1], p[2] * y[1] * y[2]);
        out[0] = -first + fast;
        out[1] = first - slow - fast;
        out[2] = slow;
    }
    fn state_jacobian_mul(&self, _t: f64, y: &[f64], p: &[f64], v: &[f64], out: &mut [f64]) {
        let first = p[0] * v[0];
        let slow = 2.0 * p[1] * y[1] * v[1];
        let fast = p[2] * (v[1] * y[2] + y[1] * v[2]);
        out[0] = -first + fast;
        out[1] = first - slow - fast;
        out[2] = slow;
    }
    fn parameter_jacobian_mul(&self, t: f64, y: &[f64], _p: &[f64], v: &[f64], out: &mut [f64]) {
        // The rates enter linearly.
        self.rhs(t, y, v, out);
    }
    fn initial_state(&self, _p: &[f64], out: &mut [f64]) {
        out[0] = 1.0;
    }
    fn initial_state_jacobian_mul(&self, _p: &[f64], _v: &[f64], _out: &mut [f64]) {}
}

/// One row per time: `t`, three concentrations, nine derivatives ordered by rate.
fn reference() -> Vec<Vec<f64>> {
    let rows: Vec<Vec<f64>> = REFERENCE
        .lines()
        .skip(1)
        .map(|line| line.split(',').map(|x| x.parse().unwrap()).collect())
        .collect();
    assert_eq!(rows.len(), 19);
    assert!(rows.iter().all(|row| row.len() == 13));
    assert_eq!((rows[0][0], rows[18][0]), (0.4, 4.0e5));
    rows
}

fn options() -> OdeOptions {
    // y2 stays below 4e-5 and falls to 2e-8.
    OdeOptions::new(1e-9, vec![1e-12, 1e-17, 1e-12])
}

#[test]
fn robertson_vs_generated_reference() {
    let rows = reference();
    let times: Vec<f64> = rows.iter().map(|row| row[0]).collect();
    let mut worst = [0.0_f64; 3];
    let plain = solve(&Robertson, &RATES, &times, &options()).unwrap();
    let joint = solve_with_sensitivities(&Robertson, &RATES, &times, &options()).unwrap();
    for (i, row) in rows.iter().enumerate() {
        for solution in [&plain, &joint] {
            for species in 0..3 {
                let expected = row[1 + species];
                let error = (solution.state(i)[species] / expected - 1.0).abs();
                assert!(error <= 1e-6, "t={} species {species}: {error:.1e}", row[0]);
                worst[species] = worst[species].max(error);
            }
        }
    }
    println!(
        "largest relative errors {worst:?}, {} and {} steps",
        plain.steps(),
        joint.steps()
    );
}

#[test]
fn robertson_sensitivities_vs_generated_reference() {
    let rows = reference();
    let times: Vec<f64> = rows.iter().map(|row| row[0]).collect();
    let solution = solve_with_sensitivities(&Robertson, &RATES, &times, &options()).unwrap();
    let mut worst = 0.0_f64;
    for (i, row) in rows.iter().enumerate() {
        for rate in 0..3 {
            for species in 0..3 {
                let expected = row[4 + 3 * rate + species];
                let error = (solution.sensitivity(i, rate)[species] / expected - 1.0).abs();
                assert!(
                    error <= 1e-5,
                    "t={} dy{}/dk{}: {error:.1e}",
                    row[0],
                    species + 1,
                    rate + 1
                );
                worst = worst.max(error);
            }
        }
    }
    println!("largest relative error of a derivative {worst:.1e}");
}
