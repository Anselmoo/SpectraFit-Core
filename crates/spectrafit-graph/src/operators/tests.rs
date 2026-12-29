//! The two ways to one sum, and what an evaluation counts.

use super::background::integral_to_the_end;
use super::convolve::{direct, Kernel, Plans};
use super::kernel::Weights;
use super::DIRECT_POINTS;

/// A linear congruential generator, enough for test numbers in `[0, 1)`.
pub(super) struct Random(pub(super) u64);

impl Random {
    pub(super) fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1_u64 << 53) as f64
    }
}

fn kernel(values: Vec<f64>) -> Weights {
    Weights {
        derivatives: vec![values.iter().map(|w| w * w - 0.25).collect()],
        values,
    }
}

fn largest(values: &[f64]) -> f64 {
    values.iter().fold(0.0, |m, v| m.max(v.abs()))
}

/// Twenty kernels of 65 to 513 weights: the Fourier transform gives the direct sum to 1e-14 of its
/// largest value, for the curve and for a derivative.
#[test]
fn convolve_fft_equals_the_direct_sum() {
    let mut random = Random(20_261_223);
    for round in 0..20 {
        let half = 32 + (random.next() * 225.0) as usize;
        let n_kernel = if round == 0 { 513 } else { 2 * half + 1 };
        assert!((65..=513).contains(&n_kernel) && n_kernel > DIRECT_POINTS);
        let mut values: Vec<f64> = (0..n_kernel).map(|_| random.next()).collect();
        let sum: f64 = values.iter().sum();
        values.iter_mut().for_each(|w| *w /= sum);
        let n = 200 + (random.next() * 1800.0) as usize;
        let input: Vec<f64> = (0..n + n_kernel - 1).map(|_| random.next()).collect();
        let weights = kernel(values);

        let mut expected = vec![0.0; n];
        direct(&weights.values, &input, &mut expected);
        let mut derivative = vec![0.0; n];
        direct(&weights.derivatives[0], &input, &mut derivative);
        let got = Kernel::new(weights, input.len(), &Plans::default())
            .and_then(|k| k.apply(&input, &[0]))
            .unwrap();
        for (got, expected) in [
            (got.value, expected),
            (got.derivatives[0].clone(), derivative),
        ] {
            let allowed = 1e-14 * largest(&expected);
            assert_eq!(got.len(), expected.len());
            for (g, e) in got.iter().zip(&expected) {
                assert!((g - e).abs() <= allowed, "{n_kernel} weights: {g} {e}");
            }
        }
    }
}

/// `Σ_k w[k]·f[i + K − 1 − k]` by hand: the last weight belongs to the earliest input.
#[test]
fn the_kernel_runs_against_the_input() {
    let mut out = [0.0; 2];
    direct(&[1.0, 10.0, 100.0], &[1.0, 2.0, 3.0, 4.0], &mut out);
    assert_eq!(out, [3.0 + 20.0 + 100.0, 4.0 + 30.0 + 200.0]);
}

#[test]
fn the_integral_ends_at_the_last_value() {
    let mut out = [9.0; 5];
    integral_to_the_end(&[1.0, 2.0, 4.0], &mut out);
    assert_eq!(out, [4.5, 3.0, 0.0, 0.0, 0.0]);
    integral_to_the_end(&[], &mut out);
    assert_eq!(out, [0.0; 5]);
}

/// The count needs no memory: a refused graph has no grids yet.
#[test]
fn operators_and_datasets_have_a_largest_number_of_pairs() {
    let spec = |n: usize| {
        let operator = |i: usize| {
            serde_json::json!({"id": format!("s{i}"), "kind": "shirley", "inputs": ["g"],
                "energy_axis": "kinetic", "parameters": {}})
        };
        let operators: Vec<_> = (0..n).map(operator).collect();
        let graph = serde_json::json!({"schema_version": "0.2", "nodes": [], "expr_edges": [],
            "operators": operators});
        serde_json::from_value::<spectrafit_types::FitGraphSpec>(graph).expect("a graph")
    };
    for n in [1, 4] {
        assert!(super::grid::check_pairs(&spec(n), (1 << 20) / n).is_ok());
        let refused = super::grid::check_pairs(&spec(n), (1 << 20) / n + 1);
        let text = refused.expect_err("a refusal").to_string();
        assert!(text.contains("'s0'") && text.contains("1048576"), "{text}");
    }
    assert!(super::grid::check_pairs(&spec(4), usize::MAX).is_err());
    assert!(super::grid::check_pairs(&spec(0), usize::MAX).is_ok());
}
