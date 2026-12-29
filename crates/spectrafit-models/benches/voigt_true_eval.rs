//! Time per point of the `true_voigt` kernel over 2000 points:
//! `cargo bench -p spectrafit-models --bench voigt_true_eval`.
//!
//! `scripts/bench_true_voigt_fit.py` compares whole fits with an earlier release.

mod support;

use spectrafit_models::{model_from_str, Tangent};
use std::hint::black_box;

const POINTS: usize = 2000;

fn main() {
    let kernel = model_from_str("true_voigt").expect("a built-in kernel");
    let x: Vec<f64> = (0..POINTS).map(|i| -10.0 + 0.01 * i as f64).collect();
    let mut curve = vec![0.0; POINTS];
    let mut jacobian = vec![0.0; 4 * POINTS];
    let per_point = |seconds: f64| seconds * 1e9 / POINTS as f64;
    let shapes = [("narrow", 0.05), ("equal", 0.5), ("lorentzian", 5.0)].map(|(name, gamma)| {
        let p = [1.0, 0.3, 0.5, gamma];
        let value = support::median_seconds(|| {
            kernel.eval_slice_into(black_box(&x), black_box(&p), &mut curve);
            black_box(&curve);
        });
        let derivatives = support::median_seconds(|| {
            let all = [Tangent::Unit; 4];
            kernel.jac_slice_into(black_box(&x), black_box(&p), &all, &mut jacobian);
            black_box(&jacobian);
        });
        serde_json::json!({
            "shape": name,
            "gamma_over_sigma": gamma / 0.5,
            "eval_ns_per_point": per_point(value),
            "jacobian_ns_per_point": per_point(derivatives),
        })
    });
    support::write(
        "voigt_true_eval",
        &serde_json::json!({
            "median_of": support::repeats(),
            "points": POINTS,
            "shapes": shapes,
        }),
    );
}
