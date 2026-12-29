//! Small problems with a known minimum, shared by the tests of the drivers.

use faer::MatMut;
use spectrafit_types::CoreError;

use super::TrustRegionProblem;

/// Linear residual `r(x) = A·x − b`, constant Jacobian `J = A`.
///
/// `½‖r‖²` is a convex quadratic, so the minimiser is the normal-equations
/// solution and any correct LM step reaches it in one accepted iteration.
pub(crate) struct LinearProblem {
    pub(crate) a: Vec<Vec<f64>>, // m × p, row-major
    pub(crate) b: Vec<f64>,      // m
    pub(crate) x: Vec<f64>,      // current params, p
    /// Parameter vector at every `jacobian_into` call, in call order. Lets a
    /// test name the point the driver's reported `gradient_norm` is supposed
    /// to refer to (the most recent Jacobian evaluation) without guessing.
    pub(crate) jac_points: Vec<Vec<f64>>,
}

impl TrustRegionProblem for LinearProblem {
    fn n_residuals(&self) -> usize {
        self.a.len()
    }
    fn n_params(&self) -> usize {
        self.x.len()
    }
    fn params(&self) -> Vec<f64> {
        self.x.clone()
    }
    fn set_params(&mut self, p: &[f64]) {
        self.x.copy_from_slice(p);
    }
    fn residuals_into(&mut self, mut r: MatMut<'_, f64>) -> Result<(), CoreError> {
        for (i, row) in self.a.iter().enumerate() {
            let dot: f64 = row.iter().zip(&self.x).map(|(a, x)| a * x).sum();
            r[(i, 0)] = dot - self.b[i];
        }
        Ok(())
    }
    fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
        self.jac_points.push(self.x.clone());
        for (i, row) in self.a.iter().enumerate() {
            for (jx, &v) in row.iter().enumerate() {
                jac[(i, jx)] = v;
            }
        }
        Ok(())
    }
}

/// Rosenbrock as least squares: `r₁ = 10(x₂ − x₁²)`, `r₂ = 1 − x₁`.
/// Global minimum at `(1, 1)` with cost `0`.
pub(crate) struct RosenbrockProblem {
    pub(crate) x: [f64; 2],
}

impl TrustRegionProblem for RosenbrockProblem {
    fn n_residuals(&self) -> usize {
        2
    }
    fn n_params(&self) -> usize {
        2
    }
    fn params(&self) -> Vec<f64> {
        self.x.to_vec()
    }
    fn set_params(&mut self, p: &[f64]) {
        self.x = [p[0], p[1]];
    }
    fn residuals_into(&mut self, mut r: MatMut<'_, f64>) -> Result<(), CoreError> {
        r[(0, 0)] = 10.0 * (self.x[1] - self.x[0] * self.x[0]);
        r[(1, 0)] = 1.0 - self.x[0];
        Ok(())
    }
    fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
        // ∂r₁/∂x = [−20·x₁, 10]; ∂r₂/∂x = [−1, 0]
        jac[(0, 0)] = -20.0 * self.x[0];
        jac[(0, 1)] = 10.0;
        jac[(1, 0)] = -1.0;
        jac[(1, 1)] = 0.0;
        Ok(())
    }
}

/// Sloppy two-exponential `m(t) = e^{-k₁t} + e^{-k₂t}` (free `k₁,k₂`). With
/// nearby rates the Jacobian columns are near-collinear (`JᵀJ` ill-conditioned),
/// the canonical "sloppy" surface where geodesic acceleration pays off.
pub(crate) struct TwoExpProblem {
    pub(crate) t: Vec<f64>,
    pub(crate) y: Vec<f64>,
    pub(crate) k: [f64; 2],
}

impl TwoExpProblem {
    pub(crate) fn new(k_true: [f64; 2], k_init: [f64; 2]) -> Self {
        let t: Vec<f64> = (0..25).map(|i| 0.1 + 0.12 * i as f64).collect();
        let y: Vec<f64> = t
            .iter()
            .map(|&ti| (-k_true[0] * ti).exp() + (-k_true[1] * ti).exp())
            .collect();
        Self { t, y, k: k_init }
    }
}

impl TrustRegionProblem for TwoExpProblem {
    fn n_residuals(&self) -> usize {
        self.t.len()
    }
    fn n_params(&self) -> usize {
        2
    }
    fn params(&self) -> Vec<f64> {
        self.k.to_vec()
    }
    fn set_params(&mut self, p: &[f64]) {
        self.k = [p[0], p[1]];
    }
    fn residuals_into(&mut self, mut r: MatMut<'_, f64>) -> Result<(), CoreError> {
        for (i, &ti) in self.t.iter().enumerate() {
            let m = (-self.k[0] * ti).exp() + (-self.k[1] * ti).exp();
            r[(i, 0)] = m - self.y[i];
        }
        Ok(())
    }
    fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
        for (i, &ti) in self.t.iter().enumerate() {
            jac[(i, 0)] = -ti * (-self.k[0] * ti).exp();
            jac[(i, 1)] = -ti * (-self.k[1] * ti).exp();
        }
        Ok(())
    }
}

/// A problem by name, at its start, with a box that no iterate comes near.
pub(crate) fn golden_problem(name: &str) -> (Box<dyn TrustRegionProblem>, Vec<(f64, f64)>) {
    match name {
        "linear" => (
            // Inconsistent overdetermined system: non-zero residual at the optimum.
            Box::new(LinearProblem {
                a: vec![
                    vec![1.0, 0.0],
                    vec![0.0, 1.0],
                    vec![1.0, 1.0],
                    vec![1.0, -2.0],
                ],
                b: vec![2.0, 1.0, 1.5, -0.25],
                x: vec![-3.0, 5.0],
                jac_points: Vec::new(),
            }),
            vec![(-40.0, 40.0), (-35.0, f64::INFINITY)],
        ),
        "rosenbrock" => (
            Box::new(RosenbrockProblem { x: [-1.2, 1.0] }),
            vec![(-25.0, 25.0), (f64::NEG_INFINITY, 30.0)],
        ),
        "twoexp" => (
            Box::new(TwoExpProblem::new([0.9, 1.4], [0.4, 2.4])),
            vec![(-20.0, 20.0), (-20.0, 20.0)],
        ),
        other => panic!("unknown golden problem {other}"),
    }
}
