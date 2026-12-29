//! Single steps of the Levenberg-Marquardt family against exact solutions.
//!
//! The expected steps are exact fractions, solved for small integer problems
//! in rational arithmetic, not output of this crate. [`Exact::certify`] checks in integer
//! arithmetic, without rounding, that each of them solves its linear system,
//! so a wrong reference value cannot pass unnoticed.

use faer::{Mat, MatMut, MatRef};
use spectrafit_levenberg_marquardt::{
    factorize, minimize, StepKind, StrategyConfig, TrustRegionProblem,
};
use spectrafit_types::CoreError;

const KINDS: [StepKind; 3] = [
    StepKind::NormalEqLlt,
    StepKind::SvdSecular,
    StepKind::NormalBlocks,
];

/// The kinds with geodesic acceleration.
const WITH_JACOBIAN: [StepKind; 2] = [StepKind::NormalEqLlt, StepKind::SvdSecular];

/// An integer system `(JᵀJ + λD²) x = rhs` with `λ = lambda.0 / lambda.1`,
/// and its solution `x = numerators / denominator`.
struct Exact {
    j: Vec<Vec<i128>>,
    d: Vec<i128>,
    lambda: (i128, i128),
    rhs: Vec<i128>,
    numerators: Vec<i128>,
    denominator: i128,
}

impl Exact {
    /// Insert the solution into the system, multiplied by both denominators.
    fn certify(&self) {
        for (i, (&d, &rhs)) in self.d.iter().zip(&self.rhs).enumerate() {
            let hx: i128 = self
                .j
                .iter()
                .map(|row| {
                    let jx: i128 = row.iter().zip(&self.numerators).map(|(a, x)| a * x).sum();
                    row[i] * jx
                })
                .sum();
            let damping = self.lambda.0 * d * d * self.numerators[i];
            assert_eq!(
                self.lambda.1 * hx + damping,
                rhs * self.denominator * self.lambda.1,
                "row {i} of the reference"
            );
        }
    }

    fn solution(&self) -> Vec<f64> {
        let x = self.numerators.iter();
        x.map(|&n| n as f64 / self.denominator as f64).collect()
    }

    fn lambda(&self) -> f64 {
        self.lambda.0 as f64 / self.lambda.1 as f64
    }

    fn jacobian(&self) -> Mat<f64> {
        Mat::from_fn(self.j.len(), self.d.len(), |i, c| self.j[i][c] as f64)
    }

    fn diag(&self) -> Vec<f64> {
        self.d.iter().map(|&d| d as f64).collect()
    }
}

fn column(v: &[f64]) -> Mat<f64> {
    Mat::from_fn(v.len(), 1, |i, _| v[i])
}

fn assert_close(got: MatRef<'_, f64>, want: &[f64], rel: f64, what: &str) {
    let scale = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert_eq!(got.nrows(), want.len(), "{what}");
    for (i, w) in want.iter().enumerate() {
        let g = got[(i, 0)];
        assert!(
            (g - w).abs() <= rel * scale,
            "{what}, component {i}: {g:e} instead of {w:e}"
        );
    }
}

/// `(name, system, residual r, predicted reduction, relative tolerance)`: the
/// right-hand side of each system is `−Jᵀr`.
fn damped_steps() -> Vec<(&'static str, Exact, Vec<i128>, f64, f64)> {
    let gradient = |j: &[Vec<i128>], r: &[i128]| -> Vec<i128> {
        let p = j[0].len();
        (0..p)
            .map(|c| -j.iter().zip(r).map(|(row, r)| row[c] * r).sum::<i128>())
            .collect()
    };
    let case = |j: Vec<Vec<i128>>, d: &[i128], lambda, r: &[i128], numerators: &[i128], den| {
        let rhs = gradient(&j, r);
        let exact = Exact {
            j,
            d: d.to_vec(),
            lambda,
            rhs,
            numerators: numerators.to_vec(),
            denominator: den,
        };
        (exact, r.to_vec())
    };
    let tall = case(
        vec![vec![2, 1, 0], vec![2, -2, 1], vec![1, 3, -1], vec![0, 1, 4]],
        &[3, 4, 5],
        (1, 2),
        &[1, -2, 3, 5],
        &[1032, -31961, -19576],
        37605,
    );
    let wide = case(
        vec![vec![1, 2, 0], vec![0, 1, 3]],
        &[1, 2, 3],
        (1, 4),
        &[4, -5],
        &[-408, -45, 212],
        150,
    );
    let dependent = case(
        vec![vec![1, 2], vec![2, 4], vec![3, 6]],
        &[1, 3],
        (1, 8),
        &[1, 1, -2],
        &[216, 48],
        1465,
    );
    // Columns that differ by 1 part in 1000: the damping decides the step.
    let near = case(
        vec![vec![1000, 1001], vec![1000, 1000], vec![1000, 999]],
        &[1000, 1000],
        (1, 1024),
        &[3, -1, 2],
        &[-624_128 * 96_113_961, -113_168 * 4_004_748_375],
        96_113_961 * 4_004_748_375,
    );
    vec![
        (
            "tall",
            tall.0,
            tall.1,
            46_806_582_511.0 / 2_828_272_050.0,
            1e-13,
        ),
        ("wide", wide.0, wide.1, 19_707.0 / 1000.0, 1e-13),
        (
            "dependent columns",
            dependent.0,
            dependent.1,
            689_832.0 / 2_146_225.0,
            1e-13,
        ),
        (
            "almost parallel columns",
            near.0,
            near.1,
            24_645_246_846_371_216.0 / 9_237_893_499_109_521.0,
            // The damped matrix has a condition number of 2·10³.
            1e-11,
        ),
    ]
}

/// `δ` of `(JᵀJ + λD²) δ = −Jᵀr` and its model reduction
/// `−gᵀδ − ½‖Jδ‖²`, by Cholesky and by singular values.
#[test]
fn a_damped_step_solves_its_system() {
    for (name, exact, r, reduction, rel) in damped_steps() {
        exact.certify();
        let (j, diag) = (exact.jacobian(), exact.diag());
        let r = column(&r.iter().map(|&v| v as f64).collect::<Vec<_>>());
        let g = j.transpose() * r.as_ref();
        for kind in KINDS {
            let what = format!("{name}, {kind:?}");
            let step = factorize(kind, j.as_ref(), &diag)
                .and_then(|f| f.solve(g.as_ref(), r.as_ref(), &diag, exact.lambda()))
                .expect("the damped matrix is positive definite");
            assert_close(step.delta.as_ref(), &exact.solution(), rel, &what);
            let got = step.predicted_reduction;
            assert!(
                (got - reduction).abs() <= rel * reduction,
                "{what}: reduction {got:e} instead of {reduction:e}"
            );
        }
    }
}

/// The same matrix with a right-hand side that is not a gradient, the solve
/// behind the acceleration.
#[test]
fn a_second_right_hand_side_uses_the_same_matrix() {
    let exact = Exact {
        j: vec![vec![2, 1, 0], vec![2, -2, 1], vec![1, 3, -1], vec![0, 1, 4]],
        d: vec![3, 4, 5],
        lambda: (1, 2),
        rhs: vec![7, -11, 13],
        numerators: vec![6584, -6067, 4928],
        denominator: 12535,
    };
    assert_solves_rhs(&exact, &KINDS);
}

fn assert_solves_rhs(exact: &Exact, kinds: &[StepKind]) {
    exact.certify();
    let (j, diag) = (exact.jacobian(), exact.diag());
    let rhs = column(&exact.rhs.iter().map(|&v| v as f64).collect::<Vec<_>>());
    for &kind in kinds {
        let x = factorize(kind, j.as_ref(), &diag)
            .and_then(|f| f.solve_rhs(&diag, exact.lambda(), rhs.as_ref()))
            .expect("the damped matrix is positive definite");
        assert_close(x.as_ref(), &exact.solution(), 1e-13, &format!("{kind:?}"));
    }
}

/// Fewer rows than columns and a right-hand side outside the row space of `J`.
fn wide_system() -> Exact {
    Exact {
        j: vec![vec![1, 2, 0], vec![0, 1, 3]],
        d: vec![1, 2, 3],
        lambda: (1, 4),
        rhs: vec![7, -11, 13],
        numerators: vec![2352, -1155, 412],
        denominator: 90,
    }
}

#[test]
fn a_wide_system_takes_any_right_hand_side_by_cholesky() {
    assert_solves_rhs(
        &wide_system(),
        &[StepKind::NormalEqLlt, StepKind::NormalBlocks],
    );
}

/// The thin decomposition has no vectors outside the row space, so that part
/// of the right-hand side is lost. The driver only asks for right-hand sides
/// `Jᵀu`, which have no such part.
#[test]
#[should_panic(expected = "SvdSecular, component 0")]
fn known_limit_a_wide_system_takes_any_right_hand_side_by_svd() {
    assert_solves_rhs(&wide_system(), &[StepKind::SvdSecular]);
}

/// Residuals `rᵢ(p) = cᵢ + Jᵢp + ½ pᵀCᵢp`, started at `p = 0`, with fixed
/// bound factors `v` for the scaling near bounds.
struct Quadratic {
    c: Vec<f64>,
    j: Vec<Vec<f64>>,
    curvature: Vec<Vec<Vec<f64>>>,
    v: Option<Vec<f64>>,
    p: Vec<f64>,
}

impl Quadratic {
    fn curvature_times_p(&self, i: usize, a: usize) -> f64 {
        let row = self.curvature.get(i).map(|m| &m[a]);
        row.map_or(0.0, |row| row.iter().zip(&self.p).map(|(c, p)| c * p).sum())
    }
}

impl TrustRegionProblem for Quadratic {
    fn n_residuals(&self) -> usize {
        self.c.len()
    }
    fn n_params(&self) -> usize {
        self.p.len()
    }
    fn params(&self) -> Vec<f64> {
        self.p.clone()
    }
    fn set_params(&mut self, p: &[f64]) {
        self.p.copy_from_slice(p);
    }
    fn residuals_into(&mut self, mut r: MatMut<'_, f64>) -> Result<(), CoreError> {
        for i in 0..self.c.len() {
            let terms = self.p.iter().enumerate();
            r[(i, 0)] = self.c[i]
                + terms
                    .map(|(a, p)| p * (self.j[i][a] + 0.5 * self.curvature_times_p(i, a)))
                    .sum::<f64>();
        }
        Ok(())
    }
    fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
        for i in 0..self.c.len() {
            for a in 0..self.p.len() {
                jac[(i, a)] = self.j[i][a] + self.curvature_times_p(i, a);
            }
        }
        Ok(())
    }
    fn trust_scaling(&self, _grad: &[f64]) -> Option<Vec<f64>> {
        self.v.clone()
    }
}

/// The first accepted step from 0, which must have been the first trial.
fn first_step<P: TrustRegionProblem>(mut problem: P, cfg: StrategyConfig) -> Vec<f64> {
    let cfg = StrategyConfig { max_iter: 1, ..cfg };
    let report = minimize(&mut problem, &cfg);
    let evaluations = 2 + usize::from(cfg.geodesic);
    assert_eq!(report.n_iter, 1, "{report:?}");
    assert_eq!(report.n_residual_evals, evaluations, "{report:?}");
    problem.params()
}

/// `J` with column norms 3 and 6 and `r = (1, −2, 3)` at the start.
fn two_columns(curvature: Vec<Vec<Vec<f64>>>, v: Option<Vec<f64>>) -> Quadratic {
    Quadratic {
        c: vec![1.0, -2.0, 3.0],
        j: vec![vec![2.0, 2.0], vec![2.0, 4.0], vec![1.0, 4.0]],
        curvature,
        v,
        p: vec![0.0, 0.0],
    }
}

/// The system of [`two_columns`] at `λ = 1/2`, damped with `D² = d2`.
fn two_columns_step(d: [i128; 2], numerators: [i128; 2], denominator: i128) -> Exact {
    Exact {
        j: vec![vec![2, 2], vec![2, 4], vec![1, 4]],
        d: d.to_vec(),
        lambda: (1, 2),
        rhs: vec![-1, -6],
        numerators: numerators.to_vec(),
        denominator,
    }
}

/// The driver damps with the column norms, `D = diag(3, 6)`; the factors
/// `v = (1/4, 1)` turn that into `D/√v = diag(6, 6)` for `trf` only.
#[test]
fn the_driver_damps_with_column_norms_and_bound_factors() {
    let plain = two_columns_step([3, 6], [42, -65], 473);
    let scaled = two_columns_step([6, 6], [21, -73], 601);
    let v = Some(vec![0.25, 1.0]);
    for kind in KINDS {
        for (bound_scaling, v, exact) in [
            (false, None, &plain),
            (true, None, &plain),
            (false, v.clone(), &plain),
            (true, v.clone(), &scaled),
        ] {
            exact.certify();
            let cfg = StrategyConfig {
                kind,
                initial_lambda: 0.5,
                bound_scaling,
                ..Default::default()
            };
            let what = format!("{kind:?}, scaling {bound_scaling}, {v:?}");
            let step = first_step(two_columns(vec![], v), cfg);
            assert_close(column(&step).as_ref(), &exact.solution(), 1e-13, &what);
        }
    }
}

fn geodesic(kind: StepKind, lambda: f64) -> StrategyConfig {
    StrategyConfig {
        kind,
        initial_lambda: lambda,
        geodesic: true,
        ..Default::default()
    }
}

/// `r = x + ½kx² − c` from 0 has `δ = c/(1+λ)` and `r'' = k`, so the
/// acceleration is `a = −kδ²/(1+λ)` and the step `δ + ½a`, for any probe
/// length. It is taken up to `|a| = ¾|δ|`, that is `k|δ| = ¾(1+λ)`, and
/// dropped above.
#[test]
fn the_acceleration_of_a_parabola_is_exact() {
    let (c, lambda) = (0.5, 0.25);
    let velocity = c / (1.0 + lambda);
    let limit = 0.75 * (1.0 + lambda) / velocity;
    for kind in WITH_JACOBIAN {
        for (k, h) in [
            (0.5, 0.1),
            (-1.25, 0.1),
            (1.0, 0.5),
            (0.99 * limit, 0.1),
            (1.01 * limit, 0.1),
        ] {
            let problem = Quadratic {
                c: vec![-c],
                j: vec![vec![1.0]],
                curvature: vec![vec![vec![k]]],
                v: None,
                p: vec![0.0],
            };
            let cfg = StrategyConfig {
                geodesic_h: h,
                ..geodesic(kind, lambda)
            };
            let step = first_step(problem, cfg);
            let accel = -k * velocity * velocity / (1.0 + lambda);
            let want = if k < limit {
                velocity + 0.5 * accel
            } else {
                velocity
            };
            assert!(
                (step[0] - want).abs() <= 1e-13,
                "{kind:?}, k = {k}: {} instead of {want}",
                step[0]
            );
        }
    }
}

/// Two coupled parameters: `r_vv = (δᵀCᵢδ)ᵢ` with mixed second derivatives,
/// and `a` from the damped matrix of the velocity. The denominator is
/// `473³`.
#[test]
fn the_acceleration_of_two_parameters_is_exact() {
    let curvature = vec![
        vec![vec![1.0, 0.0], vec![0.0, -2.0]],
        vec![vec![0.0, 1.0], vec![1.0, 0.0]],
        vec![vec![2.0, 0.0], vec![0.0, 3.0]],
    ];
    // δ = (42, −65)/473, r_vv = (−6686, −5460, 16203)/473², a from r_vv.
    let accel = Exact {
        rhs: vec![2 * 6686 + 2 * 5460 - 16203, 2 * 6686 + 4 * 5460 - 4 * 16203],
        ..two_columns_step([3, 6], [910_406, -529_024], 473)
    };
    accel.certify();
    let den = 473.0_f64.powi(3);
    let want = [9_851_821.0 / den, -14_806_897.0 / den];
    for kind in WITH_JACOBIAN {
        let step = first_step(two_columns(curvature.clone(), None), geodesic(kind, 0.5));
        assert_close(column(&step).as_ref(), &want, 1e-12, &format!("{kind:?}"));
    }
}

/// `r = eˣ − 1 − c` from 0: `J = 1` and `r_vv = δ²`.
struct Exponential {
    c: f64,
    x: f64,
}

impl TrustRegionProblem for Exponential {
    fn n_residuals(&self) -> usize {
        1
    }
    fn n_params(&self) -> usize {
        1
    }
    fn params(&self) -> Vec<f64> {
        vec![self.x]
    }
    fn set_params(&mut self, p: &[f64]) {
        self.x = p[0];
    }
    fn residuals_into(&mut self, mut r: MatMut<'_, f64>) -> Result<(), CoreError> {
        r[(0, 0)] = self.x.exp_m1() - self.c;
        Ok(())
    }
    fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
        jac[(0, 0)] = self.x.exp();
        Ok(())
    }
}

/// Where the third derivative is not zero the probe of length `h` gives
/// `r_vv = 2(e^{hδ} − 1 − hδ)/h² = δ²(1 + hδ/3 + …)`: `δ²` up to a relative
/// error of `hδ/3` to first order, on either side of the start.
#[test]
fn the_probe_gives_the_second_derivative_to_first_order() {
    let lambda = 0.25;
    for kind in WITH_JACOBIAN {
        for c in [0.5, -0.5] {
            let velocity = c / (1.0 + lambda);
            for h in [0.1, 0.01, 0.001] {
                let cfg = StrategyConfig {
                    geodesic_h: h,
                    ..geodesic(kind, lambda)
                };
                let step = first_step(Exponential { c, x: 0.0 }, cfg);
                let r_vv = 2.0 * (velocity - step[0]) * (1.0 + lambda);
                let error = r_vv / (velocity * velocity) - 1.0;
                let first_order = h * velocity / 3.0;
                assert!(
                    (error / first_order - 1.0).abs() < 0.02,
                    "{kind:?}, c = {c}, h = {h}: {error:e} instead of {first_order:e}"
                );
            }
        }
    }
}
