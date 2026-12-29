//! Variable projection with bounds on the linear and the nonlinear
//! parameters.
//!
//! The fit is `min ‖W (Φ(α) c − y)‖²` subject to `lo ≤ c ≤ hi` and
//! `lo_α ≤ α ≤ hi_α`, with `W = diag(1/σ)`. For a given α the linear
//! coefficients are the bounded-variable least-squares solution
//! `c*(α)` ([`crate::bvls`], solved on the triangular factor of one thin QR
//! of `W Φ(α)`), which splits them into a free set F and a held set A. The
//! nonlinear problem is the projected residual
//!
//! ```text
//! f(α) = W (Φ(α) c*(α) − y) = −P⊥_F(α) · W (y − Φ_A(α) c_A)
//! ```
//!
//! in which a held coefficient is fixed at its bound, so its column becomes
//! an offset that moves with α. For a fixed active set the exact Jacobian is
//! the Golub-Pereyra derivative of the projection (G. H. Golub, V. Pereyra,
//! "The Differentiation of Pseudo-Inverses and Nonlinear Least Squares
//! Problems Whose Variables Separate", SIAM J. Numer. Anal. 10(2):413-432,
//! 1973), with the derivative of that offset included:
//!
//! ```text
//! ∂f/∂α_k = P⊥_F (W ∂Φ/∂α_k c) − (W Φ_F)⁺ᵀ (W ∂Φ_F/∂α_k)ᵀ f
//! ```
//!
//! The first term alone is the approximation of L. Kaufman, "A variable
//! projection method for solving separable nonlinear least squares
//! problems", BIT 15:49-57, 1975; the full form is used here because it is
//! the exact Jacobian of `f`.
//!
//! [`JointProblem`] exposes `f`, of one or of several datasets, to the faer Levenberg-Marquardt driver,
//! which projects every trial α onto its box and holds a component on a
//! bound whose descent direction leaves the box (the driver's module doc
//! gives the sources).
//!
//! The coefficients, the active set and `f` are cached together with the α
//! they belong to. The driver installs a rejected trial point and then
//! restores the previous α without a new residual evaluation, so every
//! consumer of the cache checks that it belongs to the current α and solves
//! again when it does not.

use std::collections::HashMap;

use faer::MatMut;
use nalgebra::{DMatrix, DVector, Dyn, OVector};
use spectrafit_levenberg_marquardt::{
    minimize, select_regime, StrategyConfig, Termination, TrustRegionProblem,
};
use spectrafit_types::{CoreError, FitOptionsSpec, ParameterSpec, TerminationKind};
use varpro::model::SeparableNonlinearModel;

use crate::bvls::{bvls, BoundState};
use crate::model::GraphSeparableModel;
use crate::solver::SolveRecord;

/// The inner solve at one α.
#[derive(Debug, Clone)]
pub(crate) struct InnerSolution {
    /// The α this solution belongs to.
    pub alpha: Vec<f64>,
    /// Linear coefficients, in column order of Φ.
    pub coefficients: Vec<f64>,
    /// Free or held, per coefficient.
    pub state: Vec<BoundState>,
    /// `W Φ(α)`.
    phi_w: DMatrix<f64>,
    /// The projected residual `f = W (Φ c − y)`.
    residual: DVector<f64>,
}

/// The projected problem in α of one model.
pub(crate) struct ProjectedProblem {
    model: GraphSeparableModel,
    /// `W y` (y already net of the fixed offset).
    y_w: DVector<f64>,
    /// Per-point weight `1/σ` (all ones without σ).
    w: DVector<f64>,
    /// `√λ` of the penalty `λ·‖c‖²`, whose rows `√λ·c` follow those of the data.
    root_ridge: Option<f64>,
    /// Box of each linear coefficient, in column order.
    linear_bounds: Vec<(f64, f64)>,
    /// Box of each α.
    alpha_bounds: Vec<(f64, f64)>,
    /// Current α.
    alpha: Vec<f64>,
    /// Inner solve at the most recently evaluated α.
    cache: Option<InnerSolution>,
}

/// `t` projected onto `[lo, hi]`; a value inside (or NaN) is unchanged.
fn project(t: f64, (lo, hi): (f64, f64)) -> f64 {
    if t < lo {
        lo
    } else if t > hi {
        hi
    } else {
        t
    }
}

impl ProjectedProblem {
    /// A problem over the α of `model`, started at `alpha0` projected onto
    /// `alpha_bounds`.
    ///
    /// # Errors
    /// [`CoreError::Eval`] when the starting α cannot be installed in the
    /// model.
    pub(crate) fn new(
        model: GraphSeparableModel,
        y_w: DVector<f64>,
        w: DVector<f64>,
        linear_bounds: Vec<(f64, f64)>,
        alpha_bounds: Vec<(f64, f64)>,
        alpha0: &[f64],
    ) -> Result<Self, CoreError> {
        let alpha: Vec<f64> = alpha0
            .iter()
            .zip(&alpha_bounds)
            .map(|(&a, &b)| project(a, b))
            .collect();
        let mut problem = Self {
            model,
            y_w,
            w,
            root_ridge: None,
            linear_bounds,
            alpha_bounds,
            alpha: Vec::new(),
            cache: None,
        };
        problem.install(&alpha)?;
        Ok(problem)
    }

    /// This problem with the penalty `ridge·‖c‖²`: one more residual `√ridge·c_j` per coefficient, with
    /// the datum 0.
    pub(crate) fn with_ridge(mut self, ridge: Option<f64>) -> Self {
        if let Some(ridge) = ridge {
            let rows = self.y_w.len() + self.linear_bounds.len();
            self.y_w = self.y_w.resize_vertically(rows, 0.0);
            self.root_ridge = Some(ridge.sqrt());
            self.cache = None;
        }
        self
    }

    /// Install α in the model (recomputes the shape columns of Φ).
    fn install(&mut self, alpha: &[f64]) -> Result<(), CoreError> {
        self.model
            .set_params(OVector::<f64, Dyn>::from_column_slice(alpha))
            .map_err(|e| CoreError::Eval(format!("VarPro model update failed: {e}")))?;
        self.alpha = alpha.to_vec();
        Ok(())
    }

    /// The inner solve at the current α, from the cache when it belongs to
    /// this α.
    ///
    /// # Errors
    /// [`CoreError::Eval`] when the inner solve fails or does not converge.
    pub(crate) fn inner(&mut self) -> Result<&InnerSolution, CoreError> {
        let fresh = self.cache.as_ref().is_some_and(|c| c.alpha == self.alpha);
        if !fresh {
            let warm = self.cache.as_ref().map(|c| c.state.clone());
            let solution = self.solve_inner(warm.as_deref())?;
            self.cache = Some(solution);
        }
        self.cache
            .as_ref()
            .ok_or_else(|| CoreError::Eval("VarPro: no inner solution".into()))
    }

    /// Bounded linear solve at the current α, warm-started from `warm`.
    fn solve_inner(&self, warm: Option<&[BoundState]>) -> Result<InnerSolution, CoreError> {
        // A NaN or ±∞ in Φ (e.g. `sigma = 0` with the centre on a data point)
        // is refused before any decomposition sees it: the SVD of the linear
        // solve does not converge on it and would not return.
        if !self.model.phi_is_finite() {
            return Err(CoreError::Eval(
                "VarPro: the basis matrix is not finite at the current parameters".into(),
            ));
        }
        let phi = self.model.phi();
        let (m, n) = phi.shape();
        let mut phi_w = phi.clone();
        for (i, wi) in self.w.iter().enumerate() {
            phi_w.row_mut(i).scale_mut(*wi);
        }
        if let Some(root) = self.root_ridge {
            phi_w = phi_w.resize_vertically(m + n, 0.0);
            for j in 0..n {
                phi_w[(m + j, j)] = root;
            }
        }
        // ‖Φ_w c − y_w‖² = ‖R c − Qᵀ y_w‖² + const: BVLS on the n×n factor.
        let qr = phi_w.clone().qr();
        let q = qr.q();
        let r = qr.r();
        let qty = q.transpose() * &self.y_w;
        let solution = bvls(&r, &qty, &self.linear_bounds, warm, m.max(n))
            .ok_or_else(|| CoreError::Eval("VarPro: bounded linear solve failed".into()))?;
        if !solution.converged {
            return Err(CoreError::Eval(
                "VarPro: bounded linear solve did not converge".into(),
            ));
        }
        let c = DVector::from_column_slice(&solution.coefficients);
        let residual = &phi_w * &c - &self.y_w;
        Ok(InnerSolution {
            alpha: self.alpha.clone(),
            coefficients: solution.coefficients,
            state: solution.state,
            phi_w,
            residual,
        })
    }

    /// The Golub-Pereyra Jacobian of the projected residual at the current α
    /// for the active set of the inner solution (module doc), `m × n_α`.
    ///
    /// # Errors
    /// [`CoreError::Eval`] when the inner solve or the SVD of the free
    /// columns of `W Φ` fails.
    pub(crate) fn projected_jacobian(&mut self) -> Result<DMatrix<f64>, CoreError> {
        let inner = self.inner()?.clone();
        let m = inner.residual.len();
        let n_alpha = self.alpha.len();
        let free: Vec<usize> = (0..inner.state.len())
            .filter(|&j| inner.state[j] == BoundState::Free)
            .collect();
        // Thin SVD of W Φ_F with the lstsq cut-off: U_r, S_r, V_r.
        let phi_f = DMatrix::from_fn(m, free.len(), |i, k| inner.phi_w[(i, free[k])]);
        let svd = crate::lstsq::truncated_svd(&phi_f, m).ok_or_else(|| {
            CoreError::Eval(
                "VarPro: SVD of the basis matrix failed (non-finite or no convergence)".into(),
            )
        })?;
        let (u_r, s_r, v_r) = (svd.u, svd.s, svd.v);
        // Position of each column in the free set.
        let mut free_pos: Vec<Option<usize>> = vec![None; inner.state.len()];
        for (k, &j) in free.iter().enumerate() {
            free_pos[j] = Some(k);
        }
        let f = &inner.residual;
        let mut jac = DMatrix::<f64>::zeros(m, n_alpha);
        // dΦ c and (W dΦ_F)ᵀ f, accumulated per α.
        let mut dphi_c: Vec<DVector<f64>> = vec![DVector::zeros(m); n_alpha];
        let mut dphi_f_t_f: Vec<DVector<f64>> = vec![DVector::zeros(free.len()); n_alpha];
        for (col, a, d) in self.model.alpha_derivatives()? {
            // The penalty does not depend on α.
            let d_w = d.component_mul(&self.w).resize_vertically(m, 0.0);
            dphi_c[a].axpy(inner.coefficients[col], &d_w, 1.0);
            if let Some(k) = free_pos[col] {
                dphi_f_t_f[a][k] += d_w.dot(f);
            }
        }
        for a in 0..n_alpha {
            // P⊥_F v = v − U_r U_rᵀ v.
            let v = &dphi_c[a];
            let mut col = v - &u_r * (u_r.transpose() * v);
            // (W Φ_F)⁺ᵀ u = U_r S_r⁻¹ V_rᵀ u.
            if !free.is_empty() {
                let t = (v_r.transpose() * &dphi_f_t_f[a]).component_div(&s_r);
                col -= &u_r * t;
            }
            jac.set_column(a, &col);
        }
        Ok(jac)
    }

    /// The model (tests read the column keys from it).
    #[cfg(test)]
    pub(crate) fn model(&self) -> &GraphSeparableModel {
        &self.model
    }

    #[cfg(test)]
    fn params(&self) -> Vec<f64> {
        self.alpha.clone()
    }

    #[cfg(test)]
    fn set_params(&mut self, alpha: &[f64]) {
        self.install(alpha).expect("alpha");
    }
}

/// The projections of several datasets, joined by the shape parameters they share.
///
/// The residual is that of the datasets one after another, and so are the rows of the Jacobian: with
/// linear parameters that belong to one dataset each, the projection of the whole is that of the parts.
pub(crate) struct JointProblem {
    /// Each projection with the positions of its α among those of the whole.
    blocks: Vec<(ProjectedProblem, Vec<usize>)>,
    /// The names of all α, in the order they first appear.
    alpha_keys: Vec<String>,
    alpha_bounds: Vec<(f64, f64)>,
    alpha: Vec<f64>,
}

impl JointProblem {
    /// The problem of `blocks`, which start at the same value of every α they share.
    pub(crate) fn new(blocks: Vec<ProjectedProblem>) -> Self {
        let mut joint = Self {
            blocks: Vec::with_capacity(blocks.len()),
            alpha_keys: Vec::new(),
            alpha_bounds: Vec::new(),
            alpha: Vec::new(),
        };
        let mut known: HashMap<String, usize> = HashMap::new();
        for block in blocks {
            let own = block.model.alpha_keys.iter().enumerate();
            let positions = own
                .map(|(i, key)| {
                    *known.entry(key.clone()).or_insert_with(|| {
                        joint.alpha_keys.push(key.clone());
                        joint.alpha_bounds.push(block.alpha_bounds[i]);
                        joint.alpha.push(block.alpha[i]);
                        joint.alpha.len() - 1
                    })
                })
                .collect();
            joint.blocks.push((block, positions));
        }
        joint
    }

    /// Install α in every block, or in none.
    fn install(&mut self, alpha: &[f64]) -> Result<(), CoreError> {
        let result = self.install_blocks(alpha);
        if result.is_ok() {
            self.alpha = alpha.to_vec();
        } else {
            let previous = self.alpha.clone();
            self.install_blocks(&previous)?;
        }
        result
    }

    fn install_blocks(&mut self, alpha: &[f64]) -> Result<(), CoreError> {
        self.blocks.iter_mut().try_for_each(|(block, positions)| {
            let own: Vec<f64> = positions.iter().map(|&a| alpha[a]).collect();
            block.install(&own)
        })
    }

    /// The linear coefficients at the current α, block after block.
    fn coefficients(&mut self) -> Result<Vec<f64>, CoreError> {
        let mut all = Vec::new();
        for (block, _) in &mut self.blocks {
            all.extend_from_slice(&block.inner()?.coefficients);
        }
        Ok(all)
    }
}

impl TrustRegionProblem for JointProblem {
    fn n_residuals(&self) -> usize {
        self.blocks.iter().map(|(b, _)| b.y_w.len()).sum()
    }

    fn n_params(&self) -> usize {
        self.alpha.len()
    }

    fn params(&self) -> Vec<f64> {
        self.alpha.clone()
    }

    fn set_params(&mut self, p: &[f64]) {
        // The driver projects trial points onto `bounds()` before this call;
        // a failed update leaves the previous α, which `params()` reports.
        let _ = self.install(p);
    }

    fn residuals_into(&mut self, mut r: MatMut<'_, f64>) -> Result<(), CoreError> {
        let mut first = 0;
        for (block, _) in &mut self.blocks {
            let inner = block.inner()?;
            for (i, v) in inner.residual.iter().enumerate() {
                r[(first + i, 0)] = *v;
            }
            first += inner.residual.len();
        }
        Ok(())
    }

    fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
        jac.fill(0.0);
        let mut first = 0;
        for (block, positions) in &mut self.blocks {
            let j = block.projected_jacobian()?;
            // A NaN derivative (e.g. `sigma = 0` with the centre between data
            // points: Φ is a zero column, ∂Φ/∂σ is 0·∞) would read as a zero
            // gradient and stop the driver as converged; it is a numerical
            // failure instead.
            if !j.iter().all(|v| v.is_finite()) {
                return Err(CoreError::Eval(
                    "VarPro: the projected Jacobian is not finite at the current parameters".into(),
                ));
            }
            for (c, &a) in positions.iter().enumerate() {
                for i in 0..j.nrows() {
                    jac[(first + i, a)] = j[(i, c)];
                }
            }
            first += j.nrows();
        }
        Ok(())
    }

    /// Coleman-Li scaling as in the joint solvers: the fraction of a
    /// two-sided box still available in the descent direction `−g_i`, 1 for
    /// a parameter with at most one finite bound.
    fn trust_scaling(&self, grad: &[f64]) -> Option<Vec<f64>> {
        if !self
            .alpha_bounds
            .iter()
            .any(|&(lo, hi)| lo.is_finite() || hi.is_finite())
        {
            return None;
        }
        let v = self
            .alpha_bounds
            .iter()
            .zip(&self.alpha)
            .enumerate()
            .map(|(i, (&(lo, hi), &x))| {
                let g = grad.get(i).copied().unwrap_or(0.0);
                let up = if hi.is_finite() {
                    hi - x
                } else {
                    f64::INFINITY
                };
                let down = if lo.is_finite() {
                    x - lo
                } else {
                    f64::INFINITY
                };
                let dist = if g < 0.0 {
                    up
                } else if g > 0.0 {
                    down
                } else {
                    up.min(down)
                };
                let range = hi - lo;
                if range.is_finite() && range > 0.0 {
                    (dist / range).clamp(1e-9, 1.0)
                } else {
                    1.0
                }
            })
            .collect();
        Some(v)
    }

    fn bounds(&self) -> Option<Vec<(f64, f64)>> {
        self.alpha_bounds
            .iter()
            .any(|&(lo, hi)| lo.is_finite() || hi.is_finite())
            .then(|| self.alpha_bounds.clone())
    }
}

/// The stop key and typed reason of a faer Levenberg-Marquardt
/// [`Termination`], the same keys `spectrafit-solver` reports for the joint
/// solvers.
pub fn lm_termination(t: Termination) -> (&'static str, TerminationKind) {
    match t {
        Termination::Gtol => ("converged_gtol", TerminationKind::ConvergedGtol),
        Termination::Ftol => ("converged_ftol", TerminationKind::ConvergedFtol),
        Termination::Xtol => ("converged_xtol", TerminationKind::ConvergedXtol),
        Termination::ResidualsZero => ("residuals_zero", TerminationKind::ResidualsZero),
        Termination::ConvergedAtFloor => ("converged_at_floor", TerminationKind::ConvergedAtFloor),
        Termination::MaxEval => ("max_iterations", TerminationKind::BudgetExhausted),
        Termination::NoImprovement => ("no_improvement_possible", TerminationKind::NoImprovement),
        Termination::NumericalError => ("numerical_error", TerminationKind::NumericalError),
        Termination::Cancelled => ("user_cancelled", TerminationKind::Cancelled),
    }
}

/// One part of a problem: a model with the data that only it describes.
pub(crate) struct Part {
    pub model: GraphSeparableModel,
    /// The data without the fixed offset.
    pub y_free: Vec<f64>,
    pub sigma: Option<Vec<f64>>,
}

/// Bounded variable projection of `y_free ≈ Φ(α) c` (weights `1/σ`) for every part together, with
/// the boxes of `all_params`, under the tolerance and iteration budget of
/// `options` as the joint solvers read them: `ftol = xtol = gtol =
/// tolerance` ([`FitOptionsSpec::DEFAULT_TOLERANCE`] when not positive) and at most
/// [`FitOptionsSpec::max_evaluations`] of `n_α` residual evaluations and
/// [`FitOptionsSpec::max_steps`] accepted steps.
///
/// Without α the fit is the single bounded linear solve, reported as
/// `converged_gtol` like the joint solvers' result for the same graph.
///
/// # Errors
/// [`CoreError::Eval`] when the starting α cannot be installed or the final
/// inner solve fails.
pub(crate) fn solve_bounded(
    parts: Vec<Part>,
    all_params: &HashMap<String, ParameterSpec>,
    options: &FitOptionsSpec,
) -> Result<SolveRecord, CoreError> {
    let box_of = |key: &String| {
        all_params
            .get(key)
            .map_or((f64::NEG_INFINITY, f64::INFINITY), |p| (p.min, p.max))
    };
    let start_of = |key: &String| all_params.get(key).map_or(0.0, |p| p.value);
    let mut linear_keys: Vec<String> = Vec::new();
    // The linear start projected onto its box: what a numerical failure
    // before any finite inner solve reports.
    let mut coefficients0: Vec<f64> = Vec::new();
    let mut blocks = Vec::with_capacity(parts.len());
    for part in parts {
        let m = part.y_free.len();
        let weight = |i: usize| match &part.sigma {
            Some(s) if s[i] > 0.0 => 1.0 / s[i],
            _ => 1.0,
        };
        let w = DVector::from_iterator(m, (0..m).map(weight));
        let y_w = DVector::from_vec(part.y_free).component_mul(&w);
        let model = part.model;
        let linear_bounds: Vec<(f64, f64)> = model.linear_keys.iter().map(box_of).collect();
        let alpha_bounds: Vec<(f64, f64)> = model.alpha_keys.iter().map(box_of).collect();
        let alpha0: Vec<f64> = model.alpha_keys.iter().map(start_of).collect();
        let starts = model.linear_keys.iter().zip(&linear_bounds);
        coefficients0.extend(starts.map(|(key, &b)| project(start_of(key), b)));
        linear_keys.extend_from_slice(&model.linear_keys);
        let block = ProjectedProblem::new(model, y_w, w, linear_bounds, alpha_bounds, &alpha0)?
            .with_ridge(options.ridge);
        blocks.push(block);
    }
    let mut problem = JointProblem::new(blocks);
    let alpha_keys = problem.alpha_keys.clone();
    let (m, n_alpha) = (problem.n_residuals(), problem.n_params());

    if n_alpha == 0 {
        if !problem.blocks.iter().all(|(b, _)| b.model.phi_is_finite()) {
            let failure = SolveRecord::numerical_failure(Vec::new(), coefficients0);
            return Ok(failure.named(alpha_keys, linear_keys));
        }
        return Ok(SolveRecord {
            alpha_keys,
            linear_keys,
            alpha: Vec::new(),
            coefficients: problem.coefficients()?,
            termination: TerminationKind::ConvergedGtol,
            success: true,
            message: "converged_gtol".to_string(),
            n_iter: 0,
            n_func_evals: Some(1),
            n_jac_evals: Some(0),
            cost_history: Vec::new(),
            gradient_norm_history: Vec::new(),
        });
    }

    let tol = options.effective_tolerance();
    let cfg = StrategyConfig {
        kind: select_regime(m, n_alpha),
        ftol: tol,
        xtol: tol,
        gtol: tol,
        max_nfev: options.max_evaluations(n_alpha),
        max_iter: options.max_steps(),
        ..StrategyConfig::default()
    };
    let report = minimize(&mut problem, &cfg);
    let (message, termination) = lm_termination(report.termination);
    // The driver may end on a restored α after a rejected trial: solve at the
    // α it reports, not at the last trial.
    let alpha = problem.params();
    // A run that ended on a non-finite Φ has no inner solution at the α it
    // reports; it keeps the projected linear start.
    let coefficients = match problem.coefficients() {
        Ok(coefficients) => coefficients,
        Err(_) if report.termination == Termination::NumericalError => coefficients0,
        Err(e) => return Err(e),
    };
    Ok(SolveRecord {
        alpha_keys,
        linear_keys,
        alpha,
        coefficients,
        termination,
        success: report.termination.was_successful(),
        message: message.to_string(),
        n_iter: report.n_iter as u64,
        n_func_evals: Some(report.n_residual_evals as u64),
        n_jac_evals: Some(report.n_jacobian_evals as u64),
        cost_history: report.cost_history,
        gradient_norm_history: report.gradient_norm_history,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use spectrafit_types::{FitGraphSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr};

    const INF: f64 = f64::INFINITY;

    fn spec(value: f64, min: f64, max: f64) -> ParameterSpec {
        ParameterSpec {
            value,
            min,
            max,
            vary: true,
            expr: None,
            scale: None,
        }
    }

    /// `(id, type, [(name, spec)])` per node.
    type Nodes<'a> = [(&'a str, ModelTypeStr, Vec<(&'a str, ParameterSpec)>)];

    /// The nodes on 161 points in [−8, 8], data `y(x)`, weights `w(x)`.
    fn problem(
        nodes: &Nodes<'_>,
        y: impl Fn(f64) -> f64,
        w: impl Fn(f64) -> f64,
    ) -> ProjectedProblem {
        let x: Vec<f64> = (0..161).map(|i| -8.0 + 0.1 * i as f64).collect();
        let mut all = HashMap::new();
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: nodes
                .iter()
                .map(|(id, t, ps)| {
                    for (name, p) in ps {
                        all.insert(format!("{id}.{name}"), p.clone());
                    }
                    ModelNodeSpec {
                        shared: Default::default(),
                        id: (*id).into(),
                        model_type: t.clone(),
                        dataset_index: None,
                        parameters: ps
                            .iter()
                            .map(|(n, p)| ((*n).to_string(), p.clone()))
                            .collect(),
                        table: None,
                    }
                })
                .collect(),
            expr_edges: vec![],
        };
        let data = MeasurementSpec {
            schema_version: None,
            x: vec![x.clone()],
            y: x.iter().map(|&v| y(v)).collect(),
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        let model = GraphSeparableModel::new(&graph, &data, &all).expect("model");
        let wv = DVector::from_iterator(x.len(), x.iter().map(|&v| w(v)));
        let y_w = DVector::from_column_slice(&data.y).component_mul(&wv);
        let lin = model
            .linear_keys
            .iter()
            .map(|k| (all[k].min, all[k].max))
            .collect();
        let alb = model
            .alpha_keys
            .iter()
            .map(|k| (all[k].min, all[k].max))
            .collect();
        let a0: Vec<f64> = model.alpha_keys.iter().map(|k| all[k].value).collect();
        ProjectedProblem::new(model, y_w, wv, lin, alb, &a0).expect("problem")
    }

    fn gauss(x: f64, a: f64, c: f64, s: f64) -> f64 {
        a * (-(x - c).powi(2) / (2.0 * s * s)).exp()
    }

    /// Relative Frobenius distance between the Golub-Pereyra Jacobian and
    /// central differences of the projected residual (h = 1e-6·max(|α|, 1)),
    /// after checking that the active set does not change across the
    /// stencil; also returns the active set at α.
    fn jacobian_error(pr: &mut ProjectedProblem) -> (f64, Vec<BoundState>) {
        let alpha = pr.params();
        let state = pr.inner().expect("inner").state.clone();
        let j = pr.projected_jacobian().expect("jacobian");
        let mut num = 0.0;
        for k in 0..alpha.len() {
            let h = 1e-6 * alpha[k].abs().max(1.0);
            let mut f = Vec::new();
            for sgn in [1.0, -1.0] {
                let mut a = alpha.clone();
                a[k] += sgn * h;
                pr.set_params(&a);
                let inner = pr.inner().expect("inner");
                assert_eq!(inner.state, state, "active set changed across the stencil");
                f.push(inner.residual.clone());
            }
            pr.set_params(&alpha);
            let d = (&f[0] - &f[1]) / (2.0 * h);
            num += (j.column(k) - d).norm_squared();
        }
        (num.sqrt() / j.norm(), state)
    }

    #[test]
    fn golub_pereyra_jacobian_with_no_active_coefficient() {
        let mut pr = problem(
            &[
                (
                    "p",
                    ModelTypeStr::Gaussian,
                    vec![
                        ("amplitude", spec(1.0, -INF, INF)),
                        ("center", spec(0.2, -INF, INF)),
                        ("sigma", spec(1.3, -INF, INF)),
                    ],
                ),
                (
                    "b",
                    ModelTypeStr::Linear,
                    vec![
                        ("slope", spec(0.0, -INF, INF)),
                        ("intercept", spec(0.0, -INF, INF)),
                    ],
                ),
            ],
            |x| gauss(x, 2.0, 0.5, 1.0) + 0.3 * x + 1.0 + 0.01 * (7.0 * x).sin(),
            |_| 1.0,
        );
        let (err, state) = jacobian_error(&mut pr);
        assert!(state.iter().all(|s| *s == BoundState::Free));
        assert!(err <= 1e-7, "GP vs central differences: {err:e}");
    }

    #[test]
    fn golub_pereyra_jacobian_with_held_amplitude() {
        let mut pr = problem(
            &[
                (
                    "p",
                    ModelTypeStr::Gaussian,
                    vec![
                        ("amplitude", spec(1.0, -INF, 1.5)),
                        ("center", spec(0.2, -INF, INF)),
                        ("sigma", spec(1.3, -INF, INF)),
                    ],
                ),
                (
                    "b",
                    ModelTypeStr::Linear,
                    vec![
                        ("slope", spec(0.0, -INF, INF)),
                        ("intercept", spec(0.0, -INF, INF)),
                    ],
                ),
            ],
            |x| gauss(x, 2.0, 0.5, 1.0) + 0.3 * x + 1.0 + 0.01 * (7.0 * x).sin(),
            |x| 1.0 / (0.01 + 0.002 * (x + 8.0)),
        );
        let (err, state) = jacobian_error(&mut pr);
        assert_eq!(state[0], BoundState::AtUpper, "amplitude held at 1.5");
        assert_eq!(pr.inner().expect("inner").coefficients[0], 1.5);
        assert!(err <= 1e-7, "GP vs central differences: {err:e}");
    }

    #[test]
    fn golub_pereyra_jacobian_with_two_held_coefficients() {
        let mut pr = problem(
            &[
                (
                    "p",
                    ModelTypeStr::Gaussian,
                    vec![
                        ("amplitude", spec(1.0, -INF, 1.5)),
                        ("center", spec(-0.3, -INF, INF)),
                        ("sigma", spec(1.1, -INF, INF)),
                    ],
                ),
                (
                    "q",
                    ModelTypeStr::PseudoVoigt,
                    vec![
                        ("amplitude", spec(1.0, -INF, INF)),
                        ("center", spec(2.2, -INF, INF)),
                        ("sigma", spec(0.7, -INF, INF)),
                        ("fraction", spec(0.4, 0.0, 1.0)),
                    ],
                ),
                (
                    "b",
                    ModelTypeStr::Linear,
                    vec![
                        ("slope", spec(0.0, -INF, 0.2)),
                        ("intercept", spec(0.0, -INF, INF)),
                    ],
                ),
            ],
            |x| {
                gauss(x, 2.0, -0.2, 1.0)
                    + gauss(x, 0.8, 2.0, 0.8)
                    + 0.3 * x
                    + 1.0
                    + 0.01 * (5.0 * x).cos()
            },
            |_| 1.0,
        );
        let (err, state) = jacobian_error(&mut pr);
        let keys = pr.model().linear_keys.clone();
        let mut held: Vec<&str> = keys
            .iter()
            .zip(&state)
            .filter(|(_, s)| **s != BoundState::Free)
            .map(|(k, _)| k.as_str())
            .collect();
        held.sort_unstable();
        assert_eq!(held, vec!["b.slope", "p.amplitude"]);
        assert!(err <= 1e-7, "GP vs central differences: {err:e}");
    }

    /// Three datasets, each with a peak of its own height, joined by centre and width: the Jacobian of the
    /// whole against central differences.
    #[test]
    fn the_jacobian_of_joined_datasets_matches_central_differences() {
        let block = |height: f64| {
            let shape = vec![
                ("amplitude", spec(1.0, -INF, INF)),
                ("center", spec(0.2, -INF, INF)),
                ("sigma", spec(1.3, -INF, INF)),
            ];
            problem(
                &[("p", ModelTypeStr::Gaussian, shape)],
                |x| gauss(x, height, 0.5, 1.0) + 0.01 * (7.0 * x).sin(),
                |x| 1.0 / (1.0 + 0.1 * x.abs()),
            )
        };
        let mut joint = JointProblem::new(vec![block(2.0), block(-0.5), block(1.0)]);
        assert_eq!(joint.params(), [0.2, 1.3]);
        let (m, n) = (joint.n_residuals(), joint.n_params());
        assert_eq!((m, n), (3 * 161, 2));
        let mut jacobian = faer::Mat::<f64>::zeros(m, n);
        joint
            .jacobian_into(jacobian.as_mut())
            .expect("the Jacobian");
        let mut at = |alpha: [f64; 2]| {
            joint.set_params(&alpha);
            let mut r = faer::Mat::<f64>::zeros(m, 1);
            joint.residuals_into(r.as_mut()).expect("the residual");
            r
        };
        let h = 1e-6;
        for (a, step) in [[h, 0.0], [0.0, h]].into_iter().enumerate() {
            let up = at([0.2 + step[0], 1.3 + step[1]]);
            let down = at([0.2 - step[0], 1.3 - step[1]]);
            for i in 0..m {
                let slope = (up[(i, 0)] - down[(i, 0)]) / (2.0 * h);
                assert!((jacobian[(i, a)] - slope).abs() < 1e-8, "{i}, {a}");
            }
        }
    }

    /// Two datasets with one peak in common and another one that only the second has, and has first: every column of the
    /// Jacobian stands at the α of its name.
    #[test]
    fn a_shape_parameter_of_one_dataset_keeps_its_column() {
        let block = |peaks: &[(&'static str, f64)]| {
            let nodes: Vec<_> = peaks
                .iter()
                .map(|&(id, center)| {
                    let shape = vec![
                        ("amplitude", spec(1.0, -INF, INF)),
                        ("center", spec(center, -INF, INF)),
                        ("sigma", spec(1.3, -INF, INF)),
                    ];
                    (id, ModelTypeStr::Gaussian, shape)
                })
                .collect();
            let y = |x: f64| gauss(x, 2.0, 0.5, 1.0) + gauss(x, 1.0, 3.0, 0.7);
            problem(&nodes, y, |_| 1.0)
        };
        let mut joint =
            JointProblem::new(vec![block(&[("p", 0.2)]), block(&[("q", 3.1), ("p", 0.2)])]);
        let start = [0.2, 1.3, 3.1, 1.3];
        assert_eq!(
            joint.alpha_keys,
            ["p.center", "p.sigma", "q.center", "q.sigma"]
        );
        assert_eq!(joint.params(), start);
        let (m, n) = (joint.n_residuals(), joint.n_params());
        let mut jacobian = faer::Mat::<f64>::zeros(m, n);
        joint
            .jacobian_into(jacobian.as_mut())
            .expect("the Jacobian");
        let h = 1e-6;
        for a in 0..n {
            let mut at = |step: f64| {
                let mut alpha = start;
                alpha[a] += step;
                joint.set_params(&alpha);
                let mut r = faer::Mat::<f64>::zeros(m, 1);
                joint.residuals_into(r.as_mut()).expect("the residual");
                r
            };
            let (up, down) = (at(h), at(-h));
            for i in 0..m {
                let slope = (up[(i, 0)] - down[(i, 0)]) / (2.0 * h);
                assert!((jacobian[(i, a)] - slope).abs() < 1e-8, "{i}, {a}");
            }
        }
    }

    /// The factors of the nonlinear parameters: the part of the box left in
    /// descent direction, at least `1e-9`, and 1 without two finite bounds.
    #[test]
    fn trust_scaling_is_the_part_of_the_box_left_in_descent_direction() {
        let factors = |center: (f64, f64), sigma: (f64, f64), g: [f64; 2]| {
            let nodes = [(
                "g",
                ModelTypeStr::Gaussian,
                vec![
                    ("amplitude", spec(1.0, -INF, INF)),
                    ("center", spec(1.0, center.0, center.1)),
                    ("sigma", spec(2.0, sigma.0, sigma.1)),
                ],
            )];
            let y = |x: f64| (-0.5 * x * x).exp();
            JointProblem::new(vec![problem(&nodes, y, |_| 1.0)]).trust_scaling(&g)
        };
        let box_ = (0.0, 8.0);
        for (center, sigma, g, want) in [
            ((0.0, 4.0), box_, [1.0, -1.0], [0.25, 0.75]),
            ((0.0, 4.0), box_, [-1.0, 1.0], [0.75, 0.25]),
            ((-1.0, 4.0), (0.0, 2.5), [0.0, 0.0], [0.4, 0.2]),
            ((1.0, 4.0), (0.5, 2.0), [1.0, -1.0], [1e-9, 1e-9]),
            ((1.0, 4.0), (0.5, 2.0), [-1.0, 1.0], [1.0, 1.0]),
            ((0.0, INF), (-INF, 8.0), [1.0, -1.0], [1.0, 1.0]),
        ] {
            let got = factors(center, sigma, g);
            assert_eq!(got, Some(want.to_vec()), "{center:?}, {sigma:?}, {g:?}");
        }
        assert_eq!(factors((-INF, INF), (-INF, INF), [1.0, 1.0]), None);
    }

    /// The cached inner solution always belongs to the installed α: after a
    /// trial α is installed and the previous one restored without a residual
    /// call, the next read solves at the restored α. The start α is
    /// projected onto its box.
    #[test]
    fn cache_follows_the_installed_alpha() {
        let mut pr = problem(
            &[(
                "p",
                ModelTypeStr::Gaussian,
                vec![
                    ("amplitude", spec(1.0, 0.0, INF)),
                    ("center", spec(0.2, -INF, INF)),
                    ("sigma", spec(1.3, 0.05, INF)),
                ],
            )],
            |x| gauss(x, 2.0, 0.5, 1.0),
            |_| 1.0,
        );
        let a0 = pr.params();
        let r0 = pr.inner().expect("inner").residual.clone();
        pr.set_params(&[0.4, 1.1]);
        let r1 = pr.inner().expect("inner").residual.clone();
        assert_ne!(r0, r1);
        // Restored without a residual call: the next read solves at a0 again.
        pr.set_params(&a0);
        assert_eq!(pr.inner().expect("inner").residual, r0);
        // The start is projected onto the box.
        let pr2 = problem(
            &[(
                "p",
                ModelTypeStr::Gaussian,
                vec![
                    ("amplitude", spec(1.0, 0.0, INF)),
                    ("center", spec(6.0, -4.0, 4.0)),
                    ("sigma", spec(1.3, 0.05, INF)),
                ],
            )],
            |x| gauss(x, 2.0, 0.5, 1.0),
            |_| 1.0,
        );
        assert_eq!(pr2.params(), vec![4.0, 1.3]);
    }
}
