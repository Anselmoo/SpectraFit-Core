//! Manual implementation of [`SeparableNonlinearModel`] backed by a compiled
//! spectrafit graph.
//!
//! # Model layout
//!
//! The basis-function matrix Φ (n_data × n_basis) has one column per **free
//! linear parameter**, in graph-node order and, within a node, in the order the
//! kernel lists them ([`Primitive::varpro_columns`]):
//!
//! * in a node with a free shape parameter the column of a linear parameter is the kernel with
//!   this parameter at 1 and the other linear ones at 0. It depends on the
//!   shape parameters and is re-evaluated at every α;
//! * in a node without one (`constant`, `linear`, a peak whose shape is fixed) it is
//!   `∂f/∂p` (1 for `c` and `intercept`, x for `slope`), evaluated once.
//!
//! [`GraphSeparableModel::linear_keys`] names the parameter of each column, so
//! the solved coefficients map back by key.
//!
//! The nonlinear parameter vector α is the concatenation of each node's free shape
//! parameters, in graph-node order, then model-param order.
//!
//! # Fixed linear parameters
//!
//! A fixed (`vary = false`) linear parameter gets no column. Its contribution
//! at the fixed value does not depend on α and is returned by
//! [`GraphSeparableModel::fixed_offset`]; the solver subtracts it from the
//! data, so the parameter is reported unchanged. That covers fixed
//! background parameters and a fixed `amplitude` whose shape parameters are
//! all fixed too. A fixed `amplitude` with a free shape parameter would be an
//! α-dependent offset, which the projection cannot express: the constructor
//! refuses it (see [`crate::fixed_amplitude_with_free_shape`]).
//!
//! # Ties and datasets
//!
//! A shape parameter that is tied to another as it is, which is also what a shared parameter becomes, has the
//! α of that one. Other ties are refused before ([`crate::unsupported_tie`]). A model can be limited
//! to the nodes of one dataset; [`crate::projected`] joins one per dataset.

use nalgebra::{DVector, Dyn, OMatrix, OVector};
use spectrafit_graph::CompiledGraph;
use spectrafit_models::primitive::{Points, Primitive};
use spectrafit_models::Tangent;
use spectrafit_types::{CoreError, FitGraphSpec, MeasurementSpec, ParameterSpec};
use std::collections::HashMap;
use std::sync::Arc;
use varpro::model::errors::ModelError;
use varpro::model::SeparableNonlinearModel;

/// Per-node parameter bookkeeping, as built by [`node_layout`].
#[derive(Debug)]
struct NodeLayout {
    /// The value of each parameter as given; α replaces the free shape parameters when a
    /// column is evaluated.
    param_values: Vec<f64>,
    /// The index in α of each free shape parameter; `None` for a linear and for a fixed one.
    alpha_indices: Vec<Option<usize>>,
    /// Slots of the linear parameters, as the kernel lists them.
    linear: Vec<usize>,
    /// Those of `linear` that are free.
    free_linear: Vec<usize>,
}

impl NodeLayout {
    fn has_free_shape(&self) -> bool {
        self.alpha_indices.iter().any(Option::is_some)
    }
}

/// Where a column of Φ comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Column {
    /// The factor of the linear parameter in slot `linear` of node `node`, re-evaluated at
    /// every α.
    Shape {
        /// Index into the node list.
        node: usize,
        /// Position in the node's parameters.
        linear: usize,
    },
    /// A column of a node without a free shape parameter, written into Φ once at
    /// construction.
    Invariant,
}

/// Error of [`GraphSeparableModel`] as a `SeparableNonlinearModel`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphModelError {
    /// An error of the `varpro` model interface (parameter count, derivative
    /// index).
    Model(ModelError),
    /// The basis matrix Φ holds a NaN or ±∞ at the current α, e.g. a
    /// Gaussian with `sigma = 0` whose centre is a data point (0/0 there).
    ///
    /// Φ is refused rather than handed to a decomposition: an SVD of a
    /// matrix with a NaN entry does not converge, and nalgebra's `svd`
    /// iterates without a cap, so it would never return.
    NonFiniteBasis,
    /// A node cannot be evaluated at the current α; the text says why.
    Refused(String),
}

impl std::fmt::Display for GraphModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Model(e) => write!(f, "{e}"),
            Self::NonFiniteBasis => {
                f.write_str("the basis matrix is not finite at the current parameters")
            }
            Self::Refused(why) => f.write_str(why),
        }
    }
}

impl std::error::Error for GraphModelError {}

impl From<ModelError> for GraphModelError {
    fn from(e: ModelError) -> Self {
        Self::Model(e)
    }
}

impl From<CoreError> for GraphModelError {
    fn from(e: CoreError) -> Self {
        Self::Refused(e.to_string())
    }
}

/// Implements varpro's `SeparableNonlinearModel` trait for an arbitrary
/// separable spectrafit graph.
pub struct GraphSeparableModel {
    /// What each node evaluates, in graph order.
    nodes: Vec<Arc<Primitive>>,
    /// Per-node parameter bookkeeping.
    node_specs: Vec<NodeLayout>,
    /// Source of each column of Φ, in column order.
    columns: Vec<Column>,
    /// Flat x values (single 1-D dataset).
    x: Vec<f64>,
    /// Number of data points.
    n_data: usize,
    /// Current nonlinear parameters α.
    params: OVector<f64, Dyn>,
    /// Cached basis matrix Φ (n_data × n_basis). Shape columns are recomputed
    /// in `set_params`; invariant columns are written once.
    phi: OMatrix<f64, Dyn, Dyn>,
    /// Model contribution of the fixed linear parameters, per data point.
    fixed_offset: DVector<f64>,
    /// Names of alpha keys, for mapping results back.
    pub alpha_keys: Vec<String>,
    /// Parameter key (`"node.param"`) of each column of Φ, for mapping the
    /// solved linear coefficients back.
    pub linear_keys: Vec<String>,
}

impl GraphSeparableModel {
    /// Build from a compiled graph, one dataset, and the full parameter map.
    ///
    /// `all_params` maps `"node_id.param_name"` → [`ParameterSpec`]; a
    /// parameter absent from it is treated as fixed at 0.
    ///
    /// # Errors
    /// Returns [`ModelError::ParameterNotInModel`] when `graph` fails to
    /// compile, when a kernel offers no linear parameters, or when a node has a fixed
    /// linear and a free shape parameter, or [`ModelError::IncorrectParameterCount`] if the
    /// initial `set_params` call (used to prime the Φ cache) receives a
    /// parameter vector whose length does not match the model's own count.
    pub fn new(
        graph: &FitGraphSpec,
        dataset: &MeasurementSpec,
        all_params: &HashMap<String, ParameterSpec>,
    ) -> Result<Self, ModelError> {
        let compiled =
            CompiledGraph::compile(graph).map_err(|_| ModelError::ParameterNotInModel {
                parameter: "graph compilation failed".into(),
            })?;
        Self::of_compiled(&compiled, dataset, None, all_params)
    }

    /// [`new`](Self::new) for a graph that is compiled. With `scope` the model is that of the dataset with
    /// this index: the nodes of other datasets have no part in it.
    pub(crate) fn of_compiled(
        compiled: &CompiledGraph,
        dataset: &MeasurementSpec,
        scope: Option<usize>,
        all_params: &HashMap<String, ParameterSpec>,
    ) -> Result<Self, ModelError> {
        let aliases = crate::ties::aliases(&compiled.tied_plan);
        let x: Vec<f64> = dataset.x.first().cloned().unwrap_or_default();
        let n_data = x.len();

        let mut alpha_keys: Vec<String> = Vec::new();
        let mut linear_keys: Vec<String> = Vec::new();
        let mut columns: Vec<Column> = Vec::new();
        let mut invariant_columns: Vec<(usize, DVector<f64>)> = Vec::new();
        let mut fixed_offset = DVector::<f64>::zeros(n_data);
        let mut node_specs: Vec<NodeLayout> = Vec::new();

        let in_scope = |of: Option<usize>| scope.is_none() || of.is_none() || of == scope;
        let entries: Vec<_> = compiled
            .nodes
            .iter()
            .filter(|node| in_scope(node.dataset_index))
            .collect();
        for (j, node_entry) in entries.iter().enumerate() {
            let primitive = &node_entry.primitive;
            let refused = |why: &str| ModelError::ParameterNotInModel {
                parameter: format!("{}: {why}", node_entry.id),
            };
            let layout = node_layout(
                &node_entry.id,
                &node_entry.param_names,
                primitive
                    .varpro_columns()
                    .ok_or_else(|| refused("the kernel offers no linear parameter"))?,
                (all_params, &aliases),
                &mut alpha_keys,
            );
            let has_free_shape = layout.has_free_shape();
            if has_free_shape && layout.free_linear.len() < layout.linear.len() {
                return Err(refused("fixed amplitude with a free shape"));
            }

            for &i in &layout.free_linear {
                linear_keys.push(format!("{}.{}", node_entry.id, node_entry.param_names[i]));
                if has_free_shape {
                    columns.push(Column::Shape { node: j, linear: i });
                    continue;
                }
                columns.push(Column::Invariant);
                let col = partial(primitive, &x, &layout.param_values, i)
                    .map_err(|e| refused(&e.to_string()))?;
                invariant_columns.push((columns.len() - 1, col));
            }
            if layout.free_linear.len() < layout.linear.len() {
                let mut pv = layout.param_values.clone();
                for &i in &layout.free_linear {
                    pv[i] = 0.0;
                }
                fixed_offset += curve(primitive, &x, &pv).map_err(|e| refused(&e.to_string()))?;
            }
            node_specs.push(layout);
        }

        let init_alpha: Vec<f64> = alpha_keys
            .iter()
            .map(|k| all_params.get(k).map(|s| s.value).unwrap_or(0.0))
            .collect();
        let params = OVector::<f64, Dyn>::from_vec(init_alpha);

        let mut phi = OMatrix::<f64, Dyn, Dyn>::zeros(n_data, columns.len());
        for (k, col) in &invariant_columns {
            phi.set_column(*k, col);
        }

        let nodes: Vec<Arc<Primitive>> = entries.iter().map(|n| Arc::clone(&n.primitive)).collect();

        let mut model_obj = Self {
            nodes,
            node_specs,
            columns,
            x,
            n_data,
            params: params.clone(),
            phi,
            fixed_offset,
            alpha_keys,
            linear_keys,
        };
        model_obj.install_params(params).map_err(|e| match e {
            GraphModelError::Model(e) => e,
            other => ModelError::ParameterNotInModel {
                parameter: other.to_string(),
            },
        })?;
        Ok(model_obj)
    }

    /// Set α and recompute the shape columns of Φ.
    ///
    /// # Errors
    /// [`ModelError::IncorrectParameterCount`] when `parameters` does not
    /// have one value per nonlinear parameter; [`GraphModelError::Refused`] when a node cannot be
    /// evaluated there.
    fn install_params(&mut self, parameters: OVector<f64, Dyn>) -> Result<(), GraphModelError> {
        if parameters.len() != self.params.len() {
            return Err(ModelError::IncorrectParameterCount {
                expected: self.params.len(),
                actual: parameters.len(),
            }
            .into());
        }
        let previous = std::mem::replace(&mut self.params, parameters);
        let shapes = self.columns.iter().enumerate();
        let shapes = shapes.filter_map(|(k, column)| match *column {
            Column::Shape { node, linear } => Some(self.eval_column(node, linear).map(|c| (k, c))),
            Column::Invariant => None,
        });
        match shapes.collect::<Result<Vec<_>, _>>() {
            Ok(shapes) => {
                for (k, col) in shapes {
                    self.phi.set_column(k, &col);
                }
            }
            Err(e) => {
                // Φ still belongs to the previous α.
                self.params = previous;
                return Err(e.into());
            }
        }
        Ok(())
    }

    /// Model contribution of the fixed linear parameters at every data point
    /// (zeros when there is none). It does not depend on α; the solver fits
    /// `y − fixed_offset` with `Φ(α)·c`.
    pub fn fixed_offset(&self) -> &DVector<f64> {
        &self.fixed_offset
    }

    /// The basis matrix Φ at the current α (`n_data × n_basis`, columns in
    /// [`Self::linear_keys`] order).
    pub(crate) fn phi(&self) -> &OMatrix<f64, Dyn, Dyn> {
        &self.phi
    }

    /// Whether every entry of Φ at the current α is finite.
    pub(crate) fn phi_is_finite(&self) -> bool {
        self.phi.iter().all(|v| v.is_finite())
    }

    /// Every nonzero entry of `∂Φ/∂α` at the current α, as
    /// `(column, alpha index, ∂(column)/∂α)`.
    ///
    /// A shape column depends only on the α of its own node, and an invariant
    /// column on none, so these are all the nonzero derivative columns. The
    /// kernel Jacobian is evaluated once per point and node.
    ///
    /// # Errors
    /// Whatever a node refuses.
    pub(crate) fn alpha_derivatives(&self) -> Result<Vec<(usize, usize, DVector<f64>)>, CoreError> {
        let mut out = Vec::new();
        for (k, column) in self.columns.iter().enumerate() {
            let Column::Shape { node, linear } = *column else {
                continue;
            };
            let spec = &self.node_specs[node];
            let owned: Vec<(usize, usize)> = spec
                .alpha_indices
                .iter()
                .enumerate()
                .filter_map(|(pos, ai)| ai.map(|a| (pos, a)))
                .collect();
            if owned.is_empty() {
                continue;
            }
            let pv = self.unit_params(node, linear);
            let mut tangents = vec![Tangent::Zero; pv.len()];
            for &(pos, _) in &owned {
                tangents[pos] = Tangent::Unit;
            }
            let jac = partials(&self.nodes[node], &self.x, &pv, &tangents)?;
            for &(pos, a) in &owned {
                out.push((k, a, column_of(&jac, pv.len(), pos)));
            }
        }
        Ok(out)
    }

    /// The parameters of node `node` at the current α, with the linear one in slot `linear` at 1 and
    /// the other linear ones at 0. The kernel there is the factor of that parameter, and its
    /// derivatives over the shape are those of the factor.
    fn unit_params(&self, node: usize, linear: usize) -> Vec<f64> {
        let spec = &self.node_specs[node];
        let mut pv = spec.param_values.clone();
        for (slot, alpha) in pv.iter_mut().zip(&spec.alpha_indices) {
            if let Some(a) = *alpha {
                *slot = self.params[a];
            }
        }
        for &i in &spec.linear {
            pv[i] = f64::from(i == linear);
        }
        pv
    }

    /// The column of the linear parameter in slot `linear` of node `node` at the current α.
    fn eval_column(&self, node: usize, linear: usize) -> Result<DVector<f64>, CoreError> {
        curve(&self.nodes[node], &self.x, &self.unit_params(node, linear))
    }

    /// The derivative of that column over `α[alpha_idx]`.
    fn deriv_column(
        &self,
        node: usize,
        linear: usize,
        alpha_idx: usize,
    ) -> Result<DVector<f64>, CoreError> {
        let owned = self.node_specs[node].alpha_indices.iter().enumerate();
        let pv = self.unit_params(node, linear);
        let mut sum = DVector::zeros(self.n_data);
        // Two parameters of one node can be tied to the same α.
        for (position, _) in owned.filter(|(_, ai)| **ai == Some(alpha_idx)) {
            sum += partial(&self.nodes[node], &self.x, &pv, position)?;
        }
        Ok(sum)
    }
}

/// The curve of `node` at every point of `x`.
fn curve(node: &Primitive, x: &[f64], params: &[f64]) -> Result<DVector<f64>, CoreError> {
    let mut out = DVector::zeros(x.len());
    node.eval(Points::new(x, 1), params, out.as_mut_slice())?;
    Ok(out)
}

/// The derivatives of `node` along `tangents`, one row per point of `x` and one column per
/// parameter, 0 where the parameter does not move.
fn partials(
    node: &Primitive,
    x: &[f64],
    params: &[f64],
    tangents: &[Tangent],
) -> Result<Vec<f64>, CoreError> {
    let mut out = vec![0.0; x.len() * params.len()];
    node.jvp(Points::new(x, 1), params, tangents, &mut out)?;
    Ok(out)
}

/// Column `j` of a row-major matrix with `n_cols` columns.
fn column_of(matrix: &[f64], n_cols: usize, j: usize) -> DVector<f64> {
    let column = matrix.iter().skip(j).step_by(n_cols).copied();
    DVector::from_iterator(matrix.len() / n_cols, column)
}

/// The derivative of `node` over its parameter `j` at every point of `x`.
fn partial(
    node: &Primitive,
    x: &[f64],
    params: &[f64],
    j: usize,
) -> Result<DVector<f64>, CoreError> {
    let mut tangents = vec![Tangent::Zero; params.len()];
    tangents[j] = Tangent::Unit;
    let jac = partials(node, x, params, &tangents)?;
    Ok(column_of(&jac, params.len(), j))
}

/// Classify the parameters of one node and assign α indices.
///
/// `linear` lists the linear parameters of the kernel. A free shape parameter gets the next
/// α index and its key is appended to `alpha_keys`; a free linear one is listed in
/// `free_linear`. A parameter missing from `all_params` is fixed at 0. One that is tied to another as it
/// is (`aliases`) is that one: it has its value and its α.
fn node_layout(
    node_id: &str,
    param_names: &[String],
    linear: Vec<usize>,
    (all_params, aliases): (&HashMap<String, ParameterSpec>, &HashMap<String, String>),
    alpha_keys: &mut Vec<String>,
) -> NodeLayout {
    let mut param_values = Vec::with_capacity(param_names.len());
    let mut alpha_indices = vec![None; param_names.len()];
    let mut free = vec![false; param_names.len()];
    for (i, pname) in param_names.iter().enumerate() {
        let own = format!("{node_id}.{pname}");
        let key = aliases.get(&own).unwrap_or(&own);
        let spec = all_params.get(key);
        param_values.push(spec.map_or(0.0, |s| s.value));
        free[i] = spec.is_some_and(|s| s.vary && s.expr.is_none());
        if free[i] && !linear.contains(&i) {
            let known = alpha_keys.iter().position(|k| k == key);
            alpha_indices[i] = Some(known.unwrap_or(alpha_keys.len()));
            if known.is_none() {
                alpha_keys.push(key.clone());
            }
        }
    }
    let free_linear = linear.iter().copied().filter(|&i| free[i]).collect();
    NodeLayout {
        param_values,
        alpha_indices,
        linear,
        free_linear,
    }
}

impl std::fmt::Debug for GraphSeparableModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GraphSeparableModel")
            .field("n_data", &self.n_data)
            .field("n_basis", &self.columns.len())
            .field("n_alpha", &self.params.len())
            .finish()
    }
}

impl SeparableNonlinearModel for GraphSeparableModel {
    type ScalarType = f64;
    type Error = GraphModelError;

    fn parameter_count(&self) -> usize {
        self.params.len()
    }

    fn base_function_count(&self) -> usize {
        self.columns.len()
    }

    fn output_len(&self) -> usize {
        self.n_data
    }

    fn set_params(&mut self, parameters: OVector<f64, Dyn>) -> Result<(), Self::Error> {
        self.install_params(parameters)
    }

    fn params(&self) -> OVector<f64, Dyn> {
        self.params.clone()
    }

    /// Φ at the current α.
    ///
    /// # Errors
    /// [`GraphModelError::NonFiniteBasis`] when an entry is NaN or ±∞. The
    /// `varpro` crate then drops its cached projection, its
    /// Levenberg-Marquardt run ends with a typed stop reason, and no SVD sees
    /// the non-finite matrix.
    fn eval(&self) -> Result<OMatrix<f64, Dyn, Dyn>, Self::Error> {
        if self.phi_is_finite() {
            Ok(self.phi.clone())
        } else {
            Err(GraphModelError::NonFiniteBasis)
        }
    }

    fn eval_partial_deriv(
        &self,
        derivative_index: usize,
    ) -> Result<OMatrix<f64, Dyn, Dyn>, Self::Error> {
        if derivative_index >= self.params.len() {
            return Err(GraphModelError::Model(
                ModelError::DerivativeIndexOutOfBounds {
                    index: derivative_index,
                },
            ));
        }
        let mut dphi = OMatrix::<f64, Dyn, Dyn>::zeros(self.n_data, self.columns.len());
        for (k, column) in self.columns.iter().enumerate() {
            if let Column::Shape { node, linear } = *column {
                let col = self.deriv_column(node, linear, derivative_index)?;
                dphi.set_column(k, &col);
            }
        }
        Ok(dphi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spectrafit_models::{model_from_str, DerivativeRule, Model, Partials};
    use std::borrow::Cow;

    /// `A1·exp(−lam1·x) + A2·exp(−lam2·x)` with both heights offered, on `x` where no rate is
    /// negative.
    struct TwoDecays(Box<dyn Model>);

    impl Model for TwoDecays {
        fn eval(&self, x: &[f64], p: &[f64]) -> f64 {
            self.0.eval(x, p)
        }
        fn jacobian_into(&self, x: &[f64], p: &[f64], out: &mut Partials<'_>) {
            self.0.jacobian_into(x, p, out);
        }
        fn check(&self, _coords: &[f64], p: &[f64]) -> Result<(), CoreError> {
            if p[1] < 0.0 || p[3] < 0.0 {
                return Err(CoreError::Eval("a rate is negative".into()));
            }
            Ok(())
        }
        fn varpro_columns(&self) -> Option<Vec<usize>> {
            Some(vec![0, 2])
        }
        fn feature_scales(&self, p: &[f64]) -> Vec<f64> {
            self.0.feature_scales(p)
        }
        fn linear_reach(&self, p: &[f64], axis: &[f64]) -> Vec<Option<f64>> {
            self.0.linear_reach(p, axis)
        }
        fn derivative_rule(&self) -> DerivativeRule {
            self.0.derivative_rule()
        }
        fn param_names(&self) -> Vec<Cow<'static, str>> {
            self.0.param_names()
        }
    }

    fn two_decays(x: &[f64]) -> GraphSeparableModel {
        let param = |value: f64| serde_json::json!({"value": value, "min": -99.0, "max": 99.0, "vary": true});
        let graph: FitGraphSpec = serde_json::from_value(serde_json::json!({
            "schema_version": "0.1", "expr_edges": [],
            "nodes": [{"id": "d", "model_type": "double_exponential", "parameters": {
                "A1": param(3.0), "lam1": param(0.5), "A2": param(2.0), "lam2": param(1.5)}}]
        }))
        .expect("a graph");
        let all = graph.nodes[0].parameters.iter();
        let all = all.map(|(k, v)| (format!("d.{k}"), v.clone())).collect();
        let mut compiled = CompiledGraph::compile(&graph).expect("compile");
        let kernel = model_from_str("double_exponential").expect("a kernel");
        compiled.nodes[0].primitive = Primitive::Kernel(Box::new(TwoDecays(kernel))).into();
        let data = serde_json::json!({"x": [x], "y": vec![0.0; x.len()]});
        let data = serde_json::from_value(data).expect("data");
        GraphSeparableModel::of_compiled(&compiled, &data, None, &all).expect("separable")
    }

    /// One node with two linear and two shape parameters gives two columns, `exp(−lam1·x)` and
    /// `exp(−lam2·x)`, each with a derivative over its own rate alone.
    #[test]
    fn a_node_may_give_several_columns_that_depend_on_its_shape() {
        let x = [0.0, 0.4, 2.0];
        let mut model = two_decays(&x);
        assert_eq!(model.linear_keys, ["d.A1", "d.A2"]);
        assert_eq!(model.alpha_keys, ["d.lam1", "d.lam2"]);
        let rates = [0.7, 1.9];
        model
            .set_params(OVector::<f64, Dyn>::from_column_slice(&rates))
            .expect("rates");
        let phi = model.eval().expect("finite");
        let derivatives = model.alpha_derivatives().expect("derivatives");
        assert_eq!(derivatives.len(), 4);
        for (i, x) in x.iter().enumerate() {
            for (c, rate) in rates.iter().enumerate() {
                let decay = (-rate * x).exp();
                assert!((phi[(i, c)] - decay).abs() < 1e-15);
                for a in 0..2 {
                    let want = if a == c { -x * decay } else { 0.0 };
                    let dphi = model.eval_partial_deriv(a).expect("a rate");
                    assert!((dphi[(i, c)] - want).abs() < 1e-15);
                    let (.., d) = derivatives
                        .iter()
                        .find(|(k, alpha, _)| (*k, *alpha) == (c, a))
                        .expect("listed");
                    assert_eq!(d[i], dphi[(i, c)]);
                }
            }
        }
    }

    /// Centre and width of one node tied to the same α: the derivative of the column is the sum over both.
    #[test]
    fn two_shape_parameters_of_one_node_can_have_one_alpha() {
        let param =
            |v: f64| serde_json::json!({"value": v, "min": null, "max": null, "vary": true});
        let tied = serde_json::json!({"value": 1.0, "min": null, "max": null, "vary": true, "expr": "g.center"});
        let graph: FitGraphSpec = serde_json::from_value(serde_json::json!({
            "schema_version": "0.1", "expr_edges": [],
            "nodes": [{"id": "g", "model_type": "gaussian", "parameters": {
                "amplitude": param(1.0), "center": param(0.8), "sigma": tied}}]
        }))
        .expect("a graph");
        let all = graph.nodes[0].parameters.iter();
        let all = all.map(|(k, v)| (format!("g.{k}"), v.clone())).collect();
        let data = serde_json::json!({"x": [[-1.0, 0.3, 2.0]], "y": [0.0, 0.0, 0.0]});
        let data: MeasurementSpec = serde_json::from_value(data).expect("data");
        let model = GraphSeparableModel::new(&graph, &data, &all).expect("separable");
        assert_eq!(model.alpha_keys, ["g.center"]);
        let whole = model.eval_partial_deriv(0).expect("the one α");
        let parts = model.alpha_derivatives().expect("derivatives");
        // exp(−(x − a)²/(2a²)) = exp(−(x/a − 1)²/2), so d/da = (x/a − 1)·x/a²·exp(…).
        let a = 0.8;
        for (i, x) in data.x[0].iter().enumerate() {
            let u = x / a - 1.0;
            let want = u * x / (a * a) * (-0.5 * u * u).exp();
            let sum: f64 = parts.iter().map(|(.., d)| d[i]).sum();
            assert!((whole[(i, 0)] - want).abs() < 1e-14, "{x}");
            assert!((sum - want).abs() < 1e-14, "{x}");
        }
    }

    /// A step the node refuses leaves the matrix and the parameters of the step before.
    #[test]
    fn a_refused_step_changes_nothing() {
        let mut model = two_decays(&[0.0, 1.0]);
        let (before, phi) = (model.params(), model.phi().clone());
        let step = OVector::<f64, Dyn>::from_column_slice(&[0.9, -1.0]);
        let err = model.set_params(step).expect_err("a negative rate");
        assert!(err.to_string().contains("a rate is negative"), "{err}");
        assert_eq!(model.params(), before);
        assert_eq!(*model.phi(), phi);
    }
}
