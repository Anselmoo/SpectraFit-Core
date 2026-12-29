//! The result of a fit in the parameters of a graph with relations.
//!
//! The solvers fit the graph [`lower_relations`](spectrafit_graph::lower_relations) makes, in which a hidden variable stands for one
//! parameter of each relation. [`report`] turns their result into one of the graph the caller stated:
//! every parameter is there under its own name, with a column in the covariance, and no hidden variable is left.
//!
//! With `T` the derivatives of the parameters over the variables of the solver, taken from the ties
//! at the fitted values, the covariance is `T C Tᵀ`. The relations between parameters and variables are smooth, so this is
//! the covariance a fit in the parameters themselves gives where no relation is active.
//!
//! An active relation holds its variable, as a bound holds a parameter: the variable adds nothing to the
//! covariance, and the standard errors of the two parameters are conditional on the relation.
//!
//! Two entries of a result speak of the variables of the solver, since they describe its work and not
//! the parameters: `condition_number` and `gradient_norm_history`.

use std::collections::{BTreeMap, HashMap, HashSet};

use spectrafit_graph::{relation_value, CompiledGraph, KeptRelation, LoweredRelations};
use spectrafit_types::{
    BoundSide, CoreError, FitGraphSpec, FitResultSpec, MeasurementSpec, ParameterSpec,
    ParameterStderrReason, RelationKind, RelationResultSpec, RelationSpec, ResultWarningKind,
    ResultWarningSpec,
};

use crate::dispatch::point_major_x;
use crate::free_parameters::free_parameters;
use crate::lm_problem::compile_scoped;
use crate::postfit::{apply_postfit_guards, guard_r_squared};
use crate::shared::rename_text;
use crate::tied_stderr::quadratic_form;

/// A derivative over the variables of the solver: `(position, value)`, without the zeros.
type Row = Vec<(usize, f64)>;

/// The largest part of the errors of its parameters that may be left of the error of a quantity which an
/// active relation fixes. The derivatives cancel to rounding then.
const CANCELLED: f64 = 1e-10;

/// Whether an active relation in `result` fixes the quantity with the gradient `g` and the standard error
/// `stderr`, so that nothing but rounding is left of it.
pub(crate) fn is_fixed(g: &BTreeMap<String, f64>, stderr: f64, result: &FitResultSpec) -> bool {
    if result.relations.iter().all(|r| r.active.is_none()) {
        return false;
    }
    let error = |key: &String| result.parameters.get(key).and_then(|p| p.stderr);
    let parts = g.iter().map(|(key, d)| d.abs() * error(key).unwrap_or(0.0));
    stderr <= CANCELLED * parts.sum::<f64>()
}

/// What the solver fitted, in its own variables.
struct Solved<'a> {
    graph: &'a FitGraphSpec,
    compiled: CompiledGraph,
    variables: Vec<String>,
    /// The bound of the solver's graph each variable ended on.
    held: Vec<Option<BoundSide>>,
    stderr: Vec<Option<f64>>,
    covariance: Option<Vec<Vec<f64>>>,
    /// Every parameter and variable at the end.
    values: HashMap<String, f64>,
    /// The derivatives of the ties at the end, by target.
    ties: BTreeMap<String, BTreeMap<String, f64>>,
    /// Shares of a range without width: they change nothing, so nothing depends on them.
    idle: HashSet<String>,
}

impl Solved<'_> {
    fn position(&self, variable: &str) -> Option<usize> {
        self.variables.iter().position(|v| v == variable)
    }

    /// The derivatives of the parameter `key`: empty for one that does not vary, `None` when its tie has no
    /// value.
    fn row(&self, key: &str) -> Option<Row> {
        if let Some(own) = self.position(key) {
            return Some(vec![(own, 1.0)]);
        }
        if !self
            .compiled
            .tied_plan
            .order
            .iter()
            .any(|t| t.target == key)
        {
            return Some(Vec::new());
        }
        let sources = self.ties.get(key)?.iter();
        let sources = sources.filter(|(source, _)| !self.idle.contains(*source));
        sources
            .map(|(source, d)| Some((self.position(source)?, *d)))
            .collect()
    }

    /// Those of `row` that are not held.
    fn open(&self, row: &Row) -> Row {
        let open = row.iter().filter(|(v, _)| self.held[*v].is_none());
        open.copied().collect()
    }

    /// The standard error of what has the derivatives `row`: `None` when nothing in it varies, or one of
    /// its variables has none.
    fn error(&self, row: &Row) -> Option<f64> {
        let open = self.open(row);
        if open.iter().any(|&(v, _)| self.stderr[v].is_none()) {
            return None;
        }
        let error = match open[..] {
            [] => None,
            [(v, d)] => self.stderr[v].map(|e| d.abs() * e),
            _ => quadratic_form(&open, self.covariance.as_deref()?).map(f64::sqrt),
        };
        error.filter(|e| e.is_finite())
    }

    /// `T C Tᵀ` for the derivatives `rows`.
    fn propagated(&self, rows: &[Option<Row>]) -> Option<Vec<Vec<f64>>> {
        let c = self.covariance.as_ref()?;
        let entry = |a: &Option<Row>, b: &Option<Row>| {
            let (Some(a), Some(b)) = (a, b) else {
                return f64::NAN;
            };
            let pairs = a.iter().flat_map(|x| b.iter().map(move |y| (x, y)));
            pairs.map(|(&(i, x), &(j, y))| x * c[i][j] * y).sum()
        };
        let mut all = vec![vec![0.0; rows.len()]; rows.len()];
        for i in 0..rows.len() {
            for j in 0..=i {
                let value = entry(&rows[i], &rows[j]);
                (all[i][j], all[j][i]) = (value, value);
            }
        }
        Some(all)
    }
}

/// The parameter each hidden variable stands for, with the limits its two bounds are.
struct Replaced<'a> {
    parameter: &'a str,
    limits: [Option<BoundSide>; 2],
}

fn by_variable(lowered: &LoweredRelations) -> HashMap<&str, Replaced<'_>> {
    let kept = lowered.kept.iter().filter_map(|kept| match kept {
        KeptRelation::ByVariable {
            replaced,
            variable,
            lower,
            upper,
        } => Some((
            variable.as_str(),
            Replaced {
                parameter: replaced,
                limits: [*lower, *upper],
            },
        )),
        KeptRelation::ByBounds => None,
    });
    kept.collect()
}

/// `"node.param"` keys with what `graph` states about them.
fn stated_specs(graph: &FitGraphSpec) -> HashMap<String, &ParameterSpec> {
    let sets = graph.parameter_sets();
    sets.flat_map(|(id, own)| own.iter().map(move |(n, p)| (format!("{id}.{n}"), p)))
        .collect()
}

/// Rewrite `result`, the one of `lowered`, as the result of `graph`. `datasets` are the points the fit
/// used.
///
/// # Errors
/// Those of [`CompiledGraph::compile`].
pub(crate) fn report(
    graph: &FitGraphSpec,
    lowered: &LoweredRelations,
    datasets: &[MeasurementSpec],
    result: &mut FitResultSpec,
) -> Result<(), CoreError> {
    let stated = compile_scoped(graph, datasets)?;
    let specs = stated_specs(graph);
    let hidden = by_variable(lowered);
    let mut solved = solved(&lowered.graph, &hidden, result)?;
    let children: HashMap<&str, &str> = hidden.iter().map(|(v, r)| (r.parameter, *v)).collect();
    for key in children.keys() {
        // The last digit of the end of a range.
        if let (Some(value), Some(spec)) = (solved.values.get_mut(*key), specs.get(*key)) {
            *value = value.clamp(spec.min, spec.max);
        }
    }

    for (key, variable) in &children {
        // A variable on the end of its range that is a bound of the parameter, to the last digit.
        let side = solved.position(variable).and_then(|v| solved.held[v]);
        let on_bound = side.is_some_and(|side| limit_of(&hidden[*variable], side).is_none());
        if let (true, Some(value), Some(spec)) =
            (on_bound, solved.values.get_mut(*key), specs.get(*key))
        {
            *value = match nearest_bound(*value, spec) {
                BoundSide::Lower => spec.min,
                BoundSide::Upper => spec.max,
            };
        }
    }

    // Which bound, if any, and which relation holds each parameter.
    let order = &stated.free_keys;
    let all_rows: Vec<Option<Row>> = order.iter().map(|key| solved.row(key)).collect();
    let mut rows = all_rows.clone();
    let mut sides: Vec<Option<BoundSide>> = Vec::with_capacity(order.len());
    for (key, row) in order.iter().zip(&mut rows) {
        let spec = specs[key.as_str()];
        let value = solved.values[key.as_str()];
        let variable = children.get(key.as_str());
        let held = row.as_ref().is_some_and(|row| solved.open(row).is_empty());
        let at_end = variable.is_some_and(|v| {
            let side = solved.position(v).and_then(|v| solved.held[v]);
            side.is_some_and(|side| limit_of(&hidden[*v], side).is_none())
        });
        let side = match held || at_end || variable.is_some() {
            true => BoundSide::of(value, spec.min, spec.max),
            false => None,
        };
        let side = side.or_else(|| at_end.then(|| nearest_bound(value, spec)));
        if let Some(entry) = result.parameters.get_mut(key) {
            (entry.value, entry.min, entry.max) = (value, Some(spec.min), Some(spec.max));
            entry.at_bound = side;
            entry.stderr = match (side, &row) {
                (None, Some(row)) => solved.error(row),
                _ => None,
            };
            entry.stderr_reason = match (side, held) {
                (Some(_), _) => Some(ParameterStderrReason::AtBound),
                (None, true) => Some(ParameterStderrReason::RelationActive),
                (None, false) => None,
            };
        }
        *row = match side {
            Some(_) => Some(Vec::new()),
            None => row.as_ref().map(|row| solved.open(row)),
        };
        sides.push(side);
    }
    result.covariance = solved.propagated(&rows);
    result.params_history = history(&solved, order, &specs, &result.params_history);
    result.relations = relations(graph, lowered, &solved);
    result.covariance_param_order.clone_from(order);
    for hidden in lowered.graph.hidden_variables() {
        for name in hidden.parameters.keys() {
            result.parameters.remove(&format!("{}.{name}", hidden.id));
        }
    }
    let names: HashMap<&str, &str> = hidden.iter().map(|(v, r)| (*v, r.parameter)).collect();
    result.message = rename_text(&names, &result.message);
    let warnings = std::mem::take(&mut result.warnings);
    let on_bound = order.iter().zip(&sides).filter(|(_, side)| side.is_some());
    let on_bound: Vec<&str> = on_bound.map(|(key, _)| key.as_str()).collect();
    let (whole, others): (Vec<_>, Vec<_>) = warnings
        .into_iter()
        .partition(|w| w.kind == ResultWarningKind::DofClamped);
    let others = others
        .into_iter()
        .filter_map(|w| in_parameters(w, order, &all_rows, &solved, &names));
    result.warnings = whole
        .into_iter()
        .chain(ResultWarningSpec::parameters_at_bound(&on_bound))
        .chain(ResultWarningSpec::relations_active(&result.relations))
        .chain(others)
        .collect();
    crate::poorly_determined::attach(&stated, datasets, result);
    guard(graph, &stated, &children, datasets, result)
}

/// The limit of the relation that the bound `side` of its variable is.
fn limit_of(replaced: &Replaced<'_>, side: BoundSide) -> Option<BoundSide> {
    match side {
        BoundSide::Lower => replaced.limits[0],
        BoundSide::Upper => replaced.limits[1],
    }
}

fn nearest_bound(value: f64, spec: &ParameterSpec) -> BoundSide {
    if (value - spec.min).abs() <= (value - spec.max).abs() {
        BoundSide::Lower
    } else {
        BoundSide::Upper
    }
}

fn solved<'a>(
    graph: &'a FitGraphSpec,
    hidden: &HashMap<&str, Replaced<'_>>,
    result: &mut FitResultSpec,
) -> Result<Solved<'a>, CoreError> {
    let compiled = CompiledGraph::compile(graph)?;
    let variables = std::mem::take(&mut result.covariance_param_order);
    let entries = result.parameters.iter();
    let values: HashMap<String, f64> = entries.map(|(k, p)| (k.clone(), p.value)).collect();
    let ties = compiled.tied_plan.gradients(&values, &variables);
    let of = |key: &String| result.parameters.get(key);
    let idle = hidden.iter().filter(|(variable, r)| {
        let d = ties.get(r.parameter).map(|g| g.get(**variable));
        let d = d.map(|d| d.copied().unwrap_or(0.0).abs());
        let size = values.get(r.parameter).map_or(1.0, |v| v.abs().max(1.0));
        r.limits.contains(&None) && d.is_some_and(|d| d <= BoundSide::AT_BOUND_REL * size)
    });
    Ok(Solved {
        graph,
        held: variables.iter().map(|k| of(k)?.at_bound).collect(),
        stderr: variables.iter().map(|k| of(k)?.stderr).collect(),
        idle: idle.map(|(variable, _)| (*variable).to_owned()).collect(),
        covariance: result.covariance.take(),
        compiled,
        variables,
        values,
        ties,
    })
}

/// The steps of the solver in the parameters `order`, each in the units of its `scale`.
fn history(
    solved: &Solved<'_>,
    order: &[String],
    specs: &HashMap<String, &ParameterSpec>,
    steps: &[Vec<f64>],
) -> Vec<Vec<f64>> {
    let of_solver = stated_specs(solved.graph);
    let scale = |spec: Option<&&ParameterSpec>| spec.and_then(|s| s.scale).unwrap_or(1.0);
    let mut values = solved.values.clone();
    let mut in_parameters = |step: &Vec<f64>| {
        for (key, scaled) in solved.variables.iter().zip(step) {
            values.insert(key.clone(), scaled * scale(of_solver.get(key)));
        }
        solved.compiled.tied_plan.apply_reporting(&mut values);
        let value = |key: &String| match solved.position(key) {
            Some(own) => step.get(own).copied().unwrap_or(f64::NAN),
            None => {
                let spec = specs[key.as_str()];
                values[key].max(spec.min).min(spec.max) / scale(Some(&spec))
            }
        };
        order.iter().map(value).collect()
    };
    steps.iter().map(&mut in_parameters).collect()
}

/// The limit `value` lies on, to rounding.
fn limit_at(r: &RelationSpec, value: f64, parameter: f64, reference: f64) -> Option<BoundSide> {
    let rounding = match r.kind {
        RelationKind::Gap => 8.0 * f64::EPSILON * parameter.abs().max(reference.abs()),
        RelationKind::Ratio => 0.0,
    };
    let on = |limit: f64| {
        let near = BoundSide::AT_BOUND_REL * limit.abs().max(1.0) + rounding;
        limit.is_finite() && (value - limit).abs() <= near
    };
    if on(r.min) {
        Some(BoundSide::Lower)
    } else {
        on(r.max).then_some(BoundSide::Upper)
    }
}

/// The relations of `graph` at the end of the fit.
fn relations(
    graph: &FitGraphSpec,
    lowered: &LoweredRelations,
    solved: &Solved<'_>,
) -> Vec<RelationResultSpec> {
    let hidden = by_variable(lowered);
    let one = |(r, kept): (&RelationSpec, &KeptRelation)| {
        let at = |key: &String| solved.values.get(key).copied().unwrap_or(f64::NAN);
        let (p, q) = (at(&r.parameter), at(&r.reference));
        let value = relation_value(r.kind, p, q);
        let on_bound = |key: &String| {
            let own = solved.position(key);
            own.is_some_and(|v| solved.held[v].is_some())
        };
        let active = match kept {
            KeptRelation::ByVariable { variable, .. } if !solved.idle.contains(variable) => {
                let side = solved.position(variable).and_then(|v| solved.held[v]);
                side.and_then(|side| limit_of(&hidden[variable.as_str()], side))
            }
            KeptRelation::ByVariable { .. } => limit_at(r, value, p, q),
            KeptRelation::ByBounds => (on_bound(&r.parameter) || on_bound(&r.reference))
                .then(|| limit_at(r, value, p, q))
                .flatten(),
        };
        let (dp, dq) = match r.kind {
            RelationKind::Gap => (1.0, -1.0),
            RelationKind::Ratio => (1.0 / q, -p / (q * q)),
        };
        let row = || {
            let mut sum: BTreeMap<usize, f64> = BTreeMap::new();
            for (key, d) in [(&r.parameter, dp), (&r.reference, dq)] {
                for (v, own) in solved.row(key)? {
                    *sum.entry(v).or_default() += d * own;
                }
            }
            Some(sum.into_iter().filter(|(_, d)| *d != 0.0).collect::<Row>())
        };
        let stderr = active.is_none().then(row).flatten();
        RelationResultSpec {
            kind: r.kind,
            parameter: r.parameter.clone(),
            reference: r.reference.clone(),
            min: Some(r.min),
            max: Some(r.max),
            value: Some(value).filter(|v| v.is_finite()),
            stderr: stderr.and_then(|row| solved.error(&row)),
            active,
        }
    };
    graph.relations.iter().zip(&lowered.kept).map(one).collect()
}

/// A warning about variables of the solver as one about the parameters `order`; `None` for one that
/// is found again, or that is about nothing.
fn in_parameters(
    mut warning: ResultWarningSpec,
    order: &[String],
    rows: &[Option<Row>],
    solved: &Solved<'_>,
    names: &HashMap<&str, &str>,
) -> Option<ResultWarningSpec> {
    match warning.kind {
        ResultWarningKind::ParameterAtBound | ResultWarningKind::ParameterPoorlyDetermined => None,
        ResultWarningKind::ParameterUnidentified => {
            // A parameter is as open as any variable it follows from.
            let named = |v: usize| warning.parameters.contains(&solved.variables[v]);
            let open = |row: &Option<Row>| match row {
                Some(row) => row.iter().any(|&(v, _)| named(v)),
                None => true,
            };
            let keys = order.iter().zip(rows).filter(|(_, row)| open(row));
            let keys: Vec<&str> = keys.map(|(key, _)| key.as_str()).collect();
            ResultWarningSpec::parameters_unidentified(&keys)
        }
        _ => {
            warning.message = rename_text(names, &warning.message);
            crate::shared::rename_keys(names, &mut warning.parameters);
            let mut seen = HashSet::new();
            warning.parameters.retain(|key| seen.insert(key.clone()));
            Some(warning)
        }
    }
}

/// Take a success back where a parameter that a relation replaced ran away or collapsed: the solver looked
/// at its variables only.
fn guard(
    graph: &FitGraphSpec,
    stated: &CompiledGraph,
    children: &HashMap<&str, &str>,
    datasets: &[MeasurementSpec],
    result: &mut FitResultSpec,
) -> Result<(), CoreError> {
    if !result.success {
        return Ok(());
    }
    let mut free = free_parameters(stated, graph)?;
    free.retain(|p| children.contains_key(p.key));
    let x: Vec<f64> = datasets.iter().flat_map(point_major_x).collect();
    let y: Vec<f64> = datasets.iter().flat_map(|ds| ds.y.clone()).collect();
    let entries = result.parameters.iter();
    let values = entries.map(|(k, p)| (k.clone(), p.value)).collect();
    let message = std::mem::take(&mut result.message);
    let r2 = guard_r_squared(result.rss, result.r_squared, &y);
    (result.success, result.message) =
        apply_postfit_guards(&free, &values, &x, &y, r2, true, message);
    Ok(())
}
