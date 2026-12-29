//! Exact derivatives of tied parameters by reverse accumulation.
//!
//! An expression is flattened once into a [`Tape`]: its operations in the
//! order [`Expr::eval`] carries them out, with every operand given by its
//! position. A derivative then takes one walk forwards for the values and one
//! walk back, which hands each operation the derivative of the result with
//! respect to it. Both visit an operation once, so the cost is linear in the
//! length of the expression however many parameters it refers to, and neither
//! recurses, so a long chain needs no stack.
//!
//! [`TieGradients`] holds the tapes of all ties of a graph together with
//! everything about them that does not depend on the parameter values: which
//! reference is free, tied or fixed, and the column of each free one.
//!
//! # Rounding and range
//!
//! The factors along `a * b * c` are multiplied from the last to the first,
//! not in the order of the value, so a derivative can differ from the one of
//! the forward rules by rounding. The factors of sums are all ±1 and their
//! contributions are added from left to right, so the derivative of a linear
//! tie without parentheses has the bits of the forward rules. With them it has
//! not: in `x + (1e16 * x - 1e16 * x)` the forward rules cancel the inner pair
//! first and give 1, while the sum from left to right loses the 1. The error
//! stays at the rounding of the largest contribution. A product of only some of the factors can
//! leave the range of `f64` although the derivative is an ordinary number
//! (`x * 1e-200 * 1e200 * 1e200`), so the walk back carries its products as
//! [`Scaled`] numbers with an exponent of their own.

use std::collections::{BTreeMap, HashMap, HashSet};

use spectrafit_types::CoreError;

use crate::error::GraphError;
use crate::expr::{finite_tie_value, BinOp, Expr, Function, TieFailure, TiedPlan};

/// `2^512`, the step of [`Scaled::exponent`].
const STEP: f64 = f64::from_bits((1023 + 512) << 52);

/// `2^256`: a [`Scaled`] mantissa stays between its reciprocal and itself.
const LIMIT: f64 = f64::from_bits((1023 + 256) << 52);

/// The number `mantissa · 2^(512 · exponent)`.
///
/// A finite non-zero mantissa lies in `[2^-256, 2^256]`, so a product or a
/// quotient of two of them neither overflows nor underflows. The scaling is by
/// powers of two and hence exact: where `f64` does not leave its normal range,
/// every operation gives the same bits as `f64`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Scaled {
    mantissa: f64,
    exponent: i32,
}

impl Scaled {
    const ZERO: Scaled = Scaled {
        mantissa: 0.0,
        exponent: 0,
    };
    const ONE: Scaled = Scaled {
        mantissa: 1.0,
        exponent: 0,
    };

    /// Bring the mantissa back into its range.
    fn new(mut mantissa: f64, mut exponent: i32) -> Self {
        if mantissa != 0.0 && mantissa.is_finite() {
            while mantissa.abs() > LIMIT {
                mantissa /= STEP;
                exponent += 1;
            }
            while mantissa.abs() < 1.0 / LIMIT {
                mantissa *= STEP;
                exponent -= 1;
            }
        }
        Scaled { mantissa, exponent }
    }

    fn times(self, other: Scaled) -> Self {
        Scaled::new(
            self.mantissa * other.mantissa,
            self.exponent + other.exponent,
        )
    }

    fn over(self, other: Scaled) -> Self {
        Scaled::new(
            self.mantissa / other.mantissa,
            self.exponent - other.exponent,
        )
    }

    fn negated(self) -> Self {
        Scaled {
            mantissa: -self.mantissa,
            ..self
        }
    }

    /// The sum. Where the exponents are two or more apart, the smaller number
    /// is below the last bit of the larger one.
    fn plus(self, other: Scaled) -> Self {
        if !(self.mantissa.is_finite() && other.mantissa.is_finite()) {
            return Scaled::new(self.mantissa + other.mantissa, 0);
        }
        if self.mantissa == 0.0 {
            return other;
        }
        if other.mantissa == 0.0 {
            return self;
        }
        let (large, small) = if self.exponent >= other.exponent {
            (self, other)
        } else {
            (other, self)
        };
        let shifted = match large.exponent - small.exponent {
            0 => small.mantissa,
            1 => small.mantissa / STEP,
            _ => 0.0,
        };
        Scaled::new(large.mantissa + shifted, large.exponent)
    }

    /// The nearest `f64`: infinite or zero where the number is out of range.
    /// Only the last of the scalings can round, and only to a subnormal number,
    /// which is then rounded twice: once as a mantissa and once here.
    fn value(self) -> f64 {
        let mut v = self.mantissa;
        for _ in 0..self.exponent.clamp(-4, 4).unsigned_abs() {
            v = if self.exponent > 0 {
                v * STEP
            } else {
                v / STEP
            };
        }
        v
    }
}

impl From<f64> for Scaled {
    fn from(v: f64) -> Self {
        Scaled::new(v, 0)
    }
}

/// The distinct `"node.param"` keys some tapes refer to. A tape names a key by
/// its position here, so a key is looked up once per evaluation.
#[derive(Debug, Clone, Default)]
struct Keys {
    names: Vec<String>,
    index: HashMap<String, usize>,
}

impl Keys {
    fn intern(&mut self, key: String) -> usize {
        if let Some(&slot) = self.index.get(&key) {
            return slot;
        }
        let slot = self.names.len();
        self.names.push(key.clone());
        self.index.insert(key, slot);
        slot
    }

    /// The value of every key, `None` for one that `values` does not hold.
    fn resolve(&self, values: &HashMap<String, f64>, out: &mut Vec<Option<f64>>) {
        out.clear();
        out.extend(self.names.iter().map(|k| values.get(k).copied()));
    }
}

/// One operation of a [`Tape`]; an operand is the position of an earlier one.
#[derive(Debug, Clone, Copy)]
enum Step {
    Num(f64),
    /// A reference, by the position of its key in [`Keys`].
    Key(usize),
    Neg(usize),
    Apply {
        function: Function,
        operand: usize,
    },
    Binary {
        op: BinOp,
        lhs: usize,
        rhs: usize,
    },
}

/// The working memory of a walk, kept from one tape to the next.
#[derive(Debug, Clone, Default)]
struct Scratch {
    values: Vec<f64>,
    adjoints: Vec<Scaled>,
    totals: Vec<Scaled>,
}

/// An expression as a list of operations, operands first, the result last.
/// Every operation but the last is the operand of exactly one later one.
#[derive(Debug, Clone, Default)]
struct Tape {
    steps: Vec<Step>,
    /// Whether a wanted reference occurs in the operand ending at each step.
    /// The walk back leaves out the others.
    active: Vec<bool>,
    /// The wanted references from left to right: the step of each and the
    /// position its derivative is added to.
    leaves: Vec<(usize, usize)>,
}

impl Tape {
    /// The operations of `expr`; no reference is wanted yet.
    fn new(expr: &Expr, keys: &mut Keys) -> Self {
        let mut tape = Tape::default();
        tape.push(expr, keys);
        tape
    }

    /// Append `expr` and return the position of its result. A chain of
    /// operators is a loop; only nesting recurses, which the parser limits.
    fn push(&mut self, expr: &Expr, keys: &mut Keys) -> usize {
        let step = match expr {
            Expr::Num(n) => Step::Num(*n),
            Expr::Ref { node, param } => Step::Key(keys.intern(format!("{node}.{param}"))),
            Expr::Neg(inner) => Step::Neg(self.push(inner, keys)),
            Expr::Apply { function, operand } => Step::Apply {
                function: *function,
                operand: self.push(operand, keys),
            },
            Expr::Binary { .. } => {
                let (first, chain) = expr.chain();
                let mut lhs = self.push(first, keys);
                for (op, operand) in chain {
                    let rhs = self.push(operand, keys);
                    lhs = self.append(Step::Binary { op, lhs, rhs });
                }
                return lhs;
            }
        };
        self.append(step)
    }

    fn append(&mut self, step: Step) -> usize {
        self.steps.push(step);
        self.steps.len() - 1
    }

    /// The distinct keys of the references, in the order they first occur.
    fn slots(&self) -> Vec<usize> {
        let mut seen = HashSet::new();
        self.steps
            .iter()
            .filter_map(|step| match step {
                Step::Key(slot) if seen.insert(*slot) => Some(*slot),
                _ => None,
            })
            .collect()
    }

    /// Ask for the derivative with respect to every key that `group` maps to a
    /// position of the result of [`Tape::partials`].
    fn want(&mut self, group: &HashMap<usize, usize>) {
        self.leaves.clear();
        self.active.clear();
        for (i, step) in self.steps.iter().enumerate() {
            let active = match *step {
                Step::Num(_) => false,
                Step::Key(slot) => match group.get(&slot) {
                    Some(&g) => {
                        self.leaves.push((i, g));
                        true
                    }
                    None => false,
                },
                Step::Neg(a) | Step::Apply { operand: a, .. } => self.active[a],
                Step::Binary { lhs, rhs, .. } => self.active[lhs] || self.active[rhs],
            };
            self.active.push(active);
        }
    }

    /// The value, by the operations of [`Expr::eval`] in their order; the value
    /// of every step stays in `out`.
    ///
    /// # Errors
    /// As [`Expr::eval`].
    fn evaluate(
        &self,
        keys: &Keys,
        resolved: &[Option<f64>],
        out: &mut Vec<f64>,
    ) -> Result<f64, GraphError> {
        out.clear();
        let mut last = f64::NAN;
        for step in &self.steps {
            count_visit();
            last = match *step {
                Step::Num(n) => n,
                Step::Key(slot) => resolved[slot]
                    .ok_or_else(|| GraphError::MissingParamKey(keys.names[slot].clone()))?,
                Step::Neg(a) => -out[a],
                Step::Apply { function, operand } => function.value(out[operand])?,
                Step::Binary { op, lhs, rhs } => {
                    let (l, r) = (out[lhs], out[rhs]);
                    match op {
                        BinOp::Add => l + r,
                        BinOp::Sub => l - r,
                        BinOp::Mul => l * r,
                        BinOp::Div if r == 0.0 => return Err(GraphError::DivisionByZero),
                        BinOp::Div => l / r,
                    }
                }
            };
            out.push(last);
        }
        Ok(last)
    }

    /// The value, and in `sums` the derivative with respect to each wanted key,
    /// every occurrence of the key included.
    ///
    /// The quotient rule is `-(l / r) / r`, since `r * r` can leave the range
    /// of `f64`.
    ///
    /// # Errors
    /// As [`Tape::evaluate`].
    fn partials(
        &self,
        keys: &Keys,
        resolved: &[Option<f64>],
        scratch: &mut Scratch,
        sums: &mut [f64],
    ) -> Result<f64, GraphError> {
        let Scratch {
            values,
            adjoints,
            totals,
        } = scratch;
        let value = self.evaluate(keys, resolved, values)?;
        adjoints.clear();
        adjoints.resize(self.steps.len(), Scaled::ONE);
        for (i, step) in self.steps.iter().enumerate().rev() {
            if !self.active[i] {
                continue;
            }
            count_visit();
            let outer = adjoints[i];
            match *step {
                Step::Num(_) | Step::Key(_) => {}
                Step::Neg(a) => adjoints[a] = outer.negated(),
                Step::Apply { function, operand } => {
                    let slope = slope(function, values[operand], values[i]);
                    adjoints[operand] = outer.times(slope);
                }
                Step::Binary { op, lhs, rhs } => {
                    let (l, r) = (values[lhs], values[rhs]);
                    if self.active[lhs] {
                        adjoints[lhs] = match op {
                            BinOp::Add | BinOp::Sub => outer,
                            BinOp::Mul => outer.times(r.into()),
                            BinOp::Div => outer.times(Scaled::ONE.over(r.into())),
                        };
                    }
                    if self.active[rhs] {
                        adjoints[rhs] = match op {
                            BinOp::Add => outer,
                            BinOp::Sub => outer.negated(),
                            BinOp::Mul => outer.times(l.into()),
                            BinOp::Div => outer.times(Scaled::from(-values[i]).over(r.into())),
                        };
                    }
                }
            }
        }
        self.sum_leaves(adjoints, totals, sums);
        Ok(value)
    }

    /// Whether the derivatives are the same numbers whatever the wanted references
    /// hold: no product of two operands that depend on them, no divisor and no
    /// operand of a function that does.
    /// Every factor of the walk back is then a constant.
    fn is_affine(&self) -> bool {
        self.steps.iter().all(|step| match *step {
            Step::Binary { op, lhs, rhs } => match op {
                BinOp::Add | BinOp::Sub => true,
                BinOp::Mul => !(self.active[lhs] && self.active[rhs]),
                BinOp::Div => !self.active[rhs],
            },
            Step::Apply { operand, .. } => !self.active[operand],
            Step::Num(_) | Step::Key(_) | Step::Neg(_) => true,
        })
    }

    /// Add up the occurrences of each wanted key from left to right. The sums
    /// are scaled too: two occurrences whose derivatives are each out of range
    /// can cancel.
    fn sum_leaves(&self, adjoints: &[Scaled], totals: &mut Vec<Scaled>, sums: &mut [f64]) {
        totals.clear();
        totals.resize(sums.len(), Scaled::ZERO);
        for &(step, group) in &self.leaves {
            totals[group] = totals[group].plus(adjoints[step]);
        }
        for (sum, total) in sums.iter_mut().zip(totals.iter()) {
            *sum = total.value();
        }
    }
}

/// The derivative of `function` at `x`, where its value is `y`. Infinite for the square
/// root at 0 and for zero to a power between 0 and 1.
fn slope(function: Function, x: f64, y: f64) -> Scaled {
    match function {
        Function::Sqrt => Scaled::from(0.5).over(y.into()),
        Function::Power(0.0) => Scaled::ZERO,
        Function::Power(p) => {
            let power = x.powf(p - 1.0);
            // Beside the range of `f64` the quotient `y / x` still holds it.
            let in_range = power.is_normal() || x == 0.0;
            let power = if in_range {
                Scaled::from(power)
            } else {
                Scaled::from(y).over(x.into())
            };
            power.times(p.into())
        }
    }
}

/// The value of `expr` and its partial derivative with respect to every key it
/// refers to, behind [`Expr::eval_with_partials`].
///
/// # Errors
/// As [`Expr::eval`].
pub(crate) fn value_and_partials(
    expr: &Expr,
    values: &HashMap<String, f64>,
) -> Result<(f64, BTreeMap<String, f64>), CoreError> {
    let mut keys = Keys::default();
    let mut tape = Tape::new(expr, &mut keys);
    tape.want(&(0..keys.names.len()).map(|slot| (slot, slot)).collect());
    let mut sums = vec![0.0; keys.names.len()];
    let mut resolved = Vec::new();
    keys.resolve(values, &mut resolved);
    let value = tape.partials(&keys, &resolved, &mut Scratch::default(), &mut sums)?;
    Ok((value, keys.names.into_iter().zip(sums).collect()))
}

/// What a reference of a tie leads to, where that is a free parameter.
#[derive(Debug, Clone, Copy)]
enum Source {
    /// The free parameter of this column.
    Free(usize),
    /// The tie at this position of the plan, itself dependent on a free one.
    Tied(usize),
}

/// One tie, prepared: its tape and where the derivatives of the tape go.
#[derive(Debug, Clone)]
struct PreparedTie {
    tape: Tape,
    /// What each position of the derivatives belongs to, in the order of the
    /// keys' names.
    sources: Vec<Source>,
    /// Every tie this one refers to, also one without a free parameter: where
    /// one of them has no value, this one has no derivative.
    requires: Vec<usize>,
    /// The position of the target among the keys, if some tie refers to it.
    slot: Option<usize>,
}

/// The exact gradient of one tie: `(column, ∂target/∂free)` in ascending
/// column, the non-zero entries only. `None` where the tie, or a tie it refers
/// to, cannot be evaluated or has no finite value.
pub type TieGradient = Option<Vec<(usize, f64)>>;

/// The derivatives of all ties of a plan over a list of free parameters,
/// prepared so that an evaluation repeats nothing that depends on the graph
/// alone.
///
/// References that lead to no free parameter are evaluated but not
/// differentiated. An evaluation costs one visit per operation of each tie for
/// the value, at most one more for the derivatives, and one multiplication per
/// entry of the gradient of each tie referred to.
#[derive(Debug, Clone, Default)]
pub struct TieGradients {
    keys: Keys,
    ties: Vec<PreparedTie>,
    /// What each key of `keys` is, `None` for a fixed parameter.
    kinds: Vec<Option<Source>>,
    n_free: usize,
    domain_sources: Vec<usize>,
    /// Whether no gradient depends on the free values ([`Tape::is_affine`]).
    affine: bool,
}

/// The working memory of [`TieGradients`] for one graph and one set of fixed values:
/// the values and gradients of its ties at the last point. After the first evaluation
/// the next ones allocate nothing, unless a tie fails.
///
/// The fixed values are read once, so a workspace belongs to one fit.
#[derive(Debug, Clone, Default)]
pub struct TieWorkspace {
    /// The value of every key; empty before the first evaluation.
    resolved: Vec<Option<f64>>,
    scratch: Scratch,
    values: Vec<f64>,
    partials: Vec<f64>,
    row: SparseRow,
    gradients: Vec<Vec<(usize, f64)>>,
    /// Whether each tie has a gradient.
    known: Vec<bool>,
    builds: usize,
}

impl TieWorkspace {
    /// The value of every tie in the order of the plan, NaN for one that failed.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// The gradient of the tie at position `tie` of the plan, as [`TieGradient`].
    #[must_use]
    pub fn gradient(&self, tie: usize) -> Option<&[(usize, f64)]> {
        self.known[tie].then(|| self.gradients[tie].as_slice())
    }

    /// How often the gradients were calculated: once for a graph whose ties are all
    /// affine, else once per point.
    #[must_use]
    pub fn gradient_builds(&self) -> usize {
        self.builds
    }
}

impl TieGradients {
    /// Prepare the ties of `plan` for derivatives over the keys `free`.
    #[must_use]
    pub fn new(plan: &TiedPlan, free: &[String]) -> Self {
        if plan.is_empty() {
            return TieGradients::default();
        }
        let columns: HashMap<&str, usize> = positions(free.iter().map(String::as_str));
        let targets = positions(plan.order.iter().map(|tie| tie.target.as_str()));
        let mut keys = Keys::default();
        let mut ties: Vec<PreparedTie> = Vec::with_capacity(plan.len());
        for tied in &plan.order {
            let mut tape = Tape::new(&tied.expr, &mut keys);
            let mut slots = tape.slots();
            slots.sort_unstable_by(|&a, &b| keys.names[a].cmp(&keys.names[b]));
            let (mut sources, mut requires) = (Vec::new(), Vec::new());
            let mut group = HashMap::new();
            for slot in slots {
                let name = keys.names[slot].as_str();
                let source = if let Some(&column) = columns.get(name) {
                    Source::Free(column)
                } else if let Some(&tie) = targets.get(name) {
                    requires.push(tie);
                    if ties.get(tie).is_none_or(|t| t.sources.is_empty()) {
                        continue;
                    }
                    Source::Tied(tie)
                } else {
                    continue;
                };
                group.insert(slot, sources.len());
                sources.push(source);
            }
            tape.want(&group);
            ties.push(PreparedTie {
                tape,
                sources,
                requires,
                slot: None,
            });
        }
        for (tie, tied) in ties.iter_mut().zip(&plan.order) {
            tie.slot = keys.index.get(&tied.target).copied();
        }
        let kind = |name: &String| match columns.get(name.as_str()) {
            Some(&column) => Some(Source::Free(column)),
            None => targets.get(name.as_str()).map(|&tie| Source::Tied(tie)),
        };
        TieGradients {
            kinds: keys.names.iter().map(kind).collect(),
            affine: ties.iter().all(|tie| tie.tape.is_affine()),
            keys,
            ties,
            n_free: free.len(),
            domain_sources: plan.domain_sources(free),
        }
    }

    /// [`TiedPlan::domain_sources`] over the free parameters.
    #[must_use]
    pub fn domain_sources(&self) -> &[usize] {
        &self.domain_sources
    }

    /// Whether every tie is affine in the free parameters. True without ties.
    #[must_use]
    pub fn is_affine(&self) -> bool {
        self.ties.is_empty() || self.affine
    }

    /// Whether the tie at position `tie` of the plan depends on a free parameter, directly or
    /// through other ties. One that does not keeps its value during a fit.
    #[must_use]
    pub fn moves(&self, tie: usize) -> bool {
        self.ties.get(tie).is_some_and(|t| !t.sources.is_empty())
    }

    /// The gradient of every tie, in the order of the plan, at `values` (a flat
    /// `"node.param"` map that holds the tied values too). A reference to
    /// another tie is chained through that one's gradient. An entry can be
    /// non-finite when the derivative overflows.
    #[must_use]
    pub fn evaluate(&self, values: &HashMap<String, f64>) -> Vec<TieGradient> {
        let mut work = TieWorkspace::default();
        self.keys.resolve(values, &mut work.resolved);
        self.differentiate(&mut work);
        let known = work.known.iter();
        known
            .zip(work.gradients)
            .map(|(&known, gradient)| known.then_some(gradient))
            .collect()
    }

    /// Evaluate the ties of `plan`, the one these gradients were prepared from, at the
    /// free values `free` (by column) and the values `fixed` of the other parameters.
    /// The values are left in `work` ([`TieWorkspace::values`]).
    ///
    /// The values, the NaN of a tie that fails and the failure returned are those of
    /// [`TiedPlan::apply_reporting`], bit for bit, without a map per point.
    pub fn apply(
        &self,
        plan: &TiedPlan,
        free: impl Fn(usize) -> f64,
        fixed: &HashMap<String, f64>,
        work: &mut TieWorkspace,
    ) -> Option<TieFailure> {
        self.install(free, |_| f64::NAN, fixed, work);
        let mut first = None;
        work.values.clear();
        for (tie, tied) in self.ties.iter().zip(&plan.order) {
            let evaluated = tie
                .tape
                .evaluate(&self.keys, &work.resolved, &mut work.scratch.values)
                .map_err(CoreError::from);
            let value = finite_tie_value(&tied.target, evaluated).unwrap_or_else(|failure| {
                first.get_or_insert(failure);
                f64::NAN
            });
            if let Some(slot) = tie.slot {
                work.resolved[slot] = Some(value);
            }
            work.values.push(value);
        }
        first
    }

    /// Calculate the gradients at the free values `free` (by column), the tied values
    /// `tied` (by position in the plan) and the values `fixed` of the other parameters.
    /// They are left in `work` ([`TieWorkspace::gradient`]). Those of a graph whose ties
    /// are all affine are the same wherever the ties have values and calculated once.
    pub fn differentiate_at(
        &self,
        free: impl Fn(usize) -> f64,
        tied: impl Fn(usize) -> f64,
        fixed: &HashMap<String, f64>,
        work: &mut TieWorkspace,
    ) {
        let ready = self.affine && work.builds > 0 && work.known.iter().all(|&known| known);
        if ready && (0..self.ties.len()).all(|tie| tied(tie).is_finite()) {
            return;
        }
        self.install(free, tied, fixed, work);
        self.differentiate(work);
    }

    /// Put the values of the keys into `work`; those of the fixed ones stay there.
    fn install(
        &self,
        free: impl Fn(usize) -> f64,
        tied: impl Fn(usize) -> f64,
        fixed: &HashMap<String, f64>,
        work: &mut TieWorkspace,
    ) {
        if work.resolved.is_empty() {
            self.keys.resolve(fixed, &mut work.resolved);
        }
        for (value, kind) in work.resolved.iter_mut().zip(&self.kinds) {
            match *kind {
                Some(Source::Free(column)) => *value = Some(free(column)),
                Some(Source::Tied(tie)) => *value = Some(tied(tie)),
                None => {}
            }
        }
    }

    /// Calculate the gradients at the key values in `work`.
    fn differentiate(&self, work: &mut TieWorkspace) {
        work.builds += 1;
        work.row.resize(self.n_free);
        work.gradients.resize_with(self.ties.len(), Vec::new);
        work.known.clear();
        for (t, tie) in self.ties.iter().enumerate() {
            work.partials.resize(tie.sources.len(), 0.0);
            let evaluated = tie
                .tape
                .partials(
                    &self.keys,
                    &work.resolved,
                    &mut work.scratch,
                    &mut work.partials,
                )
                .is_ok_and(f64::is_finite);
            let known = |&t: &usize| work.known.get(t).is_some_and(|&known| known);
            let known = evaluated && tie.requires.iter().all(known);
            work.known.push(known);
            if !known {
                continue;
            }
            for (source, &d) in tie.sources.iter().zip(&work.partials) {
                match *source {
                    Source::Free(column) => work.row.add(column, d),
                    Source::Tied(t) => {
                        for &(column, x) in &work.gradients[t] {
                            work.row.add(column, d * x);
                        }
                    }
                }
            }
            work.row.take_into(&mut work.gradients[t]);
        }
    }
}

/// The position of each name, the first one where a name repeats.
fn positions<'a>(names: impl Iterator<Item = &'a str>) -> HashMap<&'a str, usize> {
    let mut index = HashMap::new();
    for (i, name) in names.enumerate() {
        index.entry(name).or_insert(i);
    }
    index
}

/// A row over the free parameters of which few are set: adding to a column and
/// taking the set ones out do not depend on the length of the row.
#[derive(Debug, Clone, Default)]
struct SparseRow {
    values: Vec<f64>,
    is_set: Vec<bool>,
    set: Vec<usize>,
}

impl SparseRow {
    fn resize(&mut self, len: usize) {
        self.values.resize(len, 0.0);
        self.is_set.resize(len, false);
    }

    fn add(&mut self, column: usize, x: f64) {
        if !self.is_set[column] {
            self.is_set[column] = true;
            self.set.push(column);
        }
        self.values[column] += x;
    }

    /// Move the non-zero entries to `out` in ascending column; the row is empty afterwards.
    fn take_into(&mut self, out: &mut Vec<(usize, f64)>) {
        self.set.sort_unstable();
        out.clear();
        for column in self.set.drain(..) {
            self.is_set[column] = false;
            let x = std::mem::take(&mut self.values[column]);
            if x != 0.0 {
                out.push((column, x));
            }
        }
    }
}

#[cfg(test)]
thread_local! {
    /// The operations the walks of this thread have visited.
    static VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Count one visit of an operation, in the unit tests only.
#[inline(always)]
fn count_visit() {
    #[cfg(test)]
    VISITS.with(|v| v.set(v.get() + 1));
}

#[cfg(test)]
#[path = "tie_gradient_tests.rs"]
mod tests;
