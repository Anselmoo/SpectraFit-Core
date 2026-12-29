use spectrafit_types::CoreError;

use crate::kinetic_ode::KineticOde;
use crate::numdiff::size_or;
use crate::{Break, DerivativeRule, Model, Partials, Tangent};

/// A block of data points.
#[derive(Debug, Clone, Copy)]
pub struct Points<'a> {
    coords: &'a [f64],
    n_dims: usize,
    formula: Formula,
}

/// Which formula of a kernel evaluates the points. Both state the same curve and may differ
/// in the last bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Formula {
    /// Point by point: [`Model::eval`] and [`Model::jacobian_into`].
    Point,
    /// All at once: [`Model::eval_slice_into`] and [`Model::jac_slice_into`].
    Slice,
}

impl<'a> Points<'a> {
    /// The points of `coords`, point-major with `n_dims` coordinates each, to be evaluated one
    /// by one.
    #[must_use]
    pub fn new(coords: &'a [f64], n_dims: usize) -> Self {
        debug_assert!(n_dims > 0 && coords.len().is_multiple_of(n_dims));
        Self {
            coords,
            n_dims,
            formula: Formula::Point,
        }
    }

    /// Points with one coordinate, to be evaluated by the slice formula of the kernel.
    #[must_use]
    pub fn slice(coords: &'a [f64]) -> Self {
        Self {
            coords,
            n_dims: 1,
            formula: Formula::Slice,
        }
    }

    /// The slice formula where it was asked for or where `model` has the same bits by it.
    fn formula_for(&self, model: &dyn Model) -> Formula {
        match self.formula {
            Formula::Point if self.n_dims == 1 && model.slice_is_pointwise() => Formula::Slice,
            Formula::Point => Formula::Point,
            Formula::Slice => Formula::Slice,
        }
    }

    /// The number of points.
    #[must_use]
    pub fn len(&self) -> usize {
        self.coords.len() / self.n_dims
    }

    /// Whether there is no point.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.coords.is_empty()
    }
}

/// What a primitive takes: known without evaluating it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Signature {
    /// Number of parameters.
    pub n_params: usize,
    /// Number of coordinates of a point.
    pub n_dims: usize,
}

/// What a node of a compiled graph evaluates.
///
/// The set is closed: [`abstract_eval`](Primitive::abstract_eval), [`eval`](Primitive::eval) and
/// [`jvp`](Primitive::jvp) match every variant by name and have no catch-all arm, so a new
/// kind of node does not compile before all three know it.
pub enum Primitive {
    /// A kernel: the value at a point depends on this point alone.
    Kernel(Box<dyn Model>),
    /// The solution of differential equations: one solve gives the values at all points, so a caller
    /// hands over all of them at once ([`needs_every_point`](Primitive::needs_every_point)).
    Curve(KineticOde),
    /// An operator on the curves of other nodes. Its value at a point depends on them at other points,
    /// so the evaluation of the whole graph works it out and this enum holds its shape alone.
    Operator(Signature),
    /// A variable that only ties read. It is 0 at every point.
    Hidden(Signature),
}

/// The refusal of a value that only the whole graph has.
fn no_point_value() -> CoreError {
    CoreError::Eval("an operator has no value without the curves it acts on".into())
}

impl Primitive {
    /// The number of parameters and coordinates, without evaluating anything.
    #[must_use]
    pub fn abstract_eval(&self) -> Signature {
        match self {
            Self::Kernel(model) => Signature {
                n_params: model.param_names().len(),
                n_dims: model.n_dims(),
            },
            Self::Curve(ode) => Signature {
                n_params: ode.param_names().len(),
                n_dims: 1,
            },
            Self::Operator(signature) | Self::Hidden(signature) => *signature,
        }
    }

    /// Whether every call of [`eval`](Primitive::eval) and [`jvp`](Primitive::jvp) costs a solve, however few points
    /// it asks for. The points of such a node are not to be shared out into blocks.
    #[must_use]
    pub fn needs_every_point(&self) -> bool {
        match self {
            Self::Kernel(_) | Self::Operator(_) | Self::Hidden(_) => false,
            Self::Curve(_) => true,
        }
    }

    /// Where the derivatives come from, see [`Model::derivative_rule`].
    #[must_use]
    pub fn derivative_rule(&self) -> DerivativeRule {
        match self {
            Self::Kernel(model) => model.derivative_rule(),
            Self::Curve(ode) => ode.derivative_rule(),
            Self::Operator(_) | Self::Hidden(_) => DerivativeRule::Exact,
        }
    }

    /// Whether the node can be evaluated at every point of `coords`, see [`Model::check`]. An
    /// operator has no limit of its own; what its inputs refuse is theirs. Whether equations have a solution
    /// is found when they are solved, not here.
    ///
    /// # Errors
    /// What [`eval`](Primitive::eval) would refuse with.
    pub fn check(&self, coords: &[f64], params: &[f64]) -> Result<(), CoreError> {
        match self {
            Self::Kernel(model) => model.check(coords, params),
            Self::Curve(ode) => ode.check(coords, params),
            Self::Operator(_) | Self::Hidden(_) => Ok(()),
        }
    }

    /// Write the value at every point to `out`, one entry per point.
    ///
    /// # Errors
    /// Whatever the node refuses, see [`Model::check`]; `out` is then left as it was. An operator
    /// refuses always.
    pub fn eval(
        &self,
        points: Points<'_>,
        params: &[f64],
        out: &mut [f64],
    ) -> Result<(), CoreError> {
        debug_assert_eq!(points.len(), out.len());
        match self {
            Self::Kernel(model) => {
                model.check(points.coords, params)?;
                match points.formula_for(&**model) {
                    Formula::Slice => model.eval_slice_into(points.coords, params, out),
                    Formula::Point => {
                        let coords = points.coords.chunks_exact(points.n_dims);
                        for (slot, coord) in out.iter_mut().zip(coords) {
                            *slot = model.eval(coord, params);
                        }
                    }
                }
                Ok(())
            }
            Self::Curve(ode) => ode.curve_into(points.coords, params, out),
            Self::Operator(_) => Err(no_point_value()),
            Self::Hidden(_) => {
                out.fill(0.0);
                Ok(())
            }
        }
    }

    /// Write the derivative at every point along each tangent that is not [`Tangent::Zero`].
    ///
    /// `tangents` has one entry per parameter, and `out` is row-major with one row per point
    /// and one column per parameter. The column of a parameter that does not move is
    /// neither computed nor written.
    ///
    /// # Errors
    /// As [`eval`](Primitive::eval).
    pub fn jvp(
        &self,
        points: Points<'_>,
        params: &[f64],
        tangents: &[Tangent],
        out: &mut [f64],
    ) -> Result<(), CoreError> {
        debug_assert_eq!(points.len() * tangents.len(), out.len());
        match self {
            Self::Kernel(model) => {
                model.check(points.coords, params)?;
                match points.formula_for(&**model) {
                    Formula::Slice => model.jac_slice_into(points.coords, params, tangents, out),
                    Formula::Point => {
                        let rows = out.chunks_exact_mut(tangents.len());
                        for (row, coord) in rows.zip(points.coords.chunks_exact(points.n_dims)) {
                            model.jacobian_into(coord, params, &mut Partials::of(tangents, row));
                        }
                    }
                }
                Ok(())
            }
            Self::Curve(ode) => ode.partials_into(points.coords, params, tangents, out),
            Self::Operator(_) => Err(no_point_value()),
            Self::Hidden(_) => {
                for row in out.chunks_exact_mut(tangents.len().max(1)) {
                    let mut partials = Partials::of(tangents, row);
                    (0..tangents.len()).for_each(|j| partials.set(j, || 0.0));
                }
                Ok(())
            }
        }
    }

    /// One length per parameter, see [`Model::feature_scales`].
    #[must_use]
    pub fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        match self {
            Self::Kernel(model) => model.feature_scales(params),
            Self::Curve(ode) => ode.feature_scales(params),
            Self::Operator(_) | Self::Hidden(_) => {
                params.iter().map(|&p| size_or(p, 1.0)).collect()
            }
        }
    }

    /// How far the curve changes per unit of a linear parameter, see [`Model::linear_reach`].
    #[must_use]
    pub fn linear_reach(&self, params: &[f64], axis: &[f64]) -> Vec<Option<f64>> {
        match self {
            Self::Kernel(model) => model.linear_reach(params, axis),
            Self::Curve(ode) => ode.linear_reach(params, axis),
            Self::Operator(_) | Self::Hidden(_) => vec![None; params.len()],
        }
    }

    /// The coordinate at which the curve jumps from 0 to a height, see [`Model::onset`].
    #[must_use]
    pub fn onset(&self, params: &[f64]) -> Option<f64> {
        match self {
            Self::Kernel(model) => model.onset(params),
            Self::Curve(ode) => ode.onset(params),
            Self::Operator(_) | Self::Hidden(_) => None,
        }
    }

    /// Where the curve or a derivative over a parameter in `moves` jumps or has a kink, see
    /// [`Model::breaks`].
    #[must_use]
    pub fn breaks(&self, params: &[f64], moves: &[bool]) -> Vec<Break> {
        match self {
            Self::Kernel(model) => model.breaks(params, moves),
            Self::Curve(ode) => ode.breaks(params, moves),
            Self::Operator(_) | Self::Hidden(_) => Vec::new(),
        }
    }

    /// The linear parameters variable projection solves for, see [`Model::varpro_columns`].
    #[must_use]
    pub fn varpro_columns(&self) -> Option<Vec<usize>> {
        match self {
            Self::Kernel(model) => model.varpro_columns(),
            Self::Curve(_) | Self::Operator(_) | Self::Hidden(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::recipes::{kinds, recipe};
    use crate::{kernel, DerivativeRule, KernelArgs};
    use spectrafit_types::ModelTypeStr;
    use std::cell::Cell;

    thread_local! {
        /// The partials [`Counting`] computed on this thread.
        static COMPUTED: Cell<usize> = const { Cell::new(0) };
    }

    /// Every kernel at its typical points: for each subset of parameters the asked columns hold
    /// the bits of the full Jacobian and the others are not touched. A kernel that writes
    /// past its `Partials` or whose partials depend on each other fails here.
    #[test]
    fn every_kernel_writes_the_partials_asked_for_and_no_other() {
        const UNTOUCHED: f64 = -12345.0;
        for kind in kinds() {
            let kind = ModelTypeStr::from_wire(kind).expect("a listed type");
            let case = recipe(kind.as_str()).expect("a recipe").typical;
            let n_dims = case.points[0].len();
            let model = kernel(&kind, &KernelArgs::with_dims(Some(n_dims))).expect("a kernel");
            let node = Primitive::Kernel(model);
            let n = case.params.len();
            assert_eq!(
                node.abstract_eval(),
                Signature {
                    n_params: n,
                    n_dims
                }
            );
            let coords = case.points.concat();
            let mut ways = vec![Points::new(&coords, n_dims)];
            if n_dims == 1 {
                ways.push(Points::slice(&coords));
            }
            for points in ways {
                let every = vec![Tangent::Unit; n];
                let mut full = vec![0.0; points.len() * n];
                node.jvp(points, &case.params, &every, &mut full).unwrap();
                for subset in 0..1_u32 << n {
                    let asked = |j: usize| subset >> j & 1 == 1;
                    let unit = |j| {
                        if asked(j) {
                            Tangent::Unit
                        } else {
                            Tangent::Zero
                        }
                    };
                    let tangents: Vec<Tangent> = (0..n).map(unit).collect();
                    let mut out = vec![UNTOUCHED; full.len()];
                    node.jvp(points, &case.params, &tangents, &mut out).unwrap();
                    for (e, (got, want)) in out.iter().zip(&full).enumerate() {
                        let want = if asked(e % n) { *want } else { UNTOUCHED };
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "{kind:?} {subset:b} entry {e}"
                        );
                    }
                }
            }
        }
    }

    /// `f = a + b·x + c·x² + d·x³` on `x ≤ 10`, which counts the partials it computes.
    struct Counting;

    impl Model for Counting {
        fn eval(&self, x: &[f64], p: &[f64]) -> f64 {
            p[0] + x[0] * (p[1] + x[0] * (p[2] + x[0] * p[3]))
        }
        fn jacobian_into(&self, x: &[f64], _p: &[f64], out: &mut Partials<'_>) {
            for j in 0..4 {
                out.set(j, || {
                    COMPUTED.with(|n| n.set(n.get() + 1));
                    x[0].powi(j as i32)
                });
            }
        }
        fn check(&self, coords: &[f64], _p: &[f64]) -> Result<(), CoreError> {
            match coords.iter().find(|x| **x > 10.0) {
                Some(x) => Err(CoreError::Eval(format!("{x} is outside the table"))),
                None => Ok(()),
            }
        }
        fn feature_scales(&self, _p: &[f64]) -> Vec<f64> {
            vec![1.0; 4]
        }
        fn linear_reach(&self, _p: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
            vec![Some(1.0); 4]
        }
        fn derivative_rule(&self) -> DerivativeRule {
            DerivativeRule::Exact
        }
        fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
            ["a", "b", "c", "d"].map(Into::into).to_vec()
        }
    }

    /// Four parameters of which two are held: two partials per point, not four.
    #[test]
    fn a_held_parameter_costs_no_derivative() {
        let (unit, zero) = (Tangent::Unit, Tangent::Zero);
        let x = [0.5, 1.0, 2.0];
        for points in [Points::new(&x, 1), Points::slice(&x)] {
            let node = Primitive::Kernel(Box::new(Counting));
            COMPUTED.with(|n| n.set(0));
            let mut out = [0.0; 12];
            node.jvp(points, &[1.0; 4], &[unit, zero, zero, unit], &mut out)
                .unwrap();
            assert_eq!(COMPUTED.with(Cell::get), 2 * x.len());
            assert_eq!(out[8..], [1.0, 0.0, 0.0, 8.0]);
        }
    }

    #[test]
    fn a_refused_pass_returns_the_error_and_writes_nothing() {
        let node = Primitive::Kernel(Box::new(Counting));
        let mut out = [7.0; 2];
        let points = Points::new(&[1.0, 11.0], 1);
        let err = node.eval(points, &[1.0; 4], &mut out).unwrap_err();
        assert!(err.to_string().contains("11 is outside the table"), "{err}");
        assert_eq!(out, [7.0; 2]);
        let mut out = [7.0; 8];
        let err = node.jvp(points, &[1.0; 4], &[Tangent::Unit; 4], &mut out);
        assert!(err.is_err());
        assert_eq!(out, [7.0; 8]);
    }
}
