//! Kinetics of any reaction order: the rate equations of a network, solved numerically.
//!
//! A reaction that takes the species `R` with the rate constant `k` runs at the speed
//! `v = k·Π_{i ∈ R} nᵢ` (mass action), and every run of it takes one of each species of `R` and gives one
//! of each of its products:
//!
//! ```text
//! dn/dt = Σ_r (products_r − reactants_r)·v_r(n),   n(0) = p
//! ```
//!
//! The populations are the solution of this system by the crate `spectrafit-ode`, and the
//! derivatives over rates and starting populations come from the variational equations that it
//! integrates with them, not from finite differences.
//!
//! # A curve, not a sum of points
//!
//! One solve gives the whole curve, so this model is evaluated for all points at once
//! ([`KineticOde::curve_into`], [`KineticOde::partials_into`]). The point-by-point functions of
//! [`Model`] solve the equations anew for every point; no fit calls them.
//!
//! # Without the feature `ode`
//!
//! The solver is linked with the feature `ode` of this crate only. Without it the network, the parameter
//! names and the checks are all there, and every evaluation is refused with
//! [`SpecErrorKind::FeatureNotBuilt`].

use std::borrow::Cow;

use spectrafit_types::{CoreError, SpecErrorKind};

use crate::numdiff::size_or;
use crate::{DerivativeRule, Model, Partials, Tangent};

/// The largest number of species.
const MOST_SPECIES: usize = 64;

/// The largest number of species on one side of a reaction.
const MOST_PARTNERS: usize = 3;

/// The smallest relative tolerance. Below it the rounding of a step is as large as its error.
const MIN_RTOL: f64 = 1e-14;

/// Whether this build holds the solver.
pub const BUILT: bool = cfg!(feature = "ode");

/// The name of the solver; `None` in a build without it.
#[must_use]
pub const fn solver_id() -> Option<&'static str> {
    #[cfg(feature = "ode")]
    return Some(SOLVER_ID);
    #[cfg(not(feature = "ode"))]
    None
}

/// One reaction: the species it takes and the ones it gives, counted from 0. A species that takes part twice
/// is there twice.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Reaction {
    reactants: Vec<usize>,
    products: Vec<usize>,
}

/// The numbers of `text`, separated by `_`, each as this module writes it.
fn numbers(text: &str) -> Option<Vec<usize>> {
    let number = |digits: &str| {
        let i: usize = digits.parse().ok()?;
        (i.to_string() == digits).then_some(i)
    };
    text.split('_').map(number).collect()
}

fn joined(species: &[usize]) -> String {
    let texts: Vec<String> = species.iter().map(usize::to_string).collect();
    texts.join("_")
}

impl Reaction {
    /// The reaction that takes `reactants` and gives `products`, in any order.
    #[must_use]
    pub fn new(mut reactants: Vec<usize>, mut products: Vec<usize>) -> Self {
        reactants.sort_unstable();
        products.sort_unstable();
        Self {
            reactants,
            products,
        }
    }

    /// The name of its rate constant.
    ///
    /// A step of one species is written as in `kinetic_species`: `k_0_1` from species 0 to species 1, `k_1` out of the
    /// scheme. Every other reaction has a `to` between its two sides: `k_0_0_to_1` for two of
    /// species 0 that give species 1, `k_0_1_to` for two that vanish together.
    #[must_use]
    pub fn name(&self) -> String {
        let (from, to) = (joined(&self.reactants), joined(&self.products));
        match (self.reactants.len(), self.products.len()) {
            (1, 0) => format!("k_{from}"),
            (1, 1) => format!("k_{from}_{to}"),
            (_, 0) => format!("k_{from}_to"),
            _ => format!("k_{from}_to_{to}"),
        }
    }

    /// The reaction whose rate constant is called `name`; `None` for another spelling of one, too.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        let sides = name.strip_prefix("k_")?;
        let (from, to) = match (sides.split_once("_to_"), sides.strip_suffix("_to")) {
            (Some((from, to)), _) => (numbers(from)?, numbers(to)?),
            (None, Some(from)) => (numbers(from)?, Vec::new()),
            (None, None) => match numbers(sides)?.as_slice() {
                [from] => (vec![*from], Vec::new()),
                [from, to] => (vec![*from], vec![*to]),
                _ => return None,
            },
        };
        let reaction = Self::new(from, to);
        (reaction.name() == name).then_some(reaction)
    }

    /// The number of species that have to meet.
    fn order(&self) -> usize {
        self.reactants.len()
    }

    /// Whether it changes anything and stays among `species` species.
    fn is_among(&self, species: usize) -> bool {
        let sides = [&self.reactants, &self.products];
        (1..=MOST_PARTNERS).contains(&self.order())
            && self.products.len() <= MOST_PARTNERS
            && self.reactants != self.products
            && sides.into_iter().flatten().all(|&i| i < species)
    }
}

/// Which species react to which.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Network {
    species: usize,
    /// In the order of their names' numbers and without repetition.
    reactions: Vec<Reaction>,
}

impl Default for Network {
    /// One species that turns into a second, of which two vanish together.
    fn default() -> Self {
        let step = Reaction::new(vec![0], vec![1]);
        Self::new(2, vec![step, Reaction::new(vec![1, 1], Vec::new())])
    }
}

impl Network {
    /// The network of `species` species with `reactions`. A reaction with a species that is not there, with
    /// more than three on a side, or without an effect is left out.
    #[must_use]
    pub fn new(species: usize, mut reactions: Vec<Reaction>) -> Self {
        reactions.retain(|r| r.is_among(species));
        reactions.sort_unstable();
        reactions.dedup();
        Self { species, reactions }
    }

    /// The reactions, in the order of their rate constants among the parameters.
    #[must_use]
    pub fn reactions(&self) -> &[Reaction] {
        &self.reactions
    }

    /// The network that the parameters `names` of a node state: `amplitude_<i>` a species and the
    /// name of a rate its reaction ([`Reaction::name`]). At least one species.
    pub fn from_names<'a>(names: impl Iterator<Item = &'a str>) -> Self {
        let (mut species, mut reactions) = (1, Vec::new());
        for name in names {
            let numbered = name.strip_prefix("amplitude_").and_then(numbers);
            if let Some([i]) = numbered.as_deref() {
                species = species.max(i.saturating_add(1));
            }
            reactions.extend(Reaction::from_name(name));
        }
        // More species than parameters cannot all be stated; the first missing one is reported.
        Self::new(species.min(MOST_SPECIES), reactions)
    }
}

/// Signal of species that react with each other, from the numerical solution of their rate equations.
///
/// ```text
/// S(t) = Σᵢ Aᵢ·nᵢ(t − t₀) for t ≥ t₀, else 0
/// ```
///
/// Parameters (in order): `[amplitude_<i>…, k_…, population_<i>…, center, rtol, atol]`
///
/// - `amplitude_<i>`: signal of the species per unit of its population.
/// - `k_…`: rate constant of a reaction, see [`Reaction::name`].
/// - `population_<i>`: population at time zero.
/// - `center`: time zero `t₀`. On it the curve is `Σᵢ Aᵢ·pᵢ`, as for `kinetic_species` without a response.
/// - `rtol`, `atol`: tolerances of the solver, constants. `atol` has the unit of a population.
#[derive(Debug, Clone)]
pub struct KineticOde {
    network: Network,
}

/// The parameters by their role.
#[cfg_attr(not(feature = "ode"), allow(dead_code))]
struct Split<'a> {
    amplitudes: &'a [f64],
    rates: &'a [f64],
    populations: &'a [f64],
    center: f64,
    rtol: f64,
    atol: f64,
}

impl Split<'_> {
    /// The size of a population: the largest one at time zero.
    fn population(&self) -> f64 {
        let largest = self.populations.iter().fold(0.0_f64, |m, p| m.max(p.abs()));
        size_or(largest, 1.0)
    }
}

/// The refusal of an evaluation by a build without the solver.
#[must_use]
pub fn not_built() -> CoreError {
    CoreError::spec(
        SpecErrorKind::FeatureNotBuilt,
        "the model 'kinetic_ode' needs a solver that this build of spectrafit-core leaves out, as every \
         wheel does; build it from source with \
         `maturin develop --release --features pyo3/extension-module,ode`, or take \
         'kinetic_species', which needs no solver, when every reaction is a step of one species",
    )
}

impl KineticOde {
    /// The model of `network`.
    #[must_use]
    pub fn new(network: Network) -> Self {
        Self { network }
    }

    fn split<'a>(&self, params: &'a [f64]) -> Split<'a> {
        let n = self.network.species;
        let (amplitudes, rest) = params.split_at(n);
        let (rates, rest) = rest.split_at(self.network.reactions.len());
        let (populations, rest) = rest.split_at(n);
        Split {
            amplitudes,
            rates,
            populations,
            center: rest[0],
            rtol: rest[1],
            atol: rest[2],
        }
    }

    /// Write the curve at every one of `xs`, in any order, to `out`. One solve.
    ///
    /// # Errors
    /// [`SpecErrorKind::OdeNotSolved`] with the reason when the equations have no solution up to the last
    /// point or the solver did not find it, the error of [`Model::check`], and
    /// [`SpecErrorKind::FeatureNotBuilt`] without the feature `ode`. `out` is then left as it was.
    pub fn curve_into(&self, xs: &[f64], params: &[f64], out: &mut [f64]) -> Result<(), CoreError> {
        debug_assert_eq!(xs.len(), out.len());
        self.check(&[], params)?;
        #[cfg(feature = "ode")]
        return self.solved_curve(xs, params, out);
        #[cfg(not(feature = "ode"))]
        Err(not_built())
    }

    /// Write the partial of every parameter with [`Tangent::Unit`] at every one of `xs` to `out`, row-major
    /// with one column per parameter. One solve, however many are asked for.
    ///
    /// # Errors
    /// As [`curve_into`](KineticOde::curve_into).
    pub fn partials_into(
        &self,
        xs: &[f64],
        params: &[f64],
        tangents: &[Tangent],
        out: &mut [f64],
    ) -> Result<(), CoreError> {
        debug_assert_eq!(xs.len() * tangents.len(), out.len());
        self.check(&[], params)?;
        #[cfg(feature = "ode")]
        return self.solved_partials(xs, params, tangents, out);
        #[cfg(not(feature = "ode"))]
        Err(not_built())
    }
}

#[cfg(feature = "ode")]
mod solved {
    use super::*;
    use spectrafit_ode::{solve, solve_with_sensitivities, OdeOptions, OdeSolution, OdeSystem};
    use std::cell::Cell;

    pub use spectrafit_ode::SOLVER_ID;

    thread_local! {
        static SOLVES: Cell<usize> = const { Cell::new(0) };
    }

    /// How often this thread solved the equations of a `kinetic_ode` so far.
    #[must_use]
    pub fn solves_on_this_thread() -> usize {
        SOLVES.with(Cell::get)
    }

    /// A number of the equations that a derivative is asked for.
    #[derive(Clone, Copy)]
    enum Moved {
        Rate(usize),
        Population(usize),
    }

    /// The equations at fixed numbers. Their parameters are the moved ones; `p` holds their
    /// values, which are in `rates` and `populations` too.
    struct Equations<'a> {
        network: &'a Network,
        rates: &'a [f64],
        populations: &'a [f64],
        moved: &'a [Moved],
    }

    impl Equations<'_> {
        /// Add what the reaction `r` does per time at the speed `speed`.
        fn react(&self, r: usize, speed: f64, out: &mut [f64]) {
            let Reaction {
                reactants,
                products,
            } = &self.network.reactions[r];
            // A species on both sides is left out, so that its two terms need not cancel.
            let count = |side: &[usize], i: usize| side.iter().filter(|&&j| j == i).count() as f64;
            for (at, &i) in reactants.iter().enumerate() {
                if !reactants[..at].contains(&i) {
                    out[i] += (count(products, i) - count(reactants, i)) * speed;
                }
            }
            for (at, &i) in products.iter().enumerate() {
                if !products[..at].contains(&i) && !reactants.contains(&i) {
                    out[i] += count(products, i) * speed;
                }
            }
        }

        /// The product of the populations that the reaction `r` needs.
        fn encounter(&self, r: usize, y: &[f64]) -> f64 {
            let reactants = self.network.reactions[r].reactants.iter();
            reactants.map(|&i| y[i]).product()
        }
    }

    impl OdeSystem for Equations<'_> {
        fn n_states(&self) -> usize {
            self.network.species
        }

        fn n_parameters(&self) -> usize {
            self.moved.len()
        }

        fn rhs(&self, _t: f64, y: &[f64], _p: &[f64], out: &mut [f64]) {
            for (r, k) in self.rates.iter().enumerate() {
                self.react(r, k * self.encounter(r, y), out);
            }
        }

        fn state_jacobian_mul(&self, _t: f64, y: &[f64], _p: &[f64], v: &[f64], out: &mut [f64]) {
            for (r, k) in self.rates.iter().enumerate() {
                let reactants = &self.network.reactions[r].reactants;
                let term = |one: usize| -> f64 {
                    let factor = |(at, &i): (usize, &usize)| if at == one { v[i] } else { y[i] };
                    reactants.iter().enumerate().map(factor).product()
                };
                let change: f64 = (0..reactants.len()).map(term).sum();
                self.react(r, k * change, out);
            }
        }

        fn parameter_jacobian_mul(
            &self,
            _t: f64,
            y: &[f64],
            _p: &[f64],
            v: &[f64],
            out: &mut [f64],
        ) {
            for (moved, v) in self.moved.iter().zip(v) {
                if let Moved::Rate(r) = *moved {
                    self.react(r, v * self.encounter(r, y), out);
                }
            }
        }

        fn initial_state(&self, _p: &[f64], out: &mut [f64]) {
            out.copy_from_slice(self.populations);
        }

        fn initial_state_jacobian_mul(&self, _p: &[f64], v: &[f64], out: &mut [f64]) {
            for (moved, v) in self.moved.iter().zip(v) {
                if let Moved::Population(i) = *moved {
                    out[i] += v;
                }
            }
        }
    }

    /// The solution at the points after time zero, in the order of time.
    struct Solved {
        /// The point of each output time.
        points: Vec<usize>,
        solution: OdeSolution,
    }

    impl KineticOde {
        fn solve(
            &self,
            xs: &[f64],
            at: &Split<'_>,
            moved: Option<&[Moved]>,
        ) -> Result<Solved, CoreError> {
            let failed = |why: &str| {
                let message = format!("the rate equations were not solved: {why}");
                CoreError::spec(SpecErrorKind::OdeNotSolved, message)
            };
            let numbers = [at.rates, at.populations, at.amplitudes, &[at.center]];
            if !numbers.iter().all(|n| n.iter().all(|v| v.is_finite())) {
                return Err(failed("a parameter is not finite"));
            }
            let time = |&i: &usize| xs[i] - at.center;
            let mut points: Vec<usize> = (0..xs.len()).filter(|i| time(i) >= 0.0).collect();
            points.sort_by(|a, b| time(a).total_cmp(&time(b)));
            let times: Vec<f64> = points.iter().map(time).collect();

            let values: Vec<f64> = moved
                .unwrap_or_default()
                .iter()
                .map(|m| match *m {
                    Moved::Rate(r) => at.rates[r],
                    Moved::Population(i) => at.populations[i],
                })
                .collect();
            let equations = Equations {
                network: &self.network,
                rates: at.rates,
                populations: at.populations,
                moved: moved.unwrap_or_default(),
            };
            let mut options = OdeOptions::new(at.rtol, vec![at.atol]);
            let solution = match moved {
                None => solve(&equations, &[], &times, &options),
                Some(moved) => {
                    let end = times.last().copied().unwrap_or(0.0);
                    options.parameter_scales = Some(self.scales(at, end, moved));
                    solve_with_sensitivities(&equations, &values, &times, &options)
                }
            };
            SOLVES.with(|n| n.set(n.get() + 1));
            let solution = solution.map_err(|error| failed(&error.to_string()))?;
            Ok(Solved { points, solution })
        }

        /// The size of every moved number for the error control: its own, or the one at which it changes the
        /// populations by about themselves up to the time `end`, if that is larger. A rate that starts at
        /// zero is controlled like one that matters, whatever the units of time and population.
        fn scales(&self, at: &Split<'_>, end: f64, moved: &[Moved]) -> Vec<f64> {
            let population = at.population();
            let scale = |moved: &Moved| {
                let (own, natural) = match *moved {
                    Moved::Population(i) => (at.populations[i], population),
                    Moved::Rate(r) => {
                        let order = self.network.reactions[r].order() as i32;
                        (at.rates[r], 1.0 / (end * population.powi(order - 1)))
                    }
                };
                let usable = natural.is_finite() && natural > 0.0;
                own.abs().max(if usable { natural } else { 1.0 })
            };
            moved.iter().map(scale).collect()
        }

        /// See [`KineticOde::curve_into`].
        pub(super) fn solved_curve(
            &self,
            xs: &[f64],
            params: &[f64],
            out: &mut [f64],
        ) -> Result<(), CoreError> {
            let at = self.split(params);
            let solved = self.solve(xs, &at, None)?;
            out.fill(0.0);
            for (time, &point) in solved.points.iter().enumerate() {
                let y = solved.solution.state(time);
                out[point] = dot(at.amplitudes, y);
            }
            Ok(())
        }

        /// See [`KineticOde::partials_into`].
        pub(super) fn solved_partials(
            &self,
            xs: &[f64],
            params: &[f64],
            tangents: &[Tangent],
            out: &mut [f64],
        ) -> Result<(), CoreError> {
            let at = self.split(params);
            let (n, m) = (self.network.species, self.network.reactions.len());
            let asked = |j: &usize| tangents[*j] == Tangent::Unit;
            let columns: Vec<usize> = (n..2 * n + m).filter(asked).collect();
            let moved = |&j: &usize| match j - n {
                r if r < m => Moved::Rate(r),
                rest => Moved::Population(rest - m),
            };
            let moved: Vec<Moved> = columns.iter().map(moved).collect();
            let solved = self.solve(xs, &at, Some(&moved))?;

            for row in out.chunks_exact_mut(tangents.len()) {
                Partials::of(tangents, row).fill(0.0);
            }
            let equations = Equations {
                network: &self.network,
                rates: at.rates,
                populations: at.populations,
                moved: &[],
            };
            let mut slope = vec![0.0; n];
            for (time, &point) in solved.points.iter().enumerate() {
                let y = solved.solution.state(time);
                let row = &mut out[point * tangents.len()..][..tangents.len()];
                for (j, &column) in columns.iter().enumerate() {
                    row[column] = dot(at.amplitudes, solved.solution.sensitivity(time, j));
                }
                let mut row = Partials::of(tangents, row);
                for (i, population) in y.iter().enumerate() {
                    row.set(i, || *population);
                }
                row.set(2 * n + m, || {
                    slope.fill(0.0);
                    equations.rhs(0.0, y, &[], &mut slope);
                    -dot(at.amplitudes, &slope)
                });
            }
            Ok(())
        }
    }

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(a, b)| a * b).sum()
    }
}

#[cfg(feature = "ode")]
pub use solved::{solves_on_this_thread, SOLVER_ID};

impl Model for KineticOde {
    /// Solves the equations for this one point; not a number where that fails.
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        let mut value = [0.0];
        let done = self.curve_into(&x[..1], params, &mut value);
        done.map_or(f64::NAN, |()| value[0])
    }

    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let mut row = vec![0.0; params.len()];
        let every = vec![Tangent::Unit; params.len()];
        let done = self.partials_into(&x[..1], params, &every, &mut row);
        for (j, partial) in row.into_iter().enumerate() {
            out.set(j, || if done.is_ok() { partial } else { f64::NAN });
        }
    }

    fn eval_slice_into(&self, xs: &[f64], params: &[f64], out: &mut [f64]) {
        if self.curve_into(xs, params, out).is_err() {
            out.fill(f64::NAN);
        }
    }

    fn jac_slice_into(&self, xs: &[f64], params: &[f64], tangents: &[Tangent], out: &mut [f64]) {
        if self.partials_into(xs, params, tangents, out).is_err() {
            for row in out.chunks_exact_mut(tangents.len().max(1)) {
                Partials::of(tangents, row).fill(f64::NAN);
            }
        }
    }

    fn onset(&self, params: &[f64]) -> Option<f64> {
        Some(self.split(params).center)
    }

    /// A rate constant is measured by its own size or, when it is 0, by the speed of the fastest reaction.
    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        let at = self.split(params);
        let population = at.population();
        // A rate constant times this is a rate per time.
        let encounters: Vec<f64> = self
            .network
            .reactions
            .iter()
            .map(|r| size_or(population.powi(r.order() as i32 - 1), 1.0))
            .collect();
        let speeds = at.rates.iter().zip(&encounters).map(|(k, e)| (k * e).abs());
        let fastest = size_or(speeds.fold(0.0, f64::max), 1.0);
        let mut scales: Vec<f64> = at.amplitudes.iter().map(|&a| size_or(a, 1.0)).collect();
        let rates = at.rates.iter().zip(&encounters);
        scales.extend(rates.map(|(&k, e)| size_or(k, fastest / e)));
        scales.extend(at.populations.iter().map(|&p| size_or(p, population)));
        scales.push(1.0 / fastest);
        scales.extend([size_or(at.rtol, 1.0), size_or(at.atol, 1.0)]);
        scales
    }

    /// The populations count as linear in a network of steps of one species only.
    fn linear_reach(&self, params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        let at = self.split(params);
        let all: f64 = at.populations.iter().map(|p| p.abs()).sum();
        let highest = at.amplitudes.iter().fold(0.0_f64, |m, a| m.max(a.abs()));
        let n = self.network.species;
        let first_order = self.network.reactions.iter().all(|r| r.order() == 1);
        let mut reach = vec![Some(size_or(all, 1.0)); n];
        reach.extend(vec![None; self.network.reactions.len()]);
        reach.extend(vec![first_order.then(|| size_or(highest, 1.0)); n]);
        reach.extend([None, None, None]);
        reach
    }

    /// The tolerances. Whether the equations have a solution is known when they are solved only.
    fn check(&self, _coords: &[f64], params: &[f64]) -> Result<(), CoreError> {
        let at = self.split(params);
        let refused = |name: &str, message: String| {
            Err(CoreError::Spec {
                kind: SpecErrorKind::InvalidOption,
                node: None,
                param: Some(name.to_owned()),
                message,
            })
        };
        if !(MIN_RTOL..1.0).contains(&at.rtol) {
            let message = format!("rtol is {}, expected {MIN_RTOL:e} to 1", at.rtol);
            return refused("rtol", message);
        }
        if !(at.atol > 0.0 && at.atol.is_finite()) {
            let message = format!("atol is {}, expected a positive number", at.atol);
            return refused("atol", message);
        }
        Ok(())
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<Cow<'static, str>> {
        let n = self.network.species;
        let numbered = |what: &'static str| (0..n).map(move |i| Cow::from(format!("{what}_{i}")));
        numbered("amplitude")
            .chain(self.network.reactions.iter().map(|r| r.name().into()))
            .chain(numbered("population"))
            .chain(["center".into(), "rtol".into(), "atol".into()])
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every name is read back, and a second spelling of a reaction is not taken for it.
    #[test]
    fn a_reaction_has_one_name() {
        let names = [
            ("k_0", vec![0], vec![]),
            ("k_0_1", vec![0], vec![1]),
            ("k_0_0_to_1", vec![0, 0], vec![1]),
            ("k_0_1_to", vec![1, 0], vec![]),
            ("k_1_1_to_1_2", vec![1, 1], vec![2, 1]),
            ("k_0_to_1_12", vec![0], vec![12, 1]),
        ];
        for (name, from, to) in names {
            let reaction = Reaction::new(from, to);
            assert_eq!(reaction.name(), name);
            assert_eq!(Reaction::from_name(name), Some(reaction));
        }
        for name in [
            "k_0_to_1",
            "k_0_to",
            "k_1_0_to_2",
            "k_0_0_to_2_1",
            "k_01",
            "k_0_1_2",
            "k_",
            "k_to_1",
            "k_0_",
            "k_+0",
            "k",
            "kinetic",
            "k_0_to_1_to_2",
        ] {
            assert_eq!(Reaction::from_name(name), None, "{name}");
        }
    }

    #[test]
    fn a_network_follows_from_the_names() {
        let names = [
            "k_1_1_to",
            "amplitude_1",
            "k_0_1",
            "k_0_2",
            "k_1_1",
            "center",
        ];
        let model = KineticOde::new(Network::from_names(names.into_iter()));
        assert_eq!(model.network, Network::default());
        let want =
            "amplitude_0 amplitude_1 k_0_1 k_1_1_to population_0 population_1 center rtol atol";
        assert_eq!(model.param_names().join(" "), want);
        // Nothing larger than the limits is built.
        let many = Network::from_names(["amplitude_99999999999", "k_0_0_0_0_to_1"].into_iter());
        assert_eq!((many.species, many.reactions.len()), (MOST_SPECIES, 0));
    }

    #[test]
    fn tolerances_that_cannot_be_used_are_refused_by_name() {
        let model = KineticOde::new(Network::default());
        let with = |rtol: f64, atol: f64| {
            let params = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, rtol, atol];
            match model.check(&[], &params) {
                Err(CoreError::Spec { kind, param, .. }) => (kind.as_str(), param),
                _ => ("fine", None),
            }
        };
        assert_eq!(with(1e-9, 1e-12).0, "fine");
        for rtol in [0.0, -1e-6, 1e-15, 1.0, f64::NAN] {
            assert_eq!(with(rtol, 1e-12), ("invalid_option", Some("rtol".into())));
        }
        for atol in [0.0, -1e-6, f64::INFINITY, f64::NAN] {
            assert_eq!(with(1e-9, atol), ("invalid_option", Some("atol".into())));
        }
    }

    #[cfg(not(feature = "ode"))]
    #[test]
    fn a_build_without_the_solver_says_so() {
        let model = KineticOde::new(Network::default());
        let params = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1e-9, 1e-12];
        let mut out = [7.0];
        let error = model.curve_into(&[1.0], &params, &mut out).unwrap_err();
        assert_eq!(error.kind(), "feature_not_built");
        assert!(error
            .to_string()
            .contains("--features pyo3/extension-module,ode"));
        assert_eq!(out, [7.0]);
        assert!(model.eval(&[1.0], &params).is_nan());
    }
}
