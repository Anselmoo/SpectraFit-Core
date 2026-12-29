//! First-order kinetics of several species behind a Gaussian instrument response.
//!
//! The populations follow `dn/dt = K·n` from the values `p` at time zero, so that after the
//! convolution with the response each is a sum of [`Decay`]s. With `K = V·diag(μ)·V⁻¹` and
//! `F(μ)` the convolution of `exp(μ·t)`, the signal `Σᵢ Aᵢ·nᵢ` is
//!
//! ```text
//! S = Σⱼ gⱼ·cⱼ·F(μⱼ),   g = Aᵀ·V,   c = V⁻¹·p
//! ```
//!
//! and its derivative along a change `dK` of the rates is (Daleckii and Krein)
//!
//! ```text
//! dS = Σ_ab g_a·(V⁻¹·dK·V)_ab·c_b·F[μ_a, μ_b]
//! ```
//!
//! with the divided difference of `F`.
//!
//! # Which schemes have an answer
//!
//! A scheme in which no species comes back to itself has a triangular `K`. Its eigenvalues are the diagonal, exactly,
//! and its eigenvectors follow by substitution, which loses nothing when the rates lie many orders
//! apart. A scheme with a loop goes through the general eigenvalue problem.
//!
//! Three cases are refused with [`SpecErrorKind::KineticNotDiagonalisable`] instead of giving a number:
//! a `K` with too few eigenvectors (two species in a row with the same rate), one so close to that
//! that more than half of the digits are lost, and one with complex eigenvalues.

use std::borrow::Cow;
use std::cell::RefCell;

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::evd::{evd_real, evd_scratch, ComputeEigenvectors};
use faer::linalg::lu::partial_pivoting::{factor, inverse};
use faer::{diag::Diag, Mat, Par};
use spectrafit_types::{CoreError, SpecErrorKind};

use crate::irf_exp::Decay;
use crate::numdiff::size_or;
use crate::{DerivativeRule, Model, Partials, Tangent};

/// The largest condition number of the eigenvectors with an answer. Up to there at least nine digits are left.
const LARGEST_CONDITION: f64 = 1e6;

/// Below this product of the distance of two eigenvalues and the time, the divided difference is the derivative at their
/// middle. The error of that is a twenty-fourth of the square, that of the quotient the
/// rounding divided by the product.
const CLOSE: f64 = 1e-4;

/// Which species turn into which: the species are counted from 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Scheme {
    species: usize,
    /// From a species to another one, or out of the scheme. In order and without repetition.
    steps: Vec<(usize, Option<usize>)>,
}

impl Default for Scheme {
    /// One species that turns into a second, which decays.
    fn default() -> Self {
        Self::new(2, vec![(0, Some(1)), (1, None)])
    }
}

/// The species of `name` when it is `prefix` and a number as this module writes it.
fn index(name: &str, prefix: &str) -> Option<usize> {
    let digits = name.strip_prefix(prefix)?;
    let i: usize = digits.parse().ok()?;
    (i.to_string() == digits).then_some(i)
}

impl Scheme {
    /// The scheme of `species` species with `steps`. A step from or to a species that
    /// is not there, or to itself, is left out.
    #[must_use]
    pub fn new(species: usize, mut steps: Vec<(usize, Option<usize>)>) -> Self {
        steps.retain(|(from, to)| *from < species && to.is_none_or(|t| t < species && t != *from));
        steps.sort_unstable();
        steps.dedup();
        Self { species, steps }
    }

    /// The scheme that the parameters `names` of a node state: `amplitude_<i>` a species,
    /// `k_<i>_<j>` a step between two, `k_<i>` one out of the scheme. At least one species.
    pub fn from_names<'a>(names: impl Iterator<Item = &'a str>) -> Self {
        let (mut species, mut steps) = (1, Vec::new());
        for name in names {
            if let Some(i) = index(name, "amplitude_") {
                species = species.max(i.saturating_add(1));
            }
            if let Some(i) = index(name, "k_") {
                steps.push((i, None));
            } else if let Some((from, to)) = name.strip_prefix("k_").and_then(|r| r.split_once('_'))
            {
                if let (Some(from), Some(to)) = (index(from, ""), index(to, "")) {
                    steps.push((from, Some(to)));
                }
            }
        }
        // More species than parameters cannot all be stated; the first missing one is reported.
        Self::new(species.min(MOST_SPECIES), steps)
    }

    /// The species so that each step goes from an earlier to a later one; `None` with a loop.
    fn order(&self) -> Option<Vec<usize>> {
        let mut order: Vec<usize> = Vec::with_capacity(self.species);
        while order.len() < self.species {
            let fed = |i: usize| {
                let mut into = self.steps.iter().filter(|(_, to)| *to == Some(i));
                into.any(|(from, _)| !order.contains(from))
            };
            let next = (0..self.species).find(|i| !order.contains(i) && !fed(*i))?;
            order.push(next);
        }
        Some(order)
    }
}

/// The largest number of species.
const MOST_SPECIES: usize = 64;

/// `K = V·diag(μ)·V⁻¹` with real `μ`; the matrices are row-major.
#[derive(Debug, Clone)]
struct Modes {
    n: usize,
    mu: Vec<f64>,
    v: Vec<f64>,
    inverse: Vec<f64>,
}

fn refused(why: &str) -> CoreError {
    CoreError::spec(
        SpecErrorKind::KineticNotDiagonalisable,
        format!("the populations have no sum of decays at these rates: {why}"),
    )
}

/// What to do about two rates that meet.
const MEET: &str =
    "two species in a row have the same rate or almost; start from rates that differ, or fit \
                    'exp_conv_exp', which allows equal ones";

/// The memory of one evaluation with `n` species.
///
/// A fit evaluates the same scheme over and over, so every thread keeps one `Space` for each number of species it
/// has met ([`with_space`]) and an evaluation takes no memory of its own.
struct Space {
    /// `K`, row-major.
    k: Vec<f64>,
    modes: Modes,
    /// Both factors in the order of the scheme, for a scheme without a loop.
    ordered: Vec<f64>,
    ordered_inverse: Vec<f64>,
    /// Made for the first scheme with a loop.
    general: Option<General>,
    /// `g = Aᵀ·V`.
    g: Vec<f64>,
    /// `c = V⁻¹·p`.
    c: Vec<f64>,
}

/// The memory of a general eigenvalue problem.
struct General {
    matrix: Mat<f64>,
    re: Diag<f64>,
    im: Diag<f64>,
    vectors: Mat<f64>,
    factors: Mat<f64>,
    row_order: Vec<usize>,
    row_order_back: Vec<usize>,
    inverse: Mat<f64>,
    scratch: MemBuffer,
}

thread_local! {
    static SPACES: RefCell<Vec<Space>> = const { RefCell::new(Vec::new()) };
}

/// Hand the memory of this thread for `n` species to `work`, which must not ask for it again.
fn with_space<T>(n: usize, work: impl FnOnce(&mut Space) -> T) -> T {
    SPACES.with_borrow_mut(|spaces| {
        let known = spaces.iter().position(|space| space.modes.n == n);
        let at = known.unwrap_or_else(|| {
            spaces.push(Space::new(n));
            spaces.len() - 1
        });
        work(&mut spaces[at])
    })
}

impl General {
    fn new(n: usize) -> Self {
        let (no, yes) = (ComputeEigenvectors::No, ComputeEigenvectors::Yes);
        let scratch = StackReq::any_of(&[
            evd_scratch::<f64>(n, no, yes, Par::Seq, Default::default()),
            factor::lu_in_place_scratch::<usize, f64>(n, n, Par::Seq, Default::default()),
            inverse::inverse_scratch::<usize, f64>(n, Par::Seq),
        ]);
        let square = || Mat::zeros(n, n);
        Self {
            matrix: square(),
            re: Diag::zeros(n),
            im: Diag::zeros(n),
            vectors: square(),
            factors: square(),
            row_order: vec![0; n],
            row_order_back: vec![0; n],
            inverse: square(),
            scratch: MemBuffer::new(scratch),
        }
    }

    /// Write the modes of `k` to `modes`.
    fn solve(&mut self, k: &[f64], modes: &mut Modes) -> Result<(), CoreError> {
        let n = modes.n;
        for j in 0..n {
            for i in 0..n {
                self.matrix[(i, j)] = k[i * n + j];
            }
        }
        evd_real(
            self.matrix.as_ref(),
            self.re.as_mut(),
            self.im.as_mut(),
            None,
            Some(self.vectors.as_mut()),
            Par::Seq,
            MemStack::new(&mut self.scratch),
            Default::default(),
        )
        .map_err(|_| refused("the eigenvalues were not found"))?;
        if (0..n).any(|j| self.im[j] != 0.0) {
            return Err(refused(
                "a loop of the scheme gives complex eigenvalues, an oscillation",
            ));
        }
        self.factors.copy_from(&self.vectors);
        let (_, row_order) = factor::lu_in_place(
            self.factors.as_mut(),
            &mut self.row_order,
            &mut self.row_order_back,
            Par::Seq,
            MemStack::new(&mut self.scratch),
            Default::default(),
        );
        // `L` has ones on its diagonal, which are not read, so both factors share one matrix.
        inverse::inverse(
            self.inverse.as_mut(),
            self.factors.as_ref(),
            self.factors.as_ref(),
            row_order,
            Par::Seq,
            MemStack::new(&mut self.scratch),
        );
        for i in 0..n {
            modes.mu[i] = self.re[i];
            for j in 0..n {
                modes.v[i * n + j] = self.vectors[(i, j)];
                modes.inverse[i * n + j] = self.inverse[(i, j)];
            }
        }
        Ok(())
    }
}

impl Space {
    fn new(n: usize) -> Self {
        let square = || vec![0.0; n * n];
        Self {
            k: square(),
            modes: Modes {
                n,
                mu: vec![0.0; n],
                v: square(),
                inverse: square(),
            },
            ordered: square(),
            ordered_inverse: square(),
            general: None,
            g: vec![0.0; n],
            c: vec![0.0; n],
        }
    }

    /// Find the modes of `k`. With `order`, a permutation that makes it lower triangular,
    /// by substitution.
    fn solve(&mut self, order: Option<&[usize]>) -> Result<(), CoreError> {
        if !self.k.iter().all(|v| v.is_finite()) {
            return Err(refused("a rate is not finite"));
        }
        match order {
            Some(order) => self.solve_triangular(order),
            None => {
                let n = self.modes.n;
                let general = self.general.get_or_insert_with(|| General::new(n));
                general.solve(&self.k, &mut self.modes)?;
            }
        }
        self.modes.normalise();
        let square = |m: &[f64]| m.iter().map(|v| v * v).sum::<f64>().sqrt();
        let condition = square(&self.modes.v) * square(&self.modes.inverse);
        // Not a number is no condition either.
        if condition < LARGEST_CONDITION {
            Ok(())
        } else {
            Err(refused(MEET))
        }
    }

    fn solve_triangular(&mut self, order: &[usize]) {
        let Self {
            k,
            modes,
            ordered: v,
            ordered_inverse: w,
            ..
        } = self;
        let n = modes.n;
        let at = |i: usize, j: usize| k[order[i] * n + order[j]];
        // Columns and rows in the order of the scheme; both factors have ones on the diagonal.
        // Above it they stay 0.
        for j in 0..n {
            v[j * n + j] = 1.0;
            for i in j + 1..n {
                let fed: f64 = (j..i).map(|m| at(i, m) * v[m * n + j]).sum();
                // Two species that do not feed each other may have the same rate. With those that do the
                // quotient is infinite, and so is the condition number.
                v[i * n + j] = if fed == 0.0 {
                    0.0
                } else {
                    fed / (at(j, j) - at(i, i))
                };
            }
        }
        for j in 0..n {
            w[j * n + j] = 1.0;
            for i in j + 1..n {
                w[i * n + j] = -(j..i).map(|m| v[i * n + m] * w[m * n + j]).sum::<f64>();
            }
        }
        for i in 0..n {
            modes.mu[i] = at(i, i);
            for j in 0..n {
                modes.v[order[i] * n + j] = v[i * n + j];
                modes.inverse[j * n + order[i]] = w[j * n + i];
            }
        }
    }
}

impl Modes {
    /// Give every column of `V` the length 1. The condition number is then within `√n` of the
    /// smallest that a scaling can reach.
    fn normalise(&mut self) {
        let n = self.n;
        for j in 0..n {
            let length = (0..n)
                .map(|i| self.v[i * n + j].powi(2))
                .sum::<f64>()
                .sqrt();
            for i in 0..n {
                self.v[i * n + j] /= length;
                self.inverse[j * n + i] *= length;
            }
        }
    }
}

/// Signal of species that turn into each other by first-order steps, behind a Gaussian instrument response.
///
/// ```text
/// S(t) = Σᵢ Aᵢ·(nᵢ ⊗ N(σ))(t − t₀),   dn/dt = K·n,   n(0) = p
/// ```
///
/// Parameters (in order): `[amplitude_<i>…, k_…, population_<i>…, center, sigma]`
///
/// - `amplitude_<i>`: signal of the species per unit of its population.
/// - `k_<i>_<j>`: rate from species `i` to species `j`; `k_<i>`: rate out of the scheme.
/// - `population_<i>`: population at time zero.
/// - `center`: time zero `t₀`; `sigma`: standard deviation of the response, 0 for none. Without a response the curve
///   is `Σᵢ Aᵢ·pᵢ` at `t₀` and 0 before it.
#[derive(Debug, Clone)]
pub struct KineticSpecies {
    scheme: Scheme,
    /// See [`Scheme::order`].
    order: Option<Vec<usize>>,
}

/// The parameters by their role.
struct Split<'a> {
    amplitudes: &'a [f64],
    rates: &'a [f64],
    populations: &'a [f64],
    center: f64,
    sigma: f64,
}

/// What every point needs, made once for a slice.
struct Prepared<'a> {
    modes: &'a Modes,
    /// See [`Space::g`].
    g: &'a [f64],
    /// See [`Space::c`].
    c: &'a [f64],
    at: Split<'a>,
}

impl KineticSpecies {
    /// The kernel of `scheme`.
    #[must_use]
    pub fn new(scheme: Scheme) -> Self {
        let order = scheme.order();
        Self { scheme, order }
    }

    fn split<'a>(&self, params: &'a [f64]) -> Split<'a> {
        let n = self.scheme.species;
        let (amplitudes, rest) = params.split_at(n);
        let (rates, rest) = rest.split_at(self.scheme.steps.len());
        let (populations, rest) = rest.split_at(n);
        Split {
            amplitudes,
            rates,
            populations,
            center: rest[0],
            sigma: rest[1],
        }
    }

    /// Write `K` to `k`, row-major: the rate from `j` to `i` at `(i, j)`, and on the diagonal minus everything that
    /// leaves.
    fn fill_matrix(&self, rates: &[f64], k: &mut [f64]) {
        let n = self.scheme.species;
        k.fill(0.0);
        for (&(from, to), rate) in self.scheme.steps.iter().zip(rates) {
            k[from * n + from] -= rate;
            if let Some(to) = to {
                k[to * n + from] += rate;
            }
        }
    }

    /// Hand what every point needs at `params` to `work`, or why there is no curve.
    fn prepared<T>(
        &self,
        params: &[f64],
        work: impl FnOnce(Result<Prepared<'_>, CoreError>) -> T,
    ) -> T {
        let n = self.scheme.species;
        let at = self.split(params);
        with_space(n, |space| {
            self.fill_matrix(at.rates, &mut space.k);
            if let Err(refusal) = space.solve(self.order.as_deref()) {
                return work(Err(refusal));
            }
            let Space { modes, g, c, .. } = space;
            let sum = |term: &dyn Fn(usize) -> f64| (0..n).map(term).sum::<f64>();
            for j in 0..n {
                g[j] = sum(&|i| at.amplitudes[i] * modes.v[i * n + j]);
                c[j] = sum(&|i| modes.inverse[j * n + i] * at.populations[i]);
            }
            work(Ok(Prepared { modes, g, c, at }))
        })
    }
}

impl Prepared<'_> {
    fn value(&self, t: f64) -> f64 {
        let u = t - self.at.center;
        let weights = self.g.iter().zip(self.c);
        let terms = weights.zip(&self.modes.mu);
        terms
            .map(|((g, c), mu)| g * c * Decay::value_at(u, self.at.sigma, -mu))
            .sum()
    }

    /// The derivatives at one point. `differences` is room for one number per pair of modes.
    fn partials(
        &self,
        steps: &[(usize, Option<usize>)],
        t: f64,
        differences: &mut [f64],
        out: &mut Partials<'_>,
    ) {
        let Modes { n, mu, v, inverse } = self.modes;
        let n = *n;
        let (u, sigma) = (t - self.at.center, self.at.sigma);
        let decays: Vec<Decay> = mu.iter().map(|m| Decay::new(u, sigma, -m)).collect();
        let sum = |term: &dyn Fn(usize) -> f64| (0..n).map(term).sum::<f64>();
        for i in 0..n {
            out.set(i, || sum(&|j| v[i * n + j] * self.c[j] * decays[j].value));
            out.set(n + steps.len() + i, || {
                sum(&|j| self.g[j] * inverse[j * n + i] * decays[j].value)
            });
        }
        let last = 2 * n + steps.len();
        out.set(last, || {
            -sum(&|j| self.g[j] * self.c[j] * decays[j].by_time)
        });
        out.set(last + 1, || {
            sum(&|j| self.g[j] * self.c[j] * decays[j].by_sigma)
        });

        // F[μ_a, μ_b]; the derivative by μ is minus that by the rate.
        for a in 0..n {
            for b in 0..=a {
                let gap = mu[a] - mu[b];
                let difference = if a == b {
                    -decays[a].by_rate
                } else if gap.abs() * (u.abs() + sigma.abs()) < CLOSE {
                    -Decay::new(u, sigma, -0.5 * (mu[a] + mu[b])).by_rate
                } else {
                    (decays[a].value - decays[b].value) / gap
                };
                differences[a * n + b] = difference;
                differences[b * n + a] = difference;
            }
        }
        // The derivative by the entry (to, from) of K.
        let entry = |to: usize, from: usize| {
            sum(&|a| {
                let row = &differences[a * n..][..n];
                let part = sum(&|b| row[b] * v[from * n + b] * self.c[b]);
                self.g[a] * inverse[a * n + to] * part
            })
        };
        for (s, &(from, to)) in steps.iter().enumerate() {
            out.set(n + s, || {
                to.map_or(0.0, |to| entry(to, from)) - entry(from, from)
            });
        }
    }
}

impl Model for KineticSpecies {
    /// Not a number where [`check`](Model::check) refuses.
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        self.prepared(params, |p| p.map_or(f64::NAN, |p| p.value(x[0])))
    }

    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let n = self.scheme.species;
        self.prepared(params, |p| match p {
            Ok(p) => p.partials(&self.scheme.steps, x[0], &mut vec![0.0; n * n], out),
            Err(_) => out.fill(f64::NAN),
        });
    }

    fn eval_slice_into(&self, xs: &[f64], params: &[f64], out: &mut [f64]) {
        self.prepared(params, |p| match p {
            Ok(p) => {
                for (t, slot) in xs.iter().zip(out) {
                    *slot = p.value(*t);
                }
            }
            Err(_) => out.fill(f64::NAN),
        });
    }

    fn jac_slice_into(&self, xs: &[f64], params: &[f64], tangents: &[Tangent], out: &mut [f64]) {
        let n = self.scheme.species;
        let mut differences = vec![0.0; n * n];
        self.prepared(params, |prepared| {
            for (t, row) in xs.iter().zip(out.chunks_exact_mut(tangents.len())) {
                let mut row = Partials::of(tangents, row);
                match &prepared {
                    Ok(p) => p.partials(&self.scheme.steps, *t, &mut differences, &mut row),
                    Err(_) => row.fill(f64::NAN),
                }
            }
        });
    }

    /// A rate is measured by its own size, or by the fastest one when it is 0.
    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        let at = self.split(params);
        let fastest = at.rates.iter().fold(0.0_f64, |m, k| m.max(k.abs()));
        let fastest = size_or(fastest, 1.0);
        let width = size_or(at.sigma, 1.0 / fastest);
        let mut scales: Vec<f64> = at.amplitudes.iter().map(|&a| size_or(a, 1.0)).collect();
        scales.extend(at.rates.iter().map(|&k| size_or(k, fastest)));
        scales.extend(at.populations.iter().map(|&p| size_or(p, 1.0)));
        scales.extend([width, width]);
        scales
    }

    /// No population grows beyond the sum of the first ones.
    fn linear_reach(&self, params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        let at = self.split(params);
        let all: f64 = at.populations.iter().map(|p| p.abs()).sum();
        let highest = at.amplitudes.iter().fold(0.0_f64, |m, a| m.max(a.abs()));
        let n = self.scheme.species;
        let mut reach = vec![Some(size_or(all, 1.0)); n];
        reach.extend(vec![None; self.scheme.steps.len()]);
        reach.extend(vec![Some(size_or(highest, 1.0)); n]);
        reach.extend([None, None]);
        reach
    }

    fn check(&self, _coords: &[f64], params: &[f64]) -> Result<(), CoreError> {
        let rates = self.split(params).rates;
        with_space(self.scheme.species, |space| {
            self.fill_matrix(rates, &mut space.k);
            space.solve(self.order.as_deref())
        })
    }

    fn onset(&self, params: &[f64]) -> Option<f64> {
        let at = self.split(params);
        (at.sigma == 0.0).then_some(at.center)
    }

    /// The amplitudes. The populations are linear too, but only one of the two sets can be solved for.
    fn varpro_columns(&self) -> Option<Vec<usize>> {
        Some((0..self.scheme.species).collect())
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<Cow<'static, str>> {
        let n = self.scheme.species;
        let numbered = |what: &'static str| (0..n).map(move |i| Cow::from(format!("{what}_{i}")));
        let steps = self.scheme.steps.iter().map(|(from, to)| match to {
            Some(to) => Cow::from(format!("k_{from}_{to}")),
            None => Cow::from(format!("k_{from}")),
        });
        numbered("amplitude")
            .chain(steps)
            .chain(numbered("population"))
            .chain(["center".into(), "sigma".into()])
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The modes of `k` in the memory of this thread, so that a case also meets what the last one left there.
    fn modes_of(k: &[f64], n: usize, order: Option<&[usize]>) -> Result<Modes, CoreError> {
        with_space(n, |space| {
            space.k.copy_from_slice(k);
            space.solve(order).map(|()| space.modes.clone())
        })
    }

    fn kind(modes: Result<Modes, CoreError>) -> &'static str {
        modes.map_or_else(|e| e.kind(), |_| "a number")
    }

    /// `[[a, 1], [0, a]]` has one eigenvector, the rotation block no real one.
    #[test]
    fn a_defective_and_a_rotating_matrix_are_refused() {
        let refusal = "kinetic_not_diagonalisable";
        for a in [-1.0, 0.0, 0.3, -1e6] {
            let defective = [a, 1.0, 0.0, a];
            assert_eq!(kind(modes_of(&defective, 2, Some(&[1, 0]))), refusal);
            assert_eq!(kind(modes_of(&defective, 2, None)), refusal);
            let rotation = [a, -2.0, 2.0, a];
            assert_eq!(kind(modes_of(&rotation, 2, None)), refusal);
        }
        // Not quite defective, but with less than half of the digits.
        let close = [-1.0, 1.0, 0.0, -1.0 - 1e-9];
        assert_eq!(kind(modes_of(&close, 2, Some(&[1, 0]))), refusal);
        assert_eq!(kind(modes_of(&close, 2, None)), refusal);
        assert_eq!(kind(modes_of(&[f64::NAN; 4], 2, None)), refusal);
        // Equal rates that do not feed each other are no problem.
        assert!(modes_of(&[-1.0, 0.0, 0.0, -1.0], 2, Some(&[0, 1])).is_ok());
    }

    /// Both ways to the modes agree, and `V·diag(μ)·V⁻¹` is the matrix.
    #[test]
    fn the_modes_give_the_matrix_back() {
        let k = [-1.7, 0.0, 0.0, 1.2, -0.4, 0.0, 0.5, 0.4, -0.05];
        for order in [Some(&[0, 1, 2][..]), None] {
            let modes = modes_of(&k, 3, order).expect("three rates");
            for i in 0..3 {
                for j in 0..3 {
                    let term =
                        |m: usize| modes.v[i * 3 + m] * modes.mu[m] * modes.inverse[m * 3 + j];
                    let got: f64 = (0..3).map(term).sum();
                    assert!((got - k[i * 3 + j]).abs() < 1e-14, "{i} {j}: {got}");
                }
            }
        }
    }

    /// The memory is used again: neither a scheme of another size, nor one that was refused, nor the
    /// other way to the modes changes a bit of the next answer. The decomposition is the one that `faer` gives
    /// with memory of its own.
    #[test]
    fn used_memory_changes_no_bit() {
        use faer::linalg::solvers::DenseSolveCore;
        let bits = |m: &Modes| -> Vec<u64> {
            let all = m.mu.iter().chain(&m.v).chain(&m.inverse);
            all.map(|v| v.to_bits()).collect()
        };
        for n in 2..=9 {
            // Every species feeds the next, and the second feeds the first again.
            let mut k = vec![0.0; n * n];
            for j in 0..n {
                let rate = 0.3 + 0.7 * j as f64;
                k[j * n + j] = -rate;
                if j + 1 < n {
                    k[(j + 1) * n + j] = rate;
                }
            }
            let order: Vec<usize> = (0..n).collect();
            let chain = modes_of(&k, n, Some(&order)).expect("a chain");
            k[1] += 0.2;
            k[n + 1] -= 0.2;
            let loops = modes_of(&k, n, None).expect("a loop");

            let vectors = {
                let matrix = Mat::from_fn(n, n, |i, j| k[i * n + j]);
                let (mut re, mut im) = (Diag::zeros(n), Diag::zeros(n));
                let mut vectors = Mat::zeros(n, n);
                let (no, yes) = (ComputeEigenvectors::No, ComputeEigenvectors::Yes);
                let request = evd_scratch::<f64>(n, no, yes, Par::Seq, Default::default());
                let mut memory = MemBuffer::new(request);
                let done = evd_real(
                    matrix.as_ref(),
                    re.as_mut(),
                    im.as_mut(),
                    None,
                    Some(vectors.as_mut()),
                    Par::Seq,
                    MemStack::new(&mut memory),
                    Default::default(),
                );
                done.expect("eigenvalues");
                vectors
            };
            let inverse = vectors.partial_piv_lu().inverse();
            let rows = |m: &Mat<f64>| (0..n * n).map(|p| m[(p / n, p % n)]).collect();
            let mut own = Modes {
                n,
                mu: loops.mu.clone(),
                v: rows(&vectors),
                inverse: rows(&inverse),
            };
            own.normalise();
            assert_eq!(bits(&loops), bits(&own), "{n} species");

            assert!(modes_of(&vec![f64::NAN; n * n], n, None).is_err());
            assert!(modes_of(&[1.0; 4], 2, Some(&[0, 1])).is_err());
            assert_eq!(bits(&modes_of(&k, n, None).expect("a loop")), bits(&loops));
            k[1] -= 0.2;
            k[n + 1] = -(0.3 + 0.7);
            let again = modes_of(&k, n, Some(&order)).expect("a chain");
            assert_eq!(bits(&again), bits(&chain), "{n} species");
        }
    }

    #[test]
    fn a_scheme_follows_from_the_names() {
        let names = [
            "amplitude_0",
            "amplitude_1",
            "amplitude_2",
            "k_0_1",
            "k_1_2",
            "k_2",
        ];
        let scheme = Scheme::from_names(names.into_iter());
        let steps = vec![(0, Some(1)), (1, Some(2)), (2, None)];
        assert_eq!(scheme, Scheme::new(3, steps));
        assert_eq!(scheme.order(), Some(vec![0, 1, 2]));
        // Backwards, and with a loop.
        assert_eq!(Scheme::new(2, vec![(1, Some(0))]).order(), Some(vec![1, 0]));
        let pair = vec![(0, Some(1)), (1, Some(0))];
        assert_eq!(Scheme::new(2, pair).order(), None);
        // What is no step of this scheme is left out, so that its name is an unknown parameter.
        for name in ["k_0_0", "k_0_7", "k_01", "k_", "k_0_", "k_0_1_2", "k_a"] {
            let scheme = Scheme::from_names([name].into_iter());
            assert_eq!(scheme, Scheme::new(1, Vec::new()), "{name}");
        }
    }
}
