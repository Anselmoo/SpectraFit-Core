//! Global optimiser — Differential Evolution (DE) + LM refinement.
//!
//! DE is a stochastic population-based method that works without gradient
//! information.  It is well-suited for pathological cases (Ackley, Rastrigin,
//! multi-modal surfaces) where local LM converges to a wrong minimum.
//!
//! Algorithm (DE/rand/1/bin — the canonical variant):
//!   1. Initialise population of `pop_size` candidate vectors, uniformly
//!      sampled within the parameter bounds.
//!   2. For each generation:
//!      a. For each candidate `x_i`, select three distinct individuals `a`, `b`, `c`.
//!      b. Mutant:  `v = a + F * (b − c)` where `F` is the differential weight.
//!      c. Crossover: trial `u_j = v_j` if `rand() < CR`, else `u_j = x_j`.
//!      d. Selection: if `cost(u) < cost(x_i)`, replace `x_i` with `u`.
//!   3. After convergence (or `max_gen` reached), run LM from each of the
//!      `n_polish` best individuals, inside the search box; a refinement held
//!      on an edge of that box which the request leaves open continues from
//!      there within the request's own bounds. Keep the clean refinement (converged,
//!      `success` with a stationary end point, and without a bound,
//!      identifiability or ill-conditioning warning) with the lowest
//!      objective; only when none is clean, the lowest objective overall.
//!      Objectives within a tie margin keep the better-ranked individual.
//!   4. Refine the start values of the request as well, as `lm` would, and take that fit where it is lower than the
//!      pick of step 3 and its verdict is good enough ([`with_the_start`]). It costs the evaluations of one more
//!      local fit. The search itself does not use the start.
//!
//! Reference: Storn & Price (1997), Journal of Global Optimization.
//!
//! Why several refinements: the search stops when its best member stalls,
//! often while the population still spans several basins at nearly equal
//! cost. The ranking then does not separate them: on two Gaussians with a
//! shared width, candidates within 1 % of each other in cost refine either to
//! the exact two-peak fit or to one merged peak. Refining the best few is a
//! multistart from the evolved population and recovers the basin the ranking
//! missed, at the price of a few LM runs. The refinements are independent
//! and run in parallel in the caller's Rayon pool (one after another on the
//! calling thread inside a [`spectrafit_graph::with_sequential`] scope), each
//! serially inside
//! [`spectrafit_graph::with_sequential`] with its own search cost; the pick
//! reads them in rank order, so the result is the same at any thread count.
//!
//! Cost: the objective the LM refinement minimises, `½ Σ ((ŷ − y)/σ)²` with
//! the per-point σ, the tied parameters recomputed from each candidate and
//! every `dataset_index` node scoped to its dataset
//! ([`WeightedObjective`](crate::lm_problem::WeightedObjective)), so the search
//! and the refinement work on one landscape. Masked points never reach the
//! search: `fit` deletes them before any solver runs.
//!
//! When datasets without σ need a noise scale of their own, the cost is half the deviance
//! instead, with every unknown scale at its best value for the candidate
//! (`½ [Σ_σ ((ŷ − y)/σ)² + Σ_u n_u ln(RSS_u/n_u)]`,
//! [`spectrafit_types::deviance`]), so the search needs no scales. Each refinement
//! estimates them ([`crate::noise_scale`]) and the pick compares the same deviance. A sum of
//! squares at fixed scales would rank the candidates by what the scales happened to be, and one
//! at the scales of each refinement would be the same for all. A refinement whose
//! scale is refused is skipped like one that fails.
//!
//! Random numbers come from [`crate::rng`] (`lcg64_mmix_v1`), seeded with
//! `FitOptionsSpec::seed` or, when that is `None`, with a seed drawn from
//! operating-system entropy ([`crate::rng::entropy_seed`]). The draw order is
//! fixed: population init, then per generation and candidate: pick3 (three
//! distinct partners), mutation (no draw), crossover mask (`j_rand`, then one
//! draw per dimension other than `j_rand`). The result's `rng` record carries
//! the algorithm, the seed, the number of draws and whether the seed was
//! drawn (`seed_drawn`); a fit run again with the recorded seed is bit for
//! bit the same fit.
//!
//! A request can bring the first population (`de_init`). Its rows are used as they are and nothing is drawn
//! for them. A row outside the data-aware box widens the box.
//!
//! On request (`de_refine_top_k`) the result lists the distinct minima among the refinements
//! ([`crate::minima`]), such as the namings of peaks that can be exchanged.
//!
//! Two updates: by default a better trial replaces its candidate at once, and the next trial may be made
//! from it, so the candidates are evaluated one after the other. With `de_update = "generational"` all
//! trials of a generation are drawn from the population before it and evaluated in parallel. The draws come
//! in the same order and number, but the two searches take different ways for one seed. The result names
//! its search in `global_algorithm`.
//!
//! Usage: `FitOptions(solver="global")`.

use std::cell::RefCell;

use rayon::prelude::*;
use spectrafit_graph::CompiledGraph;
use spectrafit_levenberg_marquardt::at_bound;
use spectrafit_types::{
    CoreError, DeUpdate, FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, NoiseModel,
    RelationKind, ResultWarningKind, RngAlgorithm, RngRecordSpec,
};

use crate::dispatch::fit_core as lm_fit;
use crate::dispatch::{fit_core_reporting, point_major_x, with_start_at};
use crate::error::SolverError;
use crate::free_parameters::{free_parameters, FreeParameter};
use crate::lm_problem::{compile_scoped, WeightedObjective};
use crate::minima::{distinct, End};
use crate::rejecting_tie::Fitted;
use crate::rng::{entropy_seed, make_rng, Rng};
use crate::search_options::refinement_options;

/// Generator algorithm of the DE search.
const DE_RNG: RngAlgorithm = RngAlgorithm::Lcg64MmixV1;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration for the Differential Evolution global optimiser.
#[derive(Debug, Clone)]
pub struct DeConfig {
    /// Population size (default: 15 × n_free, min 10).
    pub pop_size: usize,
    /// Maximum number of generations (default: 100).
    pub max_gen: usize,
    /// Differential weight `F` in `[0, 2]` (default: 0.8).
    pub f_weight: f64,
    /// Crossover probability `CR` in `[0, 1]` (default: 0.9).
    pub cr: f64,
    /// Cost improvement threshold for early stopping (default: 1e-7).
    pub tol: f64,
    /// Number of best final candidates the LM refinement starts from
    /// (default: 12, at least 1); the clean refinement (see [`is_clean`])
    /// with the lowest objective wins, else the lowest objective overall.
    pub n_polish: usize,
    /// When a better trial replaces its candidate (default: at once).
    pub update: DeUpdate,
}

impl Default for DeConfig {
    fn default() -> Self {
        DeConfig {
            pop_size: 0, // 0 → auto: 15 * n_free, min 10
            max_gen: 100,
            f_weight: 0.8,
            cr: 0.9,
            tol: 1e-7,
            n_polish: 12,
            update: DeUpdate::Immediate,
        }
    }
}

/// Widen `bounds` until every one of `rows` lies inside.
///
/// Only a side that the request leaves open can move, since the rows respect its bounds. The search and the
/// first stage of the refinements then cover the given candidates too.
fn include_rows(bounds: &mut [(f64, f64)], rows: &[Vec<f64>]) {
    for row in rows {
        for ((lo, hi), &value) in bounds.iter_mut().zip(row) {
            (*lo, *hi) = (lo.min(value), hi.max(value));
        }
    }
}

// ---------------------------------------------------------------------------
// Solver entry point
// ---------------------------------------------------------------------------

/// Run Differential Evolution followed by LM refinement.
///
/// Draw order of the random stream (`lcg64_mmix_v1`, seeded with
/// `options.seed`, else with a seed drawn from operating-system entropy):
/// population init (`pop_size × n_free`
/// draws, candidate-major), then per generation and candidate: pick3 (three
/// draws, a partial Fisher-Yates over the other candidates), mutation (no
/// draw), crossover mask (one draw for `j_rand`, then one draw per dimension
/// other than `j_rand`). With [`DeUpdate::Generational`] the order is the same, and the last draw of a
/// generation comes before its first evaluation. The returned result's `rng` records the algorithm,
/// the seed, the number of draws and `seed_drawn = options.seed.is_none()`;
/// the same request with `seed` set to the recorded seed replays the fit bit
/// for bit.
///
/// # Arguments
/// * `graph`    — model DAG.
/// * `datasets` — one or more measurement datasets.
/// * `options`  — fit options (used for LM refinement step).
/// * `config`   — DE configuration.
///
/// # Errors
/// Returns [`CoreError`] when:
/// - `CompiledGraph::compile(graph)` fails (malformed graph), or a tied
///   target does not resolve to a node parameter.
/// - [`compute_de_bounds`] fails to resolve a free key to its node/parameter
///   (a free key that does not match `"node_id.param_name"`, or names a node
///   that is not in the graph).
/// - Every post-DE LM refinement fit ([`crate::dispatch::fit_core`], forced to
///   `solver = "lm"`) fails, and the one from the start of the request is no success.
///
/// Note: a candidate whose model evaluation errors during the DE loop itself
/// is not an error path — its cost is scored as `f64::INFINITY` so the
/// population selection routes around it.
pub fn solve_global(
    graph: &FitGraphSpec,
    datasets: Vec<MeasurementSpec>,
    options: &FitOptionsSpec,
    config: DeConfig,
) -> Result<Fitted, CoreError> {
    solve_global_traced(graph, datasets, options, config).map(|(result, _)| result)
}

/// [`solve_global`] that also returns the graph the returned LM refinement
/// started from, whose values the result's `init_fit` describes: the request's graph when the fit from its start is the
/// best, else the winning DE candidate with the search box as bounds, or, when that refinement
/// restarted ([`refine_two_stage`]), the request's graph with the stage-1 end
/// point as values; the request's graph when there is no free parameter.
///
/// # Errors
/// Same as [`solve_global`].
pub(crate) fn solve_global_traced(
    graph: &FitGraphSpec,
    datasets: Vec<MeasurementSpec>,
    options: &FitOptionsSpec,
    mut config: DeConfig,
) -> Result<(Fitted, FitGraphSpec), CoreError> {
    if let Some(tol) = de_stall_tolerance(options) {
        config.tol = tol;
    }
    config.update = options.de_update;
    if let Some(k) = options.de_refine_top_k {
        config.n_polish = config
            .n_polish
            .max(usize::try_from(k).unwrap_or(usize::MAX));
    }
    // ── 1. Compile graph (with the request's dataset boundaries) ────────────
    let cg = compile_scoped(graph, &datasets)?;
    let free_keys = cg.free_keys.clone();
    let n_free = free_keys.len();

    let (seed, seed_drawn) = de_seed(options);
    let record = |rng: &Rng| RngRecordSpec {
        algorithm: DE_RNG,
        seed,
        draws: rng.draws(),
        seed_drawn,
    };

    if n_free == 0 {
        // No free parameters — delegate directly to LM; nothing is drawn.
        let mut result = lm_fit(graph, datasets, &refinement_options(options))?;
        result.rng = Some(record(&make_rng(DE_RNG, seed)));
        return Ok((result, graph.clone()));
    }

    // ── 2. Data-aware bounds + the LM objective as the search cost ──────────
    let (_, _, mut bounds) = compute_de_bounds(graph, &free_parameters(&cg, graph)?, &datasets);
    include_rows(&mut bounds, options.de_init.as_deref().unwrap_or_default());

    let rule = if NoiseModel::estimates_scales(&datasets, options.noise_scale) {
        Objective::Deviance(datasets.iter().map(|ds| ds.y.len()).sum::<usize>() as f64)
    } else {
        Objective::SumOfSquares(data_scale(&datasets))
    };
    // ── 3. Initialise population ─────────────────────────────────────────────
    let pop_size = match (&options.de_init, config.pop_size) {
        (None, given @ 1..) => given,
        _ => population_size(options, n_free),
    };

    let max_nfev = options
        .budget
        .and_then(|b| b.max_nfev)
        .map(|n| usize::try_from(n).unwrap_or(usize::MAX));
    if let Some(given) = max_nfev {
        config.max_gen = config.max_gen.min(generations_within(given, pop_size)?);
    }

    let mut rng = make_rng(DE_RNG, seed);
    let workers = match config.update {
        DeUpdate::Generational if !spectrafit_graph::sequential_active() => {
            rayon::current_num_threads().clamp(1, pop_size)
        }
        _ => 1,
    };
    let costs = (0..workers).map(|_| search_cost(&cg, graph, &datasets, rule));
    let mut search = SearchCosts::new(costs.collect::<Result<_, _>>()?);
    let given = options.de_init.as_deref();
    let (mut population, mut costs) =
        first_population(&mut rng, given, &bounds, pop_size, &mut search);

    // ── 4. DE main loop ──────────────────────────────────────────────────────
    let t0 = std::time::Instant::now();
    let gens_run = run_de_evolution(
        &mut rng,
        &mut population,
        &mut costs,
        &bounds,
        &config,
        rule,
        &mut search,
    );
    if crate::dispatch::profiled() {
        eprintln!(
            "[spectrafit-profile] search={:.6}ms generations={gens_run} population={pop_size} workers={}",
            t0.elapsed().as_secs_f64() * 1e3,
            search.workers.len(),
        );
    }

    // ── 5. Refine the best candidates, keep the lowest objective ────────────
    let mut lm_opts = refinement_options(options);
    // The options for the start of the request, whose refinement has one stage; `None` when the budget does not
    // pay for it.
    let mut start_opts = Some(lm_opts.clone());
    if let (Some(given), Some(budget)) = (max_nfev, lm_opts.budget.as_mut()) {
        let left = given.saturating_sub(pop_size.saturating_mul(gens_run + 1));
        let shares = refinements_within(left, config.n_polish);
        config.n_polish = shares.candidates;
        budget.max_nfev = Some(shares.stage as u64);
        start_opts = start_opts.zip(shares.start).map(|(mut options, start)| {
            if let Some(budget) = options.budget.as_mut() {
                budget.max_nfev = Some(start as u64);
            }
            options
        });
    }
    let starts = match ranked_candidates(&costs, config.n_polish) {
        Ok(starts) => starts,
        Err(e) => {
            let start = seed_refined_graph(graph, &cg, &population[0], &bounds);
            return Err(
                refused_scale(rule, &start, graph, datasets, &lm_opts).unwrap_or_else(|| e.into())
            );
        }
    };
    // Each refinement first solves inside the data-aware box of its start
    // graph; one that ends with a parameter held on an edge of that box which
    // the request left open continues from there within the request's own
    // bounds ([`refine_two_stage`]). The result reports against the request:
    // its bounds, `at_bound` flags and stationarity gate are those of `graph`,
    // so an edge of the internal box is no bound of the result.
    let start_graphs: Vec<FitGraphSpec> = starts
        .iter()
        .map(|&i| seed_refined_graph(graph, &cg, &population[i], &bounds))
        .collect();
    // The start of the request is one more candidate, refined last and as `lm` would fit it: within the bounds of the
    // request, not in the box of the search.
    let refine = |job: Candidate<'_>| {
        spectrafit_graph::with_sequential(|| {
            let cost = search_cost(&cg, graph, &datasets, rule)?;
            match job {
                Candidate::OfTheSearch(start) => {
                    refine_two_stage(start, graph, &datasets, &lm_opts, &cg, &bounds, &cost, rule)
                }
                Candidate::OfTheRequest(options) => refine_candidate(
                    graph, graph, &datasets, options, &free_keys, &cost,
                )
                .map(|(result, objective, clean)| ((result, graph.clone()), objective, clean)),
            }
        })
    };
    let jobs = start_graphs.iter().map(Candidate::OfTheSearch);
    let jobs: Vec<_> = jobs
        .chain(start_opts.as_ref().map(Candidate::OfTheRequest))
        .collect();
    let refined: Vec<_> = if spectrafit_graph::sequential_active() {
        jobs.into_iter().map(refine).collect()
    } else {
        jobs.into_par_iter().with_min_len(1).map(refine).collect()
    };
    let found = options.de_refine_top_k.map(|_| {
        let ended = refined.iter().flatten();
        let clean = ended.filter(|(_, objective, clean)| *clean && objective.is_finite());
        let ends =
            clean.map(|((result, _), objective, _)| (*objective, End::of(result, &free_keys)));
        ends.collect::<Vec<_>>()
    });
    let mut refined = refined;
    let from_start = start_opts.and_then(|_| refined.pop());
    let picked = pick_refined(start_graphs.into_iter().zip(refined), rule);
    let (mut result, refined_graph) =
        with_the_start(picked.map(|(pick, _)| pick), from_start, rule)?;
    if let Some(found) = found {
        let widths: Vec<f64> = bounds.iter().map(|(lo, hi)| hi - lo).collect();
        result.minima = distinct(End::of(&result, &free_keys), found, &widths);
    }
    // Surface the DE search effort: `n_iter` counts only the post-DE LM
    // refinement (often 0), so without this the global search would appear to
    // have done nothing.
    result.n_de_generations = Some(gens_run as u64);
    result.rng = Some(record(&rng));
    result.global_algorithm = Some(config.update.into());
    Ok((result, refined_graph))
}

/// Candidates of the search over `n_free` parameters: as many as `options` give, else 15 for each
/// parameter.
pub(crate) fn population_size(options: &FitOptionsSpec, n_free: usize) -> usize {
    let drawn = (15 * n_free).max(10);
    options.de_init.as_ref().map_or(drawn, Vec::len)
}

/// Generations the search may run on `max_nfev` evaluations: at most half of them, the first
/// population of `pop_size` included, so that the refinements keep the other half.
///
/// # Errors
/// [`SolverError::BudgetTooSmall`] when half of them does not pay for the first population.
pub(crate) fn generations_within(max_nfev: usize, pop_size: usize) -> Result<usize, SolverError> {
    (max_nfev / 2 / pop_size)
        .checked_sub(1)
        .ok_or(SolverError::BudgetTooSmall {
            given: max_nfev,
            needed: 2 * pop_size,
        })
}

/// What `max_nfev` leaves for the refinements ([`refinements_within`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Shares {
    /// How many candidates of the search are refined.
    candidates: usize,
    /// The evaluations of each of the two stages of such a refinement ([`refine_two_stage`]).
    stage: usize,
    /// The evaluations of the refinement of the start of the request. `None`: it is not refined.
    start: Option<usize>,
}

/// How `left` evaluations are divided among at most `n_polish` candidates of the search and the start of the request.
///
/// Each gets the same share, of which one evaluation compares its end points; the refinement of the start has one stage and
/// uses the rest in one go. Fewer candidates are refined before a stage gets less than [`MIN_STAGE`], and
/// the start is left out when that leaves only one. The split does not depend on how the refinements run, so it is
/// the same with any number of threads.
fn refinements_within(left: usize, n_polish: usize) -> Shares {
    let most = n_polish.max(1).saturating_add(1);
    let refined = (left / (2 * MIN_STAGE)).clamp(1, most);
    let stage = (left / (2 * refined)).saturating_sub(1).max(1);
    Shares {
        candidates: refined.saturating_sub(1).max(1),
        stage,
        start: (refined > 1).then_some(2 * stage + 1),
    }
}

/// Fewest evaluations of one stage of a refinement while more than one candidate is refined.
const MIN_STAGE: usize = 50;

/// Why no candidate has a finite deviance, when the reason is the noise scale of a dataset:
/// a dataset that every candidate reproduces exactly has none. Any candidate shows it,
/// so the refinement of `start` gives the refusal, the one `lm` would give. `None`
/// when it is not refused, and for a search that estimates no scale.
fn refused_scale(
    rule: Objective,
    start: &FitGraphSpec,
    graph: &FitGraphSpec,
    datasets: Vec<MeasurementSpec>,
    lm_opts: &FitOptionsSpec,
) -> Option<CoreError> {
    if !matches!(rule, Objective::Deviance(_)) {
        return None;
    }
    let refined = fit_core_reporting(start, graph, datasets, lm_opts);
    refined.err().filter(|e| matches!(e, CoreError::Input(_)))
}

/// Where a refinement starts, in the error of one that cannot.
const SEARCH_END: &str = "the values the global search ended with";

/// What one refinement starts from.
enum Candidate<'a> {
    /// A candidate of the search, with the box of the search as bounds.
    OfTheSearch(&'a FitGraphSpec),
    /// The values of the request, with the options that hold its share of the budget.
    OfTheRequest(&'a FitOptionsSpec),
}

/// A refinement with the graph it started from, its objective, and whether it is clean ([`is_clean`]).
type Refined = ((Fitted, FitGraphSpec), f64, bool);

/// The pick of the search, or the refinement of the start of the request where that is better.
///
/// The start replaces the pick when its objective undercuts that of the pick ([`undercuts`]) and its verdict is good enough:
/// a success gives way to a success only, and a clean pick only to one that the data determine ([`is_determined`]). A
/// parameter on a bound is no obstacle, since the refinement of the start has the bounds of the request and no others. The start
/// also replaces a pick that is no success when it is clean itself, as among the candidates of the search. Unlike there, a clean
/// refinement with a higher objective does not replace a success, such as a better fit with a parameter on its bound.
/// So a search whose own pick is the best fit returns it bit for bit.
///
/// A clean pick therefore stays above a lower local fit in one case: when that fit leaves a parameter undetermined, such as
/// a peak that became a spike between two points.
///
/// A start that cannot be refined, for example one at which the model has no value, is left out.
///
/// # Errors
/// That of the search when no candidate could be refined and the fit from the start is no success.
fn with_the_start(
    picked: Result<Refined, CoreError>,
    start: Option<Result<Refined, CoreError>>,
    rule: Objective,
) -> Result<(Fitted, FitGraphSpec), CoreError> {
    let Some(Ok((fit, objective, clean))) = start else {
        return picked.map(|(pick, _, _)| pick);
    };
    let (pick, current, pick_clean) = match picked {
        Ok(refined) => refined,
        Err(_) if fit.0.success => return Ok(fit),
        Err(e) => return Err(e),
    };
    let rescues = clean && objective.is_finite() && !pick.0.success;
    let good_enough = (is_determined(&fit.0) || !pick_clean) && (fit.0.success || !pick.0.success);
    if rescues || (good_enough && undercuts(objective, current, rule)) {
        Ok(fit)
    } else {
        Ok(pick)
    }
}

/// One LM refinement for [`refine_best`]: the result of `lm_opts` from
/// `start` (reported against `graph`), its objective `cost_fn` at the
/// refined free values in `free_keys` order (NaN for a key the result
/// lacks), and whether it is clean ([`is_clean`]).
///
/// # Errors
/// The error of the LM fit. One that cannot start names [`SEARCH_END`], since
/// `start` holds a candidate of the search and not the caller's values.
fn refine_candidate(
    start: &FitGraphSpec,
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    lm_opts: &FitOptionsSpec,
    free_keys: &[String],
    cost_fn: &impl Fn(&[f64]) -> f64,
) -> Result<(Fitted, f64, bool), CoreError> {
    let result = fit_core_reporting(start, graph, datasets.to_vec(), lm_opts)
        .map_err(|e| with_start_at(e, SEARCH_END))?;
    let end = end_values(&result, free_keys);
    let objective = cost_fn(&end);
    let clean = is_clean(&result);
    Ok((result, objective, clean))
}

/// Free values of `result` in `free_keys` order (NaN for a missing key).
fn end_values(result: &FitResultSpec, free_keys: &[String]) -> Vec<f64> {
    free_keys
        .iter()
        .map(|k| result.parameters.get(k).map_or(f64::NAN, |p| p.value))
        .collect()
}

/// Whether some free parameter of `end` sits on an edge of the search box
/// `bounds` on a side the request leaves open (`free` states it) (an infinite `min` or
/// `max`): the box, not the request, holds it there. "On" is the LM driver's
/// at-bound test ([`at_bound`], relative `AT_BOUND_REL`), not exact equality:
/// the driver can approach an optimum that coincides with the edge from
/// inside and stop an ulp short of it. The value itself is not moved.
fn held_by_search_box(free: &[FreeParameter<'_>], end: &[f64], bounds: &[(f64, f64)]) -> bool {
    free.iter()
        .zip(end.iter().zip(bounds))
        .any(|(p, (&v, &(lo, hi)))| {
            (!p.spec.min.is_finite() && at_bound(v, lo))
                || (!p.spec.max.is_finite() && at_bound(v, hi))
        })
}

/// Whether the stage-2 refinement `(objective, clean)` replaces stage 1:
/// a clean one beats one that is not; with equal cleanliness, stage 2 must
/// undercut stage 1 ([`undercuts`]).
fn restart_wins(stage1: (f64, bool), stage2: (f64, bool), rule: impl Into<Objective>) -> bool {
    match (stage1.1, stage2.1) {
        (false, true) => true,
        (true, false) => false,
        _ => undercuts(stage2.0, stage1.0, rule),
    }
}

/// One refinement for [`refine_best`], in up to two stages.
///
/// Stage 1 is [`refine_candidate`] from `start`, which carries the search
/// box `bounds` on every side the request leaves open. When it ends with a
/// parameter held on such an edge ([`held_by_search_box`]), stage 2 runs LM
/// again from that end point with the request's own bounds, so the
/// refinement can leave the box. Of the two, the clean one wins (see
/// [`is_clean`]); with equal cleanliness, stage 2 wins only when its
/// objective undercuts stage 1's ([`undercuts`]). A stage 2 that errors
/// leaves stage 1. Returns the result with the graph it started from.
///
/// # Errors
/// The error of the stage-1 LM fit.
#[allow(clippy::too_many_arguments)]
fn refine_two_stage(
    start: &FitGraphSpec,
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    lm_opts: &FitOptionsSpec,
    cg: &CompiledGraph,
    bounds: &[(f64, f64)],
    cost_fn: &impl Fn(&[f64]) -> f64,
    rule: impl Into<Objective>,
) -> Result<((Fitted, FitGraphSpec), f64, bool), CoreError> {
    let free_keys = &cg.free_keys;
    let (first, objective, clean) =
        refine_candidate(start, graph, datasets, lm_opts, free_keys, cost_fn)?;
    let end = end_values(&first, free_keys);
    if !held_by_search_box(&free_parameters(cg, graph)?, &end, bounds) {
        return Ok(((first, start.clone()), objective, clean));
    }
    let restart = crate::multistart::with_free_values(graph, free_keys, &end);
    match refine_candidate(&restart, graph, datasets, lm_opts, free_keys, cost_fn) {
        Ok((second, objective2, clean2))
            if restart_wins((objective, clean), (objective2, clean2), rule) =>
        {
            Ok(((second, restart), objective2, clean2))
        }
        _ => Ok(((first, start.clone()), objective, clean)),
    }
}

/// Whether a refinement may be preferred over a lower one: it converged
/// (`success`, which requires a stationary end point) and carries no
/// warning that its numbers cannot be defended as they stand: no parameter
/// held on a bound, none undetermined by the data, no covariance that
/// failed to working precision. A converged end point with such a warning
/// is often a degenerate fit (a collapsed or pinned peak). A poorly determined
/// parameter does not count: its numbers stand, with a large standard error.
fn is_clean(result: &FitResultSpec) -> bool {
    let warnings = &result.warnings;
    is_determined(result)
        && !warnings
            .iter()
            .any(|w| w.kind == ResultWarningKind::ParameterAtBound)
}

/// Whether `result` is a success with every free parameter determined by the data or held on a bound.
fn is_determined(result: &FitResultSpec) -> bool {
    result.success
        && !result.warnings.iter().any(|w| {
            matches!(
                w.kind,
                ResultWarningKind::ParameterUnidentified
                    | ResultWarningKind::CovarianceIllConditioned
            )
        })
}

/// What the values the search and the pick compare are, which decides how large a
/// difference between two of them means anything.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Objective {
    /// `½ Σ ((ŷ − y)/σ)²`, with the [`data_scale`] of its rounding error.
    SumOfSquares(f64),
    /// Half the deviance with every unknown noise scale profiled out, over this many
    /// points. It can be negative, and a relative change `δ` of every residual
    /// sum of squares moves it by `½ n δ`, wherever it lies.
    Deviance(f64),
}

impl From<f64> for Objective {
    /// A sum of squares with this [`data_scale`].
    fn from(scale: f64) -> Self {
        Objective::SumOfSquares(scale)
    }
}

impl Objective {
    /// The change from `previous` to `best` relative to the misfit: to the objective
    /// itself for a sum of squares, and the equivalent relative change of the RSS
    /// for a deviance.
    fn relative_change(self, previous: f64, best: f64) -> f64 {
        let change = (previous - best).abs();
        match self {
            Objective::SumOfSquares(_) => change / previous.abs().max(f64::MIN_POSITIVE),
            Objective::Deviance(points) => change / (0.5 * points),
        }
    }
}

/// Relative part of the tie margin, applied to the current pick's objective.
///
/// Two refinements that reach the same minimum (for symmetric models also
/// with equal components relabelled) stop where LM's convergence test fires,
/// so their objectives differ by up to the order of the function tolerance
/// (relative). Over 2035 comparisons in 185 instrumented global fits at the
/// earlier default tolerance of 1e-8 the largest difference that did not
/// change the minimum was 2.3e-8 relative; 1e-6 leaves a factor of about 40,
/// and the default of 1e-12 only narrows the spread. A change of 1e-6 of the
/// objective is far below any statistically meaningful change in χ².
const REFINE_TIE_REL: f64 = 1e-6;

/// Rounding part of the tie margin, in units of `ε · data_scale`.
///
/// Each weighted residual `(ŷ − y)/σ` carries a rounding error of a few ulps
/// of `|y/σ|`, so `½ Σ r²` is rounded by at most about
/// `2 ε Σ |r| |y/σ| ≤ 2 ε (current + data_scale)`. The relative part covers
/// the `current` term; this term covers the `data_scale` term, with room for
/// the model evaluation, and decides between exact fits (objectives of order
/// `ε² · data_scale`).
const REFINE_TIE_ULPS: f64 = 64.0;

/// DE stall threshold at the default options: the threshold the default
/// tolerance of 1e-8 gave before the drivers' default became 1e-12.
const DEFAULT_OPTIONS_STALL_TOL: f64 = 1e-8;

/// The DE stall threshold the options ask for, or `None` to keep
/// [`DeConfig::tol`] (`1e-7`).
///
/// `options.tolerance` is the stopping tolerance of the deterministic
/// drivers, whose default ([`FitOptionsSpec::DEFAULT_TOLERANCE`], `1e-12`) is
/// far tighter than a stall test of a stochastic search needs. The wire has
/// no "unset" state for it, so the default value stands for "not set" and
/// maps to [`DEFAULT_OPTIONS_STALL_TOL`], the stall threshold of the default
/// options before; any other positive value passes through, and a value that
/// is not positive keeps `DeConfig::tol`.
fn de_stall_tolerance(options: &FitOptionsSpec) -> Option<f64> {
    let tol = options.tolerance;
    if tol == FitOptionsSpec::DEFAULT_TOLERANCE {
        Some(DEFAULT_OPTIONS_STALL_TOL)
    } else {
        (tol > 0.0).then_some(tol)
    }
}

/// The seed of the DE stream and whether it was drawn: `options.seed` as
/// given (`false`), else a seed drawn from operating-system entropy (`true`).
fn de_seed(options: &FitOptionsSpec) -> (u64, bool) {
    match options.seed {
        Some(seed) => (seed, false),
        None => (entropy_seed(), true),
    }
}

/// Indices of the `n` best candidates (lowest finite cost first; equal costs
/// in population order), at least one when any cost is finite.
///
/// # Errors
/// [`SolverError::GlobalFailure`] when no candidate has a finite cost.
fn ranked_candidates(costs: &[f64], n: usize) -> Result<Vec<usize>, SolverError> {
    let mut finite: Vec<usize> = (0..costs.len()).filter(|&i| costs[i].is_finite()).collect();
    if finite.is_empty() {
        return Err(SolverError::GlobalFailure(
            "all DE candidates diverged (NaN costs)".into(),
        ));
    }
    // INVARIANT: only finite costs are compared, so `total_cmp` orders them
    // as `<` does; the index breaks ties deterministically.
    finite.sort_by(|&a, &b| costs[a].total_cmp(&costs[b]).then(a.cmp(&b)));
    finite.truncate(n.max(1));
    Ok(finite)
}

/// `½ Σ (y/σ)²` over every finite term (σ = 1 without a sigma): the
/// objective of the zero model, the scale of the rounding error of an
/// objective, which [`undercuts`] allows for.
fn data_scale(datasets: &[MeasurementSpec]) -> f64 {
    datasets
        .iter()
        .flat_map(|ds| {
            ds.y.iter().enumerate().map(move |(j, &y)| {
                let s = ds
                    .sigma
                    .as_ref()
                    .and_then(|s| s.get(j))
                    .copied()
                    .unwrap_or(1.0);
                y / s
            })
        })
        .filter(|r| r.is_finite())
        .map(|r| 0.5 * r * r)
        .sum()
}

/// The tie margin of [`undercuts`]: for a sum of squares
/// `REFINE_TIE_REL · current + REFINE_TIE_ULPS · ε · data_scale`, for a deviance the same
/// relative change of the RSS, `REFINE_TIE_REL · n/2`, and
/// `REFINE_TIE_ULPS · ε · |current|`.
fn tie_margin(current: f64, rule: impl Into<Objective>) -> f64 {
    match rule.into() {
        Objective::SumOfSquares(scale) => {
            REFINE_TIE_REL * current + REFINE_TIE_ULPS * f64::EPSILON * scale
        }
        Objective::Deviance(points) => {
            REFINE_TIE_REL * 0.5 * points + REFINE_TIE_ULPS * f64::EPSILON * current.abs()
        }
    }
}

/// Whether a refinement with objective `candidate` replaces the current pick
/// with objective `current`: a finite objective beats a non-finite one, and
/// otherwise it must be lower by more than [`tie_margin`].
fn undercuts(candidate: f64, current: f64, rule: impl Into<Objective>) -> bool {
    if !candidate.is_finite() {
        return false;
    }
    if !current.is_finite() {
        return true;
    }
    candidate < current - tie_margin(current, rule)
}

/// Run `refine` from every start in order and pick one result. `refine`
/// returns the result, its objective and whether it is clean
/// ([`is_clean`]).
///
/// The pick is the clean result with the lowest objective; only when no
/// refinement is clean, the result with the lowest objective overall. Within
/// each of the two groups the lowest is meant in the sense of [`undercuts`]:
/// the earliest start wins unless a later one is lower by more than the tie
/// margin. A clean result is never displaced by another one, even a lower
/// one: a point where LM did not converge is not shown to be a minimum, and
/// a warned one is not a fit whose numbers stand. A start whose refinement
/// errors is skipped.
///
/// # Errors
/// The error of the first start when every refinement errors (or `starts` is
/// empty, which [`ranked_candidates`] rules out).
#[cfg(test)]
fn refine_best<S, R, I, F>(starts: I, mut refine: F, scale: f64) -> Result<(R, S), CoreError>
where
    I: IntoIterator<Item = S>,
    F: FnMut(&S) -> Result<(R, f64, bool), CoreError>,
{
    pick_refined(
        starts.into_iter().map(|start| {
            let refined = refine(&start);
            (start, refined)
        }),
        scale,
    )
    .map(|((result, _, _), start)| (result, start))
}

/// The pick of [`refine_best`] from refinements already run: each start with
/// its outcome, in rank order. The pick comes with its objective and whether it is clean.
///
/// # Errors
/// As [`refine_best`].
fn pick_refined<S, R, I>(
    refined: I,
    rule: impl Into<Objective>,
) -> Result<((R, f64, bool), S), CoreError>
where
    I: IntoIterator<Item = (S, Result<(R, f64, bool), CoreError>)>,
{
    let rule = rule.into();
    let lower = |best: &Option<(R, S, f64)>, objective: f64| {
        best.as_ref()
            .is_none_or(|(_, _, current)| undercuts(objective, *current, rule))
    };
    let mut clean: Option<(R, S, f64)> = None;
    let mut other: Option<(R, S, f64)> = None;
    let mut first_error: Option<CoreError> = None;
    for (start, outcome) in refined {
        match outcome {
            Ok((result, objective, true)) => {
                if lower(&clean, objective) {
                    clean = Some((result, start, objective));
                }
            }
            Ok((result, objective, false)) => {
                if lower(&other, objective) {
                    other = Some((result, start, objective));
                }
            }
            Err(e) => {
                first_error.get_or_insert(e);
            }
        }
    }
    let is_clean = clean.is_some();
    match (clean.or(other), first_error) {
        (Some((result, start, objective)), _) => Ok(((result, objective, is_clean), start)),
        (None, Some(e)) => Err(e),
        (None, None) => Err(SolverError::GlobalFailure("no DE candidate to refine".into()).into()),
    }
}

/// The cost the search minimises: the LM objective `½ Σ ((ŷ − y)/σ)²` at a
/// candidate (physical free values in `cg.free_keys` order, tied parameters
/// recomputed, nodes scoped to their datasets), evaluated on index buffers
/// without a per-candidate map. `cg` must come from
/// [`compile_scoped`] on the same `graph` and `datasets`. A candidate whose
/// residual cannot be evaluated (e.g. a coordinate layout the model rejects)
/// costs `f64::INFINITY`.
///
/// For [`Objective::Deviance`] it is half the deviance with the unknown noise
/// scales profiled out ([`WeightedObjective::profiled_cost`]).
///
/// # Errors
/// Returns [`CoreError`] when the objective cannot be built (see
/// [`WeightedObjective::new`]).
fn search_cost<'a>(
    cg: &'a CompiledGraph,
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    rule: impl Into<Objective>,
) -> Result<impl Fn(&[f64]) -> f64 + Send + 'a, CoreError> {
    let objective = RefCell::new(WeightedObjective::new(cg, graph, datasets)?);
    let rule = rule.into();
    Ok(move |params: &[f64]| {
        let mut objective = objective.borrow_mut();
        match rule {
            Objective::SumOfSquares(_) => objective.cost(params),
            Objective::Deviance(_) => objective.profiled_cost(params),
        }
    })
}

/// `(x_all, y_all, bounds)` — the combined data arrays plus the
/// per-free-parameter DE search bounds, as returned by [`compute_de_bounds`].
type DeBoundsData = (Vec<f64>, Vec<f64>, Vec<(f64, f64)>);

/// Build the combined `x`/`y` arrays of all datasets, and the
/// per-free-parameter DE search bounds.
///
/// Computing `x_all`/`y_all` here (rather than in `solve_global` directly) is
/// what lets unbounded parameters fall back to *data-aware* ranges rather
/// than a fixed ±10 window around the seed. Point-major (stride = n_dims) so
/// `evaluate_compiled` reads each point's full coordinate; 1-D reduces to the
/// old per-dataset `ds.x[0]` concatenation. Using only `ds.x[0]` broke any
/// n-D model (e.g. gaussian2d) under the global/DE path.
fn compute_de_bounds(
    graph: &FitGraphSpec,
    free: &[FreeParameter<'_>],
    datasets: &[MeasurementSpec],
) -> DeBoundsData {
    let x_all: Vec<f64> = datasets.iter().flat_map(point_major_x).collect();
    let y_all: Vec<f64> = datasets
        .iter()
        .flat_map(|ds| ds.y.iter().copied())
        .collect();

    let (x_min, x_max) = x_all
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        });
    let x_span = if x_max > x_min { x_max - x_min } else { 10.0 };
    let y_max_abs = y_all
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0_f64, |m, v| m.max(v.abs()));

    // Data-aware fallback for unbounded parameters: a `center` that may
    // roam to ±1e3 produces a flat off-domain model, so DE must explore the
    // observed x-range instead of a fixed window around the seed value.
    let interval = |p: &FreeParameter<'_>| {
        if let Some(room) = relation_room(graph, p.node, x_min, x_max, x_span, y_max_abs) {
            return de_search_interval((p.spec.min, p.spec.max), room);
        }
        let room = (p.name == "shift").then(|| shift_room(graph, p.node, datasets));
        let fallback = room.flatten().unwrap_or_else(|| {
            fallback_bounds(p.name, p.spec.value, x_min, x_max, x_span, y_max_abs)
        });
        de_search_interval((p.spec.min, p.spec.max), fallback)
    };
    let bounds = free.iter().map(interval).collect();

    (x_all, y_all, bounds)
}

/// Where to search for the hidden variable at `position` in `graph`, `None` for any other parameter: a
/// difference of at most the width of the range its parameters are searched in, or a ratio up to
/// ten times its start.
fn relation_room(
    graph: &FitGraphSpec,
    position: usize,
    x_min: f64,
    x_max: f64,
    x_span: f64,
    y_max_abs: f64,
) -> Option<(f64, f64)> {
    let first = graph.nodes.len() + graph.operators.len();
    let relation = graph.relations.get(position.checked_sub(first)?)?;
    let start = relation.hidden.as_ref()?.parameters.values().next()?.value;
    match relation.kind {
        RelationKind::Gap => {
            let name = spectrafit_graph::limited_quantity(relation);
            let (low, high) = fallback_bounds(name, start, x_min, x_max, x_span, y_max_abs);
            Some((low - high, high - low))
        }
        RelationKind::Ratio => Some((0.0, (10.0 * start).max(10.0))),
    }
}

/// The shifts of the `reference` at `position` in `graph` at which every point it acts on, and every place
/// an operator reads for one, lies inside its table. `None` for any other node, a table that goes
/// on outside, and data the table never covers.
pub(crate) fn shift_room(
    graph: &FitGraphSpec,
    position: usize,
    datasets: &[MeasurementSpec],
) -> Option<(f64, f64)> {
    let node = graph.nodes.get(position)?;
    let table = node.table.as_ref().filter(|t| !t.extrapolate)?;
    let own = |i: usize| datasets.len() < 2 || node.dataset_index.is_none_or(|d| d == i);
    let points = datasets.iter().enumerate().filter(|(i, _)| own(*i));
    let ends = points.filter_map(|(i, ds)| {
        let x = ds.x.first()?;
        spectrafit_graph::coordinates_read(graph, position, i, x)
    });
    let (first, last) = ends.reduce(|(lo, hi), (l, h)| (lo.min(l), hi.max(h)))?;
    let room = (last - table.x.last()?, first - table.x.first()?);
    (room.0 <= room.1).then_some(room)
}

/// The DE search interval of one free parameter, from its request bounds
/// `(min, max)` and its data-aware `fallback` range ([`fallback_bounds`]).
///
/// Rule: a finite request bound is its own side of the interval and an open
/// side takes the data-aware edge. The request wins over the data: when that
/// inverts the interval, the request interval lies entirely beyond the
/// data-aware range (a `min` above its upper edge, or a `max` below its lower
/// edge, the other side open), and the interval becomes the request bound
/// with the data-aware range's width on the open side, `[min, min + w]` or
/// `[max - w, max]` with `w = fallback.1 - fallback.0`, an overflowing side
/// capped at `±f64::MAX`. Intervals that are not inverted, a zero-width one
/// included, are returned unchanged. So every interval lies inside the
/// request bounds and has `lo <= hi`, which the DE clamp requires. Crossed
/// request bounds (`min > max`) pass through unchanged; the public entry
/// point [`crate::fit`] rejects them before any solver runs
/// ([`crate::check_bounds`]), so the search never sees them.
fn de_search_interval(request: (f64, f64), fallback: (f64, f64)) -> (f64, f64) {
    let (min, max) = request;
    let (fb_lo, fb_hi) = fallback;
    let lo = if min.is_finite() { min } else { fb_lo };
    let hi = if max.is_finite() { max } else { fb_hi };
    if lo <= hi {
        return (lo, hi);
    }
    let width = fb_hi - fb_lo;
    match (min.is_finite(), max.is_finite()) {
        (true, false) => (min, (min + width).min(f64::MAX)),
        (false, true) => ((max - width).max(-f64::MAX), max),
        _ => (lo, hi),
    }
}

/// The first population with its costs: the `given` rows as they are, or `pop_size` drawn ones
/// ([`init_population`]).
fn first_population<C: Fn(&[f64]) -> f64 + Send>(
    rng: &mut Rng,
    given: Option<&[Vec<f64>]>,
    bounds: &[(f64, f64)],
    pop_size: usize,
    search: &mut SearchCosts<C>,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let population = match given {
        Some(rows) => rows.to_vec(),
        None => init_population(rng, bounds, pop_size),
    };
    let costs = search.of_all(&population);
    (population, costs)
}

/// Uniformly sample `pop_size` candidate vectors within `bounds`.
///
/// RNG-order-sensitive: draws exactly `pop_size * bounds.len()` values from
/// `rng`, in row-major (candidate, then dimension) order — the same order the
/// DE main loop and its tests assume when reproducing a trajectory from a
/// fixed seed.
fn init_population(rng: &mut Rng, bounds: &[(f64, f64)], pop_size: usize) -> Vec<Vec<f64>> {
    (0..pop_size)
        .map(|_| {
            bounds
                .iter()
                .map(|&(lo, hi)| lo + (hi - lo) * rng.next_f64())
                .collect()
        })
        .collect()
}

/// The search cost of [`search_cost`], once for each thread that evaluates candidates: one of them has
/// buffers of its own, so no two threads can share it.
struct SearchCosts<C> {
    /// At least one.
    workers: Vec<C>,
}

impl<C: Fn(&[f64]) -> f64 + Send> SearchCosts<C> {
    fn new(workers: Vec<C>) -> Self {
        debug_assert!(!workers.is_empty());
        Self { workers }
    }

    /// The cost of one candidate, on the calling thread.
    fn of(&self, candidate: &[f64]) -> f64 {
        (self.workers[0])(candidate)
    }

    /// The costs of `candidates` in their order. Each worker takes one block of them, so which thread
    /// evaluates a candidate has no effect on its cost.
    fn of_all(&mut self, candidates: &[Vec<f64>]) -> Vec<f64> {
        if self.workers.len() == 1 {
            return candidates.iter().map(|c| self.of(c)).collect();
        }
        let block = candidates.len().div_ceil(self.workers.len()).max(1);
        let mut costs = vec![f64::INFINITY; candidates.len()];
        costs
            .par_chunks_mut(block)
            .zip(candidates.par_chunks(block))
            .zip(self.workers.par_iter_mut())
            .with_max_len(1)
            .for_each(|((costs, candidates), cost)| {
                spectrafit_graph::with_sequential(|| {
                    for (own, candidate) in costs.iter_mut().zip(candidates) {
                        *own = cost(candidate);
                    }
                });
            });
        costs
    }
}

/// The trial for candidate `i` of `population`, inside `bounds`.
///
/// RNG-order-sensitive: `pick3` (mutation), then the crossover draws (`j_rand`
/// plus one conditional draw per dimension, short-circuited). Reordering any of
/// this relative to `init_population`'s draws would change the entire
/// population trajectory even though the per-step logic is unchanged.
fn draw_trial(
    rng: &mut Rng,
    population: &[Vec<f64>],
    i: usize,
    bounds: &[(f64, f64)],
    config: &DeConfig,
) -> Vec<f64> {
    let n_free = bounds.len();
    // Pick 3 distinct indices ≠ i
    let (a, b, c) = pick3(rng, population.len(), i);

    // Mutant vector
    let mut trial: Vec<f64> = (0..n_free)
        .map(|j| population[a][j] + config.f_weight * (population[b][j] - population[c][j]))
        .collect();

    // Crossover
    let j_rand = (rng.next_f64() * n_free as f64) as usize;
    for j in 0..n_free {
        if j != j_rand && rng.next_f64() >= config.cr {
            trial[j] = population[i][j];
        }
        // Clamp to bounds
        let (lo, hi) = bounds[j];
        trial[j] = trial[j].clamp(lo, hi);
    }
    trial
}

/// Put every trial that costs less than its candidate in the place of it.
fn select(
    population: &mut [Vec<f64>],
    costs: &mut [f64],
    trials: Vec<Vec<f64>>,
    trial_costs: Vec<f64>,
) {
    #[cfg(test)]
    tests::SELECTIONS.with(|n| n.set(n.get() + 1));
    let own = population.iter_mut().zip(costs);
    for ((candidate, cost), (trial, trial_cost)) in own.zip(trials.into_iter().zip(trial_costs)) {
        if trial_cost < *cost {
            (*candidate, *cost) = (trial, trial_cost);
        }
    }
}

/// Run the DE/rand/1/bin main loop in place over `population`/`costs`.
///
/// Each generation draws its trials candidate by candidate ([`draw_trial`]). With
/// [`DeUpdate::Immediate`] each is evaluated and compared before the next is drawn, and so can
/// already be made from its predecessors. With [`DeUpdate::Generational`] all are drawn from the population
/// before the generation, then evaluated on the threads of `search`, then compared once
/// ([`select`]).
///
/// Early-stop guards: never quit before exploring `min_gen` generations, and
/// require several consecutive stalls of *relative* improvement afterwards.
/// The previous absolute `|Δcost| < tol` test exited after ~1 generation on a
/// degenerate start where every candidate was equally (finitely) bad.
/// Explore at least `max_gen/10` generations (floor 20) before honouring an
/// early-stop. This both escapes the degenerate flat start and pushes past
/// the early plateaus that multimodal surrogates (rastrigin/griewank) exhibit
/// before reaching the good basin; a too-low floor stops at the first plateau.
///
/// Returns the number of generations actually run.
fn run_de_evolution<C: Fn(&[f64]) -> f64 + Send>(
    rng: &mut Rng,
    population: &mut [Vec<f64>],
    costs: &mut [f64],
    bounds: &[(f64, f64)],
    config: &DeConfig,
    rule: Objective,
    search: &mut SearchCosts<C>,
) -> usize {
    let mut best_cost = costs.iter().cloned().fold(f64::INFINITY, f64::min);

    let min_gen = (config.max_gen / 10).max(20);
    let mut stall = 0usize;
    let mut gens_run = 0usize;

    for gen in 0..config.max_gen {
        gens_run = gen + 1;
        let prev_best = best_cost;

        match config.update {
            DeUpdate::Immediate => {
                for i in 0..population.len() {
                    let trial = draw_trial(rng, population, i, bounds, config);
                    let trial_cost = search.of(&trial);
                    if trial_cost < costs[i] {
                        costs[i] = trial_cost;
                        population[i] = trial;
                    }
                }
            }
            DeUpdate::Generational => {
                let trials: Vec<Vec<f64>> = (0..population.len())
                    .map(|i| draw_trial(rng, population, i, bounds, config))
                    .collect();
                let trial_costs = search.of_all(&trials);
                select(population, costs, trials, trial_costs);
            }
        }

        best_cost = costs.iter().cloned().fold(f64::INFINITY, f64::min);
        if rule.relative_change(prev_best, best_cost) < config.tol {
            stall += 1;
        } else {
            stall = 0;
        }
        if gen + 1 >= min_gen && stall >= 5 {
            break;
        }
    }

    gens_run
}

/// Clone `graph`, seeding each free parameter from `best_params` and widening
/// any still-unbounded min/max to the data-aware `bounds` DE searched.
///
/// The start of stage 1 of [`refine_two_stage`]: its LM refinement stays in
/// the data-aware range DE explored, so an originally-unbounded parameter
/// cannot diverge off-domain there (e.g. a Gaussian centre shooting to
/// 1e216). Only a refinement held on an open edge of that range continues
/// beyond it, in stage 2. User-supplied finite bounds are left untouched. The
/// widened bounds are internal to the search: the result reports the
/// request's bounds.
fn seed_refined_graph(
    graph: &FitGraphSpec,
    cg: &CompiledGraph,
    best_params: &[f64],
    bounds: &[(f64, f64)],
) -> FitGraphSpec {
    let mut refined_graph = crate::multistart::with_free_values(graph, &cg.free_keys, best_params);
    for (&(node, param), &(lo, hi)) in cg.free_slots.iter().zip(bounds) {
        let name = &cg.nodes[node].param_names[param];
        let parameters = refined_graph
            .parameter_sets_mut()
            .nth(node)
            .map(|(_, all)| all);
        if let Some(pspec) = parameters.and_then(|p| p.get_mut(name)) {
            if !pspec.min.is_finite() {
                pspec.min = lo;
            }
            if !pspec.max.is_finite() {
                pspec.max = hi;
            }
        }
    }
    refined_graph
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

/// Largest size of a correlation the search tries, the same as the bounds the Python factory sets.
const MAX_CORRELATION: f64 = 1.0 - 1e-6;

/// Data-aware fallback bounds for a parameter whose user min/max is non-finite.
///
/// The DE population is seeded uniformly inside these bounds, so they must keep
/// candidates inside the region where the model is non-degenerate:
/// * `center`-like params are clamped to the observed x-range.
/// * `amplitude`/`height` params span `[min(0, seed), ~4·max|y|]`.
/// * width-like params (`sigma`/`gamma`/`width`) stay positive and bounded by
///   the data span.
/// * everything else gets a span-scaled window around the seed.
pub(crate) fn fallback_bounds(
    param: &str,
    value: f64,
    x_min: f64,
    x_max: f64,
    x_span: f64,
    y_max_abs: f64,
) -> (f64, f64) {
    let lname = param.to_ascii_lowercase();
    if lname.contains("center") || lname.contains("position") {
        if x_max > x_min {
            (x_min, x_max)
        } else {
            (value - x_span, value + x_span)
        }
    } else if lname.contains("amplitude") || lname.contains("height") {
        let cap = (4.0 * y_max_abs).max(value.abs() * 2.0).max(1.0);
        (0.0_f64.min(value), cap)
    } else if lname.contains("sigma") || lname.contains("gamma") || lname.contains("width") {
        (1e-6, x_span.max(value.abs() * 4.0).max(1e-3))
    } else if lname == "rho" {
        // A correlation. At 1 and beyond the peak does not exist and every candidate is lost.
        (-MAX_CORRELATION, MAX_CORRELATION)
    } else if lname == "x_half" {
        // A position that has to be positive.
        let high = x_max.max(value.abs() * 2.0).max(1e-3);
        (x_min.clamp(1e-6 * high, high), high)
    } else {
        let pad = (2.0 * x_span).max(value.abs() * 2.0).max(10.0);
        (value - pad, value + pad)
    }
}

/// Pick three distinct indices in `[0, n)`, all ≠ `exclude`.
fn pick3(rng: &mut Rng, n: usize, exclude: usize) -> (usize, usize, usize) {
    let mut indices: Vec<usize> = (0..n).filter(|&i| i != exclude).collect();
    // Partial Fisher-Yates shuffle to get 3 distinct values
    for i in 0..3.min(indices.len()) {
        let j = i + (rng.next_f64() * (indices.len() - i) as f64) as usize;
        indices.swap(i, j);
    }
    (
        indices[0 % indices.len()],
        indices[1 % indices.len()],
        indices[2 % indices.len()],
    )
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::free_parameters::named;
    use std::collections::HashMap;

    use spectrafit_types::{ModelNodeSpec, ModelTypeStr, ParameterSpec, ResultWarningSpec};

    thread_local! {
        /// How often this thread has run [`select`].
        pub(super) static SELECTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    /// The generational search draws all trials of a generation before it evaluates the first, evaluates
    /// them on several threads and compares them once, on the thread that draws.
    #[test]
    fn global_draws_precede_evaluations() {
        use std::sync::atomic::Ordering;
        use std::sync::Mutex;

        const THREADS: usize = 8;
        const CANDIDATES: usize = 90;
        const GENERATIONS: usize = 4;
        let bounds = [(-1.0, 1.0); 6];
        // What each evaluation saw: the draws made so far, its thread and its candidate.
        type Evaluation = (u64, Option<usize>, Vec<f64>);
        let seen: Mutex<Vec<Evaluation>> = Mutex::default();
        let mut rng = make_rng(DE_RNG, 42);
        let mut population = init_population(&mut rng, &bounds, CANDIDATES);
        let drawn = rng.watch.clone();
        let sphere = |p: &[f64]| p.iter().map(|v| v * v).sum::<f64>();
        let cost = |p: &[f64]| {
            let entry = (
                drawn.load(Ordering::SeqCst),
                rayon::current_thread_index(),
                p.to_vec(),
            );
            seen.lock().expect("lock").push(entry);
            std::thread::sleep(std::time::Duration::from_millis(1));
            sphere(p)
        };
        let mut costs: Vec<f64> = population.iter().map(|p| sphere(p)).collect();
        let first = population.clone();
        let mut search = SearchCosts::new(vec![&cost; THREADS]);
        let config = DeConfig {
            max_gen: GENERATIONS,
            update: DeUpdate::Generational,
            ..DeConfig::default()
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(THREADS)
            .build()
            .expect("pool");
        let (ran, selections) = pool.install(|| {
            let before = SELECTIONS.with(std::cell::Cell::get);
            let ran = run_de_evolution(
                &mut rng,
                &mut population,
                &mut costs,
                &bounds,
                &config,
                Objective::SumOfSquares(0.0),
                &mut search,
            );
            (ran, SELECTIONS.with(std::cell::Cell::get) - before)
        });
        assert_eq!((ran, selections), (GENERATIONS, GENERATIONS));

        // The same search worked out step by step, from the draws alone.
        let mut rng = make_rng(DE_RNG, 42);
        let mut expected = init_population(&mut rng, &bounds, CANDIDATES);
        assert_eq!(expected, first);
        let seen = seen.into_inner().expect("lock");
        assert_eq!(seen.len(), GENERATIONS * CANDIDATES);
        for (g, evaluations) in seen.chunks(CANDIDATES).enumerate() {
            let before = expected.clone();
            let trials: Vec<Vec<f64>> = (0..CANDIDATES)
                .map(|i| draw_trial(&mut rng, &before, i, &bounds, &config))
                .collect();
            let draws = evaluations.iter().map(|(draws, _, _)| *draws);
            assert!(
                draws.clone().all(|d| d == rng.draws()),
                "generation {g}: evaluations after {:?} draws, not all {}",
                draws.collect::<std::collections::BTreeSet<_>>(),
                rng.draws()
            );
            let threads: std::collections::BTreeSet<_> =
                evaluations.iter().map(|(_, thread, _)| *thread).collect();
            assert!(
                threads.len() >= 2 && !threads.contains(&None),
                "{threads:?}"
            );
            let sorted = |mut rows: Vec<Vec<f64>>| {
                rows.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
                rows
            };
            let evaluated = evaluations.iter().map(|(_, _, p)| p.clone()).collect();
            assert_eq!(sorted(evaluated), sorted(trials.clone()), "generation {g}");
            for (own, trial) in expected.iter_mut().zip(trials) {
                if sphere(&trial) < sphere(own) {
                    *own = trial;
                }
            }
        }
        assert_eq!(population, expected);
        assert_eq!(
            costs,
            expected.iter().map(|p| sphere(p)).collect::<Vec<_>>()
        );
    }

    /// A given population is evaluated as it is, row by row, before the first draw, and the first
    /// generation is made from it.
    #[test]
    fn a_given_population_is_the_first_generation() {
        use std::sync::atomic::Ordering;

        let (graph, datasets) = one_bounded_peak();
        let cg = compile_scoped(&graph, &datasets).expect("compile");
        let free = free_parameters(&cg, &graph).expect("free");
        let (_, _, bounds) = compute_de_bounds(&graph, &free, &datasets);
        let rows = init_population(&mut make_rng(DE_RNG, 99), &bounds, 7);
        let mut rng = make_rng(DE_RNG, 42);
        let drawn = rng.watch.clone();
        let evaluated = std::sync::Mutex::new(Vec::new());
        let cost = search_cost(&cg, &graph, &datasets, 0.0).expect("objective");
        let recording = |p: &[f64]| {
            let entry = (drawn.load(Ordering::SeqCst), p.to_vec());
            evaluated.lock().expect("lock").push(entry);
            p.iter().map(|v| v * v).sum::<f64>()
        };
        let mut recorder = SearchCosts::new(vec![recording]);
        let (used, costs) = first_population(&mut rng, Some(&rows), &bounds, 7, &mut recorder);
        assert_eq!(used, rows);
        let expected: Vec<f64> = rows.iter().map(|p| p.iter().map(|v| v * v).sum()).collect();
        assert_eq!(costs, expected);
        let evaluated = evaluated.into_inner().expect("lock");
        assert_eq!(
            evaluated,
            rows.iter().map(|p| (0, p.clone())).collect::<Vec<_>>()
        );
        // With the cost of the fit: the sum of squares of the model at each row, worked out here.
        let mut search = SearchCosts::new(vec![cost]);
        let (_, costs) = first_population(&mut rng, Some(&rows), &bounds, 7, &mut search);
        for (row, cost) in rows.iter().zip(&costs) {
            let at = |name: &str| {
                row[cg
                    .free_keys
                    .iter()
                    .position(|k| k.ends_with(name))
                    .expect("key")]
            };
            let (a, c, s) = (at("amplitude"), at("center"), at("sigma"));
            let ds = &datasets[0];
            let sum: f64 = (0..ds.y.len())
                .map(|i| {
                    let z = (ds.x[0][i] - c) / s;
                    let weight = ds.sigma.as_ref().map_or(1.0, |s| s[i]);
                    ((a * (-0.5 * z * z).exp() - ds.y[i]) / weight).powi(2)
                })
                .sum();
            assert!(
                (cost - 0.5 * sum).abs() <= 1e-12 * sum,
                "{cost} against {}",
                0.5 * sum
            );
        }
    }

    /// Without request bounds the search stays where these parameters have a curve.
    #[test]
    fn correlation_and_half_position_stay_in_their_domain() {
        let (low, high) = fallback_bounds("rho", 0.3, -5.0, 5.0, 10.0, 2.0);
        assert!(low > -1.0 && high < 1.0 && low < -0.99 && high > 0.99);
        let (low, high) = fallback_bounds("x_half", 1.5, -5.0, 5.0, 10.0, 2.0);
        assert!(low > 0.0 && low < 1e-3 && high == 5.0);
        assert_eq!(
            fallback_bounds("x_half", 1.5, 0.5, 5.0, 4.5, 2.0),
            (0.5, 5.0)
        );
    }

    #[test]
    fn lcg64_range() {
        let mut rng = make_rng(DE_RNG, 42);
        for _ in 0..1000 {
            let v = rng.next_f64();
            assert!((0.0..1.0).contains(&v), "LCG out of range: {v}");
        }
    }

    #[test]
    fn pick3_distinct() {
        let mut rng = make_rng(DE_RNG, 1);
        for exclude in 0..10 {
            let (a, b, c) = pick3(&mut rng, 10, exclude);
            assert_ne!(a, exclude);
            assert_ne!(b, exclude);
            assert_ne!(c, exclude);
            assert!(a < 10 && b < 10 && c < 10);
        }
    }

    #[test]
    fn de_recovers_gaussian() {
        use spectrafit_types::{
            FitGraphSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec,
        };

        let (true_a, true_c, true_s) = (5.0_f64, 1.0_f64, 0.5_f64);
        let n = 60usize;
        let x: Vec<f64> = (0..n)
            .map(|i| -2.0 + 6.0 * i as f64 / (n - 1) as f64)
            .collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| true_a * (-(xi - true_c).powi(2) / (2.0 * true_s * true_s)).exp())
            .collect();

        let mut params = HashMap::new();
        params.insert(
            "amplitude".into(),
            ParameterSpec {
                value: 1.0,
                min: 0.0,
                max: 10.0,
                vary: true,
                expr: None,
                scale: None,
            },
        );
        params.insert(
            "center".into(),
            ParameterSpec {
                value: 0.0,
                min: -3.0,
                max: 3.0,
                vary: true,
                expr: None,
                scale: None,
            },
        );
        params.insert(
            "sigma".into(),
            ParameterSpec {
                value: 2.0,
                min: 0.01,
                max: 5.0,
                vary: true,
                expr: None,
                scale: None,
            },
        );

        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "g1".into(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let dataset = MeasurementSpec {
            schema_version: None,
            x: vec![x],
            y,
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        let options = FitOptionsSpec {
            schema_version: None,
            solver: "global".into(),
            seed: Some(42),
            max_iterations: 200,
            tolerance: 1e-8,
            delta0: None,
            max_delta: None,
            eta: None,
            ..Default::default()
        };

        let cfg = DeConfig {
            pop_size: 50,
            max_gen: 200,
            ..Default::default()
        };
        let result =
            solve_global(&graph, vec![dataset], &options, cfg).expect("DE should not error");

        let a = result.parameters["g1.amplitude"].value;
        let c = result.parameters["g1.center"].value;
        let s = result.parameters["g1.sigma"].value;
        // Tolerances are looser than LM because the global search seeds LM, which
        // then refines; the combined result should converge to <5% for clean data.
        assert!((a - true_a).abs() / true_a < 0.05, "amplitude: {a}");
        assert!((c - true_c).abs() < 0.05, "center: {c}");
        assert!((s - true_s).abs() / true_s < 0.05, "sigma: {s}");
        // The global path must surface its DE search effort: n_iter counts only
        // the post-DE LM refinement, so n_de_generations is how a caller sees
        // that DE actually ran.
        assert!(
            result.n_de_generations.unwrap_or(0) > 0,
            "global fit must report DE generations, got {:?}",
            result.n_de_generations
        );
    }

    #[test]
    fn fallback_bounds_center_uses_data_range() {
        // Unbounded center must fall back to the observed x-range, not seed±10.
        let (lo, hi) = fallback_bounds("center", 0.0, -5.0, 5.0, 10.0, 3.0);
        assert_eq!((lo, hi), (-5.0, 5.0));
    }

    #[test]
    fn de_starts_with_unbounded_centers() {
        // Regression: a two-Gaussian basis with *unbounded* centers (the case
        // the pathological benchmark uses) used to come out flat because DE
        // seeded centers in [seed-10, seed+10] and exited after ~1 generation.
        use spectrafit_types::{
            FitGraphSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec,
        };

        // Bimodal target: two well-separated Gaussians on x ∈ [-6, 6].
        let n = 120usize;
        let x: Vec<f64> = (0..n)
            .map(|i| -6.0 + 12.0 * i as f64 / (n - 1) as f64)
            .collect();
        let g = |xi: f64, a: f64, c: f64, s: f64| a * (-(xi - c).powi(2) / (2.0 * s * s)).exp();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| g(xi, 4.0, -2.5, 0.7) + g(xi, 3.0, 2.5, 0.7))
            .collect();

        let unbounded_center = |c0: f64| ParameterSpec {
            value: c0,
            min: f64::NEG_INFINITY,
            max: f64::INFINITY,
            vary: true,
            expr: None,
            scale: None,
        };
        let bounded = |v: f64, lo: f64, hi: f64| ParameterSpec {
            value: v,
            min: lo,
            max: hi,
            vary: true,
            expr: None,
            scale: None,
        };
        let make_node = |id: &str, c0: f64| {
            let mut params = HashMap::new();
            params.insert("amplitude".into(), bounded(1.0, 0.0, 20.0));
            params.insert("center".into(), unbounded_center(c0));
            params.insert("sigma".into(), bounded(1.0, 1e-3, 5.0));
            ModelNodeSpec {
                shared: Default::default(),
                id: id.into(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }
        };

        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![make_node("p1", -1.0), make_node("p2", 1.0)],
            expr_edges: vec![],
        };
        let dataset = MeasurementSpec {
            schema_version: None,
            x: vec![x],
            y: y.clone(),
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        let options = FitOptionsSpec {
            schema_version: None,
            solver: "global".into(),
            seed: Some(42),
            max_iterations: 300,
            tolerance: 1e-8,
            delta0: None,
            max_delta: None,
            eta: None,
            ..Default::default()
        };

        let result = solve_global(&graph, vec![dataset], &options, DeConfig::default())
            .expect("DE should not error");

        // The fit must actually move off the seed and reduce residuals — a flat
        // off-domain result would leave a near-zero model and a huge SSR.
        let centers = [
            result.parameters["p1.center"].value,
            result.parameters["p2.center"].value,
        ];
        assert!(
            centers.iter().all(|c| (-6.0..=6.0).contains(c)),
            "centers escaped data domain: {centers:?}"
        );
        // SSR of a flat (all-zero) model is Σy². The fit must be far below that.
        let ssr_flat: f64 = y.iter().map(|v| v * v).sum();
        let ssr_fit: f64 = result
            .best_fit
            .iter()
            .zip(y.iter())
            .map(|(p, o)| (p - o).powi(2))
            .sum();
        // Regression guard: the previous bug left the model flat/off-domain so
        // SSR stayed ≈ Σy². The fix must make DE explore and substantially
        // reduce residuals (this asserts "DE starts and improves", not global
        // optimality — solver tuning is measured separately by the benchmark).
        assert!(
            ssr_fit < 0.5 * ssr_flat,
            "fit did not improve: ssr_fit={ssr_fit}, ssr_flat={ssr_flat}"
        );
    }

    #[test]
    fn solve_global_with_zero_free_params_delegates_to_lm() {
        // n_free == 0 must short-circuit straight to LM without ever entering
        // the DE loop; `n_de_generations` is only set on the DE path (after
        // `run_de_evolution`), so it staying `None` here is the observable
        // proof that the shortcut fired instead of running DE with an empty
        // population.
        use spectrafit_types::{
            FitGraphSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec,
        };

        let mut params = HashMap::new();
        params.insert(
            "amplitude".into(),
            ParameterSpec {
                value: 2.0,
                min: f64::NEG_INFINITY,
                max: f64::INFINITY,
                vary: false,
                expr: None,
                scale: None,
            },
        );
        params.insert(
            "center".into(),
            ParameterSpec {
                value: 0.0,
                min: f64::NEG_INFINITY,
                max: f64::INFINITY,
                vary: false,
                expr: None,
                scale: None,
            },
        );
        params.insert(
            "sigma".into(),
            ParameterSpec {
                value: 1.0,
                min: f64::NEG_INFINITY,
                max: f64::INFINITY,
                vary: false,
                expr: None,
                scale: None,
            },
        );

        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "g1".into(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let x: Vec<f64> = (0..10).map(|i| i as f64 * 0.5 - 2.5).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| 2.0 * (-(xi).powi(2) / 2.0).exp())
            .collect();
        let dataset = MeasurementSpec {
            schema_version: None,
            x: vec![x],
            y,
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        let options = FitOptionsSpec {
            schema_version: None,
            solver: "global".into(),
            seed: Some(42),
            max_iterations: 50,
            tolerance: 1e-8,
            delta0: None,
            max_delta: None,
            eta: None,
            ..Default::default()
        };

        let result = solve_global(&graph, vec![dataset], &options, DeConfig::default())
            .expect("zero-free-param fit should delegate to LM and succeed");

        assert!(
            result.n_de_generations.is_none(),
            "expected the DE shortcut (n_free == 0) to skip run_de_evolution \
             entirely, got n_de_generations = {:?}",
            result.n_de_generations
        );
    }

    #[test]
    fn de_cost_fn_scores_length_mismatch_as_infinity() {
        // A dataset whose x/y lengths disagree: the residual evaluation of
        // the search cost refuses the shape, and the candidate must be scored
        // as diverged (`INFINITY`) rather than given a truncated, finite
        // cost. With every candidate scoring infinite,
        // `ranked_candidates` must find nothing finite and error out.
        use spectrafit_types::{
            FitGraphSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec,
        };

        let mut params = HashMap::new();
        params.insert(
            "amplitude".into(),
            ParameterSpec {
                value: 1.0,
                min: 0.0,
                max: 10.0,
                vary: true,
                expr: None,
                scale: None,
            },
        );
        params.insert(
            "center".into(),
            ParameterSpec {
                value: 0.0,
                min: -5.0,
                max: 5.0,
                vary: true,
                expr: None,
                scale: None,
            },
        );
        params.insert(
            "sigma".into(),
            ParameterSpec {
                value: 1.0,
                min: 0.1,
                max: 5.0,
                vary: true,
                expr: None,
                scale: None,
            },
        );

        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "g1".into(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        // x has 10 points but y only has 8 (Gaussian is 1-D, so any x length
        // is a valid layout): the model has 10 values for 8 observations.
        let x: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let y: Vec<f64> = (0..8).map(|i| i as f64).collect();
        let dataset = MeasurementSpec {
            schema_version: None,
            x: vec![x],
            y,
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        let options = FitOptionsSpec {
            schema_version: None,
            solver: "global".into(),
            seed: Some(42),
            max_iterations: 20,
            tolerance: 1e-8,
            delta0: None,
            max_delta: None,
            eta: None,
            ..Default::default()
        };
        let cfg = DeConfig {
            pop_size: 4,
            max_gen: 2,
            ..Default::default()
        };

        let err = solve_global(&graph, vec![dataset], &options, cfg)
            .expect_err("every candidate must score INFINITY and fail to select a best one");
        assert!(
            err.to_string().contains("diverged"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn de_cost_fn_scores_eval_error_as_infinity() {
        // Force the model evaluation itself to fail (not just a length
        // mismatch): a Gaussian2D node fixes the graph's coordinate
        // dimensionality at 2, but the dataset supplies a single 1-D `x`
        // array, so the flattened `x_all` length (5) is not a multiple of 2.
        // The cost must score this as `f64::INFINITY` rather than
        // propagating the error out of the DE loop.
        use spectrafit_types::{
            FitGraphSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec,
        };

        let free = |v: f64, lo: f64, hi: f64| ParameterSpec {
            value: v,
            min: lo,
            max: hi,
            vary: true,
            expr: None,
            scale: None,
        };
        let mut params = HashMap::new();
        params.insert("amplitude".into(), free(1.0, 0.0, 10.0));
        params.insert("center_x".into(), free(0.0, -5.0, 5.0));
        params.insert("center_y".into(), free(0.0, -5.0, 5.0));
        params.insert("sigma_x".into(), free(1.0, 0.1, 5.0));
        params.insert("sigma_y".into(), free(1.0, 0.1, 5.0));

        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "g2".into(),
                model_type: ModelTypeStr::Gaussian2D,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        // Single 1-D x array of length 5 → x_all.len() == 5, which is not a
        // multiple of the graph's n_dims == 2 (fixed by Gaussian2D).
        let x: Vec<f64> = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        let y: Vec<f64> = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        let dataset = MeasurementSpec {
            schema_version: None,
            x: vec![x],
            y,
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        let options = FitOptionsSpec {
            schema_version: None,
            solver: "global".into(),
            seed: Some(42),
            max_iterations: 20,
            tolerance: 1e-8,
            delta0: None,
            max_delta: None,
            eta: None,
            ..Default::default()
        };
        let cfg = DeConfig {
            pop_size: 4,
            max_gen: 2,
            ..Default::default()
        };

        let err = solve_global(&graph, vec![dataset], &options, cfg)
            .expect_err("a stride-mismatched x buffer must diverge every candidate");
        assert!(
            err.to_string().contains("diverged"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn seed_refined_graph_leaves_non_free_params_untouched() {
        // A node can mix free and fixed parameters; the loop must only seed
        // (and widen bounds for) the ones present in `free_keys`, leaving
        // every other parameter's value/min/max exactly as supplied.
        use spectrafit_types::{FitGraphSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec};

        let mut params = HashMap::new();
        params.insert(
            "amplitude".into(),
            ParameterSpec {
                value: 1.0,
                min: f64::NEG_INFINITY,
                max: f64::INFINITY,
                vary: true,
                expr: None,
                scale: None,
            },
        );
        params.insert(
            "center".into(),
            ParameterSpec {
                value: 2.5,
                min: 0.0,
                max: 5.0,
                vary: false,
                expr: None,
                scale: None,
            },
        );
        params.insert(
            "sigma".into(),
            ParameterSpec {
                value: 1.0,
                min: 0.1,
                max: 9.0,
                vary: false,
                expr: None,
                scale: None,
            },
        );
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "g1".into(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let cg = CompiledGraph::compile(&graph).expect("compile");
        assert_eq!(cg.free_keys, ["g1.amplitude"]);

        let refined = seed_refined_graph(&graph, &cg, &[9.0], &[(0.0, 20.0)]);
        let node = &refined.nodes[0];

        let amplitude = &node.parameters["amplitude"];
        assert_eq!(amplitude.value, 9.0, "free param must be seeded");
        assert_eq!(amplitude.min, 0.0, "unbounded min must widen to DE bounds");
        assert_eq!(amplitude.max, 20.0, "unbounded max must widen to DE bounds");

        let center = &node.parameters["center"];
        assert_eq!(center.value, 2.5, "non-free param value must be untouched");
        assert_eq!(center.min, 0.0, "non-free param min must be untouched");
        assert_eq!(center.max, 5.0, "non-free param max must be untouched");
    }

    #[test]
    fn fallback_bounds_center_degenerate_range_uses_seed_span() {
        // x_max <= x_min (a degenerate/empty observed range) must fall back
        // to a seed-centered window rather than the empty/backwards data
        // range.
        let (lo, hi) = fallback_bounds("center", 3.0, 5.0, 5.0, 2.0, 1.0);
        assert_eq!((lo, hi), (1.0, 5.0));
    }

    #[test]
    fn fallback_bounds_generic_param_uses_seed_span() {
        // A param name matching none of the known keywords (center/position/
        // amplitude/height/sigma/gamma/width) must fall back to the generic
        // span-scaled window around the seed value.
        let (lo, hi) = fallback_bounds("offset", 4.0, -1.0, 1.0, 2.0, 10.0);
        // pad = max(2*x_span, |value|*2, 10.0) = max(4.0, 8.0, 10.0) = 10.0
        assert_eq!((lo, hi), (-6.0, 14.0));
    }

    // ── The search cost is the LM objective ─────────────────────────────────
    //
    // Each fixture exercises one thing the earlier cost (Σ (ŷ − y)² of the
    // unscoped graph with tied targets at their placeholders) left out: σ
    // weights, a tied parameter, dataset scoping. The reference is the LM
    // driver itself: a `lm` fit started at a point records the objective at
    // that point as `cost_history[0]`.

    fn objective_param(value: f64, min: f64, max: f64, vary: bool) -> ParameterSpec {
        ParameterSpec {
            value,
            min,
            max,
            vary,
            expr: None,
            scale: None,
        }
    }

    fn objective_peak(
        id: &str,
        params: [(&str, ParameterSpec); 3],
        dataset_index: Option<usize>,
    ) -> ModelNodeSpec {
        ModelNodeSpec {
            shared: Default::default(),
            id: id.into(),
            model_type: ModelTypeStr::Gaussian,
            dataset_index,
            parameters: params
                .into_iter()
                .map(|(k, p)| (k.to_string(), p))
                .collect(),
            table: None,
        }
    }

    fn objective_data(
        n: usize,
        lo: f64,
        hi: f64,
        sigma: bool,
        peaks: &[(f64, f64, f64)],
    ) -> MeasurementSpec {
        let x: Vec<f64> = (0..n)
            .map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64)
            .collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &xi)| {
                let clean: f64 = peaks
                    .iter()
                    .map(|&(a, c, s)| a * (-(xi - c).powi(2) / (2.0 * s * s)).exp())
                    .sum();
                clean + 0.01 * ((i as f64 * 12.9898).sin() * 43758.5453).fract()
            })
            .collect();
        MeasurementSpec {
            schema_version: None,
            sigma: sigma.then(|| (0..n).map(|i| 0.05 + 0.02 * (i % 5) as f64).collect()),
            x: vec![x],
            y,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        }
    }

    /// One unbounded peak with per-point σ.
    fn sigma_weighted_peak() -> (FitGraphSpec, Vec<MeasurementSpec>) {
        let free = |v: f64| objective_param(v, f64::NEG_INFINITY, f64::INFINITY, true);
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![objective_peak(
                "p",
                [
                    ("amplitude", free(2.0)),
                    ("center", free(0.3)),
                    ("sigma", free(0.9)),
                ],
                None,
            )],
            expr_edges: vec![],
        };
        (
            graph,
            vec![objective_data(81, -4.0, 4.0, true, &[(3.0, 0.5, 0.7)])],
        )
    }

    /// Two bounded peaks, the second amplitude tied to half the first.
    fn tied_two_peaks() -> (FitGraphSpec, Vec<MeasurementSpec>) {
        let b = |v: f64, lo: f64, hi: f64| objective_param(v, lo, hi, true);
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![
                objective_peak(
                    "a",
                    [
                        ("amplitude", b(3.0, 0.0, 10.0)),
                        ("center", b(-1.5, -4.0, 4.0)),
                        ("sigma", b(0.6, 0.1, 3.0)),
                    ],
                    None,
                ),
                objective_peak(
                    "b",
                    [
                        (
                            "amplitude",
                            objective_param(0.0, f64::NEG_INFINITY, f64::INFINITY, false),
                        ),
                        ("center", b(1.5, -4.0, 4.0)),
                        ("sigma", b(0.6, 0.1, 3.0)),
                    ],
                    None,
                ),
            ],
            expr_edges: vec![spectrafit_types::ExprEdge {
                target_node: "b".into(),
                target_param: "amplitude".into(),
                expression: "0.5 * a.amplitude".into(),
            }],
        };
        let data = objective_data(101, -4.0, 4.0, false, &[(4.0, -1.2, 0.5), (2.0, 1.8, 0.7)]);
        (graph, vec![data])
    }

    /// Two datasets, one peak local to each (the dataset-scoping
    /// reproduction: two Gaussians with `dataset_index` 0 and 1, 50 points
    /// each).
    fn scoped_two_datasets() -> (FitGraphSpec, Vec<MeasurementSpec>) {
        let b = |v: f64, lo: f64, hi: f64| objective_param(v, lo, hi, true);
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![
                objective_peak(
                    "d0",
                    [
                        ("amplitude", b(0.8, 0.0, 5.0)),
                        ("center", b(-0.5, -3.0, 3.0)),
                        ("sigma", b(0.9, 0.1, 3.0)),
                    ],
                    Some(0),
                ),
                objective_peak(
                    "d1",
                    [
                        ("amplitude", b(1.2, 0.0, 5.0)),
                        ("center", b(0.4, -3.0, 3.0)),
                        ("sigma", b(0.7, 0.1, 3.0)),
                    ],
                    Some(1),
                ),
            ],
            expr_edges: vec![],
        };
        let data = vec![
            objective_data(50, -3.0, 3.0, false, &[(1.0, -0.6, 0.8)]),
            objective_data(50, -3.0, 3.0, false, &[(1.0, 0.7, 0.6)]),
        ];
        (graph, data)
    }

    /// All three at once: scoped datasets with σ and a tie across them.
    fn scoped_tied_weighted() -> (FitGraphSpec, Vec<MeasurementSpec>) {
        let (mut graph, _) = scoped_two_datasets();
        graph.nodes[1].parameters.insert(
            "sigma".into(),
            objective_param(0.0, f64::NEG_INFINITY, f64::INFINITY, false),
        );
        graph.expr_edges.push(spectrafit_types::ExprEdge {
            target_node: "d1".into(),
            target_param: "sigma".into(),
            expression: "0.8 * d0.sigma".into(),
        });
        let data = vec![
            objective_data(50, -3.0, 3.0, true, &[(1.0, -0.6, 0.8)]),
            objective_data(60, -3.0, 3.0, true, &[(1.0, 0.7, 0.64)]),
        ];
        (graph, data)
    }

    fn objective_fixtures() -> Vec<(&'static str, FitGraphSpec, Vec<MeasurementSpec>)> {
        let mut out = Vec::new();
        for (name, (g, d)) in [
            ("sigma_weighted_peak", sigma_weighted_peak()),
            ("tied_two_peaks", tied_two_peaks()),
            ("scoped_two_datasets", scoped_two_datasets()),
            ("scoped_tied_weighted", scoped_tied_weighted()),
        ] {
            out.push((name, g, d));
        }
        out
    }

    /// Deterministic points inside the search box of each free parameter.
    fn objective_points(bounds: &[(f64, f64)]) -> Vec<Vec<f64>> {
        let mut rng = make_rng(DE_RNG, 7);
        (0..20)
            .map(|_| init_population(&mut rng, bounds, 1).remove(0))
            .collect()
    }

    /// The LM driver's objective at `x`: `cost_history[0]` of a `lm` fit
    /// started there.
    fn lm_objective_at(graph: &FitGraphSpec, datasets: &[MeasurementSpec], x: &[f64]) -> f64 {
        let free_keys = CompiledGraph::compile(graph).expect("compile").free_keys;
        let start = crate::multistart::with_free_values(graph, &free_keys, x);
        let options = FitOptionsSpec {
            solver: "lm".into(),
            max_iterations: 1,
            ..Default::default()
        };
        let r = lm_fit(&start, datasets.to_vec(), &options).expect("lm fit");
        r.cost_history[0]
    }

    /// The cost of the search before it used the LM objective: Σ (ŷ − y)²
    /// of the freshly compiled (unscoped) graph, tied targets at their
    /// placeholder values, no σ.
    fn unweighted_unscoped_cost(
        graph: &FitGraphSpec,
        datasets: &[MeasurementSpec],
        x: &[f64],
    ) -> f64 {
        let cg = CompiledGraph::compile(graph).expect("compile");
        let mut flat: HashMap<String, f64> = HashMap::new();
        for node in &graph.nodes {
            for (pname, pspec) in &node.parameters {
                flat.insert(format!("{}.{}", node.id, pname), pspec.value);
            }
        }
        for (i, key) in cg.free_keys.iter().enumerate() {
            flat.insert(key.clone(), x[i]);
        }
        let x_all: Vec<f64> = datasets.iter().flat_map(point_major_x).collect();
        let pred = spectrafit_graph::evaluate_compiled(&cg, &flat, &x_all).expect("evaluate");
        pred.iter()
            .zip(datasets.iter().flat_map(|ds| ds.y.iter()))
            .map(|(p, o)| (p - o).powi(2))
            .sum()
    }

    #[test]
    fn search_cost_equals_the_lm_objective_bit_for_bit() {
        for (name, graph, datasets) in objective_fixtures() {
            let cg = compile_scoped(&graph, &datasets).expect("compile");
            let cost = search_cost(&cg, &graph, &datasets, 0.0).expect("objective");
            let (_, _, bounds) =
                compute_de_bounds(&graph, &named(&graph, &cg.free_keys), &datasets);
            for x in objective_points(&bounds) {
                let de = cost(&x);
                let lm = lm_objective_at(&graph, &datasets, &x);
                assert!(de.is_finite() && de > 0.0, "{name}: cost {de}");
                assert_eq!(
                    de.to_bits(),
                    lm.to_bits(),
                    "{name} at {x:?}: {de:e} vs lm {lm:e}"
                );
                // The fixture exercises what the earlier cost left out.
                let old = unweighted_unscoped_cost(&graph, &datasets, &x);
                assert!(
                    (old - 2.0 * de).abs() > 1e-6 * old.abs().max(1.0),
                    "{name}: the old and the new cost agree ({old:e}), the fixture tests nothing"
                );
            }
        }
    }

    /// Three bounded peaks with seeded noise on 240 points: the search has nine dimensions.
    fn three_peaks() -> (FitGraphSpec, Vec<MeasurementSpec>) {
        let b = |v: f64, lo: f64, hi: f64| objective_param(v, lo, hi, true);
        let peak = |id: &str, center: f64| {
            let params = [
                ("amplitude", b(1.0, 0.0, 10.0)),
                ("center", b(center, -6.0, 6.0)),
                ("sigma", b(0.8, 0.1, 3.0)),
            ];
            objective_peak(id, params, None)
        };
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![peak("a", -3.0), peak("b", 0.0), peak("c", 3.0)],
            expr_edges: vec![],
        };
        let truth = [(4.0, -2.7, 0.5), (2.5, 0.4, 0.9), (3.2, 3.1, 0.6)];
        (graph, vec![objective_data(240, -6.0, 6.0, false, &truth)])
    }

    /// A seeded search gives the same bits on 1, 2 and 8 threads, for a small, the usual and a
    /// large seed, with both updates.
    #[test]
    fn global_bitwise_across_pools() {
        let (graph, datasets) = three_peaks();
        let on_threads = |threads: usize, seed: u64, de_update: DeUpdate| {
            let options = FitOptionsSpec {
                de_update,
                solver: "global".into(),
                seed: Some(seed),
                ..Default::default()
            };
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool");
            let config = DeConfig {
                max_gen: 30,
                ..DeConfig::default()
            };
            let fit = || solve_global(&graph, datasets.clone(), &options, config);
            let result = pool.install(fit).expect("global fit");
            let values: Vec<(String, u64)> = result
                .parameters
                .iter()
                .map(|(key, p)| (key.clone(), p.value.to_bits()))
                .collect();
            assert_eq!(values.len(), 9);
            (values, result.chi2.to_bits(), result.n_de_generations)
        };
        for seed in [1, 42, (1 << 40) + 7] {
            let [immediate, generational] =
                [DeUpdate::Immediate, DeUpdate::Generational].map(|update| {
                    let one = on_threads(1, seed, update);
                    assert!(one.2.is_some_and(|generations| generations > 0));
                    for threads in [2, 8] {
                        let other = on_threads(threads, seed, update);
                        assert_eq!(other, one, "{threads} threads, {seed}, {update:?}");
                    }
                    one
                });
            assert_ne!(immediate, generational);
        }
        // The seed is used: two seeds start from two populations.
        let cg = CompiledGraph::compile(&graph).expect("compile");
        let (_, _, bounds) = compute_de_bounds(&graph, &named(&graph, &cg.free_keys), &datasets);
        let population = |seed| init_population(&mut make_rng(DE_RNG, seed), &bounds, 135);
        assert_eq!(population(1), population(1));
        assert_ne!(population(1), population(42));
    }

    /// The scoping reproduction: with the request's dataset boundaries each
    /// local peak is evaluated on its own dataset only, so the model the
    /// search sees is exactly the model the LM fit reports.
    #[test]
    fn search_sees_the_scoped_model() {
        let (graph, datasets) = scoped_two_datasets();
        let cg = compile_scoped(&graph, &datasets).expect("compile");
        let cost = search_cost(&cg, &graph, &datasets, 0.0).expect("objective");
        let options = FitOptionsSpec {
            solver: "lm".into(),
            ..Default::default()
        };
        let r = lm_fit(&graph, datasets.clone(), &options).expect("lm fit");
        let x: Vec<f64> = cg.free_keys.iter().map(|k| r.parameters[k].value).collect();
        // At the LM end point the search cost is ½ Σ residual², the residuals
        // being the reported ones (σ = 1 here).
        let want = 0.5 * r.residuals.iter().map(|v| v * v).sum::<f64>();
        let got = cost(&x);
        assert!((got - want).abs() <= 1e-14 * want, "{got:e} vs {want:e}");
        // The unscoped model differs from the scoped one by up to a peak height.
        let old = unweighted_unscoped_cost(&graph, &datasets, &x);
        assert!(
            old > 100.0 * 2.0 * got,
            "unscoped {old:e} vs scoped {:e}",
            2.0 * got
        );
    }

    /// A masked request runs the search on the compacted data: the global fit
    /// of a masked dataset equals the global fit of the same dataset with the
    /// masked points deleted.
    #[test]
    fn masked_global_fit_equals_the_fit_without_the_masked_points() {
        let (graph, datasets) = tied_two_peaks();
        let full = datasets[0].clone();
        let mask: Vec<bool> = (0..full.y.len()).map(|i| i % 7 == 3).collect();
        let masked = MeasurementSpec {
            mask: Some(mask.clone()),
            ..full.clone()
        };
        let keep = |v: &[f64]| -> Vec<f64> {
            v.iter()
                .zip(&mask)
                .filter(|(_, &m)| !m)
                .map(|(&x, _)| x)
                .collect()
        };
        let deleted = MeasurementSpec {
            x: vec![keep(&full.x[0])],
            y: keep(&full.y),
            ..full.clone()
        };
        let options = FitOptionsSpec {
            solver: "global".into(),
            seed: Some(42),
            max_iterations: 30,
            ..Default::default()
        };
        let a = crate::fit(&graph, vec![masked], &options).expect("masked fit");
        let b = crate::fit(&graph, vec![deleted], &options).expect("deleted fit");
        assert_eq!(a.n_de_generations, b.n_de_generations);
        assert_eq!(
            a.rng.as_ref().map(|r| r.draws),
            b.rng.as_ref().map(|r| r.draws)
        );
        assert_eq!(a.chi2.to_bits(), b.chi2.to_bits());
        for (k, p) in &b.parameters {
            assert_eq!(a.parameters[k].value.to_bits(), p.value.to_bits(), "{k}");
        }
    }

    // ── Refining several candidates ──────────────────────────────────────

    /// Two Gaussians (amplitude 3, centres ±1, width 0.5) on 80 clean points
    /// in [-3, 3], fitted with one shared width (`g2.sigma = g1.sigma`) from
    /// unbounded amplitudes and centres. Besides the exact fit it has a
    /// merged-peak minimum (one wide peak, the other amplitude 0, χ² ≈ 44)
    /// that captures much of the population.
    fn shared_width_pair() -> (FitGraphSpec, Vec<MeasurementSpec>) {
        let free = |value: f64, min: f64| ParameterSpec {
            value,
            min,
            max: f64::INFINITY,
            vary: true,
            expr: None,
            scale: None,
        };
        let node = |id: &str, center: f64, sigma: ParameterSpec| ModelNodeSpec {
            shared: Default::default(),
            id: id.into(),
            model_type: ModelTypeStr::Gaussian,
            dataset_index: None,
            parameters: [
                ("amplitude".to_string(), free(2.5, f64::NEG_INFINITY)),
                ("center".to_string(), free(center, f64::NEG_INFINITY)),
                ("sigma".to_string(), sigma),
            ]
            .into_iter()
            .collect(),
            table: None,
        };
        let tied = ParameterSpec {
            vary: false,
            expr: Some("g1.sigma".into()),
            ..free(0.4, 1e-3)
        };
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![node("g1", -0.8, free(0.4, 1e-3)), node("g2", 0.8, tied)],
            expr_edges: vec![],
        };
        let x: Vec<f64> = (0..80).map(|i| -3.0 + 6.0 * f64::from(i) / 79.0).collect();
        let peak = |t: f64, c: f64| 3.0 * (-0.5 * ((t - c) / 0.5_f64).powi(2)).exp();
        let y: Vec<f64> = x.iter().map(|&t| peak(t, -1.0) + peak(t, 1.0)).collect();
        let dataset = MeasurementSpec {
            schema_version: None,
            x: vec![x],
            y,
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        (graph, vec![dataset])
    }

    #[test]
    fn shared_width_pair_is_found_at_seed_42() {
        let (graph, datasets) = shared_width_pair();
        let options = FitOptionsSpec {
            solver: "global".into(),
            seed: Some(42),
            ..Default::default()
        };
        let config = DeConfig {
            max_gen: 200,
            ..Default::default()
        };
        let r = solve_global(&graph, datasets.clone(), &options, config.clone()).expect("fit");
        assert!(r.success, "{}", r.message);
        assert!(r.chi2 < 1e-12, "chi2 {}", r.chi2);
        assert!((r.parameters["g1.sigma"].value - 0.5).abs() < 1e-6);
        assert!((r.parameters["g2.sigma"].value - 0.5).abs() < 1e-6);
        // The best-ranked candidate alone refines to the merged peak: the
        // other candidates are what finds the fit. The start does not help here: from
        // two equal peaks a local fit ends at the merged one too.
        let single = DeConfig {
            n_polish: 1,
            ..config
        };
        let mut merged = graph.clone();
        for node in &mut merged.nodes {
            node.parameters.get_mut("center").expect("a centre").value = 0.0;
        }
        let one = solve_global(&merged, datasets, &options, single).expect("fit");
        assert!(one.chi2 > 40.0, "chi2 {}", one.chi2);
        assert_eq!(one.n_de_generations, r.n_de_generations);
        assert_eq!(
            one.rng.as_ref().map(|g| g.draws),
            r.rng.as_ref().map(|g| g.draws)
        );
    }

    #[test]
    fn ranked_candidates_take_the_lowest_finite_costs_in_order() {
        let costs = [
            3.0,
            f64::NAN,
            1.0,
            f64::INFINITY,
            1.0,
            2.0,
            f64::NEG_INFINITY,
        ];
        assert_eq!(ranked_candidates(&costs, 3).expect("finite"), vec![2, 4, 5]);
        assert_eq!(
            ranked_candidates(&costs, 9).expect("finite"),
            vec![2, 4, 5, 0]
        );
        assert_eq!(ranked_candidates(&costs, 1).expect("finite"), vec![2]);
        assert_eq!(ranked_candidates(&costs, 0).expect("finite"), vec![2]);
        assert!(ranked_candidates(&[f64::NAN, f64::INFINITY], 3).is_err());
        assert!(ranked_candidates(&[], 3).is_err());
    }

    #[test]
    fn data_scale_is_the_zero_model_objective() {
        let ds = |y: Vec<f64>, sigma: Option<Vec<f64>>| MeasurementSpec {
            schema_version: None,
            x: vec![vec![0.0; y.len()]],
            y,
            sigma,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        let datasets = [
            ds(vec![3.0, 4.0, f64::NAN], Some(vec![1.0, 2.0, 1.0])),
            ds(vec![-2.0], None),
        ];
        assert_eq!(data_scale(&datasets), 0.5 * (9.0 + 4.0 + 4.0));
        assert_eq!(data_scale(&[]), 0.0);
    }

    #[test]
    fn undercuts_needs_more_than_the_tie_margin_and_prefers_finite() {
        let scale = 100.0;
        let margin = REFINE_TIE_REL * 1.0 + REFINE_TIE_ULPS * f64::EPSILON * scale;
        assert_eq!(tie_margin(1.0, scale), margin);
        assert!(!undercuts(1.0 - 0.5 * margin, 1.0, scale));
        assert!(undercuts(1.0 - 2.0 * margin, 1.0, scale));
        // Exactly on the margin is not lower by more than the margin.
        assert!(!undercuts(1.0 - margin, 1.0, scale));
        // Both exact fits: equal within the rounding of the data scale.
        assert!(!undercuts(1e-25, 1e-20, scale));
        assert!(!undercuts(0.0, 1e-13, scale));
        assert!(undercuts(0.0, 1e-11, scale));
        // Without a data scale the margin is relative to the current value.
        assert!(undercuts(0.5, 1.0, 0.0));
        assert!(!undercuts(1.0 - 1e-7, 1.0, 0.0));
        assert!(undercuts(1.0 - 1e-5, 1.0, 0.0));
        assert!(undercuts(1e-20, 22.0, scale));
        assert!(!undercuts(f64::NAN, 1.0, scale));
        assert!(!undercuts(f64::INFINITY, f64::INFINITY, scale));
        assert!(!undercuts(2.0, 1.0, scale));
        assert!(undercuts(5.0, f64::INFINITY, scale));
        assert!(undercuts(5.0, f64::NAN, scale));
    }

    /// At a high signal-to-noise ratio the data scale is large, but it only
    /// enters the margin at rounding size: a minimum lower by Δχ² = 2 wins.
    /// Unit-height Gaussian data on 1000 points with σ = 1e-4 have
    /// `data_scale` ≈ 8.9e9; a fit with χ² ≈ n sits at objective 500.
    #[test]
    fn a_lower_minimum_wins_at_high_signal_to_noise() {
        let x: Vec<f64> = (0..1000).map(|i| -5.0 + 0.01 * f64::from(i)).collect();
        let y: Vec<f64> = x.iter().map(|&t| (-0.5 * t * t).exp()).collect();
        let dataset = MeasurementSpec {
            schema_version: None,
            x: vec![x],
            sigma: Some(vec![1e-4; y.len()]),
            y,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        let scale = data_scale(&[dataset]);
        assert!(scale > 5e9, "{scale:e}");
        assert!(undercuts(499.0, 500.0, scale));
        // The rounding part of the margin stays far below one χ² unit.
        assert!(
            tie_margin(0.0, scale) < 1e-3,
            "{:e}",
            tie_margin(0.0, scale)
        );
        // Refining from two starts: the second, lower by Δχ² = 2, is picked.
        let pick = refine_best(
            [0_usize, 1],
            |&i: &usize| Ok((i, [500.0, 499.0][i], true)),
            scale,
        )
        .expect("ok");
        assert_eq!(pick, (1, 1));
    }

    #[test]
    fn refine_best_keeps_the_earliest_unless_undercut_and_skips_errors() {
        let run = |objectives: &[Option<f64>]| {
            refine_best(
                0..objectives.len(),
                |&i: &usize| {
                    objectives[i].map(|o| (10 * i, o, true)).ok_or_else(|| {
                        CoreError::from(SolverError::GlobalFailure(format!("start {i}")))
                    })
                },
                0.0,
            )
        };
        assert_eq!(
            run(&[Some(5.0), Some(5.0), Some(1.0), Some(1.0)]).expect("ok"),
            (20, 2)
        );
        assert_eq!(run(&[None, Some(3.0), None]).expect("ok"), (10, 1));
        assert_eq!(run(&[Some(f64::NAN), Some(3.0)]).expect("ok"), (10, 1));
        assert_eq!(run(&[Some(1.0), Some(f64::NAN)]).expect("ok"), (0, 0));
        let both = run(&[None, None]).expect_err("every start errors");
        assert!(format!("{both}").contains("start 0"), "{both}");
        assert!(run(&[]).is_err());
    }

    /// The shares at and beside each number of evaluations at which one more refinement is paid for.
    #[test]
    fn the_start_gets_a_share_of_the_budget_as_a_candidate_does() {
        let shares = |candidates, stage, start| Shares {
            candidates,
            stage,
            start,
        };
        for (left, n_polish, expected) in [
            (0, 12, shares(1, 1, None)),
            (1, 12, shares(1, 1, None)),
            (199, 12, shares(1, 98, None)),
            (200, 12, shares(1, 49, Some(99))),
            (299, 12, shares(1, 73, Some(147))),
            (300, 12, shares(2, 49, Some(99))),
            (1299, 12, shares(11, 53, Some(107))),
            (1300, 12, shares(12, 49, Some(99))),
            (13_000, 12, shares(12, 499, Some(999))),
            (1000, 1, shares(1, 249, Some(499))),
            (1000, 0, shares(1, 249, Some(499))),
        ] {
            assert_eq!(
                refinements_within(left, n_polish),
                expected,
                "{left} {n_polish}"
            );
        }
        // No split spends more than there is; below 4 the smallest stage does.
        for left in 4..3000 {
            for n_polish in [1, 2, 12, usize::MAX] {
                let s = refinements_within(left, n_polish);
                let used = s.candidates * (2 * s.stage + 1) + s.start.unwrap_or(0);
                assert!(used <= left, "{left} {n_polish}: {s:?}");
            }
        }
    }

    /// When the refinement of the start replaces the pick of the search: with a lower, an equal and a higher objective.
    /// A verdict is a success without a warning (clean), one with a parameter on a bound (on a bound), one with an
    /// undetermined parameter (undetermined), or no success.
    ///
    /// | pick                      | start        | lower | equal | higher |
    /// |---------------------------|--------------|-------|-------|--------|
    /// | clean                     | clean        | start | pick  | pick   |
    /// | clean                     | on a bound   | start | pick  | pick   |
    /// | clean                     | undetermined | pick  | pick  | pick   |
    /// | clean                     | no success   | pick  | pick  | pick   |
    /// | on a bound, undetermined  | any success  | start | pick  | pick   |
    /// | on a bound, undetermined  | no success   | pick  | pick  | pick   |
    /// | no success                | clean        | start | start | start  |
    /// | no success                | any other    | start | pick  | pick   |
    #[test]
    fn the_start_replaces_the_pick_only_where_it_is_better() {
        let (graph, data) = sigma_weighted_peak();
        let mut base = lm_fit(&graph, data, &FitOptionsSpec::default()).expect("fits");
        base.warnings.clear();
        let refined = |name: &str, objective: f64, verdict: Verdict| -> Refined {
            let mut result = base.clone();
            result.message = name.to_owned();
            result.success = verdict != Verdict::Failed;
            let kind = match verdict {
                Verdict::OnABound => Some(ResultWarningKind::ParameterAtBound),
                Verdict::Undetermined => Some(ResultWarningKind::ParameterUnidentified),
                Verdict::Clean | Verdict::Failed => None,
            };
            result.warnings.extend(kind.map(|kind| ResultWarningSpec {
                kind,
                message: String::new(),
                parameters: Vec::new(),
            }));
            let clean = is_clean(&result);
            ((result, graph.clone()), objective, clean)
        };
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Verdict {
            Clean,
            OnABound,
            Undetermined,
            Failed,
        }
        use Verdict::{Clean, Failed, OnABound, Undetermined};
        let (lower, never) = ([true, false, false], [false; 3]);
        let table = [
            (Clean, [lower, lower, never, never]),
            (OnABound, [lower, lower, lower, never]),
            (Undetermined, [lower, lower, lower, never]),
            (Failed, [[true; 3], lower, lower, lower]),
        ];
        let table = table.into_iter().flat_map(|(pick, row)| {
            let starts = [Clean, OnABound, Undetermined, Failed].into_iter().zip(row);
            starts.map(move |(start, expected)| (pick, start, expected))
        });
        let rule = Objective::SumOfSquares(0.0);
        for (pick, start, expected) in table {
            for (objective, wins) in [0.9, 1.0, 1.1].into_iter().zip(expected) {
                let picked = Ok(refined("pick", 1.0, pick));
                let from_start = Some(Ok(refined("start", objective, start)));
                let (best, _) = with_the_start(picked, from_start, rule).expect("a fit");
                let name = if wins { "start" } else { "pick" };
                assert_eq!(best.message, name, "{pick:?} {start:?} {objective}");
            }
            // A start whose objective is not a number is never lower.
            let from_start = Some(Ok(refined("start", f64::NAN, start)));
            let (best, _) =
                with_the_start(Ok(refined("pick", 1.0, pick)), from_start, rule).expect("a fit");
            assert_eq!(best.message, "pick", "{pick:?} {start:?}");
        }
        let error = |text: &str| CoreError::from(SolverError::GlobalFailure(text.into()));
        let message = |outcome: Result<(Fitted, FitGraphSpec), CoreError>| match outcome {
            Ok((result, _)) => result.message.clone(),
            Err(e) => e.to_string(),
        };
        let pick = || Ok(refined("pick", 1.0, Failed));
        assert_eq!(message(with_the_start(pick(), None, rule)), "pick");
        assert_eq!(
            message(with_the_start(pick(), Some(Err(error("s"))), rule)),
            "pick"
        );
        for (start, wins) in [
            (Clean, true),
            (OnABound, true),
            (Undetermined, true),
            (Failed, false),
        ] {
            let from_start = Some(Ok(refined("start", 1.0, start)));
            let outcome = message(with_the_start(Err(error("p")), from_start, rule));
            assert_eq!(outcome == "start", wins, "{outcome}");
        }
        let neither = with_the_start(Err(error("of the search")), Some(Err(error("s"))), rule);
        assert!(message(neither).contains("of the search"));
    }

    /// The pick prefers a clean refinement: the lowest clean objective wins
    /// over any other one, lower or not; only without a clean refinement does
    /// the lowest objective overall win.
    #[test]
    fn refine_best_prefers_a_clean_refinement() {
        let run = |refinements: &[(f64, bool)]| {
            refine_best(
                0..refinements.len(),
                |&i: &usize| Ok((10 * i, refinements[i].0, refinements[i].1)),
                0.0,
            )
            .expect("ok")
        };
        // A later clean refinement at a higher objective beats an earlier
        // other one.
        assert_eq!(run(&[(1.0, false), (5.0, true)]), (10, 1));
        // A later, lower other refinement does not displace a clean one.
        assert_eq!(run(&[(5.0, true), (1.0, false)]), (0, 0));
        // Among clean refinements the lowest wins, the others aside.
        assert_eq!(
            run(&[
                (0.5, false),
                (5.0, true),
                (0.1, false),
                (3.0, true),
                (4.0, true)
            ]),
            (30, 3)
        );
        // Ties among clean refinements keep the better-ranked one.
        assert_eq!(run(&[(1.0, false), (3.0, true), (3.0, true)]), (10, 1));
        // Without a clean refinement the lowest objective overall wins,
        // ties to the better-ranked one.
        assert_eq!(run(&[(5.0, false), (1.0, false), (1.0, false)]), (10, 1));
        // A clean refinement with a non-finite objective is still preferred
        // to another finite one, and a finite clean objective replaces it.
        assert_eq!(run(&[(1.0, false), (f64::NAN, true)]), (10, 1));
        assert_eq!(run(&[(f64::NAN, true), (2.0, true)]), (10, 1));
        // An error between them is skipped.
        let skip = refine_best(
            0..3_usize,
            |&i: &usize| match i {
                1 => Err(CoreError::from(SolverError::GlobalFailure("e".into()))),
                _ => Ok((i, [1.0, 0.0, 2.0][i], i == 2)),
            },
            0.0,
        )
        .expect("ok");
        assert_eq!(skip, (2, 2));
    }

    /// [`one_bounded_peak`] refined three ways with LM from its own start:
    /// clean (the request as it is), converged on a binding bound (amplitude
    /// at most 3, the data's peak is 4) and stopped by a one-iteration
    /// budget. Each with its objective and flag, through [`refine_candidate`].
    fn three_refinements() -> [(Fitted, f64, bool); 3] {
        let (graph, datasets) = one_bounded_peak();
        let mut capped = graph.clone();
        if let Some(a) = capped.nodes[0].parameters.get_mut("amplitude") {
            a.max = 3.0;
        }
        let refine = |graph: &FitGraphSpec, max_iterations| {
            let cg = compile_scoped(graph, &datasets).expect("compile");
            let cost = search_cost(&cg, graph, &datasets, 0.0).expect("objective");
            let options = FitOptionsSpec {
                solver: "lm".into(),
                max_iterations,
                ..Default::default()
            };
            refine_candidate(graph, graph, &datasets, &options, &cg.free_keys, &cost)
                .expect("refinement")
        };
        [refine(&graph, 200), refine(&capped, 200), refine(&graph, 1)]
    }

    /// The flag [`refine_candidate`] passes on is [`is_clean`] of the real
    /// result, and the objective is the search cost at the refined values.
    #[test]
    fn refine_candidate_flags_only_a_clean_converged_result() {
        let [clean, warned, stopped] = three_refinements();
        assert!(clean.0.success && clean.2, "{}", clean.0.message);
        assert!(clean.0.warnings.is_empty(), "{:?}", clean.0.warnings);
        // Converged on the bound: a success, but warned, so not clean.
        assert!(warned.0.success, "{}", warned.0.message);
        assert!(warned
            .0
            .warnings
            .iter()
            .any(|w| w.kind == ResultWarningKind::ParameterAtBound));
        assert!(!warned.2);
        // The budget stop is no success, so not clean.
        assert!(!stopped.0.success && !stopped.2, "{}", stopped.0.message);
        // Objective: ½ Σ residual² (σ = 1), the residuals being the reported ones.
        for (result, objective, _) in [&clean, &warned, &stopped] {
            let want = 0.5 * result.residuals.iter().map(|v| v * v).sum::<f64>();
            assert!(
                (objective - want).abs() <= 1e-14 * want,
                "{objective:e} vs {want:e}"
            );
        }
        assert!(clean.1 < stopped.1 && clean.1 < warned.1);
    }

    #[test]
    fn is_clean_needs_success_and_none_of_the_degeneracy_warnings() {
        let [clean, warned, stopped] = three_refinements();
        let (clean, warned, stopped) = (clean.0, warned.0, stopped.0);
        assert!(is_clean(&clean));
        assert!(!is_clean(&warned));
        assert!(!is_clean(&stopped));
        let with = |kind: ResultWarningKind| {
            let mut r = clean.clone();
            r.warnings = vec![ResultWarningSpec {
                kind,
                message: String::new(),
                parameters: Vec::new(),
            }];
            is_clean(&r)
        };
        assert!(!with(ResultWarningKind::ParameterAtBound));
        assert!(!with(ResultWarningKind::ParameterUnidentified));
        assert!(!with(ResultWarningKind::CovarianceIllConditioned));
        // Other warnings do not make a converged fit degenerate.
        assert!(with(ResultWarningKind::DofClamped));
        assert!(with(ResultWarningKind::ParameterPoorlyDetermined));
    }

    /// Picking among real refinements, with chosen objectives: a clean
    /// converged refinement beats a lower unconverged one, and a warned
    /// converged refinement loses to a lower unconverged one.
    #[test]
    fn a_clean_refinement_beats_a_lower_one_and_a_warned_one_does_not() {
        let [clean, warned, stopped] = three_refinements();
        let pick = |order: &[(&(Fitted, f64, bool), f64)]| {
            refine_best(
                0..order.len(),
                |&i: &usize| {
                    let (r, objective) = order[i];
                    Ok((r.0.success, objective, r.2))
                },
                0.0,
            )
            .expect("ok")
            .1
        };
        // Unconverged at 1, clean converged at 5: the clean one.
        assert_eq!(pick(&[(&stopped, 1.0), (&clean, 5.0)]), 1);
        assert_eq!(pick(&[(&clean, 5.0), (&stopped, 1.0)]), 0);
        // Warned converged at 5, unconverged at 1: the lower one.
        assert_eq!(pick(&[(&warned, 5.0), (&stopped, 1.0)]), 1);
        assert_eq!(pick(&[(&stopped, 1.0), (&warned, 5.0)]), 0);
        // All three: the clean one, even as the highest.
        assert_eq!(pick(&[(&warned, 1.0), (&stopped, 2.0), (&clean, 9.0)]), 2);
    }

    // ── Population size and tolerance from the options ───────────────────

    /// One noisy Gaussian in a box (three free parameters).
    fn one_bounded_peak() -> (FitGraphSpec, Vec<MeasurementSpec>) {
        let boxed = |value: f64, min: f64, max: f64| ParameterSpec {
            value,
            min,
            max,
            vary: true,
            expr: None,
            scale: None,
        };
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "p".into(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: [
                    ("amplitude".to_string(), boxed(2.0, 0.1, 10.0)),
                    ("center".to_string(), boxed(0.5, -3.0, 3.0)),
                    ("sigma".to_string(), boxed(1.0, 0.1, 3.0)),
                ]
                .into_iter()
                .collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let x: Vec<f64> = (0..61).map(|i| -5.0 + f64::from(i) / 6.0).collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                4.0 * (-0.5 * ((t + 0.7) / 0.8_f64).powi(2)).exp() + 0.01 * (1.7 * i as f64).sin()
            })
            .collect();
        let dataset = MeasurementSpec {
            schema_version: None,
            x: vec![x],
            y,
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        (graph, vec![dataset])
    }

    #[test]
    fn an_explicit_population_size_is_used() {
        let (graph, datasets) = one_bounded_peak();
        let options = FitOptionsSpec {
            solver: "global".into(),
            seed: Some(42),
            ..Default::default()
        };
        let config = DeConfig {
            pop_size: 7,
            max_gen: 1,
            ..Default::default()
        };
        let r = solve_global(&graph, datasets, &options, config).expect("fit");
        // Init: 7 × 3 draws. One generation: per candidate 3 (pick3) + 1
        // (j_rand) + 2 (the other dimensions).
        assert_eq!(
            r.rng.as_ref().map(|g| g.draws),
            Some(7 * 3 + 7 * (3 + 1 + 2))
        );
    }

    #[test]
    fn the_options_tolerance_sets_the_stall_test() {
        let (graph, datasets) = one_bounded_peak();
        let run = |tolerance: f64| {
            let options = FitOptionsSpec {
                solver: "global".into(),
                seed: Some(42),
                tolerance,
                ..Default::default()
            };
            let config = DeConfig {
                max_gen: 200,
                ..Default::default()
            };
            solve_global(&graph, datasets.clone(), &options, config)
                .expect("fit")
                .n_de_generations
                .expect("global")
        };
        // A tight tolerance runs past the 20-generation floor.
        let tight = run(1e-12);
        assert!(tight > 20, "{tight}");
        // Every relative improvement is below 1: the search stops at the floor.
        assert_eq!(run(1.0), 20);
        // Tolerance 0 keeps the default stall test, which stops before the
        // budget; a stall test of 0 never fires.
        let default = run(0.0);
        assert!(default < 200, "{default}");
    }

    /// The drivers' default tolerance maps to the former default stall
    /// threshold 1e-8; another positive tolerance passes through; a value that
    /// is not positive keeps `DeConfig::tol`.
    #[test]
    fn the_default_tolerance_does_not_reach_the_stall_test() {
        let with = |tolerance: f64| FitOptionsSpec {
            tolerance,
            ..Default::default()
        };
        assert_eq!(de_stall_tolerance(&FitOptionsSpec::default()), Some(1e-8));
        assert_eq!(de_stall_tolerance(&with(1e-12)), Some(1e-8));
        assert_eq!(de_stall_tolerance(&with(0.0)), None);
        assert_eq!(de_stall_tolerance(&with(-1.0)), None);
        assert_eq!(de_stall_tolerance(&with(f64::NAN)), None);
        assert_eq!(de_stall_tolerance(&with(1e-8)), Some(1e-8));
        assert_eq!(de_stall_tolerance(&with(1e-13)), Some(1e-13));
        assert_eq!(DeConfig::default().tol, 1e-7);
    }

    // ── The search box does not bound the refinement ──────────────────────

    /// One Gaussian on x in [-5, 5] (101 points, a small deterministic
    /// ripple) with the given truth; the request leaves amplitude and centre
    /// unbounded and bounds the width below only, starting at
    /// `(1, 0, 1)`. The search box is `[-5, 5]` for the centre and
    /// `[1e-6, 10]` for the width.
    fn one_open_peak(
        amplitude: f64,
        center: f64,
        sigma: f64,
    ) -> (FitGraphSpec, Vec<MeasurementSpec>) {
        let open = |value: f64, min: f64| ParameterSpec {
            value,
            min,
            max: f64::INFINITY,
            vary: true,
            expr: None,
            scale: None,
        };
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "p".into(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: [
                    ("amplitude".to_string(), open(1.0, f64::NEG_INFINITY)),
                    ("center".to_string(), open(0.0, f64::NEG_INFINITY)),
                    ("sigma".to_string(), open(1.0, 1e-6)),
                ]
                .into_iter()
                .collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let x: Vec<f64> = (0..101).map(|i| -5.0 + f64::from(i) / 10.0).collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                amplitude * (-0.5 * ((t - center) / sigma).powi(2)).exp()
                    + 1e-3 * (1.7 * i as f64).sin()
            })
            .collect();
        let dataset = MeasurementSpec {
            schema_version: None,
            x: vec![x],
            y,
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        (graph, vec![dataset])
    }

    #[test]
    fn a_restart_wins_when_cleaner_or_lower_by_more_than_the_margin() {
        let scale = 1.0;
        // Cleanliness decides first, whatever the objectives.
        assert!(restart_wins((1.0, false), (9.0, true), scale));
        assert!(!restart_wins((9.0, true), (1.0, false), scale));
        // Equal cleanliness: stage 2 must undercut stage 1.
        for clean in [true, false] {
            assert!(restart_wins((9.0, clean), (1.0, clean), scale));
            assert!(!restart_wins((1.0, clean), (9.0, clean), scale));
            assert!(
                !restart_wins((1.0, clean), (1.0, clean), scale),
                "a tie keeps stage 1"
            );
        }
    }

    #[test]
    fn refine_two_stage_keeps_stage_one_unless_the_restart_wins() {
        // A start on the centre's upper box edge (x = 5) with the truth beyond
        // it (centre 7): stage 1 stays on the edge, so stage 2 restarts there.
        // Both stop at the iteration budget (neither clean), so the objective
        // decides; a cost that is lowest on the edge keeps stage 1, the search
        // cost (lower beyond the edge) takes stage 2.
        let (graph, datasets) = one_open_peak(3.0, 7.0, 2.0);
        let keys = vec![
            "p.amplitude".to_string(),
            "p.center".to_string(),
            "p.sigma".to_string(),
        ];
        let cg = compile_scoped(&graph, &datasets).expect("compile");
        let (_, _, bounds) = compute_de_bounds(&graph, &named(&graph, &keys), &datasets);
        let start = seed_refined_graph(&graph, &cg, &[1.5, 5.0, 1.2], &bounds);
        let opts = FitOptionsSpec {
            solver: "lm".into(),
            max_iterations: 1,
            ..Default::default()
        };
        let scale = data_scale(&datasets);
        let edge_cost = |p: &[f64]| (p[1] - 5.0).powi(2);
        let ((kept, from), _, clean) = refine_two_stage(
            &start, &graph, &datasets, &opts, &cg, &bounds, &edge_cost, scale,
        )
        .expect("refine");
        assert!(!clean);
        assert_eq!(kept.parameters["p.center"].value, 5.0, "stage 1 kept");
        assert_eq!(
            from.nodes[0].parameters["center"].max, 5.0,
            "from the boxed start"
        );
        let cost = search_cost(&cg, &graph, &datasets, 0.0).expect("cost");
        let ((moved, from), _, _) =
            refine_two_stage(&start, &graph, &datasets, &opts, &cg, &bounds, &cost, scale)
                .expect("refine");
        assert!(moved.parameters["p.center"].value > 5.0, "stage 2 taken");
        assert_eq!(
            from.nodes[0].parameters["center"].max,
            f64::INFINITY,
            "from the restart with the request's bounds"
        );
    }

    /// The free keys of [`one_open_peak`].
    fn open_peak_keys() -> Vec<String> {
        vec![
            "p.amplitude".to_string(),
            "p.center".to_string(),
            "p.sigma".to_string(),
        ]
    }

    #[test]
    fn stage_two_fires_from_the_amplitude_lower_edge() {
        // A dip (amplitude -2) with the amplitude unbounded in the request and
        // a start of 1: the search box puts the amplitude's lower edge at 0.
        let (graph, datasets) = one_open_peak(-2.0, 0.5, 1.0);
        let keys = open_peak_keys();
        let (_, _, bounds) = compute_de_bounds(&graph, &named(&graph, &keys), &datasets);
        assert_eq!(bounds[0].0, 0.0);
        let opts = FitOptionsSpec {
            solver: "lm".into(),
            ..Default::default()
        };
        let cg = compile_scoped(&graph, &datasets).expect("compile");
        let cost = search_cost(&cg, &graph, &datasets, 0.0).expect("cost");
        let start = seed_refined_graph(&graph, &cg, &[0.5, 0.3, 1.2], &bounds);
        // Stage 1 ends held on that edge.
        let (first, _, _) =
            refine_candidate(&start, &graph, &datasets, &opts, &keys, &cost).expect("stage 1");
        let end = end_values(&first, &keys);
        assert_eq!(end[0], 0.0, "amplitude on the box's lower edge");
        assert!(held_by_search_box(&named(&graph, &keys), &end, &bounds));
        // Stage 2 leaves it for the dip, from a start with the request's bounds.
        let ((r, from), _, clean) = refine_two_stage(
            &start,
            &graph,
            &datasets,
            &opts,
            &cg,
            &bounds,
            &cost,
            data_scale(&datasets),
        )
        .expect("refine");
        assert!(clean, "{}", r.message);
        assert!((r.parameters["p.amplitude"].value + 2.0).abs() < 1e-3);
        assert_eq!(from.nodes[0].parameters["amplitude"].min, f64::NEG_INFINITY);
        // The whole global fit finds the dip.
        let options = FitOptionsSpec {
            solver: "global".into(),
            seed: Some(42),
            ..Default::default()
        };
        let g = solve_global(&graph, datasets, &options, DeConfig::default()).expect("fit");
        assert!(g.success, "{}", g.message);
        assert!((g.parameters["p.amplitude"].value + 2.0).abs() < 1e-3);
    }

    #[test]
    fn a_clean_stage_one_on_the_edge_is_kept() {
        // Noise-free truth with its centre exactly on the box's upper edge
        // (x = 5): stage 1 ends there, held and clean, so stage 2 restarts and
        // reaches the same point. LM never accepts an increase, so a restart
        // from the stage-1 end is never worse; it must undercut to win, and
        // here it does not, so stage 1 and its boxed start are kept.
        let (graph, mut datasets) = one_open_peak(3.0, 5.0, 1.0);
        let x = datasets[0].x[0].clone();
        datasets[0].y = x
            .iter()
            .map(|&t| 3.0 * (-0.5 * (t - 5.0).powi(2)).exp())
            .collect();
        let keys = open_peak_keys();
        let (_, _, bounds) = compute_de_bounds(&graph, &named(&graph, &keys), &datasets);
        let opts = FitOptionsSpec {
            solver: "lm".into(),
            ..Default::default()
        };
        let cg = compile_scoped(&graph, &datasets).expect("compile");
        let cost = search_cost(&cg, &graph, &datasets, 0.0).expect("cost");
        let scale = data_scale(&datasets);
        let start = seed_refined_graph(&graph, &cg, &[3.5, 4.0, 0.8], &bounds);
        let (first, objective, clean) =
            refine_candidate(&start, &graph, &datasets, &opts, &keys, &cost).expect("stage 1");
        let end = end_values(&first, &keys);
        assert!(clean, "{}", first.message);
        assert_eq!(end[1], 5.0, "centre on the box's upper edge");
        assert!(held_by_search_box(&named(&graph, &keys), &end, &bounds));
        let restart = crate::multistart::with_free_values(&graph, &keys, &end);
        let (_, objective2, clean2) =
            refine_candidate(&restart, &graph, &datasets, &opts, &keys, &cost).expect("stage 2");
        assert!(clean2 && !undercuts(objective2, objective, scale));
        let ((kept, from), kept_objective, kept_clean) =
            refine_two_stage(&start, &graph, &datasets, &opts, &cg, &bounds, &cost, scale)
                .expect("refine");
        assert!(kept_clean);
        assert_eq!(kept_objective.to_bits(), objective.to_bits());
        assert_eq!(end_values(&kept, &keys), end, "stage 1 kept");
        assert_eq!(
            from.nodes[0].parameters["center"].max, 5.0,
            "from the boxed start"
        );
    }

    /// The same noise-free edge optimum from ten starts across the box: stage
    /// 1 must end with the centre within 2e-13 of the edge from every start,
    /// exactly on it from at least nine, and at a cost of at most 2e-26 (the
    /// cost at the truth is about 6e-31). Measured: nine starts end exactly on
    /// the edge at a cost of at most 5e-30, one ends 1.2e-13 short at 1.4e-26.
    /// Before the fraction-to-boundary rule, three of the ten starts ended
    /// exactly on the edge and the others up to 4.9e-12 short of it, four of
    /// them at costs of 6e-25 to 2.6e-23.
    #[test]
    fn the_edge_optimum_is_reached_from_every_start() {
        let (graph, mut datasets) = one_open_peak(3.0, 5.0, 1.0);
        let x = datasets[0].x[0].clone();
        datasets[0].y = x
            .iter()
            .map(|&t| 3.0 * (-0.5 * (t - 5.0).powi(2)).exp())
            .collect();
        let keys = open_peak_keys();
        let (_, _, bounds) = compute_de_bounds(&graph, &named(&graph, &keys), &datasets);
        assert_eq!(bounds[1].1, 5.0, "the centre's box edge is the truth");
        let opts = FitOptionsSpec {
            solver: "lm".into(),
            ..Default::default()
        };
        let cg = compile_scoped(&graph, &datasets).expect("compile");
        let cost = search_cost(&cg, &graph, &datasets, 0.0).expect("cost");
        let starts = [
            [3.5, 4.0, 0.8],
            [1.0, 0.0, 1.0],
            [2.0, 3.0, 2.0],
            [5.0, 4.5, 0.5],
            [3.0, 4.9, 1.0],
            [0.5, 2.0, 1.5],
            [4.0, -2.0, 3.0],
            [2.5, 4.99, 1.2],
            [3.2, 4.7, 0.9],
            [1.5, 1.0, 2.5],
        ];
        let mut on_edge = 0;
        for st in starts {
            let start = seed_refined_graph(&graph, &cg, &st, &bounds);
            let (first, _, _) =
                refine_candidate(&start, &graph, &datasets, &opts, &keys, &cost).expect("stage 1");
            let end = end_values(&first, &keys);
            assert!(
                5.0 - end[1] <= 2e-13,
                "start {st:?}: centre {} short of the edge",
                end[1]
            );
            let c = cost(&end);
            assert!(c <= 2e-26, "start {st:?}: cost {c:e}");
            on_edge += usize::from(end[1] == 5.0);
        }
        assert!(on_edge >= 9, "{on_edge} of 10 starts exactly on the edge");
    }

    #[test]
    fn held_by_search_box_needs_an_edge_the_request_leaves_open() {
        let (graph, datasets) = one_open_peak(1.0, 0.0, 1.0);
        let keys = vec![
            "p.amplitude".to_string(),
            "p.center".to_string(),
            "p.sigma".to_string(),
        ];
        let (_, _, bounds) = compute_de_bounds(&graph, &named(&graph, &keys), &datasets);
        let held = |end: [f64; 3]| held_by_search_box(&named(&graph, &keys), &end, &bounds);
        assert!(!held([1.0, 0.0, 1.0]), "inside the box");
        assert!(held([1.0, 5.0, 1.0]), "centre on the upper box edge");
        let ulp_inside = f64::from_bits(5.0_f64.to_bits() - 1);
        assert!(
            held([1.0, ulp_inside, 1.0]),
            "centre an ulp inside the upper edge"
        );
        assert!(
            !held([1.0, 5.0 - 1e-9, 1.0]),
            "centre clearly inside the upper edge"
        );
        assert!(held([1.0, -5.0, 1.0]), "centre on the lower box edge");
        assert!(held([1.0, 0.0, 10.0]), "width on the open upper edge");
        // The width's lower edge is the request's own bound: no restart.
        assert!(!held([1.0, 0.0, 1e-6]), "width on the request bound");
    }

    #[test]
    fn the_search_box_is_not_a_bound_of_the_refinement() {
        let options = FitOptionsSpec {
            solver: "global".into(),
            seed: Some(42),
            ..Default::default()
        };
        let (graph, datasets) = one_open_peak(1.0, 0.0, 1.0);
        let free_keys = vec![
            "p.amplitude".to_string(),
            "p.center".to_string(),
            "p.sigma".to_string(),
        ];
        let (_, _, bounds) = compute_de_bounds(&graph, &named(&graph, &free_keys), &datasets);
        // The truths below lie outside this box.
        assert_eq!(bounds[1], (-5.0, 5.0));
        assert_eq!(bounds[2], (1e-6, 10.0));
        // A centre beyond either data edge (the peak's flank is in the data)
        // and a width beyond the data span: all inside the request's bounds.
        for (center, sigma) in [(7.0, 2.0), (-7.0, 2.0), (0.0, 14.0)] {
            let (graph, datasets) = one_open_peak(3.0, center, sigma);
            let r = solve_global(&graph, datasets, &options, DeConfig::default()).expect("fit");
            let c = r.parameters["p.center"].value;
            let s = r.parameters["p.sigma"].value;
            assert!(r.success, "truth ({center}, {sigma}): {}", r.message);
            assert!(
                (c - center).abs() < 0.02 * sigma,
                "centre {c}, truth {center}"
            );
            assert!((s - sigma).abs() < 0.02 * sigma, "width {s}, truth {sigma}");
            assert!(
                r.parameters.values().all(|p| p.at_bound.is_none()),
                "no parameter is on a bound"
            );
        }
    }

    /// `graph` with the start and request bounds of node `p`'s parameter `name`
    /// replaced.
    fn with_request(
        graph: &FitGraphSpec,
        name: &str,
        value: f64,
        min: f64,
        max: f64,
    ) -> FitGraphSpec {
        let mut graph = graph.clone();
        let p = graph.nodes[0].parameters.get_mut(name).expect("parameter");
        p.value = value;
        p.min = min;
        p.max = max;
        graph
    }

    #[test]
    fn de_search_interval_keeps_an_ordered_box() {
        let inf = f64::INFINITY;
        let fallback = (-5.0, 5.0);
        // Open sides take the data-aware edges; finite request bounds replace
        // their own side, also outside the data-aware range.
        assert_eq!(de_search_interval((-inf, inf), fallback), (-5.0, 5.0));
        assert_eq!(de_search_interval((-1.0, inf), fallback), (-1.0, 5.0));
        assert_eq!(de_search_interval((-inf, 2.0), fallback), (-5.0, 2.0));
        assert_eq!(de_search_interval((-100.0, inf), fallback), (-100.0, 5.0));
        assert_eq!(de_search_interval((-1.0, 100.0), fallback), (-1.0, 100.0));
        // A box of zero width, on either data-aware edge, is kept.
        assert_eq!(de_search_interval((5.0, inf), fallback), (5.0, 5.0));
        assert_eq!(de_search_interval((-inf, -5.0), fallback), (-5.0, -5.0));
        assert_eq!(de_search_interval((2.0, 2.0), fallback), (2.0, 2.0));
    }

    #[test]
    fn de_search_interval_moves_an_inverted_box_onto_the_request() {
        let inf = f64::INFINITY;
        let fallback = (-5.0, 5.0);
        // A min above the data-aware range: the box starts at the min and is
        // as wide as the data-aware range.
        assert_eq!(de_search_interval((6.0, inf), fallback), (6.0, 16.0));
        // A max below it: the box ends at the max.
        assert_eq!(de_search_interval((-inf, -6.0), fallback), (-16.0, -6.0));
        // An open side that would overflow is capped at the largest finite value.
        let big = f64::MAX / 2.0 * 1.5;
        assert_eq!(
            de_search_interval((big, inf), (0.0, big / 2.0)),
            (big, f64::MAX)
        );
        assert_eq!(
            de_search_interval((-inf, -big), (0.0, big / 2.0)),
            (-f64::MAX, -big)
        );
        // Crossed finite bounds pass through unchanged. `crate::fit` rejects
        // them before any solver runs, so the search never receives them.
        assert_eq!(de_search_interval((2.0, 1.0), fallback), (2.0, 1.0));
    }

    #[test]
    fn compute_de_bounds_moves_a_bound_beyond_the_data_onto_the_request() {
        // x in [-5, 5], the peak's flank in the data: the data-aware boxes are
        // centre [-5, 5], width [1e-6, 10] and amplitude [0, 4 max|y|].
        let keys = vec![
            "p.amplitude".to_string(),
            "p.center".to_string(),
            "p.sigma".to_string(),
        ];
        let inf = f64::INFINITY;
        let (base, datasets) = one_open_peak(3.0, 7.0, 2.0);
        let (_, _, open) = compute_de_bounds(&base, &named(&base, &keys), &datasets);
        let amp_hi = open[0].1;
        assert_eq!(open[0].0, 0.0);
        assert_eq!(open[1], (-5.0, 5.0));
        assert_eq!(open[2], (1e-6, 10.0));
        let cases = [
            ("center", 6.0, 6.0, inf, 1, (6.0, 16.0)),
            ("center", -6.0, -inf, -6.0, 1, (-16.0, -6.0)),
            ("sigma", 1e-7, -inf, 1e-7, 2, (1e-7 - (10.0 - 1e-6), 1e-7)),
            ("amplitude", 1.0, 100.0, inf, 0, (100.0, 100.0 + amp_hi)),
            ("amplitude", 1.0, -inf, -5.0, 0, (-5.0 - amp_hi, -5.0)),
        ];
        for (name, value, min, max, pos, want) in cases {
            let graph = with_request(&base, name, value, min, max);
            let (_, _, bounds) = compute_de_bounds(&graph, &named(&graph, &keys), &datasets);
            assert_eq!(bounds[pos], want, "{name} in [{min}, {max}]");
            for (i, b) in bounds.iter().enumerate() {
                if i != pos {
                    assert_eq!(*b, open[i], "{name}: other parameter {i} unchanged");
                }
            }
        }
    }

    #[test]
    fn compute_de_bounds_falls_back_to_a_default_span_on_a_single_x_value() {
        // Every x equal: no data range, so the centre's box is the start
        // +/- the default span of 10 and the width's upper edge is that span.
        let (base, mut datasets) = one_open_peak(3.0, 0.0, 1.0);
        let n = datasets[0].y.len();
        datasets[0].x = vec![vec![2.0; n]];
        let graph = with_request(&base, "center", 3.0, f64::NEG_INFINITY, f64::INFINITY);
        let keys = vec!["p.center".to_string(), "p.sigma".to_string()];
        let (_, _, bounds) = compute_de_bounds(&graph, &named(&graph, &keys), &datasets);
        assert_eq!(bounds, vec![(-7.0, 13.0), (1e-6, 10.0)]);
    }

    #[test]
    fn solve_global_with_a_bound_beyond_the_data_gives_a_result() {
        // Each case would invert the search box with the data-aware edge.
        let options = FitOptionsSpec {
            solver: "global".into(),
            seed: Some(42),
            ..Default::default()
        };
        let inf = f64::INFINITY;
        let cases = [
            ("center", 6.0, 6.0, inf),
            ("center", -6.0, -inf, -6.0),
            ("sigma", 1e-7, -inf, 1e-7),
            ("amplitude", 1.0, 100.0, inf),
            ("amplitude", 1.0, -inf, -5.0),
        ];
        for (name, value, min, max) in cases {
            let (base, datasets) = one_open_peak(3.0, 7.0, 2.0);
            let graph = with_request(&base, name, value, min, max);
            let r = solve_global(&graph, datasets, &options, DeConfig::default())
                .unwrap_or_else(|e| panic!("{name} in [{min}, {max}]: {e}"));
            assert!(r.chi2.is_finite(), "{name}: chi2 {}", r.chi2);
            let v = r.parameters[&format!("p.{name}")].value;
            assert!(v >= min && v <= max, "{name} = {v} outside [{min}, {max}]");
        }
    }

    /// The margin of a deviance does not depend on where it lies: `1e-6` of every RSS
    /// is `½ n·1e-6`, for a negative deviance, a positive one and one near 0.
    #[test]
    fn a_deviance_has_a_margin_in_points() {
        let rule = Objective::Deviance(100.0);
        for current in [-300.0, 0.0, 1e-9, 250.0] {
            let margin = tie_margin(current, rule);
            assert!((margin / 5e-5 - 1.0).abs() < 1e-6, "{current}: {margin:e}");
            assert!(!undercuts(current - 0.9 * margin, current, rule));
            assert!(undercuts(current - 1.1 * margin, current, rule));
        }
        assert!(!undercuts(f64::NEG_INFINITY, 1.0, rule));
        assert!(undercuts(1.0, f64::INFINITY, rule));
        // Half the deviance falls by ½ n ln 2 when every RSS halves.
        let halved = 0.5 * 100.0 * 2f64.ln();
        for at in [-1e3, 0.0, 10.0] {
            let change = rule.relative_change(at, at - halved);
            assert!((change - 2f64.ln()).abs() < 1e-12, "{at}: {change}");
        }
        assert_eq!(Objective::from(3.0).relative_change(4.0, 3.0), 0.25);
        assert_eq!(Objective::from(3.0).relative_change(0.0, 0.0), 0.0);
    }

    /// The cost of a request that estimates scales is half the deviance, whatever
    /// the unit of a dataset without σ up to a constant, and a candidate that cannot have
    /// a scale costs infinity.
    #[test]
    fn the_search_cost_with_estimated_scales_is_half_the_deviance() {
        let graph: FitGraphSpec = serde_json::from_value(serde_json::json!({
            "schema_version": "0.1", "expr_edges": [],
            "nodes": [{"id": "k", "model_type": "constant", "parameters":
                       {"c": {"value": 1.0, "min": null, "max": null, "vary": true}}}],
        }))
        .expect("graph");
        let data = |y: [f64; 3], sigma: Option<[f64; 3]>| -> MeasurementSpec {
            serde_json::from_value(
                serde_json::json!({"x": [[0.0, 1.0, 2.0]], "y": y, "sigma": sigma}),
            )
            .expect("data")
        };
        let datasets = [
            data([1.0, 2.0, 3.0], Some([0.5, 1.0, 2.0])),
            data([4.0, 4.0, 4.0], None),
        ];
        let cg = compile_scoped(&graph, &datasets).expect("compile");
        let cost = search_cost(&cg, &graph, &datasets, Objective::Deviance(6.0)).expect("cost");
        // At 2: residuals 1, 0, −1 over σ, and 2 three times.
        let want = 0.5 * (4.0 + 0.0 + 0.25 + 3.0 * 4f64.ln());
        assert!((cost(&[2.0]) - want).abs() < 1e-14, "{}", cost(&[2.0]));
        let kind = spectrafit_types::NoiseModelKind::PartialSigmaScaled;
        let deviance = spectrafit_types::deviance(&datasets, &[2.0; 6], kind);
        assert!((2.0 * cost(&[2.0]) - deviance).abs() < 1e-14);
        assert_eq!(
            cost(&[4.0]),
            f64::INFINITY,
            "an exact fit of the second dataset"
        );
        assert_eq!(cost(&[f64::NAN]), f64::INFINITY);
    }
}
