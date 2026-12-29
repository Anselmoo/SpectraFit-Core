//! The fraction-to-the-boundary rule raises the rate of successful IRLS fits.
//!
//! Whether an `irls` fit reaches a stationary point within a given number of
//! reweighting passes depends on the inner solver's steps, and the rule that
//! cuts a step short of a bound helps many of them. The test fits the same
//! units with the rule on and off and compares the rates.
//!
//! **Pass cap.** The test calls [`solve_irls`] with 20 passes, not with the
//! default of 100. Given 100 passes nearly every fit arrives either way (166 of
//! 168 with the rule, 165 without), so the rate no longer shows what the rule
//! does.
//!
//! **Units.** 28 random starts on the Fe L2,3 edge of Fe2O3 between 700 and
//! 735 eV (EELS Data Base, ODbL; licence and attribution in
//! `reproducibility/spectra/eelsdb-fe2o3-l23/README.md`), each fitted on two
//! bounded models with three weights: 168 fits with the rule, 168 without.
//! `scripts/generate_irls_boundary_rule_units.py` records the starts. Without a
//! finite bound the rule is inert, so no unbounded model is included.
//!
//! **Measure.** A unit counts when it reports `success`, which needs a
//! stationary end point at the weights of its own residuals, and every
//! parameter and residual is finite. That `success` implies stationarity is
//! checked against an independent measure in
//! `tests/regression/test_irls_success_implies_stationary.py`, not here.
//!
//! **Requirement.** `rate_on ≥ rate_off + 0.05`. Without the rule both rates
//! are equal and the test fails whatever they are. The comparison is paired: an
//! interval that treated the 336 fits as independent would overstate the
//! precision. Measured: 114 of 168 with the rule, 87 without.
//!
//! **Not covered.** The acceptance check of the rule (a cut step may only
//! shorten a step the plain projection would accept). A missing check may pass
//! here and is caught by the per-fit floors of `tests/nist_strd_regression.rs`.
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde::Deserialize;
use spectrafit_types::{FitGraphSpec, FitOptionsSpec, MeasurementSpec};

use crate::dispatch::BOUNDARY_FRACTION_OVERRIDE;
use crate::irls::{solve_irls, WeightFn, DEFAULT_TOL_WEIGHTS};

/// Reweighting passes of this test (module text).
const PASSES: usize = 20;

/// Required gap between the two rates.
const DELTA: f64 = 0.05;

/// Solver strings with the weight functions they select.
const WEIGHTS: [(&str, WeightFn); 3] = [
    ("irls:huber", WeightFn::Huber(1.345)),
    ("irls:bisquare", WeightFn::Bisquare(4.685)),
    ("irls:cauchy", WeightFn::Cauchy(2.385)),
];

#[derive(Deserialize)]
struct Fixture {
    /// `node.parameter` names, the order of every start.
    keys: Vec<String>,
    models: BTreeMap<String, Model>,
}

#[derive(Deserialize)]
struct Model {
    graph: FitGraphSpec,
    starts: Vec<Vec<f64>>,
}

/// One fit: start index, model name, solver string, weights and the graph.
struct Unit {
    start: usize,
    model: String,
    solver: &'static str,
    weight: WeightFn,
    graph: FitGraphSpec,
}

/// The measured spectrum between 700 and 735 eV.
fn spectrum() -> MeasurementSpec {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../reproducibility/spectra/eelsdb-fe2o3-l23/DspecTi3wqG.msa"
    );
    let raw = std::fs::read(path).expect("the spectrum is readable");
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for line in String::from_utf8_lossy(&raw).lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let (energy, counts) = line.split_once(',').expect("two columns");
        let energy: f64 = energy.trim().parse().expect("an energy");
        if (700.0..=735.0).contains(&energy) {
            x.push(energy);
            y.push(counts.trim().parse::<f64>().expect("a count"));
        }
    }
    assert_eq!(x.len(), 701, "points in the window");
    // The solver's layout: one row per dimension.
    serde_json::from_value(serde_json::json!({ "x": [x], "y": y })).expect("a measurement")
}

/// All units in a fixed order.
fn units() -> Vec<Unit> {
    let fixture: Fixture =
        serde_json::from_str(include_str!("fixtures/irls_boundary_rule_units.json"))
            .expect("the fixture parses");
    let mut units = Vec::new();
    for (name, model) in &fixture.models {
        for (start, values) in model.starts.iter().enumerate() {
            let mut graph = model.graph.clone();
            for (key, &value) in fixture.keys.iter().zip(values) {
                let (node, parameter) = key.split_once('.').expect("node.parameter");
                graph
                    .nodes
                    .iter_mut()
                    .find(|n| n.id == node)
                    .and_then(|n| n.parameters.get_mut(parameter))
                    .expect("a parameter of the graph")
                    .value = value;
            }
            units.extend(WEIGHTS.map(|(solver, weight)| Unit {
                start,
                model: name.clone(),
                solver,
                weight,
                graph: graph.clone(),
            }));
        }
    }
    units
}

/// Whether the fit of `unit` counts (module text), with the boundary fraction
/// `tau`, or the default rule for `None`.
fn solved(unit: &Unit, data: &MeasurementSpec, tau: Option<f64>) -> bool {
    let options = FitOptionsSpec {
        solver: unit.solver.into(),
        ..FitOptionsSpec::default()
    };
    BOUNDARY_FRACTION_OVERRIDE.set(tau);
    let fit = solve_irls(
        &unit.graph,
        vec![data.clone()],
        &options,
        unit.weight,
        PASSES,
        DEFAULT_TOL_WEIGHTS,
    );
    BOUNDARY_FRACTION_OVERRIDE.set(None);
    let fit = fit.expect("the fit returns a result");
    fit.success
        && fit.parameters.values().all(|p| p.value.is_finite())
        && fit.residuals.iter().all(|r| r.is_finite())
}

#[test]
fn the_rule_raises_the_success_rate_at_20_passes() {
    let (units, data) = (units(), spectrum());
    assert_eq!(units.len(), 168);
    // Unit `k` with the rule is job `2k`, without it job `2k + 1`.
    let next = AtomicUsize::new(0);
    // Honours `RAYON_NUM_THREADS`, as the rest of the workspace.
    let workers = rayon::current_num_threads();
    let mut jobs: Vec<(usize, bool)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let job = next.fetch_add(1, Ordering::Relaxed);
                        let Some(unit) = units.get(job / 2) else {
                            return done;
                        };
                        let tau = (job % 2 == 1).then_some(0.0);
                        done.push((job, solved(unit, &data, tau)));
                    }
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("a worker finishes"))
            .collect()
    });
    jobs.sort_unstable();
    for &(job, ok) in &jobs {
        let (unit, rule) = (&units[job / 2], if job % 2 == 0 { "on" } else { "off" });
        println!("{rule} {} {} {} {ok}", unit.start, unit.solver, unit.model);
    }
    let count = |arm| {
        jobs.iter()
            .filter(|(job, ok)| job % 2 == arm && *ok)
            .count()
    };
    let (on, off, n) = (count(0), count(1), units.len());
    assert!(
        on as f64 >= off as f64 + DELTA * n as f64,
        "successes with the rule {on} of {n}, without it {off}: the gap is below {DELTA}"
    );
}
