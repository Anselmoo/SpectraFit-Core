//! Seed and random-number contract of the stochastic solver.
//!
//! `solver = "global"` records its stream on the result: algorithm
//! `lcg64_mmix_v1`, the seed, the number of draws and whether the seed was
//! drawn. Without a seed it draws one from operating-system entropy, so two
//! seedless requests differ, and the same request with the recorded seed
//! replays the fit bit for bit. An explicit seed is recorded as given (seed 42
//! keeps its old numbers, pinned at the bit level by `result_pins.rs`); another
//! seed gives another stream. Batch and multi-start items each record their
//! own stream. The deterministic solvers carry no record.

use std::collections::HashMap;

use serde_json::Value;
use spectrafit_solver::{fit, fit_batch, fit_multistart};
use spectrafit_types::{
    FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr,
    ParameterSpec, RngAlgorithm, RngRecordSpec,
};

fn bounded(value: f64, min: f64, max: f64) -> ParameterSpec {
    ParameterSpec {
        value,
        min,
        max,
        vary: true,
        expr: None,
        scale: None,
    }
}

fn graph() -> FitGraphSpec {
    let mut p = HashMap::new();
    p.insert("amplitude".to_string(), bounded(1.0, 0.0, 10.0));
    p.insert("center".to_string(), bounded(-1.0, -3.0, 3.0));
    p.insert("sigma".to_string(), bounded(1.5, 0.05, 4.0));
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes: vec![ModelNodeSpec {
            shared: Default::default(),
            id: "g".to_string(),
            model_type: ModelTypeStr::Gaussian,
            dataset_index: None,
            parameters: p.into_iter().collect(),
            table: None,
        }],
        expr_edges: vec![],
    }
}

fn dataset() -> MeasurementSpec {
    let x: Vec<f64> = (0..80).map(|i| -3.0 + 6.0 * i as f64 / 79.0).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| {
            4.0 * (-(xi - 0.8).powi(2) / (2.0 * 0.4 * 0.4)).exp()
                + 0.01 * ((i * 29 % 13) as f64 / 13.0 - 0.5)
        })
        .collect();
    MeasurementSpec {
        schema_version: None,
        x: vec![x],
        y,
        sigma: None,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

fn run(solver: &str, seed: Option<u64>) -> FitResultSpec {
    let options = FitOptionsSpec {
        solver: solver.to_string(),
        max_iterations: 40,
        seed,
        ..FitOptionsSpec::default()
    };
    fit(&graph(), vec![dataset()], &options).unwrap_or_else(|e| panic!("{solver}: {e}"))
}

/// Options of a global fit with 40 generations and `seed`.
fn options(seed: Option<u64>) -> FitOptionsSpec {
    FitOptionsSpec {
        solver: "global".into(),
        max_iterations: 40,
        seed,
        ..FitOptionsSpec::default()
    }
}

/// The serialised result without its `rng` record.
fn without_rng(r: &FitResultSpec) -> Value {
    let mut v = serde_json::to_value(r).expect("serialise");
    v.as_object_mut().expect("object").remove("rng");
    v
}

/// The fields a replay must reproduce at the bit level: every parameter value,
/// chi2 and `n_iter`.
fn fingerprint(r: &FitResultSpec) -> (Vec<(String, u64)>, u64, u64) {
    let params = r
        .parameters
        .iter()
        .map(|(k, p)| (k.clone(), p.value.to_bits()))
        .collect();
    (params, r.chi2.to_bits(), r.n_iter)
}

/// The seed a result recorded, asserting that it was drawn.
fn drawn_seed(r: &FitResultSpec) -> u64 {
    let rng = r.rng.as_ref().expect("global records its stream");
    assert!(rng.seed_drawn, "the options carried no seed");
    rng.seed
}

#[test]
fn global_without_seed_draws_its_seed_and_says_so() {
    let a = run("global", None);
    let b = run("global", None);
    let (ra, rb) = (
        a.rng.clone().expect("record"),
        b.rng.clone().expect("record"),
    );
    assert_eq!(ra.algorithm, RngAlgorithm::Lcg64MmixV1);
    assert!(ra.seed_drawn && rb.seed_drawn);
    assert!(ra.draws > 0 && rb.draws > 0);
    assert_ne!(ra.seed, rb.seed, "two unseeded fits drew the same seed");
    let wire = serde_json::to_value(&a).expect("serialise");
    assert_eq!(wire["rng"]["algorithm"], "lcg64_mmix_v1");
    assert_eq!(wire["rng"]["seed_drawn"], true);
    assert_eq!(wire["rng"]["seed"], ra.seed);
}

#[test]
fn a_drawn_seed_replays_the_fit_bit_for_bit() {
    let drawn = run("global", None);
    let seed = drawn_seed(&drawn);
    let replay = run("global", Some(seed));
    assert_eq!(fingerprint(&drawn), fingerprint(&replay));
    assert_eq!(without_rng(&drawn), without_rng(&replay));
    let (d, r) = (drawn.rng.expect("record"), replay.rng.expect("record"));
    assert_eq!(
        (d.algorithm, d.seed, d.draws),
        (r.algorithm, r.seed, r.draws)
    );
    assert!(!r.seed_drawn, "an explicit seed is recorded as given");
}

#[test]
fn an_explicit_seed_is_recorded_as_given() {
    let a = run("global", Some(42));
    let b = run("global", Some(42));
    let rng = a.rng.clone().expect("record");
    assert_eq!((rng.algorithm, rng.seed), (RngAlgorithm::Lcg64MmixV1, 42));
    assert!(!rng.seed_drawn);
    assert!(rng.draws > 0);
    assert_eq!(
        serde_json::to_value(&a).expect("serialise")["rng"]["seed_drawn"],
        false
    );
    assert_eq!(fingerprint(&a), fingerprint(&b));
    assert_eq!(a.rng, b.rng);
}

/// A batch of unseeded global fits: every item draws and records its own seed,
/// and the single fit of that item with its recorded seed is the same fit.
#[test]
fn batch_items_draw_their_own_seeds_and_replay() {
    let items = fit_batch(
        &graph(),
        vec![dataset(), dataset(), dataset()],
        &options(None),
    );
    let results: Vec<FitResultSpec> = items.into_iter().map(|r| r.expect("item")).collect();
    let seeds: Vec<u64> = results.iter().map(drawn_seed).collect();
    assert!(seeds[0] != seeds[1] && seeds[1] != seeds[2] && seeds[0] != seeds[2]);
    for (item, seed) in results.iter().zip(seeds) {
        let single = fit(&graph(), vec![dataset()], &options(Some(seed))).expect("replay");
        assert_eq!(fingerprint(item), fingerprint(&single));
        assert_eq!(without_rng(item), without_rng(&single));
    }
}

/// Multi-start rows behave like batch items: each unseeded global row draws and
/// records its own seed, and replays from it.
#[test]
fn multistart_rows_draw_their_own_seeds_and_replay() {
    let starts = vec![vec![1.0, -1.0, 1.5], vec![2.0, 0.5, 0.8]];
    let out = fit_multistart(&graph(), &starts, vec![dataset()], &options(None)).expect("ms");
    let rows: Vec<FitResultSpec> = out.rows.into_iter().map(|r| r.expect("row")).collect();
    let seeds: Vec<u64> = rows.iter().map(drawn_seed).collect();
    assert_ne!(seeds[0], seeds[1]);
    for ((row, seed), start) in rows.iter().zip(seeds).zip(&starts) {
        let one = fit_multistart(
            &graph(),
            std::slice::from_ref(start),
            vec![dataset()],
            &options(Some(seed)),
        )
        .expect("replay")
        .rows
        .remove(0)
        .expect("row");
        assert_eq!(fingerprint(row), fingerprint(&one));
    }
}

/// Inside a `with_sequential` scope (the binding's `threads=1`) the LM
/// refinements of a seeded global fit run one after another on the calling
/// thread and give the same result, `rng` record included.
#[test]
fn a_seeded_global_fit_in_a_sequential_scope_equals_the_parallel_one() {
    let parallel = run("global", Some(42));
    let sequential = spectrafit_graph::with_sequential(|| run("global", Some(42)));
    assert_eq!(
        serde_json::to_value(&sequential).expect("serialise"),
        serde_json::to_value(&parallel).expect("serialise")
    );
}

#[test]
fn another_seed_gives_another_stream() {
    let a = run("global", Some(42));
    let b = run("global", Some(7));
    assert_eq!(b.rng.as_ref().expect("record").seed, 7);
    // `init_fit` on the global path is the model at the DE candidate whose
    // refinement is returned, which depends on the stream.
    assert_ne!(
        serde_json::to_value(&a.init_fit).expect("serialise"),
        serde_json::to_value(&b.init_fit).expect("serialise")
    );
}

/// The draw count follows the documented order: `pop × n` for the initial
/// population, then per generation and candidate 3 (pick3) + 1 (`j_rand`) +
/// `n − 1` (crossover mask).
#[test]
fn draw_count_follows_the_documented_order() {
    let r = run("global", Some(3));
    let n_free = 3u64;
    let pop = (15 * n_free).max(10);
    let gens = r.n_de_generations.expect("generations");
    let expected = pop * n_free + gens * pop * (3 + 1 + (n_free - 1));
    assert_eq!(r.rng.expect("record").draws, expected);
}

#[test]
fn deterministic_solvers_carry_no_rng_record() {
    for solver in ["lm", "trf", "varpro", "irls:huber"] {
        let mut g = graph();
        if solver == "varpro" {
            // VarPro ignores bounds; give it an unbounded graph.
            for node in &mut g.nodes {
                for p in node.parameters.values_mut() {
                    p.min = f64::NEG_INFINITY;
                    p.max = f64::INFINITY;
                }
            }
        }
        let options = FitOptionsSpec {
            solver: solver.to_string(),
            seed: Some(5),
            ..FitOptionsSpec::default()
        };
        let r = fit(&g, vec![dataset()], &options).unwrap_or_else(|e| panic!("{solver}: {e}"));
        assert!(r.rng.is_none(), "{solver}");
        assert!(!serde_json::to_string(&r).expect("json").contains("\"rng\""));
    }
}

#[test]
fn large_seeds_round_trip_exactly() {
    let seed = u64::MAX - 12_345;
    let options = FitOptionsSpec {
        solver: "global".into(),
        seed: Some(seed),
        ..FitOptionsSpec::default()
    };
    let json = serde_json::to_string(&options).expect("json");
    let back: FitOptionsSpec = serde_json::from_str(&json).expect("parse");
    assert_eq!(back.seed, Some(seed));
    let record = RngRecordSpec {
        algorithm: RngAlgorithm::Lcg64MmixV1,
        seed,
        draws: 1,
        seed_drawn: false,
    };
    let back: RngRecordSpec =
        serde_json::from_str(&serde_json::to_string(&record).expect("json")).expect("parse");
    assert_eq!(back, record);
    // Payloads without the field still parse, and `None` is not written.
    let legacy: FitOptionsSpec =
        serde_json::from_str(r#"{"solver":"global","max_iterations":20,"tolerance":1e-8}"#)
            .expect("legacy options");
    assert_eq!(legacy.seed, None);
    assert!(!serde_json::to_string(&legacy)
        .expect("json")
        .contains("seed"));
}
