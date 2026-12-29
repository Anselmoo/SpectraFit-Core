//! The global search refines the start of the request too, so it does not end above a successful local fit from
//! there whose parameters the data determine.

#[path = "common/requests.rs"]
mod requests;

use requests::{dataset, free, gaussian, graph, grid, in_pool, node, options, peak, Normal};
use spectrafit_solver::{fit, fit_batch};
use spectrafit_types::{
    BudgetSpec, DeUpdate, FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec,
    ModelTypeStr,
};

const PEAKS: [[f64; 3]; 3] = [[5.0, -3.0, 0.8], [3.0, 0.0, 0.7], [2.0, 3.0, 0.9]];
const START: [[f64; 3]; 3] = [[4.0, -3.2, 1.0], [2.0, 0.3, 1.0], [1.0, 3.5, 1.0]];

/// Three separate peaks on a level, without bounds: a search over ten parameters that often ends in a merged peak.
fn data() -> MeasurementSpec {
    let mut noise = Normal(11);
    let x = grid(300, -10.0, 10.0);
    let curve = |x: f64| PEAKS.iter().map(|&p| peak(x, p)).sum::<f64>() + 0.5;
    let y = x.iter().map(|&x| curve(x) + 0.05 * noise.draw()).collect();
    dataset(x, y, None)
}

fn request(start: [[f64; 3]; 3]) -> FitGraphSpec {
    let [a, b, c] = start;
    let level = node("k", ModelTypeStr::Constant, None, &[("c", free(0.0))]);
    let peaks = [
        gaussian("a", None, a),
        gaussian("b", None, b),
        gaussian("c", None, c),
    ];
    graph(peaks.into_iter().chain([level]).collect())
}

fn search(seed: u64) -> FitOptionsSpec {
    FitOptionsSpec {
        seed: Some(seed),
        ..options("global", "dense")
    }
}

fn run(graph: &FitGraphSpec, options: &FitOptionsSpec) -> FitResultSpec {
    fit(graph, vec![data()], options).expect("the fit runs")
}

fn json(result: &FitResultSpec) -> serde_json::Value {
    serde_json::to_value(result).expect("a result is JSON")
}

/// Both ways to update the population, over twelve seeds.
#[test]
fn a_search_does_not_end_above_the_local_fit_from_its_start() {
    let local = run(&request(START), &options("lm", "dense"));
    assert!(local.success, "{}", local.message);
    for de_update in [DeUpdate::Immediate, DeUpdate::Generational] {
        for seed in 0..12 {
            let options = FitOptionsSpec {
                de_update,
                ..search(seed)
            };
            let found = run(&request(START), &options);
            let context = format!("{de_update:?}, {seed}");
            assert!(found.success, "{context}: {}", found.message);
            assert!(
                found.chi2 <= local.chi2 * (1.0 + 1e-6),
                "{context}: {} above {}",
                found.chi2,
                local.chi2
            );
            assert!(found.n_de_generations.is_some() && found.rng.is_some());
        }
    }
}

/// The same with a width limited below its true value of 0.9. The local fit then ends on that limit, a success that
/// says so, and a search that has merged two peaks has no such warning.
#[test]
fn a_local_fit_on_a_limit_of_the_request_counts_as_well() {
    for limit in [0.65, 0.85] {
        let mut limited = request(START);
        let width = limited.nodes[2].parameters.get_mut("sigma").expect("one");
        (width.value, width.max) = (0.6, limit);
        let local = run(&limited, &options("lm", "dense"));
        assert!(local.success, "{limit}: {}", local.message);
        assert_eq!(local.parameters["c.sigma"].value, limit);
        for seed in 0..12 {
            let found = run(&limited, &search(seed));
            let context = format!("{limit}, {seed}");
            assert!(found.success, "{context}: {}", found.message);
            assert!(
                found.chi2 <= local.chi2 * (1.0 + 1e-6),
                "{context}: {} above {}",
                found.chi2,
                local.chi2
            );
        }
    }
}

/// The search itself does not see the start: it draws the same numbers over the same generations, whatever the
/// start is, and a start that leads nowhere changes nothing in the result.
#[test]
fn a_start_that_helps_nothing_leaves_the_result_of_the_search() {
    // Two starts at which a local fit gets nowhere: all peaks at one place far outside the data, or of width 0.
    let far = [[1.0, 500.0, 0.01]; 3];
    let flat = START.map(|[a, c, _]| [a, c, 0.0]);
    let mut kept = 0;
    for seed in 0..12 {
        let good = run(&request(START), &search(seed));
        let (far, flat) = (
            run(&request(far), &search(seed)),
            run(&request(flat), &search(seed)),
        );
        for other in [&far, &flat] {
            assert_eq!(other.rng, good.rng, "{seed}");
            assert_eq!(other.n_de_generations, good.n_de_generations, "{seed}");
            assert!(good.chi2 <= other.chi2 * (1.0 + 1e-6), "{seed}");
        }
        assert_eq!(
            json(&far)["parameters"],
            json(&flat)["parameters"],
            "{seed}"
        );
        kept += usize::from(json(&far)["parameters"] == json(&good)["parameters"]);
    }
    // Where the search has found the minimum by itself, its own end point stays, bit for bit.
    assert!(kept > 0 && kept < 12, "{kept}");
}

#[test]
fn the_result_is_the_same_on_any_number_of_threads() {
    for de_update in [DeUpdate::Immediate, DeUpdate::Generational] {
        for seed in [0, 1, 2, 3] {
            let options = FitOptionsSpec {
                de_update,
                de_refine_top_k: Some(3),
                ..search(seed)
            };
            let one = json(&in_pool(1, || run(&request(START), &options)));
            for threads in [2, 3, 7] {
                let many = json(&in_pool(threads, || run(&request(START), &options)));
                assert_eq!(many, one, "{de_update:?}, {seed}, {threads} threads");
            }
            // An item of a batch runs serially.
            let item = fit_batch(&request(START), vec![data()], &options).remove(0);
            assert_eq!(
                json(&item.expect("fits")),
                one,
                "{de_update:?}, {seed}, batch"
            );
        }
    }
}

/// A start outside the bounds is projected onto them, as in a local fit.
#[test]
fn a_start_outside_the_bounds_is_no_error() {
    let mut outside = request(START);
    let height = outside.nodes[0]
        .parameters
        .get_mut("amplitude")
        .expect("one");
    (height.value, height.max) = (50.0, 20.0);
    let local = run(&outside, &options("lm", "dense"));
    for seed in 0..4 {
        let found = run(&outside, &search(seed));
        assert!(found.success, "{seed}: {}", found.message);
        assert!(found.chi2 <= local.chi2 * (1.0 + 1e-6), "{seed}");
        assert_eq!(found.parameters["a.amplitude"].max, Some(20.0));
    }
}

/// The start is refined within the budget too: with 150 candidates 1500 evaluations leave 600 or more for the
/// refinements, enough for six of them.
#[test]
fn a_budget_keeps_a_share_for_the_start() {
    let local = run(&request(START), &options("lm", "dense"));
    for seed in 0..6 {
        let options = FitOptionsSpec {
            budget: Some(BudgetSpec {
                max_nfev: Some(1500),
                ..Default::default()
            }),
            ..search(seed)
        };
        let found = run(&request(START), &options);
        assert!(
            found.chi2 <= local.chi2 * (1.0 + 1e-6),
            "{seed}: {}",
            found.chi2
        );
        assert!(found.n_func_evals.expect("a count") <= 1500, "{seed}");
    }
}

/// The minimum the start leads to is in the list of the minima when the search has another one.
#[test]
fn the_minimum_of_the_start_is_listed() {
    let listing = FitOptionsSpec {
        de_refine_top_k: Some(12),
        ..search(0)
    };
    let found = run(&request(START), &listing);
    assert_eq!(found.minima[0].chi2.to_bits(), found.chi2.to_bits());
    assert!(found
        .minima
        .windows(2)
        .all(|pair| pair[0].chi2 <= pair[1].chi2 * (1.0 + 1e-6)));
}
