//! Native batch fit: many independent spectra, one graph, one call.
//!
//! `fit_batch` is **not** the joint multi-dataset fit. `fit(graph, [A, B, C])`
//! fits one shared model to all datasets at once; `fit_batch(graph, [A, B, C])`
//! runs three independent fits, one per dataset, and returns three results in
//! input order. Datasets may have different lengths.
//!
//! Each item calls [`crate::fit`] unchanged with a one-element dataset list,
//! inside [`spectrafit_graph::with_sequential`], so the batch parallelises over
//! spectra only and each inner fit runs serially. Every
//! item is bitwise equal to the corresponding single `fit` call at any Rayon
//! pool size: the fits share no state, no reduction crosses items, and the
//! point-level parallel paths a single `fit` may take (`spectrafit-graph`
//! executor) are order-preserving element-wise maps.
//!
//! `solver = "global"` without a seed draws one seed per item, so items differ
//! from run to run; each item's `rng` record holds its seed, and the single fit
//! with that seed equals the item bit for bit.
//!
//! Fits whose operators keep very many values run on fewer threads
//! ([`run_within_memory`]), so that a batch does not need the memory of such a fit on
//! every thread. The results are the same.
//!
//! The batch runs in the caller's current Rayon pool; the PyO3 binding installs
//! a pool of the requested size around the call. Called inside
//! [`spectrafit_graph::with_sequential`], the items run one after another on
//! the calling thread instead, and no Rayon pool is touched; the results are
//! the same.

use rayon::prelude::*;
use spectrafit_graph::CompiledGraphCache;
use spectrafit_types::{
    check_schema_version, CoreError, FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec,
};

/// The values that the operators of fits running at the same time may keep together; a fit that needs more
/// runs alone. Between 12 and 100 bytes per value were measured.
#[cfg(not(test))]
const KEPT_TOGETHER: usize = 1 << 28;
/// So few that small fits are large ones in the tests.
#[cfg(test)]
const KEPT_TOGETHER: usize = 1 << 14;

/// Run `fit` on each of `items` with its position, on all threads, and give the results in their order.
///
/// `values` says for each item how many values the operators of its fit keep. Items of which every thread
/// can hold one run first. The larger ones follow in so few runs, one after the other in each, that they stay
/// within [`KEPT_TOGETHER`]. Threads that only waited would not do, since each keeps the memory of
/// its last fit.
pub(crate) fn run_within_memory<T: Send, R: Send>(
    items: Vec<T>,
    values: &[usize],
    fit: impl Fn((usize, T)) -> R + Send + Sync,
) -> Vec<R> {
    let share = KEPT_TOGETHER / rayon::current_num_threads();
    let largest = values.iter().copied().max().unwrap_or(0);
    let items = items.into_iter().enumerate();
    if largest <= share {
        let items: Vec<_> = items.collect();
        return items.into_par_iter().with_min_len(1).map(fit).collect();
    }
    let (small, mut large): (Vec<_>, Vec<_>) = items.partition(|(i, _)| values[*i] <= share);
    let fit = |(i, item)| (i, fit((i, item)));
    let mut done: Vec<(usize, R)> = small.into_par_iter().with_min_len(1).map(fit).collect();
    let in_a_row = large.len().div_ceil((KEPT_TOGETHER / largest).max(1));
    let mut runs = Vec::new();
    while !large.is_empty() {
        let rest = large.split_off(in_a_row.min(large.len()));
        runs.push(std::mem::replace(&mut large, rest));
    }
    let run = |run: Vec<_>| run.into_iter().map(fit).collect::<Vec<_>>();
    let runs: Vec<_> = runs.into_par_iter().with_min_len(1).map(run).collect();
    done.extend(runs.into_iter().flatten());
    done.sort_unstable_by_key(|(i, _)| *i);
    done.into_iter().map(|(_, result)| result).collect()
}

/// How many values the operators keep in a fit of `graph` to each of `datasets`, for [`run_within_memory`].
/// Spectra on the axis of the first one are not counted again.
pub(crate) fn values_of_each(graph: &FitGraphSpec, datasets: &[MeasurementSpec]) -> Vec<usize> {
    fn axis(data: &MeasurementSpec) -> &[f64] {
        data.x.first().map_or(&[][..], Vec::as_slice)
    }
    let Some(first) = datasets.first().map(axis) else {
        return Vec::new();
    };
    let of_first = spectrafit_graph::values_kept(graph, &[first]);
    let values = |data: &MeasurementSpec| match axis(data) {
        x if graph.operators.is_empty() || x == first => of_first,
        x => spectrafit_graph::values_kept(graph, &[x]),
    };
    datasets.par_iter().map(values).collect()
}

/// Run one independent fit per dataset and return the results in input order.
///
/// Item `i` of the output is exactly `fit(graph, vec![datasets[i]], options)`,
/// in the caller's Rayon pool, or serially on the calling thread inside a
/// [`spectrafit_graph::with_sequential`] scope, except in three ways. An error about the data names the
/// dataset by its index in the batch. A panic
/// inside that fit is caught and returned as
/// [`CoreError::Eval`] for that item only: one bad spectrum does not discard
/// the others. And the `schema_version`s are checked before the fit by
/// [`check_item_versions`], so an unsupported graph or options version is the
/// error of every item and an unsupported dataset version names the dataset by
/// its index in the batch (`measurement i`), not by its index in the
/// one-element list the inner fit sees.
pub fn fit_batch(
    graph: &FitGraphSpec,
    datasets: Vec<MeasurementSpec>,
    options: &FitOptionsSpec,
) -> Vec<Result<FitResultSpec, CoreError>> {
    let cache = CompiledGraphCache::current();
    let fit_one = |(index, dataset): (usize, MeasurementSpec)| {
        cache.scope(|| fit_item(graph, options, index, dataset))
    };
    let (started, items) = (std::time::Instant::now(), datasets.len());
    let results = if spectrafit_graph::sequential_active() {
        datasets.into_iter().enumerate().map(fit_one).collect()
    } else {
        let values = values_of_each(graph, &datasets);
        run_within_memory(datasets, &values, fit_one)
    };
    crate::dispatch::print_engine_time(started, items);
    results
}

/// Item `index` of a batch: the checks of its versions and its fit.
pub(crate) fn fit_item(
    graph: &FitGraphSpec,
    options: &FitOptionsSpec,
    index: usize,
    dataset: MeasurementSpec,
) -> Result<FitResultSpec, CoreError> {
    check_item_versions(graph, options, index, &dataset)?;
    fit_isolated(graph, dataset, options).map_err(|e| e.in_dataset(index))
}

/// The `schema_version` checks of batch item `index`: the graph and the
/// options, which the whole batch shares, then the dataset, named
/// `measurement {index}`.
///
/// # Errors
/// [`CoreError::Spec`] with kind `UnsupportedSchemaVersion`.
fn check_item_versions(
    graph: &FitGraphSpec,
    options: &FitOptionsSpec,
    index: usize,
    dataset: &MeasurementSpec,
) -> Result<(), CoreError> {
    check_schema_version("graph", Some(graph.schema_version.as_str()))?;
    check_schema_version("options", options.schema_version.as_deref())?;
    check_schema_version(
        &format!("measurement {index}"),
        dataset.schema_version.as_deref(),
    )
}

/// One batch item: `fit` on a single dataset with its panics isolated.
fn fit_isolated(
    graph: &FitGraphSpec,
    dataset: MeasurementSpec,
    options: &FitOptionsSpec,
) -> Result<FitResultSpec, CoreError> {
    fit_isolated_datasets(graph, vec![dataset], options)
}

/// `fit` on `datasets`, run serially, with its panics isolated: one item of a
/// batch or one start of a multi-start fit.
pub(crate) fn fit_isolated_datasets(
    graph: &FitGraphSpec,
    datasets: Vec<MeasurementSpec>,
    options: &FitOptionsSpec,
) -> Result<FitResultSpec, CoreError> {
    #[cfg(test)]
    tests::note_thread(graph);
    // AssertUnwindSafe: the closure owns `datasets` and only reads `graph` and
    // `options`; an unwind leaves no shared value half-modified.
    // Inner fit serial: a batch or multi-start parallelises over items only.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        #[cfg(test)]
        tests::panic_if_labelled(&datasets);
        spectrafit_graph::with_sequential(|| crate::fit(graph, datasets, options))
    }))
    .unwrap_or_else(|payload| {
        let msg = payload
            .downcast_ref::<&str>()
            .map(|s| (*s).to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "unknown panic".to_string());
        Err(CoreError::Eval(format!(
            "internal error (Rust panic) in batch item: {msg}"
        )))
    })
}

#[cfg(test)]
mod tests {
    //! How a batch is split when its fits need much memory.
    use super::*;
    use serde_json::json;
    use std::collections::BTreeSet;
    use std::sync::Mutex;

    /// The id of the first node of every graph fitted here, with the thread that fitted it.
    static SEEN: Mutex<Vec<(String, Option<usize>)>> = Mutex::new(Vec::new());

    pub(super) fn note_thread(graph: &FitGraphSpec) {
        let id = graph.nodes.first().map_or(String::new(), |n| n.id.clone());
        let mut seen = SEEN.lock().expect("a list");
        seen.push((id, rayon::current_thread_index()));
    }

    /// Panics as a fit could, for a dataset labelled for it: with a text, with a formatted text or
    /// with something that is no text.
    pub(super) fn panic_if_labelled(datasets: &[MeasurementSpec]) {
        match datasets.first().and_then(|d| d.label.as_deref()) {
            Some("panic: text") => panic!("a plain text"),
            Some("panic: formatted") => panic!("{} points", datasets[0].y.len()),
            Some("panic: number") => std::panic::panic_any(7),
            _ => {}
        }
    }

    fn on_threads<T: Send>(n: usize, call: impl FnOnce() -> T + Send) -> T {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(n).build();
        pool.expect("a pool").install(call)
    }

    /// The most items at a time, and that the results have the order of the items.
    fn at_a_time(values: &[usize]) -> usize {
        let running = Mutex::new((0_usize, 0_usize));
        let fit = |(i, item): (usize, usize)| {
            {
                let mut now = running.lock().expect("a count");
                now.0 += 1;
                now.1 = now.1.max(now.0);
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
            running.lock().expect("a count").0 -= 1;
            (i, item)
        };
        let items: Vec<usize> = (0..values.len()).map(|i| 10 * i).collect();
        let done = on_threads(8, || run_within_memory(items, values, fit));
        let expected: Vec<_> = (0..values.len()).map(|i| (i, 10 * i)).collect();
        assert_eq!(done, expected);
        let most = running.lock().expect("a count").1;
        most
    }

    #[test]
    fn large_items_run_few_at_a_time() {
        assert_eq!(at_a_time(&[]), 0);
        assert!(at_a_time(&[KEPT_TOGETHER / 8; 64]) > 2);
        for n in [3, 5] {
            assert!(at_a_time(&vec![KEPT_TOGETHER / 2; n]) <= 2, "{n}");
        }
        assert_eq!(at_a_time(&[KEPT_TOGETHER / 2; 40]), 2);
        assert_eq!(at_a_time(&[KEPT_TOGETHER; 6]), 1);
        assert_eq!(at_a_time(&[usize::MAX; 6]), 1);
        // One large item leaves the threads to the small ones.
        let mut mixed = vec![1; 64];
        mixed[20] = usize::MAX;
        assert!(at_a_time(&mixed) > 2);
    }

    fn graph(id: &str) -> FitGraphSpec {
        let free = |v: f64| json!({"value": v, "min": null, "max": null, "vary": true});
        let graph = json!({"schema_version": "0.2", "expr_edges": [],
            "nodes": [{"id": id, "model_type": "gaussian", "parameters":
                {"amplitude": free(1.0), "center": free(9.0), "sigma": free(2.0)}}],
            "operators": [{"id": "o", "kind": "broaden", "inputs": [id], "kernel": "gaussian",
                "window": 900.0, "parameters": {"sigma": {"value": 1.0, "min": null, "max": null,
                "vary": false}}}]});
        serde_json::from_value(graph).expect("a graph")
    }

    fn data(n: usize) -> MeasurementSpec {
        let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|x| (-(x - 10.0).powi(2) / 9.0).exp())
            .collect();
        serde_json::from_value(json!({"x": [x], "y": y})).expect("data")
    }

    #[test]
    fn every_dataset_has_a_count_of_its_own() {
        let graph = graph("count");
        let counts = values_of_each(&graph, &[data(20), data(400), data(20)]);
        let alone = |n: usize| spectrafit_graph::values_kept(&graph, &[&data(n).x[0]]);
        assert_eq!(counts, [alone(20), alone(400), alone(20)]);
        assert!(alone(400) > alone(20) && alone(20) > KEPT_TOGETHER / 2);
        assert!(values_of_each(&graph, &[]).is_empty());
    }

    /// A panic in some items is their error alone: the others have the bits of a single fit and
    /// their places, in a pool and in a sequential scope.
    #[test]
    fn a_panic_in_an_item_leaves_its_neighbours_alone() {
        let options: FitOptionsSpec = serde_json::from_value(
            json!({"solver": "lm", "max_iterations": 50, "tolerance": 1e-8}),
        )
        .expect("options");
        let graph = graph("panics");
        let panics = [
            (1, "panic: text", "a plain text"),
            (3, "panic: formatted", "23 points"),
            (4, "panic: number", "unknown panic"),
        ];
        let mut items: Vec<_> = (20..27).map(data).collect();
        for (i, label, _) in panics {
            items[i].label = Some(label.into());
        }
        let pooled = on_threads(3, || fit_batch(&graph, items.clone(), &options));
        let serial =
            spectrafit_graph::with_sequential(|| fit_batch(&graph, items.clone(), &options));
        for results in [pooled, serial] {
            assert_eq!(results.len(), items.len());
            for (i, got) in results.into_iter().enumerate() {
                if let Some((_, _, text)) = panics.iter().find(|(at, ..)| *at == i) {
                    let message = got.expect_err("a panic").to_string();
                    let end = format!("internal error (Rust panic) in batch item: {text}");
                    assert!(message.ends_with(&end), "{i}: {message}");
                    continue;
                }
                let got = got.expect("a fit");
                let alone = crate::fit(&graph, vec![items[i].clone()], &options).expect("a fit");
                assert_eq!(got.chi2.to_bits(), alone.chi2.to_bits(), "{i}");
                assert_eq!(got.best_fit, alone.best_fit, "{i}");
            }
        }
    }

    /// Fits that each need more than half of the room run on one thread, by every way to run many.
    #[test]
    fn batches_and_starts_of_large_fits_have_one_thread() {
        let options: FitOptionsSpec = serde_json::from_value(
            json!({"solver": "lm", "max_iterations": 50, "tolerance": 1e-8}),
        )
        .expect("options");
        let threads = |id: &str| {
            let seen = SEEN.lock().expect("a list");
            let own = seen.iter().filter(|(seen, _)| seen == id);
            let own: Vec<Option<usize>> = own.map(|(_, thread)| *thread).collect();
            (own.len(), own.into_iter().collect::<BTreeSet<_>>().len())
        };
        let many = vec![data(20); 12];
        let single = crate::fit(&graph("batch"), vec![data(20)], &options).expect("a fit");
        let batch = on_threads(8, || fit_batch(&graph("batch"), many, &options));
        for got in batch {
            assert_eq!(got.expect("a fit").chi2.to_bits(), single.chi2.to_bits());
        }
        assert_eq!(threads("batch"), (12, 1));
        let starts = vec![vec![1.0, 9.0, 2.0]; 12];
        let rows = on_threads(8, || {
            crate::fit_multistart(&graph("starts"), &starts, vec![data(20)], &options)
        });
        assert_eq!(rows.expect("starts").rows.len(), 12);
        assert_eq!(threads("starts"), (12, 1));
    }
}
