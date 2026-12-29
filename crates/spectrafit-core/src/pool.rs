//! The engine's own worker pools, built lazily and cached per size.
//!
//! Importing the extension starts no thread. The first call that needs `n`
//! workers builds one Rayon pool of `n` threads named `spectrafit-0` …
//! `spectrafit-{n-1}` (at most 15 characters for any realistic `n`, the Linux
//! limit of a thread name) and keeps it for the life of the process; later
//! calls with the same `n` reuse it. Rayon's global pool is never built by
//! this crate: every entry point that can reach a parallel iterator runs its
//! work through [`run`], so `rayon::current_num_threads()` and every
//! `par_iter` inside the work resolve to the engine pool, not the global one.
//!
//! A count of one is special: the work runs on the calling thread inside
//! [`spectrafit_graph::with_sequential`], which turns every parallel branch of
//! the executor and the solver off, so no worker thread is started at all.
//!
//! The default size, used when the caller passes no count, is
//! `RAYON_NUM_THREADS` when it holds a positive integer (the variable the
//! benchmark and CI jobs already set to pin native pools) and
//! `std::thread::available_parallelism()` otherwise, one if even that fails.
//!
//! No pool has more than [`MAX_THREADS`] workers. A larger count is refused
//! before a thread is started, whether it comes from the caller or from
//! `RAYON_NUM_THREADS`; a machine with more cores gets [`MAX_THREADS`].
//!
//! A forked child has none of the workers of its parent, so it starts with an
//! empty cache and builds pools of its own (the `fork` module).
//!
//! The count changes no number: every parallel site in the workspace is an
//! order-preserving element-wise map, with no floating-point reduction split
//! by work stealing (pinned by `tests/meta/test_no_parallel_reductions.py`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use rayon::ThreadPool;
use spectrafit_graph::PerProcess;

/// The most workers of one pool. Without a limit, a mistyped count starts
/// threads until the operating system refuses.
pub(crate) const MAX_THREADS: usize = 1024;

/// Why [`run`] could not run the work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PoolError {
    /// The caller asked for zero threads.
    ZeroThreads,
    /// The caller asked for this many threads, more than [`MAX_THREADS`].
    TooManyThreads(usize),
    /// `RAYON_NUM_THREADS` asks for this many threads, more than [`MAX_THREADS`].
    TooManyInEnvironment(usize),
    /// Rayon could not build the pool (the message is Rayon's).
    Build(String),
}

/// The name of worker `index`: `spectrafit-{index}`.
pub(crate) fn thread_name(index: usize) -> String {
    format!("spectrafit-{index}")
}

/// Check a count the caller passed; `None` is the default size and passes.
///
/// # Errors
/// [`PoolError::ZeroThreads`] and [`PoolError::TooManyThreads`].
pub(crate) fn check(threads: Option<usize>) -> Result<(), PoolError> {
    match threads {
        Some(0) => Err(PoolError::ZeroThreads),
        Some(n) if n > MAX_THREADS => Err(PoolError::TooManyThreads(n)),
        _ => Ok(()),
    }
}

/// Worker count used when the caller passes none.
///
/// `RAYON_NUM_THREADS` when it parses as a positive integer, else
/// `available_parallelism()`, else one (see [`threads_from_env`]). Read on
/// every call, so it costs one environment lookup; pools are cached by size.
///
/// # Errors
/// [`PoolError::TooManyInEnvironment`] when the variable exceeds [`MAX_THREADS`].
pub(crate) fn default_threads() -> Result<usize, PoolError> {
    threads_from_env(
        std::env::var("RAYON_NUM_THREADS").ok().as_deref(),
        std::thread::available_parallelism().ok().map(usize::from),
    )
}

/// The default worker count from the raw `RAYON_NUM_THREADS` value and the
/// machine's available parallelism: the variable when it is a positive
/// integer (Rayon's own rule), else the parallelism, at most [`MAX_THREADS`],
/// else one.
fn threads_from_env(var: Option<&str>, available: Option<usize>) -> Result<usize, PoolError> {
    match var.and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(n) if n > MAX_THREADS => Err(PoolError::TooManyInEnvironment(n)),
        Some(n) if n > 0 => Ok(n),
        _ => Ok(available.unwrap_or(1).min(MAX_THREADS)),
    }
}

/// Pools built so far, keyed by worker count.
static POOLS: PerProcess<Mutex<HashMap<usize, Arc<ThreadPool>>>> = PerProcess::new();

/// Give a forked child an empty cache, see [`PerProcess::renew`].
///
/// The pools of the parent stay in memory: dropping one would talk to its
/// workers, which the child does not have.
#[cfg(unix)]
pub(crate) fn renew() {
    POOLS.renew();
}

/// The cached pool of `n` workers, built on first use.
///
/// The cache lock is held while a pool is built, so two calls racing for the
/// same size build it once. A poisoned lock is recovered: the map is only
/// ever extended by a complete insert, so it cannot be half-written.
///
/// # Errors
/// [`PoolError::Build`] when Rayon cannot spawn the workers.
pub(crate) fn pool(n: usize) -> Result<Arc<ThreadPool>, PoolError> {
    let mut cache = POOLS.get().lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(existing) = cache.get(&n) {
        return Ok(Arc::clone(existing));
    }
    let built = rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .thread_name(thread_name)
        .build()
        .map_err(|e| PoolError::Build(e.to_string()))?;
    let built = Arc::new(built);
    cache.insert(n, Arc::clone(&built));
    Ok(built)
}

/// Run `work` with `threads` workers.
///
/// - `Some(0)` and more than [`MAX_THREADS`] are rejected before `work` runs.
/// - `Some(1)`, or `None` when the default size is one, runs `work` on the
///   calling thread inside [`spectrafit_graph::with_sequential`]; no worker
///   thread is started.
/// - `Some(n)` runs `work` inside the cached pool of `n` workers
///   (`ThreadPool::install`), `None` inside the pool of [`default_threads`].
///
/// A panic in `work` propagates to the caller, as `install` propagates it.
///
/// # Errors
/// Those of [`check`] and [`default_threads`]; [`PoolError::Build`] when the
/// pool cannot be built.
pub(crate) fn run<T, F>(threads: Option<usize>, work: F) -> Result<T, PoolError>
where
    F: FnOnce() -> T + Send,
    T: Send,
{
    check(threads)?;
    match threads.map_or_else(default_threads, Ok)? {
        1 => Ok(spectrafit_graph::with_sequential(work)),
        n => Ok(pool(n)?.install(work)),
    }
}

/// Build the default pool and start every worker; return its size.
///
/// `broadcast` waits until each worker has run once, so the thread start-up
/// cost is paid here rather than by the first fit. With a default size of one
/// nothing is built (one worker runs on the caller, see [`run`]).
///
/// # Errors
/// Those of [`default_threads`]; [`PoolError::Build`] when the pool cannot be built.
pub(crate) fn warmup() -> Result<usize, PoolError> {
    let n = default_threads()?;
    if n > 1 {
        pool(n)?.broadcast(|_| ());
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_thread_runs_on_the_caller_in_a_sequential_scope() {
        let caller = std::thread::current().id();
        let (id, index, sequential) = run(Some(1), || {
            (
                std::thread::current().id(),
                rayon::current_thread_index(),
                spectrafit_graph::sequential_active(),
            )
        })
        .unwrap();
        assert_eq!(id, caller);
        assert_eq!(index, None);
        assert!(sequential);
    }

    #[test]
    fn four_threads_run_in_a_named_pool_of_four() {
        let (n, name) = run(Some(4), || {
            (
                rayon::current_num_threads(),
                std::thread::current().name().map(str::to_owned),
            )
        })
        .unwrap();
        assert_eq!(n, 4);
        let name = name.unwrap();
        let index: usize = name.strip_prefix("spectrafit-").unwrap().parse().unwrap();
        assert!(index < 4);
        assert!(!spectrafit_graph::sequential_active());
    }

    #[test]
    fn every_worker_of_a_pool_carries_its_name() {
        let names = pool(3).unwrap().broadcast(|ctx| {
            (
                ctx.index(),
                std::thread::current().name().map(str::to_owned),
            )
        });
        for (index, name) in names {
            assert_eq!(name.as_deref(), Some(thread_name(index).as_str()));
        }
    }

    #[test]
    fn names_fit_the_linux_limit() {
        assert_eq!(thread_name(3), "spectrafit-3");
        assert!(thread_name(9999).len() <= 15);
    }

    #[test]
    fn the_same_size_reuses_the_same_pool() {
        let a = pool(2).unwrap();
        let b = pool(2).unwrap();
        assert!(Arc::ptr_eq(&a, &b));
        assert!(!Arc::ptr_eq(&a, &pool(5).unwrap()));
    }

    #[test]
    fn zero_threads_is_rejected_before_any_work() {
        let mut ran = false;
        assert_eq!(run(Some(0), || ran = true), Err(PoolError::ZeroThreads));
        assert!(!ran);
    }

    #[test]
    fn more_threads_than_the_limit_are_rejected_before_any_work() {
        assert_eq!(check(Some(MAX_THREADS)), Ok(()));
        let mut ran = false;
        let refused = Err(PoolError::TooManyThreads(MAX_THREADS + 1));
        assert_eq!(run(Some(MAX_THREADS + 1), || ran = true), refused);
        assert!(!ran);
    }

    #[test]
    fn the_default_runs_with_the_default_size() {
        let n = default_threads().unwrap();
        assert!(n >= 1);
        let (index, size) = run(None, || {
            (
                rayon::current_thread_index(),
                (!spectrafit_graph::sequential_active()).then(rayon::current_num_threads),
            )
        })
        .unwrap();
        if n == 1 {
            assert_eq!((index, size), (None, None));
        } else {
            assert!(index.is_some());
            assert_eq!(size, Some(n));
        }
        assert_eq!(warmup().unwrap(), n);
    }

    #[test]
    fn the_default_follows_rayon_num_threads_then_the_machine() {
        assert_eq!(threads_from_env(Some("3"), Some(8)), Ok(3));
        assert_eq!(threads_from_env(Some(" 2 "), Some(8)), Ok(2));
        assert_eq!(threads_from_env(Some("0"), Some(8)), Ok(8));
        assert_eq!(threads_from_env(Some("many"), Some(8)), Ok(8));
        assert_eq!(threads_from_env(None, Some(8)), Ok(8));
        assert_eq!(threads_from_env(None, None), Ok(1));
    }

    #[test]
    fn the_default_keeps_the_limit() {
        assert_eq!(threads_from_env(Some("1024"), Some(8)), Ok(1024));
        let refused = Err(PoolError::TooManyInEnvironment(1025));
        assert_eq!(threads_from_env(Some("1025"), Some(8)), refused);
        assert_eq!(threads_from_env(None, Some(4096)), Ok(1024));
    }

    #[test]
    fn work_results_and_panics_pass_through() {
        assert_eq!(run(Some(2), || 7).unwrap(), 7);
        let caught = std::panic::catch_unwind(|| run(Some(2), || panic!("inside")));
        assert!(caught.is_err());
    }
}
