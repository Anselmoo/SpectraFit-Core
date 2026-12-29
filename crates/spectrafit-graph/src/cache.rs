//! Compiled structures, kept for the next graph that differs in numbers only.
//!
//! One fit compiles its graph at several points, and a series of fits repeats the graph with other
//! starts, bounds and fixed parameters. [`CompiledGraph::compile`] asks the cache of the
//! thread for the [`Topology`] and works out everything that depends on numbers anew each
//! time, so a result does not depend on what was fitted before.

use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use spectrafit_types::{CoreError, FitGraphSpec};

use crate::per_process::PerProcess;
use crate::topology::{Topology, TopologyKey};
use crate::validate::numbers_are_usable;
use crate::CompiledGraph;

/// Most structures a cache keeps; the one that was not used for the longest time goes first.
const CAPACITY: usize = 32;

/// Most text and table values, in bytes, in the key of a structure that is kept. A larger graph is compiled each time, so
/// the memory stays bounded whatever is fitted.
const MAX_KEY_BYTES: usize = 1 << 17;

/// Compiled structures by [`TopologyKey`], with a count of how many were built.
///
/// There is one for the process; [`scope`](Self::scope) puts another in its place for a
/// piece of work on one thread, for example to count its compilations.
#[derive(Default)]
pub struct CompiledGraphCache {
    /// The last used entry stands last.
    entries: Mutex<Vec<(TopologyKey, Arc<Topology>)>>,
    compiled: AtomicUsize,
}

static SHARED: PerProcess<Arc<CompiledGraphCache>> = PerProcess::new();

thread_local! {
    static CURRENT: RefCell<Option<Arc<CompiledGraphCache>>> = const { RefCell::new(None) };
}

/// Restores the cache of the thread on drop, so the scope also ends when its closure unwinds.
struct ScopeGuard(Option<Arc<CompiledGraphCache>>);

impl Drop for ScopeGuard {
    fn drop(&mut self) {
        CURRENT.with(|c| c.replace(self.0.take()));
    }
}

impl CompiledGraphCache {
    /// Give a forked child an empty cache for the process. To be called there while it has one thread
    /// only: another thread of the parent may have held the lock of the copied cache.
    pub fn renew_shared() {
        SHARED.renew();
    }

    /// An empty cache.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::default()
    }

    /// The cache [`CompiledGraph::compile`] uses on this thread.
    #[must_use]
    pub fn current() -> Arc<Self> {
        CURRENT
            .with(|c| c.borrow().clone())
            .unwrap_or_else(|| Arc::clone(SHARED.get()))
    }

    /// Run `f` with this cache as the one of the thread. Work that `f` hands to other threads
    /// takes it along by a `scope` of its own there.
    pub fn scope<T>(self: &Arc<Self>, f: impl FnOnce() -> T) -> T {
        let before = CURRENT.with(|c| c.replace(Some(Arc::clone(self))));
        let _guard = ScopeGuard(before);
        f()
    }

    /// How many structures this cache had to build so far.
    #[must_use]
    pub fn compile_count(&self) -> usize {
        self.compiled.load(Ordering::Relaxed)
    }

    /// Compile `graph`, with the structure of an earlier graph where there is one.
    ///
    /// # Errors
    /// As [`CompiledGraph::compile`]: the first problem of the graph, the same with and
    /// without an entry in the cache.
    pub fn compile(&self, graph: &FitGraphSpec) -> Result<CompiledGraph, CoreError> {
        let topology = self.topology(graph)?;
        Ok(CompiledGraph::bind(&topology, graph))
    }

    fn topology(&self, graph: &FitGraphSpec) -> Result<Arc<Topology>, CoreError> {
        let key = TopologyKey::of(graph);
        if key.bytes() > MAX_KEY_BYTES {
            return self.build(graph);
        }
        // Held while a structure is built, so that threads with the same graph build it once.
        let mut entries = self.entries();
        if let Some(i) = entries.iter().rposition(|(k, _)| *k == key) {
            // The entry vouches for the rules on the structure, not for the numbers. The full
            // check names the problem.
            if !numbers_are_usable(graph) {
                drop(entries);
                return self.build(graph);
            }
            let entry = entries.remove(i);
            let topology = Arc::clone(&entry.1);
            entries.push(entry);
            return Ok(topology);
        }
        let topology = self.build(graph)?;
        if entries.len() >= CAPACITY {
            entries.remove(0);
        }
        entries.push((key, Arc::clone(&topology)));
        Ok(topology)
    }

    fn build(&self, graph: &FitGraphSpec) -> Result<Arc<Topology>, CoreError> {
        let topology = Topology::build(graph)?;
        self.compiled.fetch_add(1, Ordering::Relaxed);
        Ok(Arc::new(topology))
    }

    /// A panic while the lock was held leaves whole entries only, so they stay in use.
    fn entries(&self) -> MutexGuard<'_, Vec<(TopologyKey, Arc<Topology>)>> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
