//! An allocator that remembers the sizes of the large requests for memory, of any thread.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Requests above this size are recorded.
static LIMIT: AtomicUsize = AtomicUsize::new(usize::MAX);
/// The sizes, each once. An allocator cannot keep them in a vector.
static SIZES: [AtomicUsize; 256] = [const { AtomicUsize::new(0) }; 256];

fn record(size: usize) {
    if size <= LIMIT.load(Ordering::Relaxed) {
        return;
    }
    for slot in &SIZES {
        match slot.compare_exchange(0, size, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return,
            Err(known) if known == size => return,
            Err(_) => {}
        }
    }
    // More sizes than slots: the last one keeps the largest.
    SIZES[SIZES.len() - 1].fetch_max(size, Ordering::Relaxed);
}

struct Recording;

// SAFETY: every call goes to `System` unchanged; the record is an array of atomic numbers.
#[allow(unsafe_code)] // an allocator can only be written as an unsafe impl; test build only
unsafe impl GlobalAlloc for Recording {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: the caller's guarantees for `alloc` are passed on.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: the caller's guarantees for `alloc_zeroed` are passed on.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` comes from `System` with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(new_size);
        // SAFETY: `ptr` comes from `System` with this layout.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static RECORDING: Recording = Recording;

/// The sizes above `limit` that `work` asks for at once, in ascending order, and what `work` returns. One test
/// only per binary, since the record is that of the process.
pub fn allocations_over<T>(limit: usize, work: impl FnOnce() -> T) -> (Vec<usize>, T) {
    for slot in &SIZES {
        slot.store(0, Ordering::Relaxed);
    }
    LIMIT.store(limit, Ordering::Relaxed);
    let result = work();
    LIMIT.store(usize::MAX, Ordering::Relaxed);
    let mut sizes: Vec<_> = SIZES.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    sizes.retain(|&size| size > 0);
    sizes.sort_unstable();
    (sizes, result)
}

/// The sizes above `limit` that `large` asks for and `small` does not. The matrix library gives every thread a
/// buffer of twice what it takes for the size of the last processor cache, whatever the problem. A `small` whose whole
/// Jacobian is below `limit` shows that buffer and nothing that grows with the data.
/// A growing block of just the size of that buffer goes unnoticed on that one machine.
pub fn grown_over<T>(
    limit: usize,
    small: impl FnOnce() -> T,
    large: impl FnOnce() -> T,
) -> (Vec<usize>, T) {
    let (fixed, _) = allocations_over(limit, small);
    let (mut sizes, result) = allocations_over(limit, large);
    sizes.retain(|size| !fixed.contains(size));
    (sizes, result)
}
