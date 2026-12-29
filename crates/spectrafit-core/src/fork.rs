//! What the engine does when the Python process forks.
//!
//! `fork` copies the memory of the process and only the thread that calls it.
//! Three things would make a core call in the child wait for ever: a cached
//! worker pool, whose workers are not there; a lock that another thread held at
//! that moment; and a value that another thread was just building for its first
//! use.
//!
//! The first two are state of the engine, which the child starts anew
//! ([`spectrafit_graph::PerProcess`]). The third concerns a few constants of the
//! engine and of the libraries it calls; they are built when this
//! module is loaded, before any thread can call it. No lock is held during a fork,
//! so threads that fork at the same time do not wait for each other.
//!
//! Python calls the hook (`os.register_at_fork`) for `os.fork` and
//! `multiprocessing`. Not covered are:
//!
//! - a `fork` while another thread is in the first call of the Python package, which
//!   loads this module and in which Pydantic builds values of its own;
//! - a `fork` from C that does not tell Python;
//! - a hook that was registered before this module was loaded and calls the engine
//!   in the child, since it runs before ours.

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};
use numpy::{PyArray1, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyCFunction, PyDict};
use pyo3::PyTypeInfo;
use spectrafit_graph::CompiledGraphCache;
use spectrafit_models::reference::Reference;

use crate::errors::{
    EngineError, InternalError, OutOfTableError, ParseError, PayloadTooLargeError, SpecError,
};

/// Build what would be built on first use.
///
/// # Errors
/// The exception of NumPy when the array cannot be made.
fn build_constants(py: Python<'_>) -> PyResult<()> {
    let _ = spectrafit_types::schema_hashes();
    drop(Reference::example());
    // Large enough that faer asks for the sizes of the processor caches.
    let a = Mat::<f64>::identity(64, 64);
    let mut product = Mat::<f64>::zeros(64, 64);
    matmul(&mut product, Accum::Replace, &a, &a, 1.0, Par::Seq);
    // The queues of Rayon's workers share this value. Do not start workers here to
    // build it: with two that had ended, some children crashed in glibc's `pthread_create`.
    let _ = crossbeam_epoch::default_collector();
    // NumPy's functions, the class that owns a returned array and the state of its borrows.
    PyArray1::from_vec(py, vec![0.0_f64]).try_readonly()?;
    for class in [
        SpecError::type_object,
        ParseError::type_object,
        OutOfTableError::type_object,
        PayloadTooLargeError::type_object,
        EngineError::type_object,
        InternalError::type_object,
    ] {
        class(py);
    }
    Ok(())
}

/// Give the child pools and caches of its own.
fn renew() {
    crate::pool::renew();
    CompiledGraphCache::renew_shared();
}

/// Prepare the process for forks. To be called when the module is loaded.
///
/// # Errors
/// The exception of `os.register_at_fork` or of NumPy.
pub(crate) fn prepare(py: Python<'_>) -> PyResult<()> {
    build_constants(py)?;
    let hooks = PyDict::new(py);
    let renew = PyCFunction::new_closure(py, None, None, |_, _| renew())?;
    hooks.set_item("after_in_child", renew)?;
    py.import("os")?
        .call_method("register_at_fork", (), Some(&hooks))?;
    Ok(())
}
