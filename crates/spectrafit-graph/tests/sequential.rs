//! `with_sequential`: a scope in which the executor's
//! point-parallel branches are off on the current thread. Batch items run
//! inside it, so a batch parallelises over spectra only.

use spectrafit_graph::{sequential_active, with_sequential};

#[test]
fn flag_is_set_inside_and_restored_after() {
    assert!(!sequential_active());
    let inside = with_sequential(sequential_active);
    assert!(inside);
    assert!(!sequential_active());
}

#[test]
fn nested_scopes_restore_the_outer_state() {
    with_sequential(|| {
        with_sequential(|| assert!(sequential_active()));
        assert!(sequential_active());
    });
    assert!(!sequential_active());
}

#[test]
fn flag_is_restored_after_a_panic() {
    let caught = std::panic::catch_unwind(|| with_sequential(|| panic!("inside")));
    assert!(caught.is_err());
    assert!(!sequential_active());
}

#[test]
fn flag_is_per_thread() {
    with_sequential(|| {
        let other = std::thread::spawn(sequential_active).join().expect("join");
        assert!(!other);
    });
}
