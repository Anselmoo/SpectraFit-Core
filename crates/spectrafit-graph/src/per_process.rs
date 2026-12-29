//! A value that a forked process starts anew.

use std::sync::OnceLock;

/// A process-wide value that a child made by `fork` does not share with its parent.
///
/// The memory of the child is a copy, in which a lock may be held by a thread that the child does not
/// have. So the child never looks at the value of its parent again: [`renew`](Self::renew) adds a
/// new value behind it, and [`get`](Self::get) returns the last one. The older values are not dropped.
#[derive(Debug)]
pub struct PerProcess<T> {
    value: OnceLock<T>,
    of_child: OnceLock<Box<Self>>,
}

impl<T: Default> PerProcess<T> {
    /// A value that is made on first use.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            value: OnceLock::new(),
            of_child: OnceLock::new(),
        }
    }

    fn last(&self) -> &Self {
        let mut last = self;
        while let Some(next) = last.of_child.get() {
            last = next;
        }
        last
    }

    /// The value of this process.
    pub fn get(&self) -> &T {
        self.last().value.get_or_init(T::default)
    }

    /// Start with a new value. To be called in a forked child while it has one thread only.
    pub fn renew(&self) {
        // Nobody else sets it at the same time, so this cannot fail.
        let _ = self.last().of_child.set(Box::new(Self::new()));
    }
}

impl<T: Default> Default for PerProcess<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn each_generation_has_a_value_of_its_own() {
        let value = PerProcess::<Mutex<Vec<u8>>>::new();
        for generation in 0..3 {
            assert!(value.get().lock().unwrap().is_empty());
            value.get().lock().unwrap().push(generation);
            assert_eq!(*value.get().lock().unwrap(), [generation]);
            value.renew();
        }
    }

    #[test]
    fn a_lock_that_nobody_releases_does_not_reach_the_child() {
        let value = PerProcess::<Mutex<u8>>::new();
        let held = value.get().lock().unwrap();
        value.renew();
        assert!(value.get().try_lock().is_ok());
        drop(held);
    }
}
