//! Floats in a saved state: every number comes back with its bits.
//!
//! JSON has no infinity and no NaN, and `serde_json` writes `null` for them. Here they are written
//! by name (`"inf"`, `"-inf"`, `"NaN"`); a finite number stays a number.

use serde::de::Error;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// A float as it is written.
#[derive(Serialize, Deserialize)]
#[serde(untagged)]
pub enum Written {
    /// A finite value.
    Finite(f64),
    /// The name of any other one.
    Named(String),
}

/// A float, or a nest of lists and pairs of them.
pub trait Floats: Sized {
    /// The same nest with written floats.
    type Written: Serialize + for<'de> Deserialize<'de>;
    /// The value as it is written.
    fn written(&self) -> Self::Written;
    /// The value that was written, or `None` for a name that is no float.
    fn read(written: Self::Written) -> Option<Self>;
}

impl Floats for f64 {
    type Written = Written;
    fn written(&self) -> Written {
        if self.is_finite() {
            Written::Finite(*self)
        } else {
            Written::Named(self.to_string())
        }
    }
    fn read(written: Written) -> Option<Self> {
        match written {
            Written::Finite(v) => Some(v),
            Written::Named(name) => name.parse().ok().filter(|v: &f64| !v.is_finite()),
        }
    }
}

impl<T: Floats> Floats for Vec<T> {
    type Written = Vec<T::Written>;
    fn written(&self) -> Self::Written {
        self.iter().map(T::written).collect()
    }
    fn read(written: Self::Written) -> Option<Self> {
        written.into_iter().map(T::read).collect()
    }
}

impl<A: Floats, B: Floats> Floats for (A, B) {
    type Written = (A::Written, B::Written);
    fn written(&self) -> Self::Written {
        (self.0.written(), self.1.written())
    }
    fn read((a, b): Self::Written) -> Option<Self> {
        Some((A::read(a)?, B::read(b)?))
    }
}

/// For `#[serde(serialize_with)]`.
///
/// # Errors
/// Those of the serializer.
pub fn write_floats<T: Floats, S: Serializer>(value: &T, s: S) -> Result<S::Ok, S::Error> {
    value.written().serialize(s)
}

/// For `#[serde(deserialize_with)]`.
///
/// # Errors
/// Those of the deserializer, and a name that is not one of the three.
pub fn read_floats<'de, T: Floats, D: Deserializer<'de>>(d: D) -> Result<T, D::Error> {
    let written = T::Written::deserialize(d)?;
    T::read(written).ok_or_else(|| D::Error::custom("not the name of a float"))
}
