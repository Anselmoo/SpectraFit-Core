//! Object-only decoding of the input structs.
//!
//! serde's derived `Deserialize` for a struct accepts a JSON object and also a
//! JSON array, whose elements fill the fields by position. A positional payload
//! has no field names, so `deny_unknown_fields` does not apply to it, and its
//! meaning depends on the declaration order of the Rust fields. serde 1.x has no
//! attribute that turns the array form off, so each input struct derives with
//! `#[serde(remote = "Self")]`, which makes the derived code inherent functions,
//! and [`object_only!`] writes the trait impls: `Serialize` forwards unchanged,
//! `Deserialize` runs the derived code through [`ObjectOnly`], which hands the
//! derived visitor a map and nothing else. The derived code reaches every
//! nested input struct through its trait impl, so the rule holds at any depth.
//!
//! The derived code stays reachable as the inherent `T::deserialize`, which
//! `remote` generates with the struct's visibility and which still reads the
//! array form. Decode through the trait instead (`serde_json::from_str`,
//! `from_value`, or `<T as Deserialize>::deserialize`), as every entry point of
//! the engine does. The workspace `clippy.toml` lists the seven inherent fns under
//! `disallowed-methods`, so a call by path fails clippy; the trait path is not
//! affected, and the impl written by [`object_only!`] is the one allowed caller.

use serde::de::{Deserializer, MapAccess, Visitor};

/// A deserializer that lets the wrapped visitor see a map only.
///
/// Every request is answered from the inner deserializer through [`MapOnly`],
/// so a sequence (or any other shape) is refused with serde's "invalid type"
/// error, which names the expected struct.
pub(crate) struct ObjectOnly<D>(pub(crate) D);

/// A visitor that forwards `visit_map` and refuses every other shape.
struct MapOnly<V>(V);

impl<'de, V: Visitor<'de>> Visitor<'de> for MapOnly<V> {
    type Value = V::Value;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.expecting(f)
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        self.0.visit_map(map)
    }
}

impl<'de, D: Deserializer<'de>> Deserializer<'de> for ObjectOnly<D> {
    type Error = D::Error;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        self.0.deserialize_map(MapOnly(visitor))
    }

    fn deserialize_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_struct(name, fields, MapOnly(visitor))
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf option unit unit_struct newtype_struct seq tuple
        tuple_struct map enum identifier ignored_any
    }
}

/// Write the `Serialize` and object-only `Deserialize` impls of structs that
/// derive both with `#[serde(remote = "Self")]`.
macro_rules! object_only {
    ($($ty:ident),+ $(,)?) => {$(
        impl<'de> ::serde::Deserialize<'de> for $ty {
            #[allow(clippy::disallowed_methods)] // the one sanctioned caller: it wraps the inherent fn in `ObjectOnly`
            fn deserialize<D: ::serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                $ty::deserialize($crate::object_only::ObjectOnly(d))
            }
        }

        impl ::serde::Serialize for $ty {
            fn serialize<S: ::serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                $ty::serialize(self, s)
            }
        }
    )+};
}
pub(crate) use object_only;
