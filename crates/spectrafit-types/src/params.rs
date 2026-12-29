//! Strict decoding of a name-keyed parameter object.
//!
//! `serde_json` into a map keeps the last of two equal keys without a word, so
//! `{"sigma": 0.5, "sigma": 5}` would evaluate at `5`. [`parse_unique_param_map`]
//! rejects such an object instead.

use std::collections::BTreeMap;
use std::fmt;

use serde::de::{Deserialize, Deserializer, Error, MapAccess, Visitor};

/// Stable start of the message of a duplicate-key error.
pub const DUPLICATE_KEY_PREFIX: &str = "duplicate parameter key";

struct UniqueMap(BTreeMap<String, f64>);

struct UniqueMapVisitor;

impl<'de> Visitor<'de> for UniqueMapVisitor {
    type Value = UniqueMap;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an object of numbers keyed by parameter name")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<UniqueMap, A::Error> {
        let mut out = BTreeMap::new();
        while let Some((key, value)) = access.next_entry::<String, f64>()? {
            if out.contains_key(&key) {
                return Err(A::Error::custom(format!("{DUPLICATE_KEY_PREFIX} '{key}'")));
            }
            out.insert(key, value);
        }
        Ok(UniqueMap(out))
    }
}

impl<'de> Deserialize<'de> for UniqueMap {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        d.deserialize_map(UniqueMapVisitor)
    }
}

/// Parse a JSON object of numbers keyed by parameter name.
///
/// # Errors
///
/// A [`serde_json::Error`] for malformed JSON, a non-object, or a non-number
/// value; for an object that repeats a key, one whose message starts with
/// [`DUPLICATE_KEY_PREFIX`] followed by the quoted key (and serde_json's line and
/// column).
pub fn parse_unique_param_map(json: &str) -> Result<BTreeMap<String, f64>, serde_json::Error> {
    serde_json::from_str::<UniqueMap>(json).map(|m| m.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_distinct_keys() {
        let m = parse_unique_param_map(r#"{"a": 1.5, "b": -2}"#).unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(m["a"], 1.5);
        assert_eq!(m["b"], -2.0);
    }

    #[test]
    fn rejects_a_duplicated_key_even_with_equal_values() {
        for json in [
            r#"{"sigma": 0.5, "sigma": 5}"#,
            r#"{"sigma": 0.5, "a": 1, "sigma": 0.5}"#,
        ] {
            let e = parse_unique_param_map(json).unwrap_err().to_string();
            assert!(
                e.starts_with("duplicate parameter key 'sigma'"),
                "{json}: {e}"
            );
        }
    }

    #[test]
    fn rejects_non_objects_and_non_numbers() {
        for json in ["[1]", "3", r#"{"a": "x"}"#, r#"{"a": null}"#, "{"] {
            assert!(parse_unique_param_map(json).is_err(), "{json}");
        }
    }

    #[test]
    fn empty_object_is_empty() {
        assert!(parse_unique_param_map("{}").unwrap().is_empty());
    }
}
