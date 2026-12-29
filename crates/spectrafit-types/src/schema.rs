//! Supported wire schema versions and the check every entry point runs.
//!
//! A graph carries `schema_version` always; measurements and options may omit
//! it. A present value outside [`SUPPORTED_SCHEMA_VERSIONS`] is refused with
//! [`SpecErrorKind::UnsupportedSchemaVersion`] before anything is compiled, so
//! a payload written for another wire version never runs under this one.
//!
//! [`peek_schema_version`] and [`peek_measurement_schema_versions`] read the
//! version from the JSON text before the strict parse, so a payload of another
//! version that also carries fields this one lacks is refused for its version,
//! not for its first unknown field.

use serde::de::{DeserializeOwned, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::Deserialize;

use crate::error::{CoreError, SpecErrorKind};
use crate::object_only::ObjectOnly;
use crate::types::{FitGraphSpec, FitOptionsSpec, MeasurementSpec};

/// The `schema_version` a graph, a measurement and options are written with by
/// default.
pub const INPUT_SCHEMA_VERSION: &str = "0.1";

/// The `schema_version` of an input that uses a field [`INPUT_SCHEMA_VERSION`] does not have.
pub const EXTENDED_INPUT_SCHEMA_VERSION: &str = "0.2";

/// The `schema_version` of every result this build returns.
pub const RESULT_SCHEMA_VERSION: &str = "0.2";

/// The `schema_version` values this build reads.
pub const SUPPORTED_SCHEMA_VERSIONS: &[&str] = &["0.1", "0.2"];

/// Refuse a `schema_version` outside [`SUPPORTED_SCHEMA_VERSIONS`]; `None`
/// (an omitted optional field) is accepted. `what` names the payload in the
/// message (`graph`, `options`, `measurement 0`, ...).
///
/// # Errors
/// [`CoreError::Spec`] with kind [`SpecErrorKind::UnsupportedSchemaVersion`].
pub fn check_schema_version(what: &str, got: Option<&str>) -> Result<(), CoreError> {
    match got {
        Some(v) if !SUPPORTED_SCHEMA_VERSIONS.contains(&v) => Err(CoreError::spec(
            SpecErrorKind::UnsupportedSchemaVersion,
            format!(
                "unsupported schema_version '{v}' of the {what}: supported are {}",
                SUPPORTED_SCHEMA_VERSIONS.join(", ")
            ),
        )),
        _ => Ok(()),
    }
}

/// [`check_schema_version`] for a graph, its measurements (in order) and,
/// when given, its options.
///
/// # Errors
/// The first unsupported version, in that order.
pub fn check_schema_versions(
    graph: &FitGraphSpec,
    data: &[MeasurementSpec],
    options: Option<&FitOptionsSpec>,
) -> Result<(), CoreError> {
    check_schema_version("graph", Some(graph.schema_version.as_str()))?;
    for (i, m) in data.iter().enumerate() {
        check_schema_version(&format!("measurement {i}"), m.schema_version.as_deref())?;
    }
    if let Some(o) = options {
        check_schema_version("options", o.schema_version.as_deref())?;
    }
    Ok(())
}

/// Deserialise the `schema_version` of a stored result, refusing one outside
/// [`SUPPORTED_SCHEMA_VERSIONS`].
pub(crate) fn deser_result_version<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    let version = String::deserialize(d)?;
    check_schema_version("result", Some(&version)).map_err(serde::de::Error::custom)?;
    Ok(version)
}

/// The `schema_version` of one JSON object, every other field skipped.
///
/// Object-only like the input structs, so an array is not read by position.
#[derive(Deserialize)]
#[serde(remote = "Self")]
struct VersionPeek {
    #[serde(default)]
    schema_version: Option<String>,
}

impl<'de> Deserialize<'de> for VersionPeek {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        VersionPeek::deserialize(ObjectOnly(d))
    }
}

/// The versions of a measurement payload: one object or an array of them.
enum MeasurementPeek {
    One(VersionPeek),
    Many(Vec<VersionPeek>),
}

impl<'de> Deserialize<'de> for MeasurementPeek {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct ShapeVisitor;

        impl<'de> Visitor<'de> for ShapeVisitor {
            type Value = MeasurementPeek;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a measurement object or an array of measurement objects")
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                <VersionPeek as Deserialize>::deserialize(
                    serde::de::value::MapAccessDeserializer::new(map),
                )
                .map(MeasurementPeek::One)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
                Vec::<VersionPeek>::deserialize(serde::de::value::SeqAccessDeserializer::new(seq))
                    .map(MeasurementPeek::Many)
            }
        }

        d.deserialize_any(ShapeVisitor)
    }
}

/// Read `json` as `T`, or `None` when it cannot be read: the strict parse that
/// follows reports that error with its position.
fn peek<T: DeserializeOwned>(json: &str) -> Option<T> {
    serde_json::from_str(json).ok()
}

/// Refuse an unsupported `schema_version` of the JSON object `json` before
/// it is parsed strictly. Every field other than `schema_version` is skipped
/// unread, unknown ones included. `what` names the payload as in
/// [`check_schema_version`].
///
/// A payload whose version cannot be read (invalid JSON, a version that is
/// not a string, an array instead of an object) passes: the strict parse
/// refuses it with its own error. An omitted version passes too.
///
/// # Errors
/// [`CoreError::Spec`] with kind [`SpecErrorKind::UnsupportedSchemaVersion`].
pub fn peek_schema_version(what: &str, json: &str) -> Result<(), CoreError> {
    match peek::<VersionPeek>(json) {
        Some(p) => check_schema_version(what, p.schema_version.as_deref()),
        None => Ok(()),
    }
}

/// [`peek_schema_version`] for a measurement payload, one object or an array
/// of objects; the message names `measurement i` with the index in the array.
/// The large `x` and `y` arrays are skipped without being stored.
///
/// # Errors
/// The first unsupported version, in array order.
pub fn peek_measurement_schema_versions(json: &str) -> Result<(), CoreError> {
    let versions = match peek::<MeasurementPeek>(json) {
        Some(MeasurementPeek::One(p)) => vec![p],
        Some(MeasurementPeek::Many(ps)) => ps,
        None => return Ok(()),
    };
    for (i, p) in versions.iter().enumerate() {
        check_schema_version(&format!("measurement {i}"), p.schema_version.as_deref())?;
    }
    Ok(())
}
