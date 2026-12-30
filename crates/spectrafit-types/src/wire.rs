//! The envelope of a payload, the hashes of the wire schemas and the migrations.
//!
//! A graph, measurements or options reach the engine bare, as JSON of the type itself, or in an envelope
//!
//! ```json
//! {"magic": "sfwire", "wire_major": 1, "schema_hash": "<64 digits>", "payload": {}}
//! ```
//!
//! which also says by which schema the payload was written. [`open_payload`] takes the envelope
//! off before anything else reads the payload. A payload without the key `magic` is bare and goes through as
//! the text it is, so every payload written before there were envelopes is read as before.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::LazyLock;

use serde::de::IgnoredAny;
use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::Value;

use crate::error::{CoreError, SpecErrorKind};

/// The `magic` of every envelope.
pub const WIRE_MAGIC: &str = "sfwire";

/// The `wire_major` of the envelopes this build reads. It changes when the envelope itself
/// does, not with the payload.
pub const WIRE_MAJOR: u64 = 1;

/// The hash of each wire schema, written and checked by `tests/schema_hash.rs`.
const HASHES_JSON: &str = include_str!("../schema/hashes.json");

/// A type that crosses the boundary as a payload of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WireType {
    /// [`crate::FitGraphSpec`].
    Graph,
    /// [`crate::MeasurementInput`].
    Measurements,
    /// [`crate::FitOptionsSpec`].
    Options,
    /// [`crate::FitResultSpec`].
    Result,
}

impl WireType {
    /// Every wire type.
    pub const ALL: [WireType; 4] = [
        WireType::Graph,
        WireType::Measurements,
        WireType::Options,
        WireType::Result,
    ];

    /// The name of the Rust type, the key in `schema/hashes.json`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            WireType::Graph => "FitGraphSpec",
            WireType::Measurements => "MeasurementInput",
            WireType::Options => "FitOptionsSpec",
            WireType::Result => "FitResultSpec",
        }
    }

    /// The payload in the words of an error message.
    const fn noun(self) -> &'static str {
        match self {
            WireType::Graph => "graph",
            WireType::Measurements => "measurements",
            WireType::Options => "options",
            WireType::Result => "result",
        }
    }

    /// The hash of the schema this build reads the type by.
    #[must_use]
    pub fn schema_hash(self) -> &'static str {
        schema_hashes()
            .get(self.as_str())
            .map_or("", String::as_str)
    }
}

/// The hash of each wire schema by the name of its type, as in `schema/hashes.json`.
#[must_use]
pub fn schema_hashes() -> &'static BTreeMap<String, String> {
    static HASHES: LazyLock<BTreeMap<String, String>> =
        LazyLock::new(|| serde_json::from_str(HASHES_JSON).unwrap_or_default());
    &HASHES
}

/// What brings a payload from one schema to the next.
#[derive(Debug, Clone, Copy)]
pub enum MigrationStep {
    /// The payload is valid by the next schema as it is, for example because the next one only
    /// has a further optional field.
    Unchanged,
    /// The payload is rewritten as JSON, never through a type of an older version. Of a repeated key
    /// the step sees the last one.
    Rewrite(fn(Value) -> Result<Value, String>),
    /// There is no way, for this reason.
    Refused(&'static str),
}

/// One known older schema of a type and the way from it.
#[derive(Debug, Clone, Copy)]
pub struct Migration {
    /// The type.
    pub wire_type: WireType,
    /// The hash of the older schema.
    pub from: &'static str,
    /// The hash of the schema the step leads to: the current one, or that of a later entry.
    pub to: &'static str,
    /// The step.
    pub step: MigrationStep,
}

/// The older schemas this build knows.
///
/// Whoever changes `schema/hashes.json` after a release adds the released hash here.
pub const MIGRATIONS: &[Migration] = &[
    // 0.2.0-alpha.1. The result can have one more kind of warning since.
    Migration {
        wire_type: WireType::Result,
        from: "4fe58080b040d9dc380415cb6d44f6bb75de849a356f4cb5987b1753b59c549a",
        to: "51a79802d20a6415f945d699efa7b2725442173a1aa06bbf41e49c9530a14f39",
        step: MigrationStep::Unchanged,
    },
];

/// The first two fields of an envelope. The rest is read once they are right, since another
/// `wire_major` may have other fields.
#[derive(Deserialize)]
struct Head {
    magic: Option<Value>,
    wire_major: Option<Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope<'a> {
    #[serde(rename = "magic")]
    _magic: IgnoredAny,
    #[serde(rename = "wire_major")]
    _wire_major: IgnoredAny,
    schema_hash: String,
    #[serde(borrow)]
    payload: &'a RawValue,
}

fn refused(wire_type: WireType, kind: SpecErrorKind, what: impl std::fmt::Display) -> CoreError {
    CoreError::spec(
        kind,
        format!("envelope of the {}: {what}", wire_type.noun()),
    )
}

/// The payload in `json`: `json` itself when it is bare, else what its envelope holds, brought
/// to the current schema.
///
/// Whether a payload is valid is not looked at here; the strict parse that follows does that, and its error gives
/// the position in the payload.
///
/// # Errors
/// [`CoreError::Spec`] with, in this order, [`SpecErrorKind::InvalidEnvelope`] for a wrong `magic`,
/// [`SpecErrorKind::UnsupportedWireMajor`], `InvalidEnvelope` for a missing or an unknown field,
/// [`SpecErrorKind::UnknownSchemaHash`] and [`SpecErrorKind::UnmigratableSchema`].
pub fn open_payload(wire_type: WireType, json: &str) -> Result<Cow<'_, str>, CoreError> {
    migrated_payload(wire_type, json, MIGRATIONS)
}

/// [`open_payload`] with another list of known schemas than [`MIGRATIONS`].
///
/// # Errors
/// As [`open_payload`].
pub fn migrated_payload<'a>(
    wire_type: WireType,
    json: &'a str,
    migrations: &[Migration],
) -> Result<Cow<'a, str>, CoreError> {
    // Spares a bare payload, which may hold megabytes of data, a parse of its own.
    if !json.contains("\"magic\"") {
        return Ok(Cow::Borrowed(json));
    }
    // An array is read by position otherwise; what is no JSON is left to the strict parse.
    if !json.trim_start().starts_with('{') {
        return Ok(Cow::Borrowed(json));
    }
    let Ok(Head {
        magic: Some(magic),
        wire_major,
    }) = serde_json::from_str::<Head>(json)
    else {
        return Ok(Cow::Borrowed(json));
    };
    let refuse = |kind, what: String| Err(refused(wire_type, kind, what));
    if magic != WIRE_MAGIC {
        let what = format!("magic is {magic}, expected \"{WIRE_MAGIC}\"");
        return refuse(SpecErrorKind::InvalidEnvelope, what);
    }
    match wire_major {
        Some(Value::Number(n)) if n.as_u64() == Some(WIRE_MAJOR) => {}
        Some(Value::Number(n)) => {
            let what = format!("wire_major is {n}, supported is the integer {WIRE_MAJOR}");
            return refuse(SpecErrorKind::UnsupportedWireMajor, what);
        }
        _ => {
            let what = "wire_major is missing or not a number".to_owned();
            return refuse(SpecErrorKind::InvalidEnvelope, what);
        }
    }
    let envelope: Envelope<'a> = match serde_json::from_str(json) {
        Ok(envelope) => envelope,
        Err(e) => return refuse(SpecErrorKind::InvalidEnvelope, e.to_string()),
    };
    migrate(
        wire_type,
        &envelope.schema_hash,
        envelope.payload.get(),
        migrations,
    )
}

/// Bring `payload` from the schema `hash` to the current one.
fn migrate<'a>(
    wire_type: WireType,
    hash: &str,
    payload: &'a str,
    migrations: &[Migration],
) -> Result<Cow<'a, str>, CoreError> {
    let current = wire_type.schema_hash();
    let stuck = |why: &str| {
        let what = format!("a payload of schema_hash '{hash}' cannot be migrated: {why}");
        refused(wire_type, SpecErrorKind::UnmigratableSchema, what)
    };
    let mut payload = Cow::Borrowed(payload);
    let mut at = hash;
    // A list without a circle is through after as many steps as it has entries.
    for _ in 0..=migrations.len() {
        if at == current {
            return Ok(payload);
        }
        let Some(next) = migrations
            .iter()
            .find(|m| m.wire_type == wire_type && m.from == at)
        else {
            break;
        };
        match next.step {
            MigrationStep::Unchanged => {}
            MigrationStep::Rewrite(rewrite) => {
                let raw = serde_json::from_str(&payload)?;
                let rewritten = rewrite(raw).map_err(|why| stuck(&why))?;
                payload = Cow::Owned(rewritten.to_string());
            }
            MigrationStep::Refused(why) => return Err(stuck(why)),
        }
        at = next.to;
    }
    if at != hash {
        return Err(stuck(
            "the list of migrations does not lead to the current schema",
        ));
    }
    match WireType::ALL.iter().find(|t| t.schema_hash() == hash) {
        Some(other) => Err(stuck(&format!("it is the schema of {}", other.as_str()))),
        None => Err(refused(
            wire_type,
            SpecErrorKind::UnknownSchemaHash,
            format!("schema_hash '{hash}' is not known to this version"),
        )),
    }
}
