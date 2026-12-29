//! The JSON Schema of the wire types, read off their `Deserialize` impls (feature `schema`).
//!
//! No schema is written by hand and none is derived from the source text. [`wire_schema`] runs the code that
//! decodes a payload against a deserializer that has no payload: it writes down what each field
//! asks for and answers with a stand-in value. To learn whether a field may be missing, what it
//! is then, and whether a further field is refused, it runs the same code again without the
//! field, or with one more. A schema therefore states what the engine reads, including
//! the bounds that take `null` and the structs that refuse unknown fields.
//!
//! What it cannot state: rules on values that hold after decoding, such as `min <= max`, and the limit of
//! 64 bits on integers.
//!
//! [`hashed_form`] is the text whose SHA-256 stands in `schema/hashes.json`.

use std::collections::BTreeMap;
use std::fmt;

use serde::de::value::StrDeserializer;
use serde::de::{
    self, DeserializeOwned, DeserializeSeed, Deserializer, IntoDeserializer, MapAccess, SeqAccess,
    Visitor,
};
use serde::Serialize;
use serde_json::{json, Map, Value};

use crate::types::{
    BandedNoiseSpec, BudgetSpec, DatasetSliceSpec, DerivedQuantitySpec, ExprEdge, FitGraphSpec,
    FitOptionsSpec, FitResultSpec, IterationRecord, MeasurementInput, MeasurementSpec,
    ModelNodeSpec, OdeSolveSpec, OperatorRunSpec, OperatorSpec, ParameterResultSpec, ParameterSpec,
    RegularisationSpec, RelationResultSpec, RelationSpec, ResultWarningSpec, RngRecordSpec,
    SearchMinimumSpec, StationaritySpec, TableSpec,
};
use crate::wire::WireType;

/// The stand-in for every string: a value the check of a `schema_version` accepts too.
const TEXT: &str = crate::schema::RESULT_SCHEMA_VERSION;

/// A field no wire type has.
const UNKNOWN: &str = "no_such_field";

/// Why a probe ended without a value.
#[derive(Debug)]
enum Refusal {
    MissingField(&'static str),
    UnknownField(String),
    Other(String),
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::MissingField(name) => write!(f, "missing field `{name}`"),
            Refusal::UnknownField(name) => write!(f, "unknown field `{name}`"),
            Refusal::Other(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for Refusal {}

impl de::Error for Refusal {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Refusal::Other(msg.to_string())
    }

    fn missing_field(field: &'static str) -> Self {
        Refusal::MissingField(field)
    }

    fn unknown_field(field: &str, _: &'static [&'static str]) -> Self {
        Refusal::UnknownField(field.to_owned())
    }
}

/// How the outermost struct is presented; those inside it are always whole.
#[derive(Clone, Copy)]
enum Fields {
    All,
    Without(&'static str),
    WithUnknown,
}

/// A deserializer that writes the schema of what is asked for to `out` and answers with a
/// stand-in value.
struct Probe<'a> {
    out: &'a mut Value,
    /// `Some` for the type a definition is made of; `None` for what lies inside it.
    outermost: Option<Fields>,
}

impl<'a> Probe<'a> {
    fn inside(out: &'a mut Value) -> Self {
        Probe {
            out,
            outermost: None,
        }
    }
}

/// Requests with one schema and one stand-in value.
macro_rules! scalars {
    ($($method:ident => $visit:ident($value:expr), $schema:tt;)+) => {$(
        fn $method<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Refusal> {
            *self.out = json!($schema);
            visitor.$visit($value)
        }
    )+};
}

/// Requests that no wire type makes. A type that starts to make one needs a schema for it here.
macro_rules! not_used {
    ($($method:ident($($arg:ty),*);)+) => {$(
        fn $method<V: Visitor<'de>>(self, $(_: $arg,)* _: V) -> Result<V::Value, Refusal> {
            Err(Refusal::Other(concat!("no schema for ", stringify!($method)).to_owned()))
        }
    )+};
}

impl<'de> Deserializer<'de> for Probe<'_> {
    type Error = Refusal;

    scalars! {
        deserialize_bool => visit_bool(false), {"type": "boolean"};
        deserialize_f64 => visit_f64(1.0), {"type": "number"};
        deserialize_i64 => visit_i64(1), {"type": "integer"};
        deserialize_u64 => visit_u64(1), {"type": "integer", "minimum": 0};
        deserialize_str => visit_borrowed_str(TEXT), {"type": "string"};
        deserialize_string => visit_borrowed_str(TEXT), {"type": "string"};
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Refusal> {
        let mut inner = Value::Null;
        let value = visitor.visit_some(Probe::inside(&mut inner))?;
        *self.out = json!({"anyOf": [inner, {"type": "null"}]});
        Ok(value)
    }

    fn deserialize_seq<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Refusal> {
        let mut items = Value::Null;
        let value = visitor.visit_seq(OneItem(Some(&mut items)))?;
        *self.out = json!({"type": "array", "items": items});
        Ok(value)
    }

    fn deserialize_map<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Refusal> {
        let mut values = Value::Null;
        let value = visitor.visit_map(OneItem(Some(&mut values)))?;
        *self.out = json!({"type": "object", "additionalProperties": values});
        Ok(value)
    }

    fn deserialize_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Refusal> {
        let mut properties = Map::new();
        let (left_out, extra) = match self.outermost {
            Some(Fields::Without(field)) => (Some(field), false),
            Some(Fields::WithUnknown) => (None, true),
            Some(Fields::All) | None => (None, false),
        };
        let mut keys: Vec<&str> = fields
            .iter()
            .copied()
            .filter(|f| Some(*f) != left_out)
            .collect();
        if extra {
            keys.push(UNKNOWN);
        }
        let value = visitor.visit_map(StructFields {
            keys: keys.into_iter(),
            current: "",
            properties: &mut properties,
        })?;
        *self.out = match self.outermost {
            Some(_) => json!({"type": "object", "title": name, "properties": properties}),
            None => json!({"$ref": format!("#/$defs/{name}")}),
        };
        Ok(value)
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        name: &'static str,
        variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Refusal> {
        let Some(first) = variants.first() else {
            return Err(Refusal::Other(format!("{name} has no variant")));
        };
        *self.out = json!({"type": "string", "enum": variants});
        let first: StrDeserializer<'_, Refusal> = first.into_deserializer();
        visitor.visit_enum(first)
    }

    /// A value that is skipped: a field the type does not have and does not refuse.
    fn deserialize_ignored_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Refusal> {
        *self.out = json!({});
        visitor.visit_unit()
    }

    /// One object or an array of them, the only choice of shapes on the wire.
    ///
    /// The items of the array say what the object is; that the type reads an object at all shows
    /// in the field it misses in an empty one.
    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Refusal> {
        if self.outermost.is_some() {
            return visitor.visit_map(OneItem(None));
        }
        let mut item = Value::Null;
        let value = visitor.visit_seq(OneItem(Some(&mut item)))?;
        *self.out = json!({"anyOf": [item.clone(), {"type": "array", "items": item}]});
        Ok(value)
    }

    not_used! {
        deserialize_i8(); deserialize_i16(); deserialize_i32(); deserialize_i128();
        deserialize_u8(); deserialize_u16(); deserialize_u32(); deserialize_u128();
        deserialize_f32(); deserialize_char(); deserialize_bytes(); deserialize_byte_buf();
        deserialize_unit(); deserialize_unit_struct(&'static str);
        deserialize_newtype_struct(&'static str); deserialize_tuple(usize);
        deserialize_tuple_struct(&'static str, usize); deserialize_identifier();
    }
}

/// An array or a map with one entry, whose schema goes to the place given; empty without one.
struct OneItem<'a>(Option<&'a mut Value>);

impl<'de> SeqAccess<'de> for OneItem<'_> {
    type Error = Refusal;

    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, Refusal> {
        let Some(out) = self.0.take() else {
            return Ok(None);
        };
        seed.deserialize(Probe::inside(out)).map(Some)
    }
}

impl<'de> MapAccess<'de> for OneItem<'_> {
    type Error = Refusal;

    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, Refusal> {
        if self.0.is_none() {
            return Ok(None);
        }
        let key: StrDeserializer<'_, Refusal> = TEXT.into_deserializer();
        seed.deserialize(key).map(Some)
    }

    fn next_value_seed<T: DeserializeSeed<'de>>(&mut self, seed: T) -> Result<T::Value, Refusal> {
        match self.0.take() {
            Some(out) => seed.deserialize(Probe::inside(out)),
            None => Err(Refusal::Other("a value without a key".to_owned())),
        }
    }
}

/// The fields of a struct, one after the other.
struct StructFields<'a, 'k, I> {
    keys: I,
    current: &'k str,
    properties: &'a mut Map<String, Value>,
}

impl<'de, 'k, I: Iterator<Item = &'k str>> MapAccess<'de> for StructFields<'_, 'k, I> {
    type Error = Refusal;

    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, Refusal> {
        let Some(key) = self.keys.next() else {
            return Ok(None);
        };
        self.current = key;
        let key: StrDeserializer<'_, Refusal> = key.into_deserializer();
        seed.deserialize(key).map(Some)
    }

    fn next_value_seed<T: DeserializeSeed<'de>>(&mut self, seed: T) -> Result<T::Value, Refusal> {
        let out = self.properties.entry(self.current).or_insert(Value::Null);
        seed.deserialize(Probe::inside(out))
    }
}

fn probe<T: DeserializeOwned>(fields: Fields) -> Result<(T, Value), Refusal> {
    let mut schema = Value::Null;
    let value = T::deserialize(Probe {
        out: &mut schema,
        outermost: Some(fields),
    })?;
    Ok((value, schema))
}

/// What a field that is left out of the JSON when empty is then: the empty value of its type, and for
/// a closed set of strings its first one.
fn empty_value(schema: &Value) -> Value {
    match schema.get("type").and_then(Value::as_str) {
        Some("array") => json!([]),
        Some("object") => json!({}),
        Some("boolean") => json!(false),
        Some("string") => schema["enum"][0].clone(),
        _ => Value::Null,
    }
}

/// The schema of the struct `T`, with a reference for each struct inside it.
fn definition<T: DeserializeOwned + Serialize>() -> Result<Value, String> {
    let (_, mut schema) = probe::<T>(Fields::All).map_err(|e| e.to_string())?;
    let name = schema["title"].clone();
    let mut required = Vec::new();
    let fields: Vec<String> = match &schema["properties"] {
        Value::Object(all) => all.keys().cloned().collect(),
        _ => return Err(format!("{name} is not a struct")),
    };
    for field in fields {
        // The names come from `&'static str`s of the derived code; the probe wants such a one back.
        let field: &'static str = Box::leak(field.into_boxed_str());
        match probe::<T>(Fields::Without(field)) {
            Ok((value, _)) => {
                let written = serde_json::to_value(&value).map_err(|e| e.to_string())?;
                let property = &mut schema["properties"][field];
                let default = written.get(field).cloned();
                property["default"] = default.unwrap_or_else(|| empty_value(property));
            }
            Err(Refusal::MissingField(missing)) if missing == field => required.push(field),
            Err(other) => return Err(format!("{name} without {field}: {other}")),
        }
    }
    required.sort_unstable();
    schema["required"] = json!(required);
    match probe::<T>(Fields::WithUnknown) {
        Ok(_) => {}
        Err(Refusal::UnknownField(_)) => schema["additionalProperties"] = json!(false),
        Err(other) => return Err(format!("{name} with a further field: {other}")),
    }
    Ok(schema)
}

/// The schema of a type that is one object or an array of them.
fn one_or_many<T: DeserializeOwned + Serialize>() -> Result<Value, String> {
    match probe::<T>(Fields::All) {
        Err(Refusal::MissingField(_)) => {}
        Err(other) => return Err(format!("an empty object: {other}")),
        Ok(_) => return Err("an empty object is accepted".to_owned()),
    }
    let mut schema = Value::Null;
    T::deserialize(Probe::inside(&mut schema)).map_err(|e| e.to_string())?;
    Ok(schema)
}

/// The definition of every struct that can stand inside a wire type, by its name on the wire.
fn definitions() -> Result<BTreeMap<String, Value>, String> {
    let all = [
        definition::<ParameterSpec>()?,
        definition::<ModelNodeSpec>()?,
        definition::<TableSpec>()?,
        definition::<ExprEdge>()?,
        definition::<OperatorSpec>()?,
        definition::<RelationSpec>()?,
        definition::<MeasurementSpec>()?,
        definition::<BandedNoiseSpec>()?,
        definition::<BudgetSpec>()?,
        definition::<ParameterResultSpec>()?,
        definition::<DatasetSliceSpec>()?,
        definition::<OperatorRunSpec>()?,
        definition::<OdeSolveSpec>()?,
        definition::<RelationResultSpec>()?,
        definition::<RegularisationSpec>()?,
        definition::<DerivedQuantitySpec>()?,
        definition::<StationaritySpec>()?,
        definition::<RngRecordSpec>()?,
        definition::<SearchMinimumSpec>()?,
        definition::<IterationRecord>()?,
        definition::<ResultWarningSpec>()?,
    ];
    let mut by_name = BTreeMap::new();
    for schema in all {
        let name = schema["title"].as_str().unwrap_or_default().to_owned();
        if by_name.insert(name.clone(), schema).is_some() {
            return Err(format!("two structs are called {name}"));
        }
    }
    Ok(by_name)
}

/// Add to `found` every definition that `schema` refers to, directly or through another one.
fn collect_references(
    schema: &Value,
    all: &BTreeMap<String, Value>,
    found: &mut Map<String, Value>,
) -> Result<(), String> {
    match schema {
        Value::Object(map) => {
            if let Some(Value::String(target)) = map.get("$ref") {
                let name = target.trim_start_matches("#/$defs/");
                if !found.contains_key(name) {
                    let definition = all
                        .get(name)
                        .ok_or_else(|| format!("no definition of {name}"))?;
                    found.insert(name.to_owned(), definition.clone());
                    collect_references(definition, all, found)?;
                }
            }
            map.values()
                .try_for_each(|v| collect_references(v, all, found))
        }
        Value::Array(items) => items
            .iter()
            .try_for_each(|v| collect_references(v, all, found)),
        _ => Ok(()),
    }
}

/// The JSON Schema (draft 2020-12) of a wire type, as the engine reads it.
///
/// # Errors
/// A text that names the type and the reason, when a type asks for something this module has no schema for.
pub fn wire_schema(wire_type: WireType) -> Result<Value, String> {
    let mut schema = match wire_type {
        WireType::Graph => definition::<FitGraphSpec>()?,
        WireType::Measurements => one_or_many::<MeasurementInput>()?,
        WireType::Options => definition::<FitOptionsSpec>()?,
        WireType::Result => definition::<FitResultSpec>()?,
    };
    let mut found = Map::new();
    collect_references(&schema, &definitions()?, &mut found)?;
    if !found.is_empty() {
        schema["$defs"] = Value::Object(found);
    }
    schema["title"] = json!(wire_type.as_str());
    schema["$schema"] = json!("https://json-schema.org/draft/2020-12/schema");
    Ok(schema)
}

/// Keys of a schema that say nothing about what is valid.
const ANNOTATIONS: [&str; 5] = ["$comment", "$schema", "description", "examples", "title"];

/// `schema` without its annotations, with sorted lists where the order means nothing.
fn without_annotations(schema: &Value) -> Value {
    match schema {
        Value::Object(map) => {
            let kept = map
                .iter()
                .filter(|(key, _)| !ANNOTATIONS.contains(&key.as_str()));
            let kept = kept.map(|(key, value)| {
                let value = match key.as_str() {
                    // The keys in here are names of fields and types, whatever they are.
                    "properties" | "$defs" => named_schemas(value),
                    // Data, not a schema.
                    "default" => value.clone(),
                    "required" | "enum" => sorted(value),
                    _ => without_annotations(value),
                };
                (key.clone(), value)
            });
            Value::Object(kept.collect())
        }
        Value::Array(items) => Value::Array(items.iter().map(without_annotations).collect()),
        other => other.clone(),
    }
}

fn named_schemas(value: &Value) -> Value {
    match value {
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(name, schema)| (name.clone(), without_annotations(schema)))
                .collect(),
        ),
        other => other.clone(),
    }
}

fn sorted(value: &Value) -> Value {
    let Value::Array(items) = value else {
        return value.clone();
    };
    let mut items = items.clone();
    items.sort_by_key(ToString::to_string);
    Value::Array(items)
}

/// Write `value` without spaces and with sorted keys, whatever order the map keeps.
fn write_canonical(value: &Value, out: &mut String) {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort_unstable();
            out.push('{');
            for (i, key) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&Value::String(key.clone()).to_string());
                out.push(':');
                write_canonical(&map[key], out);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        scalar => out.push_str(&scalar.to_string()),
    }
}

/// The text of `schema` that is hashed: compact JSON with sorted keys, without titles,
/// descriptions, comments and examples, and with `required` and `enum` in sorted order.
///
/// So a changed comment or a changed order of fields leaves the hash alone, and a changed name,
/// type, default or a field that becomes required does not.
#[must_use]
pub fn hashed_form(schema: &Value) -> String {
    let mut out = String::new();
    write_canonical(&without_annotations(schema), &mut out);
    out
}

/// The SHA-256 of the [`hashed_form`] of `schema`, in lower-case hexadecimal digits.
#[must_use]
pub fn hash_of(schema: &Value) -> String {
    sha256_hex(hashed_form(schema).as_bytes())
}

/// The first 32 bits of the fractional parts of the cube roots of the first 64 primes (FIPS 180-4, 4.2.2).
const K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// SHA-256 as in FIPS 180-4. Written out, so that a check of a few texts brings no dependency.
fn sha256_hex(message: &[u8]) -> String {
    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let mut padded = message.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&(message.len() as u64 * 8).to_be_bytes());

    for block in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (word, bytes) in w.iter_mut().zip(block.chunks_exact(4)) {
            *word = bytes.iter().fold(0, |acc, b| acc << 8 | u32::from(*b));
        }
        for t in 16..64 {
            let s0 = w[t - 15].rotate_right(7) ^ w[t - 15].rotate_right(18) ^ (w[t - 15] >> 3);
            let s1 = w[t - 2].rotate_right(17) ^ w[t - 2].rotate_right(19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16]
                .wrapping_add(s0)
                .wrapping_add(w[t - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for (k, w) in K.iter().zip(w) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add((e & f) ^ (!e & g))
                .wrapping_add(*k)
                .wrapping_add(w);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let t2 = s0.wrapping_add((a & b) ^ (a & c) ^ (b & c));
            (h, g, f, e, d, c, b, a) = (g, f, e, d.wrapping_add(t1), c, b, a, t1.wrapping_add(t2));
        }
        for (s, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *s = s.wrapping_add(v);
        }
    }
    state.iter().map(|word| format!("{word:08x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The examples of FIPS 180 for messages of one and of two blocks, and the empty message.
    #[test]
    fn sha256_gives_the_published_digests() {
        for (message, digest) in [
            (
                "abc",
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ),
            (
                "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
            (
                "",
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            ),
        ] {
            assert_eq!(sha256_hex(message.as_bytes()), digest, "{message:?}");
        }
    }

    /// `description` is an annotation of a schema, and a field may be called that.
    #[test]
    fn only_annotations_are_left_out_of_the_hash() {
        let plain = json!({"type": "object", "properties": {"description": {"type": "string"}}});
        let documented = json!({
            "type": "object",
            "title": "T",
            "description": "text",
            "properties": {"description": {"type": "string", "description": "text"}}
        });
        assert_eq!(hash_of(&plain), hash_of(&documented));
        let renamed = json!({"type": "object", "properties": {"title": {"type": "string"}}});
        assert_ne!(hash_of(&plain), hash_of(&renamed));
    }

    #[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
    struct Open {
        needed: bool,
        #[serde(default)]
        count: u64,
        choice: Option<f64>,
    }

    #[derive(Debug, serde::Deserialize, serde::Serialize)]
    struct Bytes {
        one: u8,
    }

    #[test]
    fn a_struct_that_takes_further_fields_is_told_from_one_that_refuses_them() {
        let schema = definition::<Open>().expect("a schema");
        assert_eq!(schema.get("additionalProperties"), None);
        assert_eq!(schema["required"], json!(["needed"]));
        assert_eq!(schema["properties"]["count"]["default"], json!(0));
        assert_eq!(schema["properties"]["choice"]["default"], Value::Null);
        let strict = definition::<BudgetSpec>().expect("a schema");
        assert_eq!(strict["additionalProperties"], json!(false));
    }

    #[test]
    fn a_shape_without_a_schema_is_an_error() {
        let e = definition::<Bytes>().unwrap_err();
        assert!(e.contains("deserialize_u8"), "{e}");
    }
}
