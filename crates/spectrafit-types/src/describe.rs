//! A graph read so that all its problems can be listed.

use serde_json::Value;

use crate::types::{FitGraphSpec, ModelTypeStr};

/// A graph read from JSON together with the nodes whose model does not exist.
///
/// A [`ModelTypeStr`] has no room for an unknown name, so one such name stops the parser and
/// hides every other problem of the graph. Here such a node stands in the graph as a
/// `gaussian`. What depends on the model of these nodes says nothing.
#[derive(Debug, Clone)]
pub struct NamedGraph {
    /// The graph.
    pub graph: FitGraphSpec,
    /// Position and model name of the nodes whose model does not exist, in graph order.
    pub unknown_models: Vec<(usize, String)>,
}

impl NamedGraph {
    /// Read a graph and put the nodes without a known model aside.
    ///
    /// # Errors
    /// What the strict parser says about `json` once every model is known.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        let strict = match serde_json::from_str::<FitGraphSpec>(json) {
            Ok(graph) => {
                return Ok(Self {
                    graph,
                    unknown_models: Vec::new(),
                })
            }
            Err(e) => e,
        };
        let mut raw: Value = serde_json::from_str(json)?;
        let unknown_models = replace_unknown_models(&mut raw);
        if unknown_models.is_empty() {
            return Err(strict);
        }
        let graph = serde_json::from_value(raw)?;
        Ok(Self {
            graph,
            unknown_models,
        })
    }
}

/// Make every node of `graph` with an unknown model name a `gaussian`, and list them.
fn replace_unknown_models(graph: &mut Value) -> Vec<(usize, String)> {
    let nodes = graph.get_mut("nodes").and_then(Value::as_array_mut);
    let mut replaced = Vec::new();
    for (position, node) in nodes.into_iter().flatten().enumerate() {
        let Some(Value::String(name)) = node.get_mut("model_type") else {
            continue;
        };
        if ModelTypeStr::ALL.iter().any(|known| known.as_str() == name) {
            continue;
        }
        let known = ModelTypeStr::Gaussian.as_str().to_owned();
        replaced.push((position, std::mem::replace(name, known)));
    }
    replaced
}
