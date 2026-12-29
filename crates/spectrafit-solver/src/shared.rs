//! The result of a fit in the names of a graph with shared parameters.
//!
//! The solvers fit the graph [`spectrafit_graph::lower`] makes, where a shared parameter stands at its
//! first place and the others are tied to it. [`name_shared`] gives the caller one entry
//! under the shared name.

use std::collections::HashMap;

use spectrafit_graph::Arena;
use spectrafit_types::FitResultSpec;

/// Report each shared parameter of `arena` once, under its name, in `result`: the parameters, the
/// order of the covariance, the warnings and the message. The places go to
/// [`FitResultSpec::shared_parameters`]. No number changes.
pub(crate) fn name_shared(arena: &Arena<'_>, result: &mut FitResultSpec) {
    if !arena.is_shared() {
        return;
    }
    for (id, holder, places) in arena.shared() {
        let entry = result.parameters.remove(holder);
        for place in places {
            result.parameters.remove(place);
        }
        if let Some(mut entry) = entry {
            entry.name = id.to_owned();
            result.parameters.insert(id.to_owned(), entry);
        }
        for minimum in &mut result.minima {
            if let Some(value) = minimum.parameters.remove(holder) {
                minimum.parameters.insert(id.to_owned(), value);
            }
        }
        result
            .shared_parameters
            .insert(id.to_owned(), places.to_vec());
    }
    let names = arena.names();
    rename_keys(&names, &mut result.covariance_param_order);
    for warning in &mut result.warnings {
        rename_keys(&names, &mut warning.parameters);
        // Two places of one parameter are one name.
        let mut seen = std::collections::HashSet::new();
        warning.parameters.retain(|key| seen.insert(key.clone()));
        warning.message = rename_text(&names, &warning.message);
    }
    result.message = rename_text(&names, &result.message);
    for relation in &mut result.relations {
        for key in [&mut relation.parameter, &mut relation.reference] {
            rename_keys(&names, std::slice::from_mut(key));
        }
    }
}

/// `keys` with the shared names in place of their places.
pub(crate) fn rename_keys(names: &HashMap<&str, &str>, keys: &mut [String]) {
    for key in keys {
        if let Some(&id) = names.get(key.as_str()) {
            id.clone_into(key);
        }
    }
}

/// `text` with every whole word that is a place replaced by the shared name.
pub(crate) fn rename_text(names: &HashMap<&str, &str>, text: &str) -> String {
    let in_key = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '.';
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(in_key) {
        let (before, word) = rest.split_at(start);
        let (word, after) = word.split_at(word.find(|c| !in_key(c)).unwrap_or(word.len()));
        out.push_str(before);
        out.push_str(names.get(word).copied().unwrap_or(word));
        rest = after;
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_keys_are_renamed_and_nothing_else() {
        let names = [("a.sigma", "width"), ("b.sigma", "width")].into();
        let renamed = |text| rename_text(&names, text);
        assert_eq!(
            renamed("diverged (a.sigma=1.2e3 escaped [-1, 2]); 'b.sigma'"),
            "diverged (width=1.2e3 escaped [-1, 2]); 'width'"
        );
        assert_eq!(
            renamed("aa.sigma a.sigma_l µ a.sigma"),
            "aa.sigma a.sigma_l µ width"
        );
        assert_eq!(renamed(""), "");
    }
}
