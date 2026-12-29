//! The ties that variable projection can follow.
//!
//! A shape parameter that equals another one, `b.sigma = a.sigma`, needs no parameter of its own:
//! both are one component of α. That is also what [`spectrafit_graph::lower`] makes of a parameter that
//! several nodes share. Any other expression would need its gradient in the projected
//! Jacobian, and a tied linear parameter would join two columns of the basis; both are refused.

use std::collections::{HashMap, HashSet};

use spectrafit_graph::{CompiledGraph, Expr, TiedPlan};
use spectrafit_types::FitGraphSpec;

/// The parameter that each parameter of `plan` equals, itself not one of these. A target with any other
/// expression, or tied to one that has, is absent.
pub(crate) fn aliases(plan: &TiedPlan) -> HashMap<String, String> {
    let targets: HashSet<&String> = plan.order.iter().map(|tie| &tie.target).collect();
    let mut found: HashMap<String, String> = HashMap::new();
    // The plan has a tie after those it refers to.
    for tie in &plan.order {
        let Expr::Ref { node, param } = &tie.expr else {
            continue;
        };
        let source = format!("{node}.{param}");
        let root = match found.get(&source) {
            Some(root) => root.clone(),
            None if targets.contains(&source) => continue,
            None => source,
        };
        found.insert(tie.target.clone(), root);
    }
    found
}

/// The first tied parameter, as `(node, parameter)`, that this crate cannot fit with: one that is not simply equal to
/// another, or a tie of a linear parameter or to one. `None` for a graph that does not compile, whose error
/// is reported elsewhere.
#[must_use]
pub fn unsupported_tie(graph: &FitGraphSpec) -> Option<(String, String)> {
    let plan = CompiledGraph::compile(graph).ok()?.tied_plan;
    let aliases = aliases(&plan);
    let linear = crate::linear_keys(graph);
    let followed = |target: &String| {
        !linear.contains(target)
            && aliases
                .get(target)
                .is_some_and(|root| !linear.contains(root))
    };
    let refused = plan.order.iter().find(|tie| !followed(&tie.target))?;
    let (node, param) = refused.target.split_once('.')?;
    Some((node.to_owned(), param.to_owned()))
}
