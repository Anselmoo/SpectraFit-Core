//! The message of a fit whose curve was held by the end of its table.
//!
//! A step that takes a point outside the table of a `reference` node is rejected, so a shift whose
//! best value lies beyond creeps up to the end and stops there, short of a minimum. The solver
//! then reports the test it stopped on, and the success gate that it is no minimum; the reason
//! is the table. `varpro` has no way to reject such a step and stops with a numerical error.

use spectrafit_types::{
    FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, ModelNodeSpec, TerminationKind,
};

use crate::align::is_target;
use crate::global::shift_room;

/// The room left, as a part of the length of the table, at which a shift counts as held.
const HELD: f64 = 1e-6;

/// Whether a free or tied shift can take data outside the table of `node`, a node of `graph`.
pub(crate) fn can_leave(graph: &FitGraphSpec, node: &ModelNodeSpec) -> bool {
    let shift = node.parameters.get("shift");
    // A shift that several nodes share is tied by an edge at every place but the first.
    let tied = || is_target(graph, &node.id, "shift");
    node.table.as_ref().is_some_and(|table| !table.extrapolate)
        && shift.is_some_and(|p| p.vary || p.expr.is_some() || tied())
}

/// Put the reason in front of the message of an unsuccessful `result` with a shift at the end of
/// its table. `graph` and `datasets` are the request, masks included.
pub(crate) fn name(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    options: &FitOptionsSpec,
    result: &mut FitResultSpec,
) {
    if result.success || result.message.starts_with("out_of_table") {
        return;
    }
    let nodes = graph.nodes.iter().enumerate();
    let mut moving = nodes.filter(|(_, node)| can_leave(graph, node));
    let failed = result.termination == Some(TerminationKind::NumericalError);
    let reason = if failed && options.solver == "varpro" {
        moving.next().map(|(_, node)| {
            format!(
                "a step can have left the table of '{}', which varpro cannot take back; use \
                 solver='lm' or 'trf'",
                node.id
            )
        })
    } else {
        moving
            .find(|(i, node)| is_held(graph, *i, node, datasets, result))
            .map(|(_, node)| {
                let (reach, shorter) = match graph.operators.is_empty() {
                    true => ("the data reach", "fewer points"),
                    false => (
                        "the data, or the places an operator reads for them, reach",
                        "fewer points or a shorter window",
                    ),
                };
                format!(
                    "{reach} the end of the table of '{}', which held its shift; a longer \
                     table or {shorter} leave it room",
                    node.id
                )
            })
    };
    if let Some(reason) = reason {
        result.message = format!("out_of_table ({reason}); {}", result.message);
    }
}

/// Whether the shift of `node`, the one at `position`, ended where a point of its data reaches the end of its table.
fn is_held(
    graph: &FitGraphSpec,
    position: usize,
    node: &ModelNodeSpec,
    datasets: &[MeasurementSpec],
    result: &FitResultSpec,
) -> bool {
    let near = |node: &ModelNodeSpec| {
        let table = node.table.as_ref()?;
        let (low, high) = shift_room(graph, position, datasets)?;
        let shift = result.parameters.get(&format!("{}.shift", node.id))?.value;
        let near = HELD * (table.x.last()? - table.x.first()?);
        Some(shift - low <= near || high - shift <= near)
    };
    near(node).unwrap_or(false)
}
