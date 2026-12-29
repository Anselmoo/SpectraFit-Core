//! Building blocks of [`Model::linear_reach`](crate::Model::linear_reach).

/// Largest minus smallest of `column`: how far a coefficient that multiplies it moves
/// the curve, beyond what a constant background can take up. `−∞` without a value.
pub(crate) fn change(column: impl Iterator<Item = f64>) -> f64 {
    let (low, high) = column.fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), v| {
        (low.min(v), high.max(v))
    });
    high - low
}

/// Length of the axis, the reach of a slope.
pub(crate) fn span(axis: &[f64]) -> f64 {
    change(axis.iter().copied())
}
