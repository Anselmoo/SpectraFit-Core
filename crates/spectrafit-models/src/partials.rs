//! Which partial derivatives of a kernel are asked for, and where they go.

/// How a parameter moves in a derivative.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tangent {
    /// It does not move: its partial is neither computed nor written.
    Zero,
    /// It moves by itself: its partial is asked for.
    Unit,
}

/// The partials of one kernel at one point, one slot per parameter, of which a caller may ask
/// for some only.
///
/// A kernel hands every partial to [`set`](Partials::set) as a closure, which runs when the
/// partial is asked for. A term that only one partial needs belongs inside its closure, a
/// term that several share before it.
#[derive(Debug)]
pub struct Partials<'a> {
    /// One entry per parameter; `None` asks for all of them.
    pub(crate) tangents: Option<&'a [Tangent]>,
    pub(crate) out: &'a mut [f64],
}

impl<'a> Partials<'a> {
    /// Every partial, written to `out`, which has one slot per parameter.
    #[inline]
    pub fn all(out: &'a mut [f64]) -> Self {
        Self {
            tangents: None,
            out,
        }
    }

    /// The partials of the parameters with [`Tangent::Unit`]; the other slots of `out` keep
    /// what they hold.
    #[inline]
    pub fn of(tangents: &'a [Tangent], out: &'a mut [f64]) -> Self {
        debug_assert_eq!(tangents.len(), out.len());
        Self {
            tangents: Some(tangents),
            out,
        }
    }

    /// Whether the partial of parameter `j` is asked for.
    #[inline(always)]
    #[must_use]
    pub fn wants(&self, j: usize) -> bool {
        self.tangents.is_none_or(|t| t[j] == Tangent::Unit)
    }

    /// Compute and write the partial of parameter `j`, when it is asked for.
    ///
    /// # Panics
    ///
    /// Panics (index-out-of-bounds) when there is no slot `j`.
    #[inline(always)]
    pub fn set(&mut self, j: usize, partial: impl FnOnce() -> f64) {
        if self.wants(j) {
            self.out[j] = partial();
        }
    }

    /// Give every partial that is asked for the same value: 0 outside the domain of a kernel,
    /// NaN at a pole.
    #[inline]
    pub fn fill(&mut self, value: f64) {
        for j in 0..self.out.len() {
            self.set(j, || value);
        }
    }
}

/// Hand each of `inputs` and its row in `out` (row-major, one column per tangent) to `row`.
///
/// The frame of a [`jac_slice_into`](crate::Model::jac_slice_into) for a kernel with `N`
/// parameters: with a constant length of a row the loop can be vectorised.
#[inline]
pub(crate) fn for_rows<const N: usize, T>(
    inputs: impl Iterator<Item = T>,
    tangents: &[Tangent],
    out: &mut [f64],
    mut row: impl FnMut(T, &mut Partials<'_>),
) {
    debug_assert_eq!(tangents.len(), N);
    let tangents = some_only(tangents);
    for (input, out) in inputs.zip(out.chunks_exact_mut(N)) {
        row(input, &mut Partials { tangents, out });
    }
}

/// `tangents`, or `None` when they ask for every partial. Asked once before a loop over points,
/// it lets the compiler move the test per partial out of the loop.
#[inline]
pub(crate) fn some_only(tangents: &[Tangent]) -> Option<&[Tangent]> {
    let all = tangents.iter().all(|t| *t == Tangent::Unit);
    (!all).then_some(tangents)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_partial_not_asked_for_is_neither_computed_nor_written() {
        let tangents = [Tangent::Unit, Tangent::Zero, Tangent::Unit];
        let mut row = [-1.0; 3];
        let mut out = Partials::of(&tangents, &mut row);
        assert_eq!([0, 1, 2].map(|j| out.wants(j)), [true, false, true]);
        out.set(0, || 5.0);
        out.set(1, || unreachable!("nobody asked for it"));
        assert_eq!(row, [5.0, -1.0, -1.0]);
        Partials::of(&tangents, &mut row).fill(0.0);
        assert_eq!(row, [0.0, -1.0, 0.0]);
        Partials::all(&mut row).fill(7.0);
        assert_eq!(row, [7.0; 3]);
    }

    /// Two rows; the row of an input is the same whichever partials are asked for.
    #[test]
    fn each_input_gets_its_row() {
        for (second, want) in [
            (Tangent::Unit, [0.0, 10.0, 1.0, 11.0]),
            (Tangent::Zero, [0.0, -1.0, 1.0, -1.0]),
        ] {
            let mut out = [-1.0; 4];
            let points = [0.0, 1.0];
            for_rows::<2, _>(
                points.iter(),
                &[Tangent::Unit, second],
                &mut out,
                |x, row| {
                    row.set(0, || *x);
                    row.set(1, || 10.0 + x);
                },
            );
            assert_eq!(out, want);
        }
    }
}
