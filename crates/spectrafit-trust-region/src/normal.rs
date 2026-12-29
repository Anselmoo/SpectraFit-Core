//! The normal equations of a problem in blocks, for a Jacobian that is never held as a whole.
//!
//! When every parameter acts on one group of the rows or on all of them, `JᵀJ` has the shape of an arrow:
//! a block for the parameters of each group, their coupling to the shared ones, and a corner for the
//! shared ones among themselves. Without groups the corner is all of `JᵀJ`.

use faer::{Mat, MatRef};

/// A symmetric matrix in the shape of an arrow. Every row and column belongs to one
/// [`ArrowBlock`] or to the shared ones.
#[derive(Debug, Clone)]
pub struct ArrowMatrix {
    /// One block for each group.
    pub blocks: Vec<ArrowBlock>,
    /// The columns of the corner, in its order.
    pub shared: Vec<usize>,
    /// The shared columns among themselves.
    pub corner: Mat<f64>,
}

/// What a group adds to an [`ArrowMatrix`].
#[derive(Debug, Clone)]
pub struct ArrowBlock {
    /// The columns of the group, in the order of `own`.
    pub columns: Vec<usize>,
    /// These columns among themselves.
    pub own: Mat<f64>,
    /// These columns (rows) against the shared ones (columns).
    pub coupling: Mat<f64>,
}

/// `JᵀJ`, `Jᵀr` and the column norms of `J` at the installed point.
#[derive(Debug, Clone)]
pub struct NormalEquations {
    /// `JᵀJ`.
    pub matrix: ArrowMatrix,
    /// `Jᵀr`, one column.
    pub gradient: Mat<f64>,
    /// The Euclidean norm of each column of `J`. Not the roots of the diagonal of `JᵀJ`, whose squares can
    /// leave the range of a float.
    pub column_norms: Vec<f64>,
}

impl ArrowMatrix {
    /// `matrix` without a group: all of it is the corner.
    pub fn without_groups(matrix: Mat<f64>) -> Self {
        Self {
            blocks: Vec::new(),
            shared: (0..matrix.ncols()).collect(),
            corner: matrix,
        }
    }

    /// Number of columns.
    pub fn size(&self) -> usize {
        let own = self.blocks.iter().map(|b| b.columns.len());
        self.shared.len() + own.sum::<usize>()
    }

    /// `vᵀ M v`.
    pub fn quadratic_form(&self, v: MatRef<'_, f64>) -> f64 {
        let shared = pick(v, &self.shared);
        let mut sum = form(&self.corner, &shared, &shared);
        for block in &self.blocks {
            let own = pick(v, &block.columns);
            sum += form(&block.own, &own, &own) + 2.0 * form(&block.coupling, &own, &shared);
        }
        sum
    }

    /// The rows and columns `kept`, renumbered in their order. A group of which nothing is kept is left out.
    #[must_use]
    pub fn select(&self, kept: &[usize]) -> Self {
        let mut position = vec![None; self.size()];
        for (new, &old) in kept.iter().enumerate() {
            position[old] = Some(new);
        }
        let places = |columns: &[usize]| -> Vec<usize> {
            let held = columns.iter().enumerate();
            held.filter(|(_, c)| position[**c].is_some())
                .map(|(i, _)| i)
                .collect()
        };
        let renumbered = |columns: &[usize]| columns.iter().filter_map(|&c| position[c]).collect();
        let part = |m: &Mat<f64>, rows: &[usize], columns: &[usize]| {
            Mat::from_fn(rows.len(), columns.len(), |i, c| m[(rows[i], columns[c])])
        };
        let shared = places(&self.shared);
        let blocks = self.blocks.iter().filter_map(|block| {
            let own = places(&block.columns);
            (!own.is_empty()).then(|| ArrowBlock {
                columns: renumbered(&block.columns),
                own: part(&block.own, &own, &own),
                coupling: part(&block.coupling, &own, &shared),
            })
        });
        Self {
            blocks: blocks.collect(),
            shared: renumbered(&self.shared),
            corner: part(&self.corner, &shared, &shared),
        }
    }

    /// The matrix with its zeros.
    pub fn to_dense(&self) -> Mat<f64> {
        let mut dense = Mat::zeros(self.size(), self.size());
        for (i, &r) in self.shared.iter().enumerate() {
            for (k, &c) in self.shared.iter().enumerate() {
                dense[(r, c)] = self.corner[(i, k)];
            }
        }
        for block in &self.blocks {
            for (i, &r) in block.columns.iter().enumerate() {
                for (k, &c) in block.columns.iter().enumerate() {
                    dense[(r, c)] = block.own[(i, k)];
                }
                for (k, &c) in self.shared.iter().enumerate() {
                    dense[(r, c)] = block.coupling[(i, k)];
                    dense[(c, r)] = block.coupling[(i, k)];
                }
            }
        }
        dense
    }
}

/// The entries `at` of the column `v`.
fn pick(v: MatRef<'_, f64>, at: &[usize]) -> Vec<f64> {
    at.iter().map(|&i| v[(i, 0)]).collect()
}

/// `aᵀ m b`.
fn form(m: &Mat<f64>, a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (c, y) in b.iter().enumerate() {
        for (i, x) in a.iter().enumerate() {
            sum += x * m[(i, c)] * y;
        }
    }
    sum
}
