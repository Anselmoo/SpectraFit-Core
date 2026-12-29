//! The normal equations and the triangular factor of a Jacobian that is never held as a whole.
//!
//! The rows are formed for [`CHUNK`] points at a time, by the code that forms the whole Jacobian, and each
//! chunk is reduced to a matrix of the size of the parameters before its rows are given up:
//!
//! * [`RowPlan::normal_equations`] sums `JᵀJ` and `Jᵀr` for the step of the solver;
//! * [`RowPlan::compressed_rows`] factorises the chunks and then their triangular factors in pairs, which is the
//!   tree of the communication-avoiding QR of Demmel, Grigori, Hoemmen and Langou (SIAM J. Sci. Comput.
//!   34, A206, 2012, doi:10.1137/080731992). It leaves a matrix `T` with `TᵀT = [J r]ᵀ[J r]` and, unlike `JᵀJ`,
//!   with the singular values of `J` to a relative error of `κ(J)·ε`. The covariance, the rank, the condition number
//!   and the test of a stationary point read it in place of `J`.
//!
//! DETERMINISM: the chunks are those of the data and not of the threads, and their results are added and
//! paired in the order of the points. The threads decide only who works on a chunk, so any number of them gives the
//! same bits. No parallel reduction is used.

use std::ops::Range;

use faer::{Mat, MatRef};
use rayon::prelude::*;
use spectrafit_graph::{
    jacobian_tied_with, sequential_active, with_sequential, CompiledGraph, DatasetGraph,
    JacobianScratch, TieColumn,
};
use spectrafit_levenberg_marquardt::{ArrowBlock, ArrowMatrix, NormalEquations};
use spectrafit_types::CoreError;

/// Points whose rows are formed at once. A multiple of the vector width of every kernel.
pub(crate) const CHUNK: usize = 4096;

/// How the rows of a Jacobian are divided: into groups of points on which the same parameters act, and each of these into
/// chunks.
pub(crate) struct RowPlan {
    groups: Vec<Group>,
    /// The group of each chunk and its points, in the order of the points.
    chunks: Vec<(usize, Range<usize>)>,
    /// The columns that act on every group.
    shared: Vec<usize>,
}

/// The points of one dataset, or of all.
struct Group {
    /// The nodes that act on them, `None` for the whole graph.
    part: Option<DatasetGraph>,
    /// How many columns act on no other group. The rows of a group hold these first, then the shared ones.
    n_own: usize,
    /// The column of the graph for each of the rows.
    columns: Vec<usize>,
    /// Where the rows of the part have each of these columns.
    order: Vec<usize>,
}

/// The point the rows are taken at, and the data they belong to.
#[derive(Clone, Copy)]
pub(crate) struct RowsAt<'a> {
    pub(crate) graph: &'a CompiledGraph,
    /// The parameter values of every node.
    pub(crate) values: &'a [Vec<f64>],
    pub(crate) ties: &'a [TieColumn],
    /// The coordinates, point by point.
    pub(crate) x: &'a [f64],
    /// What each row is divided by; `None` leaves the rows as they are.
    pub(crate) sigma: Option<&'a [f64]>,
    /// The factor of each column.
    pub(crate) scales: &'a [f64],
}

/// What of a [`RowsAt`] belongs to the part of one group.
struct PartAt {
    values: Vec<Vec<f64>>,
    scales: Vec<f64>,
}

/// The buffers of one thread.
#[derive(Default)]
struct Buffers {
    rows: Vec<f64>,
    jacobian: JacobianScratch,
}

/// The chunks of `points`.
fn chunks_of(points: Range<usize>) -> impl Iterator<Item = Range<usize>> {
    let end = points.end;
    points.step_by(CHUNK).map(move |s| s..(s + CHUNK).min(end))
}

impl RowPlan {
    /// The chunks of `n_points` points that each of the `n_free` parameters can act on.
    pub(crate) fn chunked(n_points: usize, n_free: usize) -> Self {
        Self {
            groups: vec![Group {
                part: None,
                n_own: 0,
                columns: (0..n_free).collect(),
                order: (0..n_free).collect(),
            }],
            chunks: chunks_of(0..n_points).map(|c| (0, c)).collect(),
            shared: (0..n_free).collect(),
        }
    }

    /// One group for each dataset of `graph`, with the columns `own[d]` that act on dataset `d` only. All others,
    /// `shared`, act on every one. `None` for a graph that has no part for a dataset ([`CompiledGraph::of_dataset`]).
    pub(crate) fn by_dataset(
        graph: &CompiledGraph,
        own: &[Vec<usize>],
        shared: &[usize],
    ) -> Option<Self> {
        let mut groups = Vec::with_capacity(own.len());
        let mut chunks = Vec::new();
        for (d, (own, points)) in own.iter().zip(graph.dataset_offsets.windows(2)).enumerate() {
            let part = graph.of_dataset(d)?;
            let columns: Vec<usize> = own.iter().chain(shared).copied().collect();
            let place = |c: &usize| part.columns.binary_search(c).ok();
            groups.push(Group {
                n_own: own.len(),
                order: columns.iter().map(place).collect::<Option<_>>()?,
                columns,
                part: Some(part),
            });
            chunks.extend(chunks_of(points[0]..points[1]).map(|c| (d, c)));
        }
        Some(Self {
            groups,
            chunks,
            shared: shared.to_vec(),
        })
    }

    /// `reduce` for the rows of every chunk, in the order of the points, with the group of the chunk.
    ///
    /// # Errors
    /// The error of the first chunk that has one.
    fn sweep<T: Send>(
        &self,
        at: RowsAt<'_>,
        reduce: impl Fn(&Range<usize>, MatRef<'_, f64>) -> T + Sync,
    ) -> Result<Vec<(usize, T)>, CoreError> {
        let stride = at.graph.n_dims()?;
        let parts: Vec<Option<PartAt>> = self
            .groups
            .iter()
            .map(|group| {
                let part = group.part.as_ref()?;
                Some(PartAt {
                    values: part.nodes.iter().map(|&i| at.values[i].clone()).collect(),
                    scales: part.columns.iter().map(|&c| at.scales[c]).collect(),
                })
            })
            .collect();
        let one = |buffers: &mut Buffers, (g, points): &(usize, Range<usize>)| {
            let group = &self.groups[*g];
            let at = match (&group.part, &parts[*g]) {
                (Some(part), Some(PartAt { values, scales })) => RowsAt {
                    graph: &part.graph,
                    values,
                    scales,
                    ..at
                },
                _ => at,
            };
            // A chunk is the unit of the threads: inside it nothing is shared out again.
            with_sequential(|| at.rows(points, stride, buffers))?;
            let columns = at.scales.len();
            let rows = MatRef::from_row_major_slice(&buffers.rows, points.len(), columns);
            let reduced = match group.part {
                None => reduce(points, rows),
                Some(_) => {
                    let ordered =
                        Mat::from_fn(points.len(), columns, |i, c| rows[(i, group.order[c])]);
                    reduce(points, ordered.as_ref())
                }
            };
            Ok((*g, reduced))
        };
        let reduced: Vec<Result<_, CoreError>> = if sequential_active() || self.chunks.len() < 2 {
            let mut buffers = Buffers::default();
            self.chunks.iter().map(|c| one(&mut buffers, c)).collect()
        } else {
            let chunks = self.chunks.par_iter();
            chunks.map_init(Buffers::default, one).collect()
        };
        reduced.into_iter().collect()
    }

    /// `JᵀJ`, `Jᵀr` and the column norms for the residuals `r`.
    ///
    /// # Errors
    /// Those of the rows.
    pub(crate) fn normal_equations(
        &self,
        at: RowsAt<'_>,
        r: &[f64],
    ) -> Result<NormalEquations, CoreError> {
        let parts = self.sweep(at, |points, rows| {
            let r = MatRef::from_column_major_slice(&r[points.clone()], points.len(), 1);
            let gram = rows.transpose() * rows;
            (gram, rows.transpose() * r, norms_of(rows))
        })?;
        let mut gradient = Mat::zeros(at.scales.len(), 1);
        let mut norms = Vec::with_capacity(parts.len());
        let empty = |g: &Group| Mat::<f64>::zeros(g.columns.len(), g.columns.len());
        let mut grams: Vec<Mat<f64>> = self.groups.iter().map(empty).collect();
        for (g, (gram, part, norm)) in parts {
            grams[g] += gram;
            for (i, &c) in self.groups[g].columns.iter().enumerate() {
                gradient[(c, 0)] += part[(i, 0)];
            }
            norms.push((g, norm));
        }
        let mut corner = Mat::zeros(self.shared.len(), self.shared.len());
        let mut blocks = Vec::new();
        for (group, gram) in self.groups.iter().zip(grams) {
            let (k, m) = (group.n_own, self.shared.len());
            corner += gram.submatrix(k, k, m, m);
            if k > 0 {
                blocks.push(ArrowBlock {
                    columns: group.columns[..k].to_vec(),
                    own: gram.submatrix(0, 0, k, k).to_owned(),
                    coupling: gram.submatrix(0, k, k, m).to_owned(),
                });
            }
        }
        Ok(NormalEquations {
            matrix: ArrowMatrix {
                blocks,
                shared: self.shared.clone(),
                corner,
            },
            gradient,
            column_norms: self.joined(&norms, at.scales.len()),
        })
    }

    /// The norm of each column of the Jacobian without the ties, its rows multiplied by `weights`. A row of weight 0 is
    /// left out, whatever it holds.
    ///
    /// # Errors
    /// Those of the rows.
    pub(crate) fn column_norms(
        &self,
        graph: &CompiledGraph,
        values: &[Vec<f64>],
        x: &[f64],
        weights: &[f64],
    ) -> Result<Vec<f64>, CoreError> {
        let at = RowsAt {
            graph,
            values,
            ties: &[],
            x,
            sigma: None,
            scales: &vec![1.0; graph.free_keys.len()],
        };
        let parts = self.sweep(at, |points, rows| {
            let weights = &weights[points.clone()];
            let weighted =
                Mat::from_fn(rows.nrows(), rows.ncols(), |i, c| match weights[i] > 0.0 {
                    true => rows[(i, c)] * weights[i],
                    false => 0.0,
                });
            norms_of(weighted.as_ref())
        })?;
        Ok(self.joined(&parts, at.scales.len()))
    }

    /// The norms of `columns` columns from those of the chunks, each with its group.
    fn joined(&self, parts: &[(usize, Vec<f64>)], columns: usize) -> Vec<f64> {
        let mut pieces = vec![Vec::new(); columns];
        for (g, norms) in parts {
            for (&c, &norm) in self.groups[*g].columns.iter().zip(norms) {
                pieces[c].push(norm);
            }
        }
        let norm = |p: &Vec<f64>| faer::Col::from_fn(p.len(), |i| p[i]).norm_l2();
        pieces.iter().map(norm).collect()
    }

    /// The triangular factor of `[J r]`: at most `p + 1` rows. With groups it is not in the
    /// shape of a triangle: the rows of the own columns come first, group by group, then those of the shared ones.
    ///
    /// All of it is `NaN` when an entry of `J` or `r` is not finite, since a factorisation would spread it anyway.
    ///
    /// # Errors
    /// Those of the rows.
    pub(crate) fn compressed_rows(&self, at: RowsAt<'_>, r: &[f64]) -> Result<Mat<f64>, CoreError> {
        let p = at.scales.len();
        let parts = self.sweep(at, |points, rows| {
            let r = &r[points.clone()];
            let columns = rows.ncols();
            let all = Mat::from_fn(rows.nrows(), columns + 1, |i, c| match c == columns {
                true => r[i],
                false => rows[(i, c)],
            });
            all.is_all_finite().then(|| triangle(&all))
        })?;
        let mut factors: Vec<Vec<Mat<f64>>> = self.groups.iter().map(|_| Vec::new()).collect();
        for (g, factor) in parts {
            match factor {
                Some(factor) => factors[g].push(factor),
                None => return Ok(Mat::full(p + 1, p + 1, f64::NAN)),
            }
        }
        let m = self.shared.len();
        let mut own = Vec::new();
        let mut rest = Vec::with_capacity(self.groups.len());
        for (group, factors) in self.groups.iter().zip(factors) {
            let k = group.n_own;
            let factor = merged(factors, k + m + 1);
            // Below row k the factor has zeros in the own columns.
            let split = k.min(factor.nrows());
            rest.push(
                factor
                    .submatrix(split, k, factor.nrows() - split, m + 1)
                    .to_owned(),
            );
            own.push((group, factor, split));
        }
        let shared = merged(rest, m + 1);
        let n_own: usize = own.iter().map(|(_, _, split)| split).sum();
        let mut compressed = Mat::zeros(n_own + shared.nrows(), p + 1);
        let mut row = 0;
        for (group, factor, split) in own {
            for i in 0..split {
                for (c, &column) in group.columns.iter().chain([&p]).enumerate() {
                    compressed[(row, column)] = factor[(i, c)];
                }
                row += 1;
            }
        }
        for i in 0..shared.nrows() {
            for (c, &column) in self.shared.iter().chain([&p]).enumerate() {
                compressed[(row + i, column)] = shared[(i, c)];
            }
        }
        Ok(compressed)
    }
}

impl RowsAt<'_> {
    /// The rows of `points`, which have `stride` coordinates each, into `buffers.rows`, row by row.
    fn rows(
        &self,
        points: &Range<usize>,
        stride: usize,
        buffers: &mut Buffers,
    ) -> Result<(), CoreError> {
        if self.scales.is_empty() {
            buffers.rows.clear();
            return Ok(());
        }
        jacobian_tied_with(
            self.graph,
            self.values,
            &self.x[points.start * stride..points.end * stride],
            self.sigma.map(|s| &s[points.clone()]),
            self.ties,
            &mut buffers.rows,
            &mut buffers.jacobian,
        )?;
        if self.scales.iter().any(|&s| s != 1.0) {
            for row in buffers.rows.chunks_exact_mut(self.scales.len()) {
                row.iter_mut().zip(self.scales).for_each(|(v, s)| *v *= s);
            }
        }
        Ok(())
    }
}

fn norms_of(rows: MatRef<'_, f64>) -> Vec<f64> {
    rows.col_iter().map(|c| c.norm_l2()).collect()
}

/// The triangular factor `R` of the QR decomposition of `rows`, with as many rows as `rows` has rows or columns,
/// whichever is less. A column of zeros stays one.
fn triangle(rows: &Mat<f64>) -> Mat<f64> {
    let qr = rows.qr();
    let r = qr.thin_R();
    Mat::from_fn(
        r.nrows(),
        r.ncols(),
        |i, c| if i <= c { r[(i, c)] } else { 0.0 },
    )
}

/// The triangular factor of the rows of all `parts` together, which have `columns` columns each: neighbours are
/// factorised in pairs until one is left.
fn merged(mut parts: Vec<Mat<f64>>, columns: usize) -> Mat<f64> {
    while parts.len() > 1 {
        let pairs = parts.chunks(2).map(|pair| match pair {
            [upper, lower] => {
                let n = upper.nrows();
                triangle(&Mat::from_fn(n + lower.nrows(), columns, |i, c| {
                    if i < n {
                        upper[(i, c)]
                    } else {
                        lower[(i - n, c)]
                    }
                }))
            }
            rest => rest[0].clone(),
        });
        parts = pairs.collect();
    }
    parts.pop().unwrap_or_else(|| Mat::zeros(0, columns))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use approx::assert_relative_eq;
    use spectrafit_types::{ExprEdge, FitGraphSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec};

    fn node(id: &str, model_type: ModelTypeStr, values: &[(&str, f64)]) -> ModelNodeSpec {
        let parameter = |value: f64| ParameterSpec {
            value,
            min: f64::NEG_INFINITY,
            max: f64::INFINITY,
            vary: true,
            expr: None,
            scale: None,
        };
        ModelNodeSpec {
            shared: Default::default(),
            id: id.into(),
            model_type,
            dataset_index: None,
            parameters: values
                .iter()
                .map(|&(n, v)| (n.to_owned(), parameter(v)))
                .collect(),
            table: None,
        }
    }

    /// Two peaks, the width of the second a multiple of that of the first, on a line.
    fn graph() -> FitGraphSpec {
        let peak = |id, center| {
            let values = [("amplitude", 3.0), ("center", center), ("sigma", 0.4)];
            node(id, ModelTypeStr::Gaussian, &values)
        };
        FitGraphSpec {
            nodes: vec![
                peak("a", -1.0),
                peak("b", 1.5),
                node(
                    "line",
                    ModelTypeStr::Linear,
                    &[("slope", 0.1), ("intercept", 2.0)],
                ),
            ],
            expr_edges: vec![ExprEdge {
                target_node: "b".into(),
                target_param: "sigma".into(),
                expression: "1.5 * a.sigma".into(),
            }],
            schema_version: "0.2".into(),
            parameters: Default::default(),
            operators: vec![],
            relations: vec![],
            derived: Default::default(),
        }
    }

    /// The parts of a fit of [`graph`] to `n` points.
    struct Case {
        graph: CompiledGraph,
        values: Vec<Vec<f64>>,
        ties: Vec<TieColumn>,
        x: Vec<f64>,
        sigma: Vec<f64>,
        scales: Vec<f64>,
        r: Vec<f64>,
    }

    impl Case {
        fn new(n: usize) -> Self {
            faer::set_global_parallelism(faer::Par::Seq);
            let compiled = CompiledGraph::compile(&graph()).expect("compiles");
            let mut values: HashMap<String, f64> = HashMap::new();
            for node in &graph().nodes {
                for (name, parameter) in &node.parameters {
                    values.insert(format!("{}.{name}", node.id), parameter.value);
                }
            }
            values.insert("b.sigma".into(), 1.5 * 0.4);
            let slot = |key: &str| compiled.free_keys.iter().position(|k| k == key);
            let (node, param) = compiled.tied_slots[0];
            let ties = vec![TieColumn {
                node,
                param,
                gradient: vec![(slot("a.sigma").expect("a free width"), 1.5)],
            }];
            let values = (0..compiled.nodes.len())
                .map(|i| compiled.node_params(i, &values).expect("every value"))
                .collect();
            let t = |i: usize| i as f64 / n as f64;
            Self {
                values,
                ties,
                x: (0..n).map(|i| 6.0 * t(i) - 3.0).collect(),
                sigma: (0..n).map(|i| 0.5 + 0.3 * (40.0 * t(i)).sin()).collect(),
                scales: (0..compiled.free_keys.len())
                    .map(|c| [1.0, 0.25, 3.0][c % 3])
                    .collect(),
                r: (0..n)
                    .map(|i| (977.0 * t(i)).cos() + 0.01 * (i % 7) as f64)
                    .collect(),
                graph: compiled,
            }
        }

        fn at(&self) -> RowsAt<'_> {
            RowsAt {
                graph: &self.graph,
                values: &self.values,
                ties: &self.ties,
                x: &self.x,
                sigma: Some(&self.sigma),
                scales: &self.scales,
            }
        }

        /// The Jacobian in one piece.
        fn dense(&self) -> Mat<f64> {
            let mut rows = Vec::new();
            let (x, sigma) = (&self.x, Some(&self.sigma[..]));
            spectrafit_graph::jacobian_tied_into(
                &self.graph,
                &self.values,
                x,
                sigma,
                &self.ties,
                &mut rows,
            )
            .expect("a Jacobian");
            let p = self.scales.len();
            Mat::from_fn(x.len(), p, |i, c| rows[i * p + c] * self.scales[c])
        }

        fn residuals(&self) -> Mat<f64> {
            Mat::from_fn(self.r.len(), 1, |i, _| self.r[i])
        }

        fn plan(&self) -> RowPlan {
            RowPlan::chunked(self.x.len(), self.scales.len())
        }
    }

    fn bits(m: &Mat<f64>) -> Vec<u64> {
        m.col_iter()
            .flat_map(|c| c.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
            .collect()
    }

    fn in_pool<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
        pool.expect("a pool").install(f)
    }

    #[test]
    fn the_sums_over_the_chunks_are_those_of_the_dense_jacobian() {
        for n in [3, CHUNK, 100_003] {
            let case = Case::new(n);
            let got = case
                .plan()
                .normal_equations(case.at(), &case.r)
                .expect("sums");
            let (j, r) = (case.dense(), case.residuals());
            let h = j.transpose() * &j;
            let off = got.matrix.to_dense() - &h;
            assert!(off.norm_l2() <= 1e-12 * h.norm_l2(), "{n}: H");
            let off = got.gradient - j.transpose() * &r;
            assert!(off.norm_l2() <= 1e-12 * j.norm_l2() * r.norm_l2(), "{n}: g");
            for (c, norm) in got.column_norms.iter().enumerate() {
                assert_relative_eq!(*norm, j.col(c).norm_l2(), max_relative = 1e-13);
            }
        }
    }

    #[test]
    fn any_number_of_threads_gives_the_same_bits() {
        let case = Case::new(100_003);
        let run = |threads| {
            in_pool(threads, || {
                let normal = case
                    .plan()
                    .normal_equations(case.at(), &case.r)
                    .expect("sums");
                let rows = case
                    .plan()
                    .compressed_rows(case.at(), &case.r)
                    .expect("a factor");
                let norms: Vec<u64> = normal.column_norms.iter().map(|v| v.to_bits()).collect();
                (
                    bits(&normal.matrix.to_dense()),
                    bits(&normal.gradient),
                    norms,
                    bits(&rows),
                )
            })
        };
        let one = run(1);
        assert_eq!(run(2), one);
        assert_eq!(run(8), one);
    }

    /// `T` has the products and the singular values of all rows, and no more rows than columns.
    #[test]
    fn the_compressed_rows_stand_for_all_rows() {
        for n in [3, CHUNK + 2, 100_003] {
            let case = Case::new(n);
            let p = case.scales.len();
            let t = case
                .plan()
                .compressed_rows(case.at(), &case.r)
                .expect("a factor");
            assert_eq!((t.nrows(), t.ncols()), (n.min(p + 1), p + 1));
            let j = case.dense();
            let all = Mat::from_fn(n, p + 1, |i, c| if c < p { j[(i, c)] } else { case.r[i] });
            let gram = all.transpose() * &all;
            let off = t.transpose() * &t - &gram;
            assert!(
                off.norm_l2() <= 1e-12 * gram.norm_l2(),
                "{n}: {}",
                off.norm_l2()
            );
            let got = t.singular_values().expect("singular values");
            let want = all.singular_values().expect("singular values");
            for (got, want) in got.iter().zip(&want) {
                assert!((got - want).abs() <= 1e-12 * all.norm_l2());
            }
        }
    }
}
