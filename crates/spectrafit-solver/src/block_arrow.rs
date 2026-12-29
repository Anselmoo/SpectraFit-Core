//! Fits of many datasets in which every parameter belongs to one dataset or to all of them.
//!
//! Sorted by dataset, `JᵀJ` of such a fit is an arrow: a small block for the parameters of each dataset, their
//! coupling to the shared ones and a corner. The step eliminates block by block
//! ([`StepKind::NormalBlocks`](spectrafit_levenberg_marquardt::StepKind)), so its cost grows with the number of datasets and not
//! with its cube, and the rows of a dataset are formed without the columns of the others, which are zero
//! there.

use spectrafit_graph::CompiledGraph;

use crate::row_blocks::RowPlan;

/// Which free parameters belong to one dataset, and which to all.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BlockArrowLayout {
    /// The columns of the nodes of each dataset, one entry per dataset. One without such a node has none.
    pub(crate) own: Vec<Vec<usize>>,
    /// The columns of the nodes that act on every dataset.
    pub(crate) shared: Vec<usize>,
}

impl BlockArrowLayout {
    /// The layout of `graph`, whose [`dataset_offsets`](CompiledGraph::dataset_offsets) are set. `None` for a graph
    /// that is no arrow: one with ties, which is how a parameter that some of the datasets share is stated
    /// too, one with operators, one of fewer than two datasets, and one in which no free parameter belongs to a
    /// single dataset.
    pub(crate) fn detect(graph: &CompiledGraph) -> Option<Self> {
        let datasets = graph.dataset_offsets.len().saturating_sub(1);
        // Without ties and operators each dataset has a graph of its own.
        if datasets < 2 || graph.of_dataset(0).is_none() {
            return None;
        }
        let mut layout = Self {
            own: vec![Vec::new(); datasets],
            shared: Vec::new(),
        };
        for (column, &(node, _)) in graph.free_slots.iter().enumerate() {
            match graph.nodes[node].dataset_index {
                None => layout.shared.push(column),
                Some(d) => layout.own.get_mut(d)?.push(column),
            }
        }
        layout
            .own
            .iter()
            .any(|own| !own.is_empty())
            .then_some(layout)
    }

    /// The rows of `graph`, one group for each dataset.
    pub(crate) fn plan(&self, graph: &CompiledGraph) -> Option<RowPlan> {
        RowPlan::by_dataset(graph, &self.own, &self.shared)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;
    use spectrafit_graph::jacobian_tied_into;
    use spectrafit_levenberg_marquardt::{factorize, StepFactor, StepKind};
    use spectrafit_types::{
        ExprEdge, FitGraphSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec,
    };

    use crate::lm_problem::compile_scoped;
    use crate::row_blocks::RowsAt;

    const DATASETS: usize = 20;
    const POINTS: usize = 300;
    const OWN: usize = 5;
    const SHARED: usize = 10;

    /// A Gaussian with the parameters `free` free.
    fn peak(id: String, dataset: Option<usize>, values: [f64; 3], free: &[&str]) -> ModelNodeSpec {
        let names = ["amplitude", "center", "sigma"];
        let parameter = |(name, value): (&str, f64)| {
            let spec = ParameterSpec {
                value,
                min: f64::NEG_INFINITY,
                max: f64::INFINITY,
                vary: free.contains(&name),
                expr: None,
                scale: None,
            };
            (name.to_owned(), spec)
        };
        ModelNodeSpec {
            shared: Default::default(),
            id,
            model_type: ModelTypeStr::Gaussian,
            dataset_index: dataset,
            parameters: names.into_iter().zip(values).map(parameter).collect(),
            table: None,
        }
    }

    fn graph_of(nodes: Vec<ModelNodeSpec>) -> FitGraphSpec {
        FitGraphSpec {
            schema_version: "0.2".into(),
            nodes,
            expr_edges: vec![],
            parameters: Default::default(),
            operators: vec![],
            relations: vec![],
            derived: Default::default(),
        }
    }

    /// Five peaks of free height in each dataset; in all of them two peaks and the height and place of two more.
    fn arrow(datasets: usize) -> FitGraphSpec {
        let every = ["amplitude", "center", "sigma"];
        let mut nodes = vec![
            peak("s0".into(), None, [3.0, -6.5, 0.6], &every),
            peak("s1".into(), None, [2.0, 5.5, 0.8], &every),
            peak("s2".into(), None, [1.5, -2.5, 0.5], &every[..2]),
            peak("s3".into(), None, [2.5, 1.5, 0.7], &every[..2]),
        ];
        for d in 0..datasets {
            nodes.extend((0..OWN).map(|k| {
                let center = -8.0 + 4.0 * k as f64 + 0.05 * d as f64;
                let height = 1.0 + 0.1 * (d + k) as f64;
                peak(
                    format!("d{d}n{k}"),
                    Some(d),
                    [height, center, 0.4],
                    &every[..1],
                )
            }));
        }
        graph_of(nodes)
    }

    fn data(datasets: usize, points: usize) -> Vec<MeasurementSpec> {
        let one = MeasurementSpec {
            schema_version: None,
            x: vec![vec![0.0; points]],
            y: vec![0.0; points],
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        vec![one; datasets]
    }

    fn compiled(graph: &FitGraphSpec, datasets: usize) -> CompiledGraph {
        compile_scoped(graph, &data(datasets, POINTS)).expect("compiles")
    }

    #[test]
    fn block_arrow_detect_finds_the_blocks() {
        let cg = compiled(&arrow(DATASETS), DATASETS);
        let layout = BlockArrowLayout::detect(&cg).expect("an arrow");
        assert_eq!(layout.own.len(), DATASETS);
        assert_eq!(layout.shared.len(), SHARED);
        assert!(layout
            .shared
            .iter()
            .all(|&c| cg.free_keys[c].starts_with('s')));
        for (d, own) in layout.own.iter().enumerate() {
            assert_eq!(own.len(), OWN);
            let prefix = format!("d{d}n");
            assert!(
                own.iter().all(|&c| cg.free_keys[c].starts_with(&prefix)),
                "{d}"
            );
        }
    }

    #[test]
    fn block_arrow_detect_refuses_a_tie() {
        let mut graph = arrow(3);
        graph.expr_edges.push(ExprEdge {
            target_node: "d1n0".into(),
            target_param: "amplitude".into(),
            expression: "2 * d0n0.amplitude".into(),
        });
        assert_eq!(BlockArrowLayout::detect(&compiled(&graph, 3)), None);
    }

    #[test]
    fn block_arrow_detect_refuses_a_parameter_of_two_datasets_of_three() {
        let mut graph = arrow(3);
        let mut height = None;
        for node in graph
            .nodes
            .iter_mut()
            .filter(|n| ["d0n0", "d1n0"].contains(&&*n.id))
        {
            height = node.parameters.remove("amplitude");
            node.shared.insert("amplitude".into(), "height".into());
        }
        let height = height.expect("a height");
        graph.parameters.insert("height".into(), height);
        assert_eq!(BlockArrowLayout::detect(&compiled(&graph, 3)), None);
    }

    #[test]
    fn block_arrow_detect_needs_datasets_with_parameters_of_their_own() {
        assert_eq!(BlockArrowLayout::detect(&compiled(&arrow(1), 1)), None);
        let mut shared_only = arrow(3);
        shared_only.nodes.retain(|n| n.dataset_index.is_none());
        assert_eq!(BlockArrowLayout::detect(&compiled(&shared_only, 3)), None);
    }

    /// The Jacobian of the arrow graph in one piece, and what its plan makes of the same rows.
    struct Fixture {
        graph: CompiledGraph,
        values: Vec<Vec<f64>>,
        x: Vec<f64>,
        r: Vec<f64>,
        dense: Mat<f64>,
    }

    impl Fixture {
        fn new() -> Self {
            faer::set_global_parallelism(faer::Par::Seq);
            let spec = arrow(DATASETS);
            let graph = compiled(&spec, DATASETS);
            let of = |node: &ModelNodeSpec| {
                ["amplitude", "center", "sigma"]
                    .map(|n| node.parameters[n].value)
                    .to_vec()
            };
            let values: Vec<Vec<f64>> = spec.nodes.iter().map(of).collect();
            let axis = (0..POINTS).map(|i| -10.0 + 20.0 * i as f64 / (POINTS - 1) as f64);
            let x: Vec<f64> = (0..DATASETS).flat_map(|_| axis.clone()).collect();
            let r = (0..x.len())
                .map(|i| (0.7 * i as f64).sin() + 0.1 * (i % 5) as f64)
                .collect();
            let mut rows = Vec::new();
            jacobian_tied_into(&graph, &values, &x, None, &[], &mut rows).expect("a Jacobian");
            let p = graph.free_keys.len();
            let dense = Mat::from_fn(x.len(), p, |i, c| rows[i * p + c]);
            Self {
                graph,
                values,
                x,
                r,
                dense,
            }
        }

        fn at<'a>(&'a self, scales: &'a [f64]) -> RowsAt<'a> {
            RowsAt {
                graph: &self.graph,
                values: &self.values,
                ties: &[],
                x: &self.x,
                sigma: None,
                scales,
            }
        }

        fn plan(&self) -> RowPlan {
            let layout = BlockArrowLayout::detect(&self.graph).expect("an arrow");
            layout.plan(&self.graph).expect("a plan")
        }
    }

    #[test]
    fn block_step_matches_dense_cholesky() {
        let fixture = Fixture::new();
        let p = fixture.graph.free_keys.len();
        assert_eq!(p, OWN * DATASETS + SHARED);
        let ones = vec![1.0; p];
        let normal = fixture
            .plan()
            .normal_equations(fixture.at(&ones), &fixture.r);
        let normal = normal.expect("sums");
        assert_eq!(normal.matrix.blocks.len(), DATASETS);

        let r = Mat::from_fn(fixture.r.len(), 1, |i, _| fixture.r[i]);
        let g = fixture.dense.transpose() * &r;
        let dense = factorize(StepKind::NormalEqLlt, fixture.dense.as_ref(), &ones);
        let dense = dense.expect("a Gram matrix");
        let blocks = StepFactor::Blocks { h: normal.matrix };
        for lambda in [0.0, 1e-6, 1e-2, 1.0, 1e3] {
            let step = |factor: &StepFactor, g: &Mat<f64>| {
                let solved = factor.solve(g.as_ref(), r.as_ref(), &normal.column_norms, lambda);
                solved.expect("positive definite")
            };
            let (got, want) = (step(&blocks, &normal.gradient), step(&dense, &g));
            let off = (&got.delta - &want.delta).norm_l2() / want.delta.norm_l2();
            assert!(off <= 1e-10, "{lambda}: {off:e}");
            let gain = got.predicted_reduction / want.predicted_reduction - 1.0;
            assert!(gain.abs() <= 1e-10, "{lambda}: {gain:e}");
        }
    }

    #[test]
    fn the_compressed_rows_of_the_blocks_stand_for_all_rows() {
        let fixture = Fixture::new();
        let p = fixture.graph.free_keys.len();
        let scales: Vec<f64> = (0..p).map(|c| [1.0, 0.25, 3.0][c % 3]).collect();
        let t = fixture
            .plan()
            .compressed_rows(fixture.at(&scales), &fixture.r);
        let t = t.expect("a factor");
        assert_eq!((t.nrows(), t.ncols()), (p + 1, p + 1));
        let all = Mat::from_fn(fixture.r.len(), p + 1, |i, c| match c == p {
            true => fixture.r[i],
            false => fixture.dense[(i, c)] * scales[c],
        });
        let gram = all.transpose() * &all;
        let off = t.transpose() * &t - &gram;
        assert!(off.norm_l2() <= 1e-12 * gram.norm_l2());

        let weights: Vec<f64> = (0..fixture.r.len()).map(|i| (i % 3) as f64).collect();
        let norms =
            fixture
                .plan()
                .column_norms(&fixture.graph, &fixture.values, &fixture.x, &weights);
        for (c, norm) in norms.expect("norms").into_iter().enumerate() {
            let column = faer::Col::from_fn(weights.len(), |i| weights[i] * fixture.dense[(i, c)]);
            let want = column.norm_l2();
            assert!((norm - want).abs() <= 1e-13 * want, "{c}: {norm} {want}");
        }
    }
}
