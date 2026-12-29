//! Integration tests for the VarPro solver path.

mod tests {
    use spectrafit_types::{FitGraphSpec, FitOptionsSpec, MeasurementSpec, ModelNodeSpec};
    use std::collections::HashMap;

    // ── helpers ──────────────────────────────────────────────────────────────

    fn gaussian_graph(amplitude: f64, center: f64, sigma: f64) -> FitGraphSpec {
        use spectrafit_types::{ModelTypeStr, ParameterSpec};
        let node = ModelNodeSpec {
            shared: Default::default(),
            id: "g0".into(),
            model_type: ModelTypeStr::Gaussian,
            dataset_index: None,
            parameters: {
                let mut m = HashMap::new();
                m.insert(
                    "amplitude".into(),
                    ParameterSpec {
                        value: amplitude,
                        min: 0.0,
                        max: f64::INFINITY,
                        vary: true,
                        expr: None,
                        scale: None,
                    },
                );
                m.insert(
                    "center".into(),
                    ParameterSpec {
                        value: center,
                        min: f64::NEG_INFINITY,
                        max: f64::INFINITY,
                        vary: true,
                        expr: None,
                        scale: None,
                    },
                );
                m.insert(
                    "sigma".into(),
                    ParameterSpec {
                        value: sigma,
                        min: 0.0,
                        max: f64::INFINITY,
                        vary: true,
                        expr: None,
                        scale: None,
                    },
                );
                m.into_iter().collect()
            },
            table: None,
        };
        FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![node],
            expr_edges: vec![],
        }
    }

    fn synthetic_gaussian(n: usize, amp: f64, ctr: f64, sig: f64) -> (Vec<f64>, Vec<f64>) {
        let x: Vec<f64> = (0..n)
            .map(|i| -5.0 + 10.0 * i as f64 / (n - 1) as f64)
            .collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| amp * (-(xi - ctr).powi(2) / (2.0 * sig * sig)).exp())
            .collect();
        (x, y)
    }

    /// The projected solve takes every free parameter of `polynomial2` as linear,
    /// which `x0` is not, so a direct call refuses a free one too.
    #[test]
    fn solve_varpro_refuses_a_free_model_constant() {
        let mut graph = gaussian_graph(1.0, 0.0, 1.0);
        let template = graph.nodes[0].parameters["center"].clone();
        graph.nodes[0].model_type = spectrafit_types::ModelTypeStr::Polynomial2;
        graph.nodes[0].parameters = ["c0", "c1", "c2", "x0"]
            .map(|name| (name.to_string(), template.clone()))
            .into_iter()
            .collect();
        let all_params: HashMap<_, _> = graph.nodes[0]
            .parameters
            .iter()
            .map(|(name, p)| (format!("g0.{name}"), p.clone()))
            .collect();
        let data: MeasurementSpec = serde_json::from_value(serde_json::json!({
            "x": [[0.0, 1.0, 2.0, 3.0]], "y": [-1.0, 0.0, 1.0, 2.0]
        }))
        .expect("a measurement");
        let error = spectrafit_varpro::solve_varpro(
            &graph,
            &[data],
            &all_params,
            &FitOptionsSpec::default(),
        )
        .expect_err("x0 is free");
        assert!(
            error.to_string().contains("'g0.x0' is a constant"),
            "{error}"
        );
    }

    // ── is_separable ─────────────────────────────────────────────────────────

    #[test]
    fn is_separable_gaussian() {
        let graph = gaussian_graph(1.0, 0.0, 1.0);
        assert!(spectrafit_varpro::is_separable(&graph));
    }

    #[test]
    fn is_separable_all_models() {
        use spectrafit_types::{FitGraphSpec, ModelNodeSpec, ModelTypeStr};
        for mt in &[
            ModelTypeStr::Gaussian,
            ModelTypeStr::Lorentzian,
            ModelTypeStr::Voigt,
            ModelTypeStr::Constant,
            ModelTypeStr::Linear,
            ModelTypeStr::ArctanStep,
            ModelTypeStr::TanhStep,
            ModelTypeStr::ErfcStep,
            ModelTypeStr::PseudoVoigt,
            ModelTypeStr::Fano,
        ] {
            let graph = FitGraphSpec {
                relations: Default::default(),
                operators: Default::default(),
                parameters: Default::default(),
                derived: Default::default(),
                nodes: vec![ModelNodeSpec {
                    shared: Default::default(),
                    id: "n0".into(),
                    model_type: mt.clone(),
                    dataset_index: None,
                    parameters: HashMap::new().into_iter().collect(),
                    table: None,
                }],
                expr_edges: vec![],
                schema_version: "0.1".into(),
            };
            assert!(
                spectrafit_varpro::is_separable(&graph),
                "{mt:?} should be separable"
            );
        }
    }

    // ── GraphSeparableModel construction ─────────────────────────────────────

    #[test]
    fn build_separable_model_gaussian() {
        use spectrafit_types::ParameterSpec;
        use spectrafit_varpro::GraphSeparableModel;

        let graph = gaussian_graph(1.0, 0.0, 1.0);
        let (x, y) = synthetic_gaussian(64, 2.0, 0.5, 0.8);
        let dataset = MeasurementSpec {
            schema_version: None,
            label: None,
            x: vec![x],
            y,
            sigma: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };

        let mut params: HashMap<String, ParameterSpec> = HashMap::new();
        params.insert(
            "g0.amplitude".into(),
            ParameterSpec {
                value: 1.0,
                min: f64::NEG_INFINITY,
                max: f64::INFINITY,
                vary: true,
                expr: None,
                scale: None,
            },
        );
        params.insert(
            "g0.center".into(),
            ParameterSpec {
                value: 0.0,
                min: f64::NEG_INFINITY,
                max: f64::INFINITY,
                vary: true,
                expr: None,
                scale: None,
            },
        );
        params.insert(
            "g0.sigma".into(),
            ParameterSpec {
                value: 1.0,
                min: f64::NEG_INFINITY,
                max: f64::INFINITY,
                vary: true,
                expr: None,
                scale: None,
            },
        );

        let model = GraphSeparableModel::new(&graph, &dataset, &params);
        assert!(
            model.is_ok(),
            "Model construction failed: {:?}",
            model.err()
        );
        let m = model.unwrap();
        // alpha = [center, sigma] (amplitude is the linear coeff)
        assert_eq!(m.alpha_keys.len(), 2);
    }

    // ── solve_varpro end-to-end ───────────────────────────────────────────────

    #[test]
    fn solve_varpro_gaussian_recovers_params() {
        use approx::assert_relative_eq;
        use spectrafit_types::ParameterSpec;

        let true_amp = 3.0_f64;
        let true_ctr = 1.2_f64;
        let true_sig = 0.6_f64;

        // Unbounded: this is the recovery test of the unbounded path. (The
        // `min = 0` of `gaussian_graph` is a bound that path does not fit.)
        let mut graph = gaussian_graph(1.0, 0.0, 1.0);
        for p in graph.nodes[0].parameters.values_mut() {
            p.min = f64::NEG_INFINITY;
        }
        let (x, y) = synthetic_gaussian(128, true_amp, true_ctr, true_sig);
        let dataset = MeasurementSpec {
            schema_version: None,
            label: None,
            x: vec![x],
            y,
            sigma: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };

        let mut params: HashMap<String, ParameterSpec> = HashMap::new();
        params.insert(
            "g0.amplitude".into(),
            ParameterSpec {
                value: 1.0,
                min: f64::NEG_INFINITY,
                max: f64::INFINITY,
                vary: true,
                expr: None,
                scale: None,
            },
        );
        params.insert(
            "g0.center".into(),
            ParameterSpec {
                value: 0.0,
                min: f64::NEG_INFINITY,
                max: f64::INFINITY,
                vary: true,
                expr: None,
                scale: None,
            },
        );
        params.insert(
            "g0.sigma".into(),
            ParameterSpec {
                value: 1.0,
                min: f64::NEG_INFINITY,
                max: f64::INFINITY,
                vary: true,
                expr: None,
                scale: None,
            },
        );

        let options = FitOptionsSpec {
            schema_version: None,
            solver: "varpro".into(),
            max_iterations: 200,
            tolerance: 1e-10,
            delta0: None,
            max_delta: None,
            eta: None,
            ..Default::default()
        };

        let result = spectrafit_varpro::solve_varpro(&graph, &[dataset], &params, &options);
        assert!(result.is_ok(), "solve_varpro failed: {:?}", result.err());
        let r = result.unwrap();

        let center = r.parameters["g0.center"].value;
        let sigma = r.parameters["g0.sigma"].value;
        let amplitude = r.parameters["g0.amplitude"].value;

        assert_relative_eq!(center, true_ctr, epsilon = 1e-3);
        assert_relative_eq!(sigma, true_sig, epsilon = 1e-3);
        assert_relative_eq!(amplitude, true_amp, epsilon = 1e-3);
    }

    /// One basis column per free linear parameter: a free peak amplitude gives
    /// its shape, a free `slope` gives x and a free `c` gives 1; a fixed
    /// `intercept` gets no column and is the fixed offset; background
    /// parameters are never nonlinear.
    #[test]
    fn layout_has_one_column_per_free_linear_parameter() {
        use spectrafit_types::{ModelTypeStr, ParameterSpec};
        use spectrafit_varpro::GraphSeparableModel;
        use varpro::model::SeparableNonlinearModel;

        let p = |value: f64, vary: bool| ParameterSpec {
            value,
            min: f64::NEG_INFINITY,
            max: f64::INFINITY,
            vary,
            expr: None,
            scale: None,
        };
        let node = |id: &str, model_type: ModelTypeStr, ps: &[(&str, f64, bool)]| ModelNodeSpec {
            shared: Default::default(),
            id: id.into(),
            model_type,
            dataset_index: None,
            parameters: ps
                .iter()
                .map(|(k, v, vary)| ((*k).to_string(), p(*v, *vary)))
                .collect(),
            table: None,
        };
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![
                node(
                    "g",
                    ModelTypeStr::Gaussian,
                    &[
                        ("amplitude", 2.0, true),
                        ("center", 0.0, true),
                        ("sigma", 1.0, true),
                    ],
                ),
                node(
                    "l",
                    ModelTypeStr::Linear,
                    &[("slope", 0.5, true), ("intercept", 1.5, false)],
                ),
                node("c", ModelTypeStr::Constant, &[("c", 0.25, true)]),
            ],
            expr_edges: vec![],
        };
        let all: HashMap<String, ParameterSpec> = graph
            .nodes
            .iter()
            .flat_map(|n| {
                n.parameters
                    .iter()
                    .map(|(k, v)| (format!("{}.{k}", n.id), v.clone()))
            })
            .collect();
        let x: Vec<f64> = (0..9).map(|i| -2.0 + 0.5 * i as f64).collect();
        let dataset = MeasurementSpec {
            schema_version: None,
            label: None,
            x: vec![x.clone()],
            y: vec![0.0; 9],
            sigma: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        let m = GraphSeparableModel::new(&graph, &dataset, &all).expect("model");

        assert_eq!(m.parameter_count(), 2);
        assert_eq!(m.base_function_count(), 3);
        let mut alpha = m.alpha_keys.clone();
        alpha.sort();
        assert_eq!(alpha, ["g.center", "g.sigma"]);
        let mut linear = m.linear_keys.clone();
        linear.sort();
        assert_eq!(linear, ["c.c", "g.amplitude", "l.slope"]);
        assert!(format!("{m:?}").contains("n_basis: 3"), "{m:?}");

        let phi = m.eval().expect("phi");
        assert_eq!(phi.ncols(), 3);
        let col = |key: &str| {
            let k = m.linear_keys.iter().position(|l| l == key).expect(key);
            phi.column(k).iter().copied().collect::<Vec<f64>>()
        };
        assert_eq!(col("l.slope"), x);
        assert_eq!(col("c.c"), vec![1.0; 9]);
        let shape: Vec<f64> = x.iter().map(|xi| (-xi * xi / 2.0).exp()).collect();
        for (a, b) in col("g.amplitude").iter().zip(&shape) {
            assert!((a - b).abs() <= 1e-15, "{a} vs {b}");
        }
        assert!(m.fixed_offset().iter().all(|&v| v == 1.5));

        // A series of 8 coefficients has 8 columns and no shape of its own.
        let names: Vec<String> = (0..8).map(|k| format!("c{k}")).collect();
        let mut series: Vec<(&str, f64, bool)> = names.iter().map(|k| (&**k, 0.1, true)).collect();
        series.extend([("x_min", -2.0, false), ("x_max", 2.0, false)]);
        let mut graph = graph;
        graph.nodes.truncate(1);
        graph
            .nodes
            .push(node("s", ModelTypeStr::Chebyshev, &series));
        let all: HashMap<String, ParameterSpec> = (graph.nodes.iter())
            .flat_map(|n| {
                let named =
                    |(k, v): (&String, &ParameterSpec)| (format!("{}.{k}", n.id), v.clone());
                n.parameters.iter().map(named)
            })
            .collect();
        let m = GraphSeparableModel::new(&graph, &dataset, &all).expect("model");
        assert_eq!((m.parameter_count(), m.base_function_count()), (2, 1 + 8));
    }
}
