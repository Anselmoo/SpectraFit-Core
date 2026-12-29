//! A fit that starts where the model reacts to no parameter is not a success, and one that
//! starts at its optimum still is.

use spectrafit_solver::fit;
use spectrafit_types::{
    FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr,
    ParameterSpec, TerminationKind,
};

const SOLVERS: [&str; 8] = [
    "lm",
    "lm-legacy",
    "trf",
    "geodesic",
    "dogleg",
    "newton-cg",
    "irls:huber",
    "irls:bisquare",
];

fn param(value: f64, half_width: f64) -> ParameterSpec {
    ParameterSpec {
        value,
        min: value - half_width,
        max: value + half_width,
        vary: true,
        expr: None,
        scale: None,
    }
}

/// `amplitude · exp(-(x - center)² / (2 sigma²))` on 201 points in `[-4, 4]`.
fn data(misfit: f64) -> MeasurementSpec {
    let x: Vec<f64> = (0..201).map(|i| -4.0 + 0.04 * f64::from(i)).collect();
    let peak = |x: f64| 3.0 * (-(x - 0.4) * (x - 0.4) / (2.0 * 0.49)).exp();
    let y = x
        .iter()
        .enumerate()
        .map(|(i, &x)| peak(x) + misfit * (1.7 * i as f64).sin())
        .collect();
    MeasurementSpec {
        schema_version: None,
        x: vec![x],
        y,
        sigma: None,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

fn run(solver: &str, start: [f64; 3], half_width: f64, misfit: f64) -> FitResultSpec {
    let names = ["amplitude", "center", "sigma"];
    let parameters = names.iter().zip(start);
    let graph = FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes: vec![ModelNodeSpec {
            shared: Default::default(),
            id: "g".into(),
            model_type: ModelTypeStr::Gaussian,
            dataset_index: None,
            parameters: parameters
                .map(|(name, value)| ((*name).to_owned(), param(value, half_width)))
                .collect(),
            table: None,
        }],
        expr_edges: vec![],
    };
    let options = FitOptionsSpec {
        solver: solver.into(),
        ..FitOptionsSpec::default()
    };
    fit(&graph, vec![data(misfit)], &options).expect("the fit runs")
}

#[test]
fn a_flat_start_is_not_converged() {
    for solver in SOLVERS {
        for center in [20.0, 40.0, 1000.0] {
            let result = run(solver, [2.5, center, 0.9], 0.5, 0.02);
            assert_eq!(
                result.termination,
                Some(TerminationKind::NotConverged),
                "{solver} from {center}: {}",
                result.message
            );
            assert!(!result.success, "{solver} from {center}");
            assert!(result.covariance.is_none(), "{solver} from {center}");
        }
    }
}

/// A background held at a tiny positive bound below a high peak: the model reacts to it, and the
/// bound is the optimum, whatever its size.
#[test]
fn a_tiny_bound_at_the_optimum_stays_a_success() {
    let fixed = |value: f64| ParameterSpec {
        vary: false,
        ..param(value, f64::INFINITY)
    };
    let node = |id: &str, model_type, parameters: Vec<(&str, ParameterSpec)>| ModelNodeSpec {
        shared: Default::default(),
        id: id.into(),
        model_type,
        dataset_index: None,
        parameters: parameters
            .into_iter()
            .map(|(name, p)| (name.to_owned(), p))
            .collect(),
        table: None,
    };
    for (height, bound) in [(1e6, 1e-15), (1e9, 1e-12), (1e9, 0.0)] {
        let peak = vec![
            ("amplitude", fixed(3.0 * height)),
            ("center", fixed(0.4)),
            ("sigma", fixed(0.7)),
        ];
        let background = ParameterSpec {
            min: bound,
            ..param(bound, f64::INFINITY)
        };
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![
                node("g", ModelTypeStr::Gaussian, peak),
                node("b", ModelTypeStr::Constant, vec![("c", background)]),
            ],
            expr_edges: vec![],
        };
        let mut below = data(0.0);
        for y in &mut below.y {
            *y = height * (*y - 0.1);
        }
        for solver in ["lm", "trf", "geodesic", "irls:huber"] {
            let options = FitOptionsSpec {
                solver: solver.into(),
                ..FitOptionsSpec::default()
            };
            let result = fit(&graph, vec![below.clone()], &options).expect("the fit runs");
            assert!(result.success, "{solver}, {bound}: {}", result.message);
        }
    }
}

#[test]
fn a_start_at_the_optimum_stays_a_success() {
    for solver in SOLVERS {
        // Exact data: the start has no residual at all.
        let exact = run(solver, [3.0, 0.4, 0.7], f64::INFINITY, 0.0);
        assert!(exact.success, "{solver}: {}", exact.message);
        // With a misfit: a second fit starts where the first one ended.
        let first = run(solver, [2.5, 0.2, 0.9], f64::INFINITY, 0.02);
        assert!(first.success, "{solver}: {}", first.message);
        let end = ["g.amplitude", "g.center", "g.sigma"].map(|k| first.parameters[k].value);
        let again = run(solver, end, f64::INFINITY, 0.02);
        assert!(again.success, "{solver}: {}", again.message);
        assert_ne!(again.termination, Some(TerminationKind::NotConverged));
    }
}
