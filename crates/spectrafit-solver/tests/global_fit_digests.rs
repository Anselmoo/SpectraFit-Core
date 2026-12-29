//! Five fits of several datasets at once, recorded before the solvers for large fits were added:
//! the default way to form a step must give the same bits after it.
//!
//! The digest is FNV-1a over the JSON of the whole result, so it covers every number, count and
//! message. It holds on the processor of the recording only, since faer selects its kernels by
//! processor. Elsewhere the end point is compared to rounding.
//!
//! Recording: `cargo test -p spectrafit-solver --test global_fit_digests -- --ignored record`.

#[path = "../../spectrafit-levenberg-marquardt/tests/common/recorded.rs"]
mod recorded;

use std::collections::BTreeMap;
use std::path::PathBuf;

use recorded::{comparison, host_fingerprint, Compared};
use serde::{Deserialize, Serialize};
use spectrafit_solver::fit;
use spectrafit_types::{
    ExprEdge, FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, ModelNodeSpec,
    ModelTypeStr, NoiseScaleMode, ParameterSpec,
};

#[derive(Serialize, Deserialize)]
struct Recording {
    host: String,
    fits: BTreeMap<String, Recorded>,
}

#[derive(Serialize, Deserialize)]
struct Recorded {
    fnv1a: String,
    chi2: f64,
    parameters: BTreeMap<String, f64>,
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

fn recorded(result: &FitResultSpec) -> Recorded {
    // Through a `Value`, whose keys are sorted: the curves of the nodes are in a hash map.
    let json = serde_json::to_value(result).expect("a result is JSON");
    let parameters = result.parameters.iter();
    Recorded {
        fnv1a: format!("{:016x}", fnv1a(json.to_string().as_bytes())),
        chi2: result.chi2,
        parameters: parameters.map(|(k, p)| (k.clone(), p.value)).collect(),
    }
}

fn free(value: f64) -> ParameterSpec {
    ParameterSpec {
        value,
        min: f64::NEG_INFINITY,
        max: f64::INFINITY,
        vary: true,
        expr: None,
        scale: None,
    }
}

fn node(
    id: &str,
    model_type: ModelTypeStr,
    dataset_index: Option<usize>,
    parameters: &[(&str, ParameterSpec)],
) -> ModelNodeSpec {
    let own = parameters.iter().map(|(k, p)| ((*k).to_owned(), p.clone()));
    ModelNodeSpec {
        shared: Default::default(),
        id: id.to_owned(),
        model_type,
        dataset_index,
        parameters: own.collect(),
        table: None,
    }
}

/// One peak of all datasets, and a peak and a constant in each.
fn graph(datasets: usize, bounded: bool) -> FitGraphSpec {
    let height = |value| ParameterSpec {
        min: if bounded { 0.0 } else { f64::NEG_INFINITY },
        max: if bounded { 20.0 } else { f64::INFINITY },
        ..free(value)
    };
    let common = [
        ("amplitude", height(2.5)),
        ("center", free(-1.3)),
        ("sigma", free(0.7)),
    ];
    let mut nodes = vec![node("common", ModelTypeStr::Gaussian, None, &common)];
    for d in 0..datasets {
        let own = [
            ("amplitude", height(1.0)),
            ("center", free(1.2)),
            ("sigma", free(0.6)),
        ];
        let peak = node(&format!("own{d}"), ModelTypeStr::Gaussian, Some(d), &own);
        let base = [("c", free(0.0))];
        let base = node(&format!("base{d}"), ModelTypeStr::Constant, Some(d), &base);
        nodes.extend([peak, base]);
    }
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes,
        expr_edges: Vec::new(),
    }
}

fn data(datasets: usize, sigma: Option<f64>) -> Vec<MeasurementSpec> {
    let peak = |x: f64, a: f64, c: f64, s: f64| a * (-0.5 * ((x - c) / s).powi(2)).exp();
    let one = |d: usize| {
        let points = 120 + 30 * d;
        let x: Vec<f64> = (0..points)
            .map(|i| -5.0 + 10.0 * i as f64 / (points - 1) as f64)
            .collect();
        let own = 1.5 + 0.4 * d as f64;
        let ripple = |i: usize| 0.02 * ((i * i) as f64 * 0.7 + d as f64).sin();
        let curve = |(i, &x): (usize, &f64)| {
            peak(x, 3.0, -1.5, 0.8) + peak(x, own, 1.4, 0.5) + 0.1 * d as f64 + ripple(i)
        };
        MeasurementSpec {
            schema_version: None,
            y: x.iter().enumerate().map(curve).collect(),
            sigma: sigma.map(|s| vec![s * (1.0 + d as f64); points]),
            x: vec![x],
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        }
    };
    (0..datasets).map(one).collect()
}

fn fits() -> BTreeMap<String, Recorded> {
    let options = |solver: &str| FitOptionsSpec {
        solver: solver.into(),
        ..Default::default()
    };
    let mut tied = graph(3, false);
    tied.expr_edges = (1..3)
        .map(|d| ExprEdge {
            target_node: format!("own{d}"),
            target_param: "sigma".into(),
            expression: "own0.sigma".into(),
        })
        .collect();
    let scales = FitOptionsSpec {
        noise_scale: NoiseScaleMode::PerDataset,
        ..options("lm")
    };
    let cases = [
        ("plain", graph(3, false), data(3, None), options("lm")),
        (
            "with_sigma",
            graph(3, false),
            data(3, Some(0.02)),
            options("auto"),
        ),
        ("bounded", graph(4, true), data(4, None), options("trf")),
        ("tied", tied, data(3, Some(0.02)), options("lm")),
        ("scale_per_dataset", graph(2, false), data(2, None), scales),
    ];
    let run = |(name, graph, data, options): (&str, FitGraphSpec, _, FitOptionsSpec)| {
        let result = fit(&graph, data, &options).expect("the fit runs");
        assert!(result.success, "{name}: {}", result.message);
        (name.to_owned(), recorded(&result))
    };
    cases.into_iter().map(run).collect()
}

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/global_fit_digests.json")
}

#[test]
fn five_global_fits_repeat_the_recorded_bits() {
    let text = std::fs::read_to_string(fixture()).expect("the recording");
    let want: Recording = serde_json::from_str(&text).expect("a recording");
    let got = fits();
    assert_eq!(want.fits.len(), 5);
    assert!(want.fits.keys().eq(got.keys()));
    let test = "five_global_fits_repeat_the_recorded_bits";
    let same = comparison(test, Some(&want.host)) == Compared::Bits;
    for (name, want) in &want.fits {
        let got = &got[name];
        if same {
            assert_eq!(want.fnv1a, got.fnv1a, "{name}");
        }
        assert!((want.chi2 - got.chi2).abs() <= 1e-8 * want.chi2, "{name}");
        assert!(want.parameters.keys().eq(got.parameters.keys()));
        for (key, value) in &want.parameters {
            let off = (value - got.parameters[key]).abs();
            assert!(off <= 1e-7 * value.abs().max(0.1), "{name} {key}: {off:e}");
        }
    }
}

#[test]
#[ignore = "records the fixture; run only on purpose"]
fn record() {
    let recording = Recording {
        host: host_fingerprint(),
        fits: fits(),
    };
    let text = serde_json::to_string_pretty(&recording).expect("JSON");
    std::fs::write(fixture(), text + "\n").expect("the fixture is written");
}
