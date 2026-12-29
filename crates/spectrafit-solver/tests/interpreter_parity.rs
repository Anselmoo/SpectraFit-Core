//! The nine scenarios of `parity.rs`, compared bit for bit with a recording:
//! residuals and Jacobian at the start, and the whole fit of each solver.
//!
//! The recording shows that a rebuild of the evaluation moved nothing. It was made on the
//! commit named in the fixture, the last one before kernels were asked for the wanted
//! derivatives only. The bits hold on the recording processor; on another
//! one the fitted values have to agree to 1e-5 of their size.
//!
//! A second recording, of the older commit named in it, holds the residuals and the Jacobian at
//! the start only: most whole fits differ from that commit. It was made with `record` below,
//! built against the sources of that commit and without the fits.
//!
//! Recording: `cargo test -p spectrafit-solver --test interpreter_parity -- --ignored`, with
//! the commit in the environment variable `RECORDED_AT`.

#[path = "../../spectrafit-graph/tests/common/bits.rs"]
mod bits;
#[path = "../../spectrafit-levenberg-marquardt/tests/common/recorded.rs"]
mod recorded;
#[path = "common/parity_scenarios.rs"]
mod scenarios;

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use bits::digest;
use scenarios::{options, Scenario};
use serde::{Deserialize, Serialize};
use spectrafit_graph::{
    jacobian_compiled_indexed_weighted_into, residuals_compiled_indexed_into, CompiledGraph,
};
use spectrafit_solver::fit;

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Fit {
    /// Value and standard error of every parameter.
    parameters: BTreeMap<String, (f64, Option<f64>)>,
    chi2: f64,
    n_iter: u64,
    best_fit: String,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Outcome {
    residuals: String,
    jacobian: String,
    fits: BTreeMap<String, Fit>,
}

#[derive(Serialize, Deserialize)]
struct Recording {
    commit: String,
    host: String,
    scenarios: BTreeMap<String, Outcome>,
}

/// Residuals and Jacobian at the start, without the fits.
#[derive(Debug, PartialEq, Deserialize)]
struct Start {
    residuals: String,
    jacobian: String,
}

#[derive(Deserialize)]
struct StartRecording {
    host: String,
    scenarios: BTreeMap<String, Start>,
}

fn scenarios() -> [Scenario; 9] {
    [
        scenarios::single_gaussian(),
        scenarios::two_gaussians(),
        scenarios::gaussian_plus_constant(),
        scenarios::sigma_weighted(),
        scenarios::bounded_gaussian(),
        scenarios::tied_pair(),
        scenarios::inside_bounds(),
        scenarios::many_peaks(),
        scenarios::single_gaussian_other_steps(),
    ]
}

/// The digests of the residuals and of the Jacobian of the nodes at the start values.
fn start(s: &Scenario) -> Start {
    let cg = CompiledGraph::compile(&s.graph).expect("compiles");
    let parameters = s.graph.nodes.iter().flat_map(|n| {
        let id = &n.id;
        n.parameters
            .iter()
            .map(move |(name, p)| (format!("{id}.{name}"), p.value))
    });
    let flat: HashMap<String, f64> = parameters.collect();
    let values: Vec<Vec<f64>> = (0..cg.nodes.len())
        .map(|i| cg.node_params(i, &flat).expect("values"))
        .collect();
    let (x, y) = (&s.data.x[0], &s.data.y);
    let sigma = s.data.sigma.clone().unwrap_or_else(|| vec![1.0; y.len()]);
    let mut residuals = vec![0.0; y.len()];
    residuals_compiled_indexed_into(&cg, &values, x, y, &sigma, &mut residuals).expect("r");
    let mut jacobian = Vec::new();
    jacobian_compiled_indexed_weighted_into(&cg, &values, x, &sigma, &mut jacobian).expect("J");
    Start {
        residuals: digest(residuals),
        jacobian: digest(jacobian),
    }
}

fn outcome(s: &Scenario) -> Outcome {
    let Start {
        residuals,
        jacobian,
    } = start(s);
    let fits = s.solvers.iter().map(|solver| {
        let r = fit(&s.graph, vec![s.data.clone()], &options(solver)).expect("a fit");
        let parameters = r.parameters.iter();
        let found = Fit {
            parameters: parameters
                .map(|(k, p)| (k.clone(), (p.value, p.stderr)))
                .collect(),
            chi2: r.chi2,
            n_iter: r.n_iter,
            best_fit: digest(r.best_fit),
        };
        ((*solver).to_string(), found)
    });
    Outcome {
        residuals,
        jacobian,
        fits: fits.collect(),
    }
}

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn fixture() -> PathBuf {
    fixtures().join("interpreter_parity.json")
}

#[test]
fn the_parity_scenarios_repeat_the_recorded_bits() {
    let text = std::fs::read_to_string(fixture()).expect("a recording");
    let want: Recording = serde_json::from_str(&text).expect("a recording");
    let test = "the_parity_scenarios_repeat_the_recorded_bits";
    let same = recorded::comparison(test, Some(&want.host)) == recorded::Compared::Bits;
    assert_eq!(want.scenarios.len(), 9);
    for s in scenarios() {
        let (want, got) = (&want.scenarios[s.name], outcome(&s));
        if same {
            assert_eq!(*want, got, "{}", s.name);
        }
        // The data of the tied pair are 0, so only its curve is determined.
        if s.name == "tied_pair" {
            continue;
        }
        for (solver, fit) in &want.fits {
            for (key, (w, _)) in &fit.parameters {
                let g = got.fits[solver].parameters[key].0;
                let close = (w.abs() - g.abs()).abs() <= 1e-5 * w.abs().max(1.0);
                assert!(close, "{} {solver} {key}: {w} vs {g}", s.name);
            }
        }
    }
}

/// The start of every scenario has the bits of the older recording. Off the recording
/// processor the two recordings are still compared with each other.
#[test]
fn the_start_repeats_the_older_recording() {
    let read = |path: PathBuf| std::fs::read_to_string(path).expect("a recording");
    let older = read(fixtures().join("interpreter_parity_start.json"));
    let older: StartRecording = serde_json::from_str(&older).expect("a recording");
    let later: Recording = serde_json::from_str(&read(fixture())).expect("a recording");
    let test = "the_start_repeats_the_older_recording";
    let same = recorded::comparison(test, Some(&older.host)) == recorded::Compared::Bits;
    assert_eq!(older.scenarios.len(), 9);
    assert_eq!(older.host, later.host);
    for s in scenarios() {
        let (want, later) = (&older.scenarios[s.name], &later.scenarios[s.name]);
        assert_eq!(want.residuals, later.residuals, "{}", s.name);
        assert_eq!(want.jacobian, later.jacobian, "{}", s.name);
        if same {
            assert_eq!(*want, start(&s), "{}", s.name);
        }
    }
}

#[test]
#[ignore = "writes the recording"]
fn record() {
    let recording = Recording {
        commit: std::env::var("RECORDED_AT").expect("RECORDED_AT"),
        host: recorded::host_fingerprint(),
        scenarios: scenarios()
            .iter()
            .map(|s| (s.name.to_string(), outcome(s)))
            .collect(),
    };
    let text = serde_json::to_string_pretty(&recording).expect("json");
    std::fs::write(fixture(), text + "\n").expect("written");
}
