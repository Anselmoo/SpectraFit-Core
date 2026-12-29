//! Recorder of the certified figures of every NIST StRD cell, for the floors
//! of `nist_strd_regression.rs`.
//!
//! The floors are taken from the figures of an earlier build, never from the
//! code under test. To record, copy this file, `common/nist_strd.rs` and the
//! fixture into a checkout of that earlier version and run
//! `NIST_STRD_RECORD_OUT=<file> cargo test --release -p spectrafit-solver
//! --test nist_strd_record -- --ignored`. The recorder fits every cell
//! `NIST_STRD_RECORD_RUNS` times (default 5) and writes, for the platform
//! it runs on ([`nist::platform`]), each cell's value and standard-error
//! figures of every run, so the run-to-run spread can be read off.
//! `NIST_STRD_RECORD_SOURCE` names the commit recorded (written to the
//! output as given).

#[path = "common/nist_strd.rs"]
mod nist;

use serde_json::{json, Value};

/// Every cell of the fixture fitted `runs` times: name, start, solver and
/// the value and standard-error figures of each run (`null` for a standard
/// error that cannot be formed, and for both on a fit error, with the error
/// text).
fn record(runs: usize) -> Vec<Value> {
    let doc = nist::fixture();
    let mut cells = Vec::new();
    for case in doc["cases"].as_array().expect("cases") {
        for solver in nist::SOLVERS {
            let mut value = Vec::new();
            let mut stderr = Vec::new();
            let mut error = None;
            for _ in 0..runs {
                match nist::figures(case, solver) {
                    Ok(f) => {
                        value.push(json!(f.value));
                        stderr.push(f.stderr.map_or(Value::Null, |s| json!(s)));
                    }
                    Err(e) => {
                        value.push(Value::Null);
                        stderr.push(Value::Null);
                        error = Some(e);
                    }
                }
            }
            cells.push(json!({
                "name": case["name"], "start": case["start"], "solver": solver,
                "value": value, "stderr": stderr, "error": error,
            }));
        }
    }
    cells
}

#[test]
#[ignore = "records develop's figures; run on develop's build with NIST_STRD_RECORD_OUT"]
fn record_figures() {
    let out = std::env::var("NIST_STRD_RECORD_OUT").expect("NIST_STRD_RECORD_OUT");
    let runs: usize = std::env::var("NIST_STRD_RECORD_RUNS")
        .ok()
        .map_or(5, |v| v.parse().expect("NIST_STRD_RECORD_RUNS"));
    let source = std::env::var("NIST_STRD_RECORD_SOURCE").unwrap_or_default();
    let doc = json!({
        "platform": nist::platform(),
        "source": source,
        "runs": runs,
        "cells": record(runs),
    });
    std::fs::write(&out, serde_json::to_string_pretty(&doc).expect("json")).expect("write");
}
