//! The NIST StRD nonlinear regression problems keep their certified figures.
//!
//! `fixtures/nist_strd_regression.json` holds the 22 NIST StRD datasets the
//! Python oracle validates (observations, both NIST starting values, the
//! certified parameters and their certified standard errors, from
//! `python/oracles/nist_strd/`), the fit graph the oracle builds for each,
//! and the map from the graph's parameters to NIST's `b1 … bk`. Every case
//! is fitted from START1 and START2 under `lm`, `trf`, `auto`, `geodesic`
//! and `lm-legacy` with `max_iterations = 10000` and default tolerances, as
//! the oracle does.
//!
//! Each cell has two measures ([`nist::figures`]): the certified significant
//! figures of the value (the minimum over `b1 … bk` of
//! `−log10(|fitted − certified| / |certified|)`, capped at 15) and the same
//! figures for the standard errors, projected onto `b1 … bk` by the delta
//! method.
//!
//! **Floors.** Per platform, the fixture holds the figures an earlier build
//! reached (`develop`, recorded by `tests/nist_strd_record.rs`, never on the
//! code under test) and their
//! spread over the recorded runs. The allowance of a cell is its spread,
//! clamped to `[0.1, 0.5]` ([`allowance`]). The floor is develop's figures
//! minus the allowance, but never below the release gate where develop meets
//! it: 6 figures for the value, 4 for the standard error ([`floor`]). A cell
//! where develop is below the gate keeps develop minus the allowance; a cell
//! without a standard error on develop pins no standard-error floor.
//!
//! **Platforms.** The floors come from the column of the platform the test
//! runs on (`<os>-<arch>`, [`nist::platform`]). A platform without a column
//! fails in CI (`CI` set); locally it falls back, loudly, to the lowest
//! recorded figures of the cell minus 3.
//!
//! **Gate band.** The cells whose develop value figures lie within the
//! allowance above the gate ([`GATE_BAND`]) have the gate itself as floor; a
//! failure there reads "gate-band cell crossed the gate".
//!
//! MGH17 START1 is the case that needs the gate: without it, a step that
//! the projection onto `lam1 ≥ 0` makes unacceptable is cut short of the
//! bound instead and accepted, and it sends `lam2` to 5·10⁴, where its
//! column is exactly 0 for the rest of the fit (−6.37 value figures against
//! develop's 7.10).
#[path = "common/nist_strd.rs"]
mod nist;

use serde_json::Value;

/// The release gate for the value figures.
const VALUE_GATE: f64 = 6.0;

/// The release gate for the standard-error figures.
const STDERR_GATE: f64 = 4.0;

/// The smallest and the largest allowance below develop's figures.
const ALLOWANCE_RANGE: (f64, f64) = (0.1, 0.5);

/// The figures below develop's of the local fallback for a platform
/// without a recorded column.
const FALLBACK_MARGIN: f64 = 3.0;

/// The platforms with a recorded column of develop's figures.
const RECORDED_PLATFORMS: [&str; 2] = ["linux-x86_64", "macos-arm64"];

/// The cells whose develop value figures lie within the allowance above
/// [`VALUE_GATE`], with the spread of develop's value figures over the
/// recorded runs on each platform.
const GATE_BAND: [GateBandCell; 2] = [
    GateBandCell {
        name: "MGH09",
        start: "START1",
        solver: "geodesic",
        spread: &[("linux-x86_64", 0.0), ("macos-arm64", 0.0)],
    },
    GateBandCell {
        name: "MGH09",
        start: "START2",
        solver: "lm-legacy",
        spread: &[("linux-x86_64", 0.0), ("macos-arm64", 0.0)],
    },
];

/// A cell in the gate band ([`GATE_BAND`]).
struct GateBandCell {
    name: &'static str,
    start: &'static str,
    solver: &'static str,
    /// `(platform, spread)`: the spread of develop's value figures over the
    /// recorded runs on that platform.
    spread: &'static [(&'static str, f64)],
}

/// The gate-band entry of a cell, if it is one.
fn gate_band(name: &str, start: &str, solver: &str) -> Option<&'static GateBandCell> {
    GATE_BAND
        .iter()
        .find(|c| c.name == name && c.start == start && c.solver == solver)
}

/// The allowance of a cell whose develop figures spread by `spread` over the
/// recorded runs: `spread`, clamped to [`ALLOWANCE_RANGE`].
fn allowance(spread: f64) -> f64 {
    spread.clamp(ALLOWANCE_RANGE.0, ALLOWANCE_RANGE.1)
}

/// The floor of a cell where develop reached `develop` figures with
/// allowance `allowance`, for the release gate `gate`:
/// `max(develop − allowance, gate)` where develop meets the gate,
/// `develop − allowance` where it does not.
fn floor(develop: f64, allowance: f64, gate: f64) -> f64 {
    if develop >= gate {
        (develop - allowance).max(gate)
    } else {
        develop - allowance
    }
}

/// The value and standard-error floors of a cell on `platform`
/// (`stderr` `None`: no floor), from its recorded column, or from the local
/// fallback (the lowest recorded figures minus [`FALLBACK_MARGIN`]).
///
/// # Panics
/// On a platform without a column when `CI` is set.
fn floors(develop: &Value, solver: &str, platform: &str) -> (f64, Option<f64>) {
    if let Some(cell) = develop.get(platform).and_then(|p| p.get(solver)) {
        let num = |k: &str| cell[k].as_f64();
        let value = floor(
            num("value").expect("value"),
            allowance(num("value_spread").expect("value_spread")),
            VALUE_GATE,
        );
        let stderr = num("stderr").map(|s| {
            floor(
                s,
                allowance(num("stderr_spread").expect("stderr_spread")),
                STDERR_GATE,
            )
        });
        return (value, stderr);
    }
    assert!(
        std::env::var_os("CI").is_none(),
        "no recorded NIST floors for platform {platform}; recorded: {RECORDED_PLATFORMS:?}"
    );
    let lowest = |k: &str| {
        RECORDED_PLATFORMS
            .iter()
            .filter_map(|p| develop.get(*p)?.get(solver)?[k].as_f64())
            .reduce(f64::min)
    };
    (
        lowest("value").expect("a recorded column") - FALLBACK_MARGIN,
        lowest("stderr").map(|s| s - FALLBACK_MARGIN),
    )
}

/// Whether the fit of a cell ends at a stationary point; without one it reports no
/// standard error.
fn ends_at_a_minimum(case: &serde_json::Value, solver: &str) -> bool {
    let result = nist::fit_case(case, solver).expect("fitted before");
    result.stationarity.is_none_or(|s| s.stationary)
}

/// Every cell that falls short of a floor on this platform, one line each.
/// A gate-band cell says so, with develop's spread per platform.
fn shortfalls() -> Vec<String> {
    let doc = nist::fixture();
    let platform = nist::platform();
    if !RECORDED_PLATFORMS.contains(&platform.as_str()) {
        eprintln!(
            "WARNING no recorded NIST floors for {platform}: falling back to the lowest \
             recorded figures minus {FALLBACK_MARGIN}"
        );
    }
    let mut out = Vec::new();
    for case in doc["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("name");
        let start = case["start"].as_str().expect("start");
        for solver in nist::SOLVERS {
            let cell = format!("{name} {start} {solver}");
            let (value_floor, stderr_floor) = floors(&case["develop"], solver, &platform);
            let figures = match nist::figures(case, solver) {
                Ok(f) => f,
                Err(e) => {
                    out.push(format!("{cell}: {e}"));
                    continue;
                }
            };
            if figures.value < value_floor {
                out.push(match gate_band(name, start, solver) {
                    Some(band) => format!(
                        "gate-band cell crossed the gate: {cell}: value {:.3} < {value_floor:.2} \
                         (develop's spread per platform {:?}, this platform {platform})",
                        figures.value, band.spread
                    ),
                    None => format!("{cell}: value {:.2} < {value_floor:.2}", figures.value),
                });
            }
            if let Some(f) = stderr_floor {
                match figures.stderr {
                    Some(s) if s >= f => {}
                    Some(s) => out.push(format!("{cell}: standard error {s:.2} < {f:.2}")),
                    // Without one correct digit on develop, and away from a minimum.
                    None if f < 0.0 && !ends_at_a_minimum(case, solver) => {}
                    None => out.push(format!("{cell}: no standard error (floor {f:.2})")),
                }
            }
        }
    }
    out
}

/// The fixture records develop's figures for every case, solver and
/// recorded platform, every spread within the largest allowance, and the
/// gate band is exactly the cells within their allowance above the gate on
/// some platform, with the spreads the fixture records.
#[test]
fn fixture_records_every_cell_on_every_platform() {
    let doc = nist::fixture();
    let cases = doc["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 44);
    let recorded = doc["develop_figures"]["platforms"]
        .as_object()
        .expect("platforms");
    let mut band = Vec::new();
    for platform in RECORDED_PLATFORMS {
        assert!(recorded.contains_key(platform), "{platform}");
        for c in cases {
            for solver in nist::SOLVERS {
                let cell = &c["develop"][platform][solver];
                let spread = cell["value_spread"].as_f64().expect("value_spread");
                assert!(spread <= ALLOWANCE_RANGE.1, "{platform} {c:?} {solver}");
                if let Some(s) = cell["stderr_spread"].as_f64() {
                    assert!(s <= ALLOWANCE_RANGE.1, "{platform} {solver}");
                }
                let value = cell["value"].as_f64().expect("value");
                if value >= VALUE_GATE && value < VALUE_GATE + allowance(spread) {
                    band.push((
                        c["name"].clone(),
                        c["start"].clone(),
                        solver,
                        platform,
                        spread,
                    ));
                }
            }
        }
    }
    for (name, start, solver, platform, spread) in &band {
        let entry = gate_band(
            name.as_str().expect("name"),
            start.as_str().expect("start"),
            solver,
        )
        .unwrap_or_else(|| panic!("{name} {start} {solver} is in the gate band on {platform}"));
        let recorded_spread = entry
            .spread
            .iter()
            .find(|(p, _)| p == platform)
            .map(|(_, s)| *s);
        assert_eq!(
            recorded_spread,
            Some(*spread),
            "{name} {start} {solver} {platform}"
        );
    }
    for entry in &GATE_BAND {
        assert!(
            band.iter()
                .any(|(n, s, v, _, _)| n == entry.name && s == entry.start && *v == entry.solver),
            "{} {} {} is not in the gate band",
            entry.name,
            entry.start,
            entry.solver
        );
    }
}

/// Every cell keeps its value and standard-error floors on this platform
/// (all 44 cases and 5 solvers).
#[test]
fn nist_cells_keep_their_certified_figures() {
    let short = shortfalls();
    assert!(short.is_empty(), "below the floor: {short:#?}");
}

/// The inverse of the symmetric positive definite matrix `m`, by
/// Gauss–Jordan elimination with partial pivoting.
fn inverse(mut m: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let n = m.len();
    let mut inv: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| f64::from(u8::from(i == j))).collect())
        .collect();
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&a, &b| m[a][col].abs().total_cmp(&m[b][col].abs()))
            .expect("pivot");
        m.swap(col, pivot);
        inv.swap(col, pivot);
        let d = m[col][col];
        for j in 0..n {
            m[col][j] /= d;
            inv[col][j] /= d;
        }
        for row in 0..n {
            if row != col {
                let f = m[row][col];
                for j in 0..n {
                    m[row][j] -= f * m[col][j];
                    inv[row][j] -= f * inv[col][j];
                }
            }
        }
    }
    inv
}

/// The analytic Jacobian row `∂f/∂b` of a NIST model at `x` for the
/// parameters `b`.
type NistJacobian = dyn Fn(f64, &[f64]) -> Vec<f64>;

/// The standard errors of NIST's `b1 … bk` computed directly in the NIST
/// parametrization at the fitted point of `r`: `√(s² · [(J_bᵀJ_b)⁻¹]_kk)`
/// with `s² = χ² / (n − p)`, `J_b` the analytic Jacobian `jac(x, b)` of the
/// NIST model in `b`, and `b` the fitted values projected onto NIST's
/// parameters.
fn direct_stderrs(
    case: &Value,
    r: &spectrafit_types::FitResultSpec,
    jac: impl Fn(f64, &[f64]) -> Vec<f64>,
) -> Vec<f64> {
    let value = |k: &str| r.parameters[k].value;
    let keys: Vec<&String> = case["certified"]
        .as_object()
        .expect("certified")
        .keys()
        .collect();
    let b: Vec<f64> = keys
        .iter()
        .map(|k| nist::project(&case["project"][k.as_str()], value))
        .collect();
    let xs: Vec<f64> = case["x"]
        .as_array()
        .expect("x")
        .iter()
        .map(|v| v.as_f64().expect("x"))
        .collect();
    let p = b.len();
    let mut jtj = vec![vec![0.0; p]; p];
    for &x in &xs {
        let row = jac(x, &b);
        for i in 0..p {
            for j in 0..p {
                jtj[i][j] += row[i] * row[j];
            }
        }
    }
    let s2 = r.chi2 / (xs.len() - p) as f64;
    let inv = inverse(jtj);
    (0..p).map(|k| (s2 * inv[k][k]).sqrt()).collect()
}

/// The projection of the standard errors onto NIST's parameters is exact:
/// fitted in the kernel's parameters `p`, the standard errors projected by
/// [`nist::project_stderr`] (the delta method, with the covariance term for
/// a product) equal those computed directly in NIST's parameters `b` at the
/// same point to at least 10 significant figures. Since `J_p = J_b · G` for
/// the Jacobian `G` of the map, `G · Cov_p · Gᵀ = Cov_b` holds exactly, with
/// the same `s² = χ² / (n − p)`; the cases are Eckerle4 (`b1 = A · σ`, a
/// product) and DanWood (`b2 = −1 / shape`, a ratio), both from START2
/// under `lm` with analytic Jacobians. Both cells have standard-error
/// figures ([`nist::Figures::stderr`]).
#[test]
fn projected_standard_errors_equal_the_direct_ones() {
    let doc = nist::fixture();
    let case = |name: &str| {
        doc["cases"]
            .as_array()
            .expect("cases")
            .iter()
            .find(|c| c["name"] == name && c["start"] == "START2")
            .expect("case")
            .clone()
    };
    let eckerle4 = |x: f64, b: &[f64]| {
        let (b1, b2, b3) = (b[0], b[1], b[2]);
        let z = (x - b3) / b2;
        let e = (-0.5 * z * z).exp();
        vec![
            e / b2,
            -b1 / (b2 * b2) * e + b1 / b2 * e * z * z / b2,
            b1 / b2 * e * z / b2,
        ]
    };
    let danwood = |x: f64, b: &[f64]| {
        let xb = x.powf(b[1]);
        vec![xb, b[0] * xb * x.ln()]
    };
    let checks: [(&str, &NistJacobian); 2] = [("Eckerle4", &eckerle4), ("DanWood", &danwood)];
    for (name, jac) in checks {
        let c = case(name);
        let r = nist::fit_case(&c, "lm").expect("fit");
        let figures = nist::figures(&c, "lm").expect("figures");
        assert!(
            figures.stderr.is_some(),
            "{name}: no standard-error figures"
        );
        let direct = direct_stderrs(&c, &r, jac);
        let keys: Vec<&String> = c["certified"]
            .as_object()
            .expect("certified")
            .keys()
            .collect();
        for (k, want) in keys.iter().zip(&direct) {
            let got = nist::project_stderr(&c["project"][k.as_str()], &r).expect("stderr");
            let figures = nist::sig_figs(got, *want);
            assert!(
                figures >= 10.0,
                "{name} {k}: projected {got:e}, direct {want:e} ({figures:.1} figures)"
            );
        }
    }
}
