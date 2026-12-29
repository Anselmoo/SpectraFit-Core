//! Data-point mask: a masked fit equals the fit of the deleted data.
//!
//! For every solver string, single and multi-dataset, with and without sigma,
//! every scalar of the result (parameters with their standard errors, the
//! covariance, chi2, dof, aic, bic, r², success, message, n_iter, termination,
//! stationarity, derived quantities, ...) and every per-dataset chi2 equal the
//! fit of the data with the masked points deleted, compared as serialised text
//! (bit for bit). The per-point arrays at the used points equal the deleted
//! fit's arrays; at the masked points they hold model values. The values at
//! masked points (placeholders) never change the result except the residual
//! there.

use std::collections::HashMap;

use serde_json::Value;
use spectrafit_solver::fit;
use spectrafit_types::{
    CoreError, ExprEdge, FitGraphSpec, FitOptionsSpec, FitResultSpec, InputError, MeasurementSpec,
    ModelNodeSpec, ModelTypeStr, ParameterSpec, ResultWarningKind,
};

const SOLVERS: [&str; 11] = [
    "lm",
    "lm-legacy",
    "trf",
    "geodesic",
    "dogleg",
    "newton-cg",
    "irls:huber",
    "irls:bisquare",
    "global",
    "varpro",
    "auto",
];

/// Per-point result arrays, compared separately at the used points.
const PER_POINT: [&str; 8] = [
    "best_fit",
    "residuals",
    "init_fit",
    "components",
    "dataset_slices",
    "n_points",
    "n_points_used",
    "mask",
];

const N: usize = 90;

fn param(value: f64) -> ParameterSpec {
    ParameterSpec {
        value,
        min: f64::NEG_INFINITY,
        max: f64::INFINITY,
        vary: true,
        expr: None,
        scale: None,
    }
}

fn gaussian_node(id: &str, a: f64, c: f64, s: f64, dataset_index: Option<usize>) -> ModelNodeSpec {
    let mut p = HashMap::new();
    p.insert("amplitude".to_string(), param(a));
    p.insert("center".to_string(), param(c));
    p.insert("sigma".to_string(), param(s));
    ModelNodeSpec {
        shared: Default::default(),
        id: id.to_string(),
        model_type: ModelTypeStr::Gaussian,
        dataset_index,
        parameters: p.into_iter().collect(),
        table: None,
    }
}

fn graph() -> FitGraphSpec {
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes: vec![gaussian_node("g", 2.5, 0.2, 0.9, None)],
        expr_edges: vec![],
    }
}

/// Two datasets, a shared peak plus a peak local to dataset 1.
fn local_graph() -> FitGraphSpec {
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes: vec![
            gaussian_node("g", 2.5, 0.2, 0.9, None),
            gaussian_node("h", 1.0, -2.0, 0.5, Some(1)),
        ],
        expr_edges: vec![],
    }
}

fn dataset(seed: usize, with_sigma: bool, local_peak: bool) -> MeasurementSpec {
    let x: Vec<f64> = (0..N)
        .map(|i| -4.0 + 8.0 * i as f64 / (N - 1) as f64)
        .collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| {
            let noise = 0.02 * (((i * 37 + seed * 11) % 23) as f64 / 23.0 - 0.5);
            let local = if local_peak {
                1.3 * (-(xi + 2.2).powi(2) / (2.0 * 0.4 * 0.4)).exp()
            } else {
                0.0
            };
            3.0 * (-(xi - 0.4).powi(2) / (2.0 * 0.7 * 0.7)).exp() + local + noise
        })
        .collect();
    let sigma = with_sigma.then(|| (0..N).map(|i| 0.02 + 0.01 * (i % 5) as f64).collect());
    MeasurementSpec {
        schema_version: None,
        x: vec![x],
        y,
        sigma,
        label: Some(format!("d{seed}")),
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

fn options(solver: &str) -> FitOptionsSpec {
    FitOptionsSpec {
        solver: solver.to_string(),
        max_iterations: if solver == "global" { 25 } else { 200 },
        seed: (solver == "global").then_some(42),
        ..FitOptionsSpec::default()
    }
}

/// Drop the masked points (and the mask) from `ds`.
fn delete(ds: &MeasurementSpec, mask: &[bool]) -> MeasurementSpec {
    let keep = |v: &[f64]| -> Vec<f64> {
        v.iter()
            .zip(mask)
            .filter(|(_, &m)| !m)
            .map(|(&x, _)| x)
            .collect()
    };
    MeasurementSpec {
        x: ds.x.iter().map(|d| keep(d)).collect(),
        y: keep(&ds.y),
        sigma: ds.sigma.as_deref().map(keep),
        mask: None,
        ..ds.clone()
    }
}

fn with_mask(ds: &MeasurementSpec, mask: &[bool]) -> MeasurementSpec {
    MeasurementSpec {
        mask: Some(mask.to_vec()),
        ..ds.clone()
    }
}

fn scalars(r: &FitResultSpec) -> String {
    let mut v = serde_json::to_value(r).expect("serialise");
    let obj = v.as_object_mut().expect("object");
    for key in PER_POINT {
        obj.remove(key);
    }
    serde_json::to_string(&v).expect("json")
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn at_used(v: &[f64], mask: &[bool]) -> Vec<u64> {
    v.iter()
        .zip(mask)
        .filter(|(_, &m)| !m)
        .map(|(x, _)| x.to_bits())
        .collect()
}

/// Fit `datasets` once with `masks` applied and once with the masked points
/// deleted, and check the masked fit against the deleted one.
fn check(
    label: &str,
    g: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    masks: &[Vec<bool>],
    solver: &str,
) -> FitResultSpec {
    let masked_in: Vec<MeasurementSpec> = datasets
        .iter()
        .zip(masks)
        .map(|(d, m)| with_mask(d, m))
        .collect();
    let deleted_in: Vec<MeasurementSpec> = datasets
        .iter()
        .zip(masks)
        .map(|(d, m)| delete(d, m))
        .collect();
    let masked = fit(g, masked_in, &options(solver))
        .unwrap_or_else(|e| panic!("{label} {solver}: masked fit failed: {e}"));
    let deleted = fit(g, deleted_in, &options(solver))
        .unwrap_or_else(|e| panic!("{label} {solver}: deleted fit failed: {e}"));

    assert_eq!(
        scalars(&masked),
        scalars(&deleted),
        "{label} {solver}: scalars differ"
    );
    let flat_mask: Vec<bool> = masks.iter().flatten().copied().collect();
    let total = flat_mask.len();
    let used = flat_mask.iter().filter(|&&m| !m).count();
    if used == total {
        // A mask that leaves out no point changes nothing, counts included.
        assert_eq!(
            serde_json::to_string(&masked).expect("json"),
            serde_json::to_string(&deleted).expect("json"),
            "{label} {solver}: all-false mask"
        );
        assert_eq!(masked.mask, None, "{label} {solver}: no echo");
        return masked;
    }
    // The result echoes the request mask, flat over the datasets in order.
    assert_eq!(masked.mask.as_ref(), Some(&flat_mask), "{label} {solver}");
    assert_eq!(deleted.mask, None);
    assert_eq!(masked.n_points, Some(total), "{label} {solver}");
    assert_eq!(masked.n_points_used, Some(used), "{label} {solver}");
    assert_eq!(deleted.n_points, Some(used), "{label} {solver}");
    assert_eq!(deleted.n_points_used, Some(used), "{label} {solver}");
    let n_free = masked.covariance_param_order.len();
    if used > n_free {
        assert_eq!(
            masked.dof,
            used as i64 - n_free as i64,
            "{label} {solver}: dof over the used points"
        );
        // No clamp; the only warnings a fit here may carry are those of a
        // collapsed or a poorly determined component, and the deleted fit carries the same.
        let of_a_component = |kind| {
            matches!(
                kind,
                ResultWarningKind::ParameterUnidentified
                    | ResultWarningKind::ParameterPoorlyDetermined
            )
        };
        assert!(
            masked.warnings.iter().all(|w| of_a_component(w.kind)),
            "{label} {solver}: no clamp {:?}",
            masked.warnings
        );
        assert_eq!(masked.warnings, deleted.warnings, "{label} {solver}");
    } else {
        assert_eq!(masked.dof, 1, "{label} {solver}: dof clamped");
        assert_eq!(
            masked.warnings.first().map(|w| w.kind),
            Some(ResultWarningKind::DofClamped),
            "{label} {solver}: clamp warning"
        );
    }
    for (name, m, d) in [
        ("best_fit", &masked.best_fit, &deleted.best_fit),
        ("residuals", &masked.residuals, &deleted.residuals),
        ("init_fit", &masked.init_fit, &deleted.init_fit),
    ] {
        assert_eq!(m.len(), total, "{label} {solver}: {name} length");
        assert_eq!(at_used(m, &flat_mask), bits(d), "{label} {solver}: {name}");
    }
    assert_eq!(
        masked.components.keys().collect::<Vec<_>>(),
        deleted.components.keys().collect::<Vec<_>>()
    );
    for (node, values) in &masked.components {
        assert_eq!(values.len(), total, "{label} {solver}: component {node}");
        assert_eq!(
            at_used(values, &flat_mask),
            bits(&deleted.components[node]),
            "{label} {solver}: component {node}"
        );
    }
    match (&masked.dataset_slices, &deleted.dataset_slices) {
        (None, None) => {}
        (Some(ms), Some(ds)) => {
            assert_eq!(ms.len(), ds.len());
            for (k, ((s_m, s_d), mask)) in ms.iter().zip(ds).zip(masks).enumerate() {
                assert_eq!(
                    s_m.chi2.to_bits(),
                    s_d.chi2.to_bits(),
                    "{label} slice {k} chi2"
                );
                assert_eq!(s_m.label, s_d.label);
                assert_eq!(s_m.n_points, mask.len());
                assert_eq!(s_m.n_points_used, Some(s_d.n_points));
                assert_eq!(s_d.n_points_used, Some(s_d.n_points));
                assert_eq!(s_m.mask.as_ref(), Some(mask), "{label} slice {k} mask");
                assert_eq!(s_d.mask, None);
                assert_eq!(at_used(&s_m.best_fit, mask), bits(&s_d.best_fit));
                assert_eq!(at_used(&s_m.residuals, mask), bits(&s_d.residuals));
            }
            // Every slice, masked points included, is its part of the top-level arrays.
            let joined_fit: Vec<f64> = ms.iter().flat_map(|sl| sl.best_fit.clone()).collect();
            let joined_res: Vec<f64> = ms.iter().flat_map(|sl| sl.residuals.clone()).collect();
            assert_eq!(
                bits(&joined_fit),
                bits(&masked.best_fit),
                "{label} {solver}: slices"
            );
            assert_eq!(
                bits(&joined_res),
                bits(&masked.residuals),
                "{label} {solver}: slices"
            );
        }
        other => panic!("{label} {solver}: slices present on one side only: {other:?}"),
    }
    // At a masked point the residual is y - best_fit.
    let y_all: Vec<f64> = datasets.iter().flat_map(|d| d.y.clone()).collect();
    for (i, &m) in flat_mask.iter().enumerate() {
        if m {
            assert_eq!(
                masked.residuals[i].to_bits(),
                (y_all[i] - masked.best_fit[i]).to_bits(),
                "{label} {solver}: residual at masked point {i}"
            );
        }
    }
    masked
}

/// 64 masks over `N` points: single points, heads and tails, alternating and
/// strided patterns, pseudo-random halves, and "all but n_free + 1".
fn hand_built_masks() -> Vec<Vec<bool>> {
    let mut out: Vec<Vec<bool>> = Vec::new();
    let from = |f: &dyn Fn(usize) -> bool| (0..N).map(f).collect::<Vec<bool>>();
    for &i in &[0, 1, N / 2, N - 2, N - 1] {
        out.push(from(&|j| j == i));
    }
    for &k in &[1, 2, 5, 10, 30, 45] {
        out.push(from(&|j| j < k));
        out.push(from(&|j| j >= N - k));
    }
    for stride in 2..=9 {
        out.push(from(&|j| j % stride == 0));
        out.push(from(&|j| j % stride != 0 && j % 2 == 1));
    }
    out.push(from(&|j| (j / 3) % 2 == 0));
    out.push(from(&|j| (j / 10) % 2 == 1));
    out.push(from(&|j| (30..60).contains(&j)));
    let mut state = 0x2545_f491_4f6c_dd1du64;
    while out.len() < 61 {
        let mask = (0..N)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                (state >> 33).is_multiple_of(2)
            })
            .collect();
        out.push(mask);
    }
    // All but n_free + 1 = 4 points, spread over the peak.
    out.push(from(&|j| ![30, 40, 50, 60].contains(&j)));
    out.push(from(&|j| ![38, 42, 46, 50].contains(&j)));
    out.push(vec![false; N]);
    assert_eq!(out.len(), 64);
    out
}

/// A few masks for the solver sweep.
fn sweep_masks() -> Vec<Vec<bool>> {
    let from = |f: &dyn Fn(usize) -> bool| (0..N).map(f).collect::<Vec<bool>>();
    vec![
        from(&|j| j == 0),
        from(&|j| j == N - 1),
        from(&|j| j % 2 == 1),
        from(&|j| j < N / 2),
        from(&|j| (j * 7) % 5 == 0),
        vec![false; N],
    ]
}

#[test]
fn masking_equals_deleting_64_masks_lm() {
    let d = dataset(1, false, false);
    for (k, mask) in hand_built_masks().iter().enumerate() {
        check(
            &format!("mask {k}"),
            &graph(),
            std::slice::from_ref(&d),
            std::slice::from_ref(mask),
            "lm",
        );
        check(
            &format!("mask {k} sigma"),
            &graph(),
            &[dataset(1, true, false)],
            std::slice::from_ref(mask),
            "lm",
        );
    }
}

#[test]
fn masking_equals_deleting_over_all_solvers() {
    for solver in SOLVERS {
        for with_sigma in [false, true] {
            for (k, mask) in sweep_masks().iter().enumerate() {
                let single = [dataset(2, with_sigma, false)];
                check(
                    &format!("single sigma={with_sigma} mask {k}"),
                    &graph(),
                    &single,
                    std::slice::from_ref(mask),
                    solver,
                );
                let multi = [dataset(3, with_sigma, false), dataset(4, with_sigma, false)];
                let other: Vec<bool> = mask.iter().rev().copied().collect();
                check(
                    &format!("multi sigma={with_sigma} mask {k}"),
                    &graph(),
                    &multi,
                    &[mask.clone(), other],
                    solver,
                );
            }
        }
    }
}

/// Dataset-scoped (local) nodes: the masked points of each dataset are
/// evaluated with that dataset's nodes only.
#[test]
fn masking_equals_deleting_with_local_nodes() {
    for solver in ["lm", "trf", "lm-legacy", "global", "irls:huber"] {
        for (k, mask) in sweep_masks().iter().enumerate() {
            let data = [dataset(5, true, false), dataset(6, true, true)];
            let second: Vec<bool> = (0..N).map(|j| j % 3 == 0).collect();
            let r = check(
                &format!("local mask {k}"),
                &local_graph(),
                &data,
                &[mask.clone(), second],
                solver,
            );
            // The local peak is absent from dataset 0, masked points included.
            let local = &r.components["h"];
            assert!(
                local[..N].iter().all(|&v| v == 0.0),
                "local mask {k} {solver}"
            );
            if r.parameters["h.amplitude"].value != 0.0 {
                assert!(
                    local[N..].iter().any(|&v| v != 0.0),
                    "local mask {k} {solver}"
                );
            }
            // A local peak that collapses to amplitude 0 (the global search
            // can end there) leaves its centre and width undetermined: they
            // are named, and only they lose their standard errors.
            let unidentified: Vec<&str> = r
                .warnings
                .iter()
                .filter(|w| w.kind == ResultWarningKind::ParameterUnidentified)
                .map(|w| w.message.as_str())
                .collect();
            if r.parameters["h.amplitude"].value == 0.0 {
                assert_eq!(unidentified.len(), 1, "local mask {k} {solver}");
                assert!(
                    unidentified[0].contains(": h.center, h.sigma;"),
                    "local mask {k} {solver}: {}",
                    unidentified[0]
                );
            } else {
                assert!(unidentified.is_empty(), "local mask {k} {solver}");
            }
            let slices = r.dataset_slices.expect("slices");
            assert_eq!(slices[0].best_fit.len(), N);
        }
    }
}

/// Values at masked points are placeholders: changing them changes nothing
/// but the residual at those points.
#[test]
fn masked_values_are_placeholders() {
    let mask: Vec<bool> = (0..N).map(|j| j % 4 == 1 || j > 80).collect();
    for solver in SOLVERS {
        let a = with_mask(&dataset(7, true, false), &mask);
        let mut b = a.clone();
        for (i, &m) in mask.iter().enumerate() {
            if m {
                b.y[i] = 1e6 * (i as f64 + 1.0);
                b.sigma.as_mut().expect("sigma")[i] = if i % 2 == 0 { 0.0 } else { -3.0 };
            }
        }
        let ra = fit(&graph(), vec![a], &options(solver)).expect("fit a");
        let rb = fit(&graph(), vec![b.clone()], &options(solver)).expect("fit b");
        assert_eq!(scalars(&ra), scalars(&rb), "{solver}");
        assert_eq!(bits(&ra.best_fit), bits(&rb.best_fit), "{solver}");
        assert_eq!(bits(&ra.init_fit), bits(&rb.init_fit), "{solver}");
        for (i, &m) in mask.iter().enumerate() {
            if m {
                assert_eq!(rb.residuals[i], b.y[i] - rb.best_fit[i], "{solver} {i}");
            } else {
                assert_eq!(ra.residuals[i].to_bits(), rb.residuals[i].to_bits());
            }
        }
    }
}

/// The free-parameter count of `graph()`: one Gaussian, three free parameters.
const N_FREE: usize = 3;

/// `dof = max(n_points_used − n_free, 1)`, with a `dof_clamped` warning
/// exactly when the clamp applies.
fn assert_dof_from_counts(r: &FitResultSpec, n_free: usize, what: &str) {
    let used = r
        .n_points_used
        .unwrap_or_else(|| panic!("{what}: n_points_used"));
    let raw = used as i64 - n_free as i64;
    assert_eq!(r.dof, raw.max(1), "{what}: dof = n_points_used - n_free");
    assert_eq!(
        r.warnings
            .iter()
            .any(|w| w.kind == ResultWarningKind::DofClamped),
        raw < 1,
        "{what}: dof_clamped warning {:?}",
        r.warnings
    );
}

/// A request without a mask reports both point counts on every solver, on
/// the result and on every dataset slice, and echoes no mask.
#[test]
fn unmasked_requests_carry_point_counts() {
    for solver in SOLVERS {
        let r = fit(&graph(), vec![dataset(8, false, false)], &options(solver)).expect("fit");
        assert_eq!(
            (r.n_points, r.n_points_used),
            (Some(N), Some(N)),
            "{solver}"
        );
        assert_dof_from_counts(&r, N_FREE, solver);
        let v: Value = serde_json::to_value(&r).expect("json");
        assert_eq!(v["n_points"], N, "{solver}: single dataset");
        assert_eq!(v["n_points_used"], N, "{solver}: single dataset");
        assert!(
            v.get("mask").is_none(),
            "{solver}: single dataset: no mask echo"
        );

        let r = fit(
            &graph(),
            vec![dataset(8, false, false), dataset(9, true, false)],
            &options(solver),
        )
        .expect("fit");
        assert_eq!(
            (r.n_points, r.n_points_used),
            (Some(2 * N), Some(2 * N)),
            "{solver}"
        );
        assert_dof_from_counts(&r, N_FREE, solver);
        let v: Value = serde_json::to_value(&r).expect("json");
        assert!(v.get("mask").is_none(), "{solver}");
        for k in 0..2 {
            let slice = &v["dataset_slices"][k];
            assert_eq!(slice["n_points"], N, "{solver} slice {k}");
            assert_eq!(slice["n_points_used"], N, "{solver} slice {k}");
            assert!(slice.get("mask").is_none(), "{solver} slice {k}");
        }
        let back: FitResultSpec = serde_json::from_str(&v.to_string()).expect("parse");
        assert_eq!(
            (back.n_points, back.n_points_used),
            (Some(2 * N), Some(2 * N))
        );
    }
}

/// An unmasked request with no more points than free parameters reports
/// its counts too, and its `dof` is the clamped `n_points_used − n_free`.
#[test]
fn unmasked_counts_hold_when_dof_is_clamped() {
    for solver in ["lm", "lm-legacy", "trf", "varpro", "irls:huber"] {
        for keep in [&[40usize, 45, 50][..], &[38, 42, 46, 50]] {
            let ds = delete(&dataset(15, false, false), &r_mask(keep));
            let r = fit(&graph(), vec![ds], &options(solver)).expect("fit");
            let n = keep.len();
            assert_eq!(
                (r.n_points, r.n_points_used),
                (Some(n), Some(n)),
                "{solver}"
            );
            assert_dof_from_counts(&r, N_FREE, &format!("{solver} keep {n}"));
        }
    }
}

#[test]
fn masked_request_json_round_trip() {
    let mask: Vec<bool> = (0..N).map(|j| j < 5).collect();
    let ds = with_mask(&dataset(10, false, false), &mask);
    let json = serde_json::to_string(&ds).expect("json");
    assert!(
        json.contains("\"mask\":[true"),
        "{}",
        &json[..80.min(json.len())]
    );
    let back: MeasurementSpec = serde_json::from_str(&json).expect("parse");
    assert_eq!(back.mask.as_deref(), Some(mask.as_slice()));
    let plain = serde_json::to_string(&dataset(10, false, false)).expect("json");
    assert!(!plain.contains("mask") && !plain.contains("nonfinite"));
}

#[test]
fn invalid_input_is_a_typed_error_through_fit() {
    let mut d = dataset(11, false, false);
    d.y[3] = f64::NAN;
    let mut mask = vec![false; N];
    mask[3] = true;
    d.mask = Some(mask);
    match fit(&graph(), vec![dataset(12, false, false), d], &options("lm")) {
        Err(CoreError::Input(InputError::NonFiniteInput {
            dataset: 1,
            index: 3,
            field: "y",
        })) => {}
        other => panic!("expected a typed non-finite error, got {other:?}"),
    }
    let mut d = dataset(13, true, false);
    d.sigma.as_mut().expect("sigma")[0] = -1.0;
    for solver in SOLVERS {
        match fit(&graph(), vec![d.clone()], &options(solver)) {
            Err(CoreError::Input(InputError::NonPositiveSigma {
                dataset: 0,
                index: 0,
            })) => {}
            other => panic!("{solver}: expected NonPositiveSigma, got {other:?}"),
        }
    }
}

/// On the global path `init_fit` is the model at the DE candidate the
/// returned LM refinement starts from; the masked points get the same start point
/// (`params_history[0]`), not the caller's initial values.
#[test]
fn global_init_fit_at_masked_points_uses_the_refinement_start() {
    let mask: Vec<bool> = (0..N).map(|j| j % 3 == 0).collect();
    let d = with_mask(&dataset(14, false, false), &mask);
    let r = fit(&graph(), vec![d.clone()], &options("global")).expect("fit");
    let start = r.params_history.first().expect("trajectory");
    let mut flat: HashMap<String, f64> = HashMap::new();
    for (key, &v) in r.covariance_param_order.iter().zip(start) {
        flat.insert(key.clone(), v);
    }
    let model = spectrafit_graph::evaluate(&graph(), &flat, &d.x[0]).expect("evaluate");
    for (i, &m) in mask.iter().enumerate() {
        let tol = 1e-12 * model[i].abs().max(1.0);
        assert!(
            (r.init_fit[i] - model[i]).abs() <= tol,
            "point {i} (masked {m}): init_fit {} vs model at the start {}",
            r.init_fit[i],
            model[i]
        );
    }
    // The caller's initial values give a different curve.
    let mut caller: HashMap<String, f64> = HashMap::new();
    for (k, v) in [("g.amplitude", 2.5), ("g.center", 0.2), ("g.sigma", 0.9)] {
        caller.insert(k.to_string(), v);
    }
    let at_caller = spectrafit_graph::evaluate(&graph(), &caller, &d.x[0]).expect("evaluate");
    assert!(mask
        .iter()
        .enumerate()
        .any(|(i, &m)| m && (r.init_fit[i] - at_caller[i]).abs() > 1e-6));
}

/// A mask that leaves no more points than free parameters: the masked fit
/// still equals the deleted one, and both carry the dof-clamp warning.
#[test]
fn masking_to_n_free_points_clamps_dof_with_a_warning() {
    for solver in ["lm", "trf", "varpro", "lm-legacy"] {
        for keep in [&[40usize, 45, 50][..], &[38, 42, 46, 50]] {
            let mask: Vec<bool> = (0..N).map(|j| !keep.contains(&j)).collect();
            let r = check(
                &format!("keep {}", keep.len()),
                &graph(),
                &[dataset(15, false, false)],
                &[mask],
                solver,
            );
            let deleted = fit(
                &graph(),
                vec![delete(&dataset(15, false, false), &r_mask(keep))],
                &options(solver),
            )
            .expect("deleted fit");
            assert_eq!(r.warnings, deleted.warnings, "{solver}");
            assert_eq!(r.warnings.is_empty(), keep.len() > 3, "{solver}");
        }
    }
}

fn r_mask(keep: &[usize]) -> Vec<bool> {
    (0..N).map(|j| !keep.contains(&j)).collect()
}

/// A tied graph (expr edge `t.sigma = g.sigma`): at masked points the best
/// fit is the closed form of the two Gaussians at the fitted values, and the
/// components sum to it.
#[test]
fn tied_graph_masked_points_follow_the_closed_form() {
    let mut g = graph();
    g.nodes.push(gaussian_node("t", 1.0, -1.5, 0.9, None));
    g.expr_edges.push(ExprEdge {
        target_node: "t".into(),
        target_param: "sigma".into(),
        expression: "g.sigma".into(),
    });
    let mask: Vec<bool> = (0..N).map(|j| j % 4 == 0).collect();
    let d = with_mask(&dataset(16, false, false), &mask);
    for solver in ["lm", "trf", "geodesic"] {
        let r = check(
            "tied",
            &g,
            std::slice::from_ref(&dataset(16, false, false)),
            std::slice::from_ref(&mask),
            solver,
        );
        let v = |k: &str| r.parameters[k].value;
        assert_eq!(v("t.sigma"), v("g.sigma"), "{solver}: tie holds");
        let peak = |x: f64, a: f64, c: f64, s: f64| a * (-(x - c).powi(2) / (2.0 * s * s)).exp();
        for (i, &m) in mask.iter().enumerate() {
            if !m {
                continue;
            }
            let x = d.x[0][i];
            let want = peak(x, v("g.amplitude"), v("g.center"), v("g.sigma"))
                + peak(x, v("t.amplitude"), v("t.center"), v("t.sigma"));
            assert!(
                (r.best_fit[i] - want).abs() <= 1e-12 * want.abs().max(1.0),
                "{solver} point {i}: {} vs {want}",
                r.best_fit[i]
            );
            let sum = r.components["g"][i] + r.components["t"][i];
            assert!((sum - r.best_fit[i]).abs() <= 1e-12 * want.abs().max(1.0));
        }
    }
}

/// `power_law_offset` (NaN where `x + offset <= 0`), optionally with a peak.
fn power_law_graph(with_peak: bool) -> FitGraphSpec {
    let mut p = HashMap::new();
    p.insert("amplitude".to_string(), param(1.8));
    p.insert("offset".to_string(), param(0.12));
    p.insert("shape".to_string(), param(1.4));
    let mut nodes = vec![ModelNodeSpec {
        shared: Default::default(),
        id: "p".to_string(),
        model_type: ModelTypeStr::PowerLawOffset,
        dataset_index: None,
        parameters: p.into_iter().collect(),
        table: None,
    }];
    if with_peak {
        nodes.push(gaussian_node("g", 0.4, 2.9, 0.35, None));
    }
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes,
        expr_edges: vec![],
    }
}

/// Data for [`power_law_graph`] on x in [-1, 5] (121 points), a finite
/// placeholder (0.0) where the model is not defined, and the mask `x <= 0.05`.
fn power_law_data(with_peak: bool) -> (MeasurementSpec, Vec<bool>) {
    let x: Vec<f64> = (0..121).map(|i| -1.0 + 6.0 * i as f64 / 120.0).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| {
            let u = xi + 0.1;
            if u <= 0.0 {
                return 0.0;
            }
            let noise = 0.01 * (((i * 37 + 5) % 23) as f64 / 23.0 - 0.5);
            let peak = if with_peak {
                0.5 * (-(xi - 3.0).powi(2) / (2.0 * 0.3 * 0.3)).exp()
            } else {
                0.0
            };
            2.0 * u.powf(-1.0 / 1.5) + peak + noise
        })
        .collect();
    let mask = x.iter().map(|&xi| xi <= 0.05).collect();
    let ds = MeasurementSpec {
        schema_version: None,
        x: vec![x],
        y,
        sigma: None,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    };
    (ds, mask)
}

/// A model that is not finite at a masked x: the masked fit equals the fit of
/// the deleted data (every scalar, the parameters, the covariance, derived
/// quantities, stationarity), and the per-point arrays hold the model there,
/// non-finite where it is not defined (written as `null` in the JSON) and
/// finite at every used point.
#[test]
fn model_not_finite_at_masked_points_equals_deleting() {
    for with_peak in [false, true] {
        let g = power_law_graph(with_peak);
        let (d, mask) = power_law_data(with_peak);
        let solvers: &[&str] = if with_peak {
            &["lm", "trf", "irls"]
        } else {
            &["lm", "trf", "irls", "global", "auto"]
        };
        for &solver in solvers {
            let label = format!("power law (peak {with_peak})");
            let r = check(
                &label,
                &g,
                std::slice::from_ref(&d),
                std::slice::from_ref(&mask),
                solver,
            );
            assert!(r.success, "{label} {solver}: {}", r.message);
            assert!(r.chi2.is_finite() && r.aic.is_finite() && r.bic.is_finite());
            assert!(r.covariance.is_some(), "{label} {solver}: covariance");
            let offset = r.parameters["p.offset"].value;
            let undefined: Vec<bool> = d.x[0].iter().map(|&xi| xi + offset <= 0.0).collect();
            assert!(undefined.iter().any(|&u| u), "{label} {solver}: no probe");
            for (i, &m) in mask.iter().enumerate() {
                let finite = !undefined[i];
                assert!(m || finite, "{label} {solver}: used point {i} undefined");
                assert_eq!(r.best_fit[i].is_finite(), finite, "{label} {solver}: {i}");
                assert_eq!(r.residuals[i].is_finite(), finite, "{label} {solver}: {i}");
                assert_eq!(r.components["p"][i].is_finite(), finite);
                if with_peak {
                    // The peak is finite everywhere; where the power law is
                    // too, the components sum to the best fit.
                    assert!(r.components["g"][i].is_finite());
                    if finite {
                        let sum = r.components["p"][i] + r.components["g"][i];
                        assert!((sum - r.best_fit[i]).abs() <= 1e-12 * sum.abs().max(1.0));
                    }
                }
            }
            if with_peak {
                assert_eq!(r.derived.len(), 3, "{label} {solver}: derived");
            }
            // Non-finite values are written as `null`, at masked points only.
            let json: Value = serde_json::to_value(&r).expect("json");
            for key in ["best_fit", "residuals"] {
                let values = json[key].as_array().expect("array");
                for (i, v) in values.iter().enumerate() {
                    assert_eq!(v.is_null(), undefined[i], "{label} {solver}: {key}[{i}]");
                }
            }
        }
    }
}

/// The echoed mask covers every dataset in order: `false` for a dataset
/// without a mask, the slices carry their own part, and the echo survives a
/// JSON round trip.
#[test]
fn echoed_mask_is_flat_over_datasets_and_round_trips() {
    let second: Vec<bool> = (0..N).map(|j| j == 1 || j == N - 3).collect();
    for solver in SOLVERS {
        let data = vec![
            dataset(17, false, false),
            with_mask(&dataset(18, false, false), &second),
        ];
        let r = fit(&graph(), data, &options(solver)).expect("fit");
        let mut want = vec![false; N];
        want.extend_from_slice(&second);
        assert_eq!(r.mask.as_ref(), Some(&want), "{solver}");
        let slices = r.dataset_slices.as_ref().expect("slices");
        assert_eq!(slices[0].mask.as_deref(), Some(&[false; N][..]), "{solver}");
        assert_eq!(slices[1].mask.as_ref(), Some(&second), "{solver}");
        let json = serde_json::to_string(&r).expect("json");
        let back: FitResultSpec = serde_json::from_str(&json).expect("parse");
        assert_eq!(back.mask, r.mask, "{solver}");
        assert_eq!(
            back.dataset_slices.expect("slices")[1].mask.as_ref(),
            Some(&second)
        );
    }
}

/// Batch items and multi-start rows go through `fit`: each echoes its own
/// request mask, and an all-`false` mask or no mask echoes nothing. Every
/// item and row carries both point counts, masked or not.
#[test]
fn batch_and_multistart_echo_the_mask_and_carry_the_counts() {
    let mask: Vec<bool> = (0..N).map(|j| j < 3 || j == 50).collect();
    let items = vec![
        with_mask(&dataset(19, false, false), &mask),
        with_mask(&dataset(20, false, false), &[false; N]),
        dataset(21, false, false),
    ];
    let out = spectrafit_solver::fit_batch(&graph(), items, &options("lm"));
    let echoes: Vec<Option<Vec<bool>>> = out
        .into_iter()
        .map(|r| r.expect("batch item").mask)
        .collect();
    assert_eq!(echoes, vec![Some(mask.clone()), None, None]);
    let used = N - mask.iter().filter(|&&m| m).count();
    let out = spectrafit_solver::fit_batch(
        &graph(),
        vec![
            with_mask(&dataset(19, false, false), &mask),
            with_mask(&dataset(20, false, false), &[false; N]),
            dataset(21, false, false),
        ],
        &options("lm"),
    );
    let counts: Vec<(Option<usize>, Option<usize>)> = out
        .into_iter()
        .map(|r| {
            let r = r.expect("batch item");
            assert_dof_from_counts(&r, N_FREE, "batch");
            (r.n_points, r.n_points_used)
        })
        .collect();
    assert_eq!(
        counts,
        vec![
            (Some(N), Some(used)),
            (Some(N), Some(N)),
            (Some(N), Some(N))
        ]
    );

    let starts = vec![vec![2.5, 0.2, 0.9], vec![3.0, 0.4, 0.7]];
    for (ds, want, want_used) in [
        (
            with_mask(&dataset(22, false, false), &mask),
            Some(&mask),
            used,
        ),
        (with_mask(&dataset(22, false, false), &[false; N]), None, N),
        (dataset(22, false, false), None, N),
    ] {
        let outcome =
            spectrafit_solver::fit_multistart(&graph(), &starts, vec![ds], &options("lm"))
                .expect("multistart");
        assert_eq!(outcome.rows.len(), 2);
        for row in outcome.rows {
            let row = row.expect("row");
            assert_eq!(row.mask.as_ref(), want);
            assert_eq!(
                (row.n_points, row.n_points_used),
                (Some(N), Some(want_used))
            );
            assert_dof_from_counts(&row, N_FREE, "multistart");
        }
    }
}
