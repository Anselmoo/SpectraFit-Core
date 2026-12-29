//! Which of several minima the start of an aligned fit lies in: that of the weighted residual sum
//! of the model as it is fitted.

use std::collections::BTreeMap;

use spectrafit_models::reference::Table;
use spectrafit_solver::fit_batch_aligned;
use spectrafit_types::{
    BudgetSpec, CoreError, FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec,
    ModelNodeSpec, ModelTypeStr, ParameterSpec, TableSpec,
};

/// Uniform and normal numbers from a seed (SplitMix64, Box and Muller).
struct Draws(u64);

impl Draws {
    fn uniform(&mut self, low: f64, high: f64) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let unit = ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64;
        low + (high - low) * unit
    }

    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * self.uniform(1e-12, 1.0).ln()).sqrt();
        radius * (std::f64::consts::TAU * self.uniform(0.0, 1.0)).cos()
    }
}

fn line(x: f64, center: f64, width: f64) -> f64 {
    (-0.5 * ((x - center) / width).powi(2)).exp()
}

fn doublet(x: f64) -> f64 {
    line(x, 4.0, 0.25) + 0.6 * line(x, 6.0, 0.25)
}

fn four_lines(x: f64) -> f64 {
    let lines = [(2.5, 1.0), (4.5, 0.95), (6.5, 0.9), (8.5, 0.6)];
    lines.iter().map(|&(c, h)| h * line(x, c, 0.2)).sum()
}

fn parameter(value: f64, vary: bool) -> ParameterSpec {
    ParameterSpec {
        value,
        min: f64::NEG_INFINITY,
        max: f64::INFINITY,
        vary,
        expr: None,
        scale: None,
    }
}

fn axis(first: f64, last: f64, n: usize) -> Vec<f64> {
    let step = (last - first) / (n - 1) as f64;
    (0..n).map(|i| first + i as f64 * step).collect()
}

/// A node of `curve` at the positions `x`, its height free or fixed at 1.
fn graph(curve: impl Fn(f64) -> f64, x: Vec<f64>, free_height: bool) -> FitGraphSpec {
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        schema_version: "0.2".into(),
        nodes: vec![ModelNodeSpec {
            id: "r".into(),
            model_type: ModelTypeStr::Reference,
            parameters: BTreeMap::from([
                ("amplitude".to_owned(), parameter(1.0, free_height)),
                ("shift".to_owned(), parameter(0.0, true)),
            ]),
            dataset_index: None,
            shared: BTreeMap::new(),
            table: Some(TableSpec {
                y: x.iter().map(|x| curve(*x)).collect(),
                x,
                extrapolate: false,
            }),
        }],
        expr_edges: Vec::new(),
        derived: Default::default(),
        parameters: BTreeMap::new(),
    }
}

/// The curve on a table from -6 to 16.
fn wide(curve: impl Fn(f64) -> f64, free_height: bool) -> FitGraphSpec {
    graph(curve, axis(-6.0, 16.0, 2201), free_height)
}

fn with_constant(mut graph: FitGraphSpec, constant: ParameterSpec) -> FitGraphSpec {
    let mut node = graph.nodes[0].clone();
    node.id = "c".into();
    node.model_type = ModelTypeStr::Constant;
    node.table = None;
    node.parameters = BTreeMap::from([("c".to_owned(), constant)]);
    graph.nodes.push(node);
    graph
}

fn scan(x: Vec<f64>, y: Vec<f64>, sigma: Option<Vec<f64>>) -> MeasurementSpec {
    MeasurementSpec {
        x: vec![x],
        y,
        schema_version: None,
        sigma,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

fn outcome(
    graph: &FitGraphSpec,
    scan: MeasurementSpec,
    options: &FitOptionsSpec,
) -> Result<FitResultSpec, CoreError> {
    fit_batch_aligned(graph, "r", vec![scan], options)
        .expect("a batch")
        .remove(0)
}

fn numbers(result: &FitResultSpec) -> [f64; 2] {
    ["r.shift", "r.amplitude"].map(|key| result.parameters[key].value)
}

/// Shift and height where the fit begins: it may evaluate the model once.
fn start(graph: &FitGraphSpec, scan: MeasurementSpec) -> [f64; 2] {
    let options = FitOptionsSpec {
        budget: Some(BudgetSpec {
            max_nfev: Some(1),
            max_iter: None,
        }),
        ..Default::default()
    };
    numbers(&outcome(graph, scan, &options).expect("a result"))
}

/// The seeds out of 40 whose fit ends more than 0.1 beside the shift that `make` put in.
fn wrong(graph: &FitGraphSpec, make: impl Fn(&mut Draws) -> (f64, MeasurementSpec)) -> Vec<u64> {
    let found = |seed: &u64| {
        let (shift, scan) = make(&mut Draws(1000 + seed));
        let end = outcome(graph, scan, &FitOptionsSpec::default()).expect("a result");
        (numbers(&end)[0] - shift).abs() > 0.1
    };
    (0..40).filter(found).collect()
}

const NONE: Vec<u64> = Vec::new();

#[test]
fn points_with_a_large_sigma_do_not_set_the_start() {
    let make = |draws: &mut Draws| {
        let shift = draws.uniform(-1.5, 1.5);
        let x = axis(0.0, 10.0, 201);
        let sigma: Vec<f64> = x
            .iter()
            .map(|&x| if x > 9.0 { 5.0 } else { 0.02 })
            .collect();
        let y = x.iter().zip(&sigma);
        let y = y.map(|(x, s)| doublet(x - shift) + s * draws.normal());
        (shift, scan(x.clone(), y.collect(), Some(sigma.clone())))
    };
    assert_eq!(wrong(&wide(doublet, true), make), NONE);
}

/// Masked or cut, the points in a gap say nothing about the curve there.
#[test]
fn a_gap_is_not_bridged() {
    for cut in [false, true] {
        let make = |draws: &mut Draws| {
            let shift = draws.uniform(-1.5, 1.5);
            let from = draws.uniform(1.5, 6.1);
            let x = axis(0.0, 10.0, 201);
            let y = x
                .iter()
                .map(|x| four_lines(x - shift) + 0.02 * draws.normal());
            let y: Vec<f64> = y.collect();
            let mask: Vec<bool> = x.iter().map(|&x| x > from && x < from + 2.4).collect();
            if !cut {
                let mut whole = scan(x, y, None);
                whole.mask = Some(mask);
                return (shift, whole);
            }
            let points = x.into_iter().zip(y).zip(mask);
            let used = points.filter(|(_, masked)| !masked).map(|(point, _)| point);
            let (x, y) = used.unzip();
            (shift, scan(x, y, None))
        };
        assert_eq!(wrong(&wide(four_lines, true), make), NONE, "cut: {cut}");
    }
}

/// Of lines with nearly the same shape, the height tells which one is in the window.
#[test]
fn a_fixed_height_counts() {
    let make = |draws: &mut Draws| {
        let shift = draws.uniform(-1.5, 1.5);
        let x = axis(3.0, 5.0, 121);
        let y = x
            .iter()
            .map(|x| four_lines(x - shift) + 0.02 * draws.normal());
        let y = y.collect();
        (shift, scan(x, y, None))
    };
    assert_eq!(wrong(&wide(four_lines, false), make), NONE);
}

/// A line of half the height in the window: only the bounds say that it is not the high one.
#[test]
fn a_bound_on_the_height_counts() {
    let curve = |x: f64| line(x, 2.0, 0.25) + 0.5 * line(x, 7.0, 0.25);
    let x = axis(5.0, 9.0, 81);
    let y: Vec<f64> = x.iter().map(|x| 0.5 * line(*x, 7.0, 0.25)).collect();
    let mut graph = wide(curve, true);
    let height = graph.nodes[0].parameters.get_mut("amplitude").unwrap();
    (height.min, height.max) = (0.8, 1.2);
    let [shift, height] = start(&graph, scan(x.clone(), y.clone(), None));
    assert!(shift.abs() <= 0.01, "starts at {shift}");
    assert!((height - 1.0).abs() <= 0.01, "height {height}");

    // At the bound itself, and with the high line as the only one allowed.
    for (min, max, expected) in [(1.0, 3.0, 0.0), (0.1, 0.5, 5.0)] {
        let height = graph.nodes[0].parameters.get_mut("amplitude").unwrap();
        (height.min, height.max) = (min, max);
        let [shift, _] = start(&graph, scan(x.clone(), y.clone(), None));
        assert!(
            (shift - expected).abs() <= 0.01,
            "{min} to {max}: starts at {shift}"
        );
    }
}

/// The curve upside down matches with a negative height only, which is found when it is asked for.
#[test]
fn a_spectrum_upside_down_is_not_matched() {
    let x = axis(0.0, 10.0, 201);
    let y: Vec<f64> = x.iter().map(|x| -doublet(x - 0.7)).collect();
    let free = with_constant(wide(doublet, true), parameter(0.0, true));
    let [shift, height] = start(&free, scan(x.clone(), y.clone(), None));
    assert!(height > 0.0, "height {height}");
    assert!((shift - 0.7).abs() > 0.25, "starts at {shift}");

    let mut negative = free.clone();
    let height = negative.nodes[0].parameters.get_mut("amplitude").unwrap();
    (height.value, height.min, height.max) = (-1.0, -5.0, 0.0);
    let mut fixed = wide(doublet, false);
    fixed.nodes[0]
        .parameters
        .get_mut("amplitude")
        .unwrap()
        .value = -1.0;
    for graph in [negative, fixed] {
        let [shift, height] = start(&graph, scan(x.clone(), y.clone(), None));
        assert!((shift - 0.7).abs() <= 0.01, "starts at {shift}");
        assert!((height + 1.0).abs() <= 0.01, "height {height}");
    }
}

/// Two equal lines, one of them on a plateau. Without a constant in the model the plateau tells
/// them apart; so does a fixed constant and one with narrow bounds.
#[test]
fn the_constant_is_that_of_the_model() {
    let curve = |x: f64| {
        let plateau = 1.0 / (1.0 + (-(x - 5.0) / 0.2).exp());
        line(x, 2.0, 0.25) + line(x, 8.0, 0.25) + plateau
    };
    let x = axis(6.5, 9.5, 61);
    let y: Vec<f64> = x.iter().map(|x| curve(*x)).collect();
    let mut bounded = parameter(0.0, true);
    (bounded.min, bounded.max) = (-0.1, 0.1);
    let plain = wide(curve, false);
    let graphs = [
        (plain.clone(), 0.0),
        (with_constant(plain.clone(), parameter(0.0, false)), 0.0),
        (with_constant(plain.clone(), bounded), 0.0),
        // The line at 2 and a constant of 1 on it.
        (with_constant(plain, parameter(1.0, false)), 6.0),
    ];
    for (i, (graph, expected)) in graphs.into_iter().enumerate() {
        let [shift, _] = start(&graph, scan(x.clone(), y.clone(), None));
        assert!(
            (shift - expected).abs() <= 0.01,
            "graph {i}: starts at {shift}"
        );
    }
    let free = with_constant(wide(doublet, true), parameter(0.0, true));
    let x = axis(0.0, 10.0, 201);
    let y = x.iter().map(|x| 40.0 + 0.1 * doublet(x - 0.7)).collect();
    let [shift, height] = start(&free, scan(x, y, None));
    assert!((shift - 0.7).abs() <= 0.01, "starts at {shift}");
    assert!((height - 0.1).abs() <= 0.001, "height {height}");
}

/// The table ends on flat ground and goes on. A shift that leaves little of the spectrum on the
/// table, all of it flat, has a small residual sum there, and none in total.
#[test]
fn a_small_overlap_is_not_rewarded() {
    let x = axis(-2.0, 7.0, 181);
    let mut graph = graph(|x| line(x, 4.0, 0.3), x, true);
    graph.nodes[0].table.as_mut().unwrap().extrapolate = true;
    for center in [3.0, 4.0, 7.5] {
        let x = axis(0.0, 10.0, 201);
        let y = x.iter().map(|x| 3.0 * line(*x, center, 0.3)).collect();
        let [shift, height] = start(&graph, scan(x, y, None));
        assert!(
            (shift - (center - 4.0)).abs() <= 0.02,
            "{center}: starts at {shift}"
        );
        assert!((height - 3.0).abs() <= 0.05, "{center}: height {height}");
    }
}

/// The steps of the search follow the curve, not the points of the spectrum: these are 0.5 apart on
/// a line of width 0.05.
#[test]
fn a_line_between_the_points_is_found() {
    let curve = |x: f64| line(x, 5.0, 2.0) + 2.0 * line(x, 4.0, 0.05);
    let graph = graph(curve, axis(-6.0, 16.0, 2201), true);
    for shift in [-1.23, 0.26, 0.98] {
        let x = axis(0.0, 10.0, 21);
        let y = x.iter().map(|x| curve(x - shift)).collect();
        let [found, _] = start(&graph, scan(x, y, None));
        assert!((found - shift).abs() <= 0.025, "{shift}: starts at {found}");
    }
}

/// Dense points on one side, sparse ones on the other, in no order.
#[test]
fn an_uneven_axis_is_searched_as_it_is() {
    let mut x = axis(0.0, 3.0, 200);
    x.extend(axis(3.1, 10.0, 60));
    x.reverse();
    x.swap(3, 200);
    for shift in [-1.41, 0.033, 1.27] {
        let y = x.iter().map(|x| 2.0 * four_lines(x - shift)).collect();
        let [found, height] = start(&wide(four_lines, true), scan(x.clone(), y, None));
        assert!((found - shift).abs() <= 0.01, "{shift}: starts at {found}");
        assert!((height - 2.0).abs() <= 0.02, "{shift}: height {height}");
    }
}

/// One line of width 2 in a table of `n` steps of 1, and 501 points on it.
fn long(n: usize) -> (FitGraphSpec, MeasurementSpec) {
    let center = 0.7 * n as f64;
    let table = graph(|x| line(x, center, 2.0), axis(0.0, (n - 1) as f64, n), true);
    let x = axis(center.round() - 1000.0, center.round() - 500.0, 501);
    let y = x.iter().map(|x| line(*x, center - 700.0, 2.0)).collect();
    (table, scan(x, y, None))
}

/// The search looks at every shift of a long table, or says that it cannot.
#[test]
fn no_shift_is_left_out_in_silence() {
    let (graph, spectrum) = long(300_000);
    let [shift, _] = start(&graph, spectrum);
    assert!((shift + 700.0).abs() <= 0.5, "starts at {shift}");

    let (mut graph, spectrum) = long(700_000);
    let error = outcome(&graph, spectrum.clone(), &FitOptionsSpec::default());
    let error = error.expect_err("a refusal");
    assert_eq!(error.kind(), "invalid_option");
    for part in ["align cannot search", "closer bounds", "max_shift"] {
        assert!(error.to_string().contains(part), "{error}");
    }
    // With closer bounds the same table is searched.
    let bounded = graph.nodes[0].parameters.get_mut("shift").unwrap();
    (bounded.min, bounded.max) = (-1000.0, 1000.0);
    let [shift, _] = start(&graph, spectrum);
    assert!((shift + 700.0).abs() <= 0.5, "starts at {shift}");
}

/// A room of less than a step is searched too, and the start never leaves it.
#[test]
fn a_narrow_room_is_searched() {
    let mut graph = wide(doublet, true);
    let x = axis(0.0, 10.0, 201);
    let y: Vec<f64> = x.iter().map(|x| 2.0 * doublet(x - 0.5)).collect();
    for (min, max, expected) in [(0.49, 0.52, 0.5), (0.2, 0.21, 0.21), (0.6, 0.6, 0.6)] {
        let shift = graph.nodes[0].parameters.get_mut("shift").unwrap();
        (shift.min, shift.max, shift.value) = (min, max, min);
        let [found, _] = start(&graph, scan(x.clone(), y.clone(), None));
        assert!((min..=max).contains(&found), "{min} to {max}: {found}");
        assert!((found - expected).abs() <= 1e-3, "{min} to {max}: {found}");
    }
}

/// Four exact points among noisy ones have 1e14 times the weight; the search still sees the rest.
#[test]
fn a_wide_range_of_weights_is_kept() {
    let x = axis(0.0, 10.0, 201);
    let sigma = (0..x.len()).map(|i| if i % 60 == 5 { 1e-8 } else { 0.1 });
    let y = x.iter().map(|x| doublet(x - 0.7)).collect();
    let [shift, _] = start(
        &wide(doublet, true),
        scan(x.clone(), y, Some(sigma.collect())),
    );
    assert!((shift - 0.7).abs() <= 0.02, "starts at {shift}");
}

/// Five very precise points have nearly all the weight. Where the curve is flat over them, the others
/// still decide between lines of nearly the same height.
#[test]
fn points_with_little_weight_still_decide() {
    let comb = |x: f64| -> f64 {
        let lines = (0..10).map(f64::from);
        lines
            .map(|i| (1.0 - i / 30.0) * line(x, 0.5 + i, 0.08))
            .sum()
    };
    let make = |draws: &mut Draws| {
        let shift = draws.uniform(-1.5, 1.5);
        let x = axis(0.0, 10.0, 201);
        let sigma = (0..x.len()).map(|i| if i % 40 == 7 { 1e-7 } else { 0.02 });
        let sigma: Vec<f64> = sigma.collect();
        let y = x.iter().zip(&sigma);
        let y = y.map(|(x, s)| comb(x - shift) + s * draws.normal());
        (shift, scan(x.clone(), y.collect(), Some(sigma.clone())))
    };
    assert_eq!(wrong(&wide(comb, true), make), NONE);
}

/// Bipolar lines, as a difference spectrum has them.
fn difference(x: f64) -> f64 {
    let lines = [
        (4.0, 0.3, 1.0),
        (4.7, 0.35, -1.0),
        (7.0, 0.3, 0.4),
        (7.6, 0.3, -0.5),
    ];
    lines.iter().map(|&(c, w, h)| h * line(x, c, w)).sum()
}

/// `spectra` of `curve` with σ 0.02, but `precise` of the 201 points `ratio` times more precise. The seeds
/// whose fit ends more than 4 above the residual sum of the true shift and height, two standard errors of one
/// parameter; the default tolerance can end a fit in the right minimum 1 above it.
fn worse_than_the_truth(
    curve: fn(f64) -> f64,
    (precise, ratio): (usize, f64),
    offset: bool,
    spectra: u64,
) -> Vec<u64> {
    let mut graph = wide(curve, true);
    if offset {
        graph = with_constant(graph, parameter(0.0, true));
    }
    // The model is the curve through the table, which is not `curve` to the last of these digits.
    let table = Table::new(graph.nodes[0].table.as_ref().expect("a table")).expect("a table");
    let worse = |seed: &u64| {
        let mut draws = Draws(77_000 + seed);
        let shift = draws.uniform(-1.5, 1.5);
        let x = axis(0.0, 10.0, 201);
        let mut sigma = vec![0.02; x.len()];
        for _ in 0..precise {
            sigma[draws.uniform(0.0, 201.0) as usize] = 0.02 / ratio;
        }
        let noise: Vec<f64> = x.iter().map(|_| draws.normal()).collect();
        let truth: f64 = noise.iter().map(|n| n * n).sum();
        let y = x.iter().zip(&sigma).zip(&noise);
        let y = y
            .map(|((x, s), n)| table.value(x - shift) + s * n)
            .collect();
        let end = outcome(&graph, scan(x, y, Some(sigma)), &FitOptionsSpec::default());
        end.expect("a result").chi2 > truth + 4.0
    };
    (0..spectra).filter(worse).collect()
}

/// One to eight points far more precise than the rest make the right minimum much narrower than a step.
#[test]
fn a_few_very_precise_points_do_not_hide_the_minimum() {
    for ratio in [100.0, 200.0, 1e3, 1e4] {
        for precise in 1..=8 {
            for (curve, offset) in [(difference as fn(f64) -> f64, false), (doublet, true)] {
                let worse = worse_than_the_truth(curve, (precise, ratio), offset, 40);
                assert_eq!(
                    worse, NONE,
                    "{precise} points, ratio {ratio}, offset {offset}"
                );
            }
        }
    }
}

/// Six precise points in noise that says nothing: every shift stays open, too many to try on 20,001 points.
#[test]
fn too_many_open_shifts_are_refused() {
    let mut draws = Draws(5);
    let x = axis(0.0, 10.0, 20_001);
    let sigma = (0..x.len()).map(|i| if i % 3_000 == 1_500 { 1e-3 } else { 1e3 });
    let sigma: Vec<f64> = sigma.collect();
    let y = x.iter().zip(&sigma);
    let y = y
        .map(|(x, s)| doublet(x - 0.7) + s * draws.normal())
        .collect();
    let spectrum = scan(x, y, Some(sigma));
    let mut graph = wide(doublet, true);
    let error = outcome(&graph, spectrum.clone(), &FitOptionsSpec::default());
    let error = error.expect_err("a refusal");
    assert_eq!(error.kind(), "invalid_option");
    for part in [
        "align cannot search",
        "nearly all the weight",
        "a mask on",
        "max_shift",
    ] {
        assert!(error.to_string().contains(part), "{error}");
    }
    // Both ways out of the message work.
    let mut masked = spectrum.clone();
    let sigma = masked.sigma.as_ref().expect("errors");
    masked.mask = Some(sigma.iter().map(|&s| s > 1.0).collect());
    let [shift, _] = start(&graph, masked);
    assert!((shift - 0.7).abs() <= 0.01, "starts at {shift} with a mask");
    let bounded = graph.nodes[0].parameters.get_mut("shift").unwrap();
    (bounded.min, bounded.max) = (0.0, 1.0);
    let [shift, _] = start(&graph, spectrum);
    assert!((shift - 0.7).abs() <= 0.01, "starts at {shift}");
}

/// Two jumps between neighbouring points of the table. The slope of the curve is 0 at all of its points, and
/// the search still looks closely enough that no fit ends more than 4 above the true shift without a warning.
#[test]
fn jumps_between_two_points_are_searched_closely() {
    let step = |x: f64| f64::from(u8::from(x > 4.0)) + 0.5 * f64::from(u8::from(x > 6.02));
    let graph = wide(step, true);
    let table = Table::new(graph.nodes[0].table.as_ref().expect("a table")).expect("a table");
    let mut above = Vec::new();
    for seed in 0..40 {
        let mut draws = Draws(3_000 + seed);
        let shift = draws.uniform(-1.5, 1.5);
        let x = axis(0.0, 10.0, 201);
        let noise: Vec<f64> = x.iter().map(|_| draws.normal()).collect();
        let truth: f64 = noise.iter().map(|n| n * n).sum();
        let y = x.iter().zip(&noise);
        let y = y.map(|(x, n)| table.value(x - shift) + 0.02 * n).collect();
        let end = outcome(
            &graph,
            scan(x, y, Some(vec![0.02; 201])),
            &FitOptionsSpec::default(),
        );
        let end = end.expect("a result");
        let silent = end.success && end.warnings.is_empty();
        if silent && end.chi2 > truth + 4.0 {
            above.push(seed);
        }
    }
    assert_eq!(above, NONE);
}
