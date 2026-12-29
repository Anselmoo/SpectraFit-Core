//! A joint fit is a success only if it describes each of its datasets: one dataset that is fitted well does not
//! hide another one whose peak was lost. A dataset without a peak is not a lost one.

#[path = "common/requests.rs"]
mod requests;

use requests::{dataset, free, gaussian, graph, grid, node, options, peak, Normal};
use spectrafit_solver::fit;
use spectrafit_types::{
    FitGraphSpec, FitResultSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr, NoiseSpec,
};

const FIRST: [f64; 3] = [2.0, 0.0, 1.0];
const SECOND: [f64; 3] = [2.6, 0.4, 0.9];
/// A start of the second peak far outside its data, where its curve is 0.
const FAR: [f64; 3] = [1.0, 7.0, 0.05];

/// `curve` on `points` points in `[-4, 4]` with noise of the size `noise`.
fn measured(points: usize, noise: f64, seed: u64, curve: impl Fn(f64) -> f64) -> MeasurementSpec {
    let mut normal = Normal(seed);
    let x = grid(points, -4.0, 4.0);
    let y = x
        .iter()
        .map(|&x| curve(x) + noise * normal.draw())
        .collect();
    dataset(x, y, None)
}

fn level(id: &str, dataset: Option<usize>, start: f64) -> ModelNodeSpec {
    node(id, ModelTypeStr::Constant, dataset, &[("c", free(start))])
}

/// One peak in each of two datasets, the second started at `start`.
fn two_peaks(start: [f64; 3]) -> FitGraphSpec {
    graph(vec![
        gaussian("a", Some(0), [1.5, 0.2, 1.2]),
        gaussian("b", Some(1), start),
    ])
}

fn two_datasets() -> Vec<MeasurementSpec> {
    vec![
        measured(120, 0.02, 1, |x| peak(x, FIRST)),
        measured(60, 0.05, 2, |x| peak(x, SECOND)),
    ]
}

fn run(graph: &FitGraphSpec, data: Vec<MeasurementSpec>, solver: &str) -> FitResultSpec {
    fit(graph, data, &options(solver, "dense")).expect("the fit runs")
}

fn assert_lost(result: &FitResultSpec, name: &str, context: &str) {
    let message = &result.message;
    assert!(!result.success, "{context}: a success ({message})");
    let expected = format!("lost_dataset ({name}: r2=");
    assert!(message.starts_with(&expected), "{context}: {message}");
}

fn assert_good(result: &FitResultSpec, context: &str) {
    assert!(result.success, "{context}: {}", result.message);
}

#[test]
fn a_lost_peak_in_one_dataset_fails_the_joint_fit() {
    for solver in [
        "lm",
        "trf",
        "auto",
        "geodesic",
        "lm-legacy",
        "dogleg",
        "newton-cg",
        "irls",
    ] {
        let result = run(&two_peaks(FAR), two_datasets(), solver);
        assert_lost(&result, "dataset 1", solver);
        assert!(result.r_squared > 0.2, "the other dataset is fitted");
        assert_good(
            &run(&two_peaks([1.0, 0.0, 1.0]), two_datasets(), solver),
            solver,
        );
    }
}

/// The units of the datasets play no part: with the first one a thousand times as large, R² of all points is above 0.999.
#[test]
fn a_large_dataset_does_not_hide_a_small_one() {
    let mut data = two_datasets();
    for y in &mut data[0].y {
        *y *= 1000.0;
    }
    let result = run(&two_peaks(FAR), data, "lm");
    assert!(result.r_squared > 0.999, "{}", result.r_squared);
    assert_lost(&result, "dataset 1", "units");
}

/// The message names the label of a dataset too, and every dataset that is lost.
#[test]
fn the_message_names_each_lost_dataset() {
    let mut data = two_datasets();
    data[1].label = Some("run 17".into());
    data.push(measured(80, 0.05, 3, |x| peak(x, SECOND)));
    data[0] = measured(120, 0.2, 1, |x| 10.0 * peak(x, FIRST));
    let mut request = two_peaks(FAR);
    request.nodes.push(gaussian("c", Some(2), FAR));
    let result = run(&request, data, "lm");
    assert_lost(&result, "dataset 1 'run 17'", "label");
    assert!(
        result.message.contains(", dataset 2: r2="),
        "{}",
        result.message
    );
}

/// A peak that belongs to all datasets but shows in one of them only can be lost as well.
#[test]
fn a_common_peak_is_judged_where_it_shows() {
    let nodes = vec![
        gaussian("a", Some(0), [1.5, 0.2, 1.2]),
        gaussian("all", None, FAR),
    ];
    assert_lost(
        &run(&graph(nodes), two_datasets(), "lm"),
        "dataset 1",
        "common",
    );
}

/// Noise around 0, around a level that the model has, and around one that it does not have: there is nothing to lose.
#[test]
fn a_flat_dataset_is_not_lost() {
    for seed in 0..40 {
        for (offset, base) in [(0.0, false), (1.7, true), (0.05, false)] {
            let flat = measured(150, 0.05, 100 + seed, |_| offset);
            let data = vec![measured(120, 0.02, seed, |x| peak(x, FIRST)), flat];
            for start in [[0.1, 0.5, 0.9], FAR] {
                let mut request = two_peaks(start);
                if base {
                    request.nodes.push(level("k", Some(1), 1.0));
                }
                let context = format!("{seed}, {offset}, {start:?}");
                let result = run(&request, data.clone(), "lm");
                assert!(!result.message.starts_with("lost_dataset"), "{context}");
                if start == FAR {
                    assert_good(&result, &context);
                }
            }
        }
    }
}

/// Data without scatter, blank or at a level, hold no peak. The peak of the model ends as a remainder that is smooth and far
/// below the data, which is no lost peak.
#[test]
fn a_flat_dataset_without_noise_is_not_lost() {
    for seed in 0..5 {
        // The last one is what a subtracted background leaves: the rounding of numbers near 3.7.
        let dust = |x: f64| (3.7 + peak(x, FIRST)) - peak(x, FIRST) - 3.7;
        let blank = |_: f64| 0.0;
        let curves: [(&str, &dyn Fn(f64) -> f64); 4] = [
            ("blank", &blank),
            ("at 1", &|_| 1.0),
            ("at 3.7", &|_| 3.7),
            ("rounding", &dust),
        ];
        for (name, curve) in curves {
            let flat = measured(150, 0.0, 1, curve);
            let data = vec![measured(120, 0.02, seed, |x| peak(x, FIRST)), flat];
            for solver in ["lm", "trf", "auto", "geodesic"] {
                for base in [false, true] {
                    let mut request = two_peaks([4.0, 0.3, 1.2]);
                    if base {
                        request.nodes.push(level("k", Some(1), 1.0));
                    }
                    let result = run(&request, data.clone(), solver);
                    let context = format!("{name}, {seed}, {solver}, {base}: {}", result.message);
                    assert!(!result.message.starts_with("lost_dataset"), "{context}");
                }
            }
        }
    }
}

/// The number of points plays no part, nor does a little noise on the level. The peak of the model imitates the level until χ²
/// hardly falls, which depends on the noise of the other dataset. The remainder can exceed the scatter of the level, but it is no lost peak.
#[test]
fn a_level_that_the_peak_imitates_is_not_lost() {
    for points in [300, 1000, 5000] {
        for size in [1.0, 1000.0] {
            for height in [0.3, 3.7, 47.0] {
                for noise in [0.0, 1e-12, 1e-9, 1e-6] {
                    let flat = measured(points, noise * height, 5, |_| height);
                    let other = measured(points, 0.05 * size, 1, |x| size * peak(x, FIRST));
                    let mut request = two_peaks([height, 0.3, 1.2]);
                    request.nodes[0] = gaussian("a", Some(0), [1.5 * size, 0.2, 1.2]);
                    let result = run(&request, vec![other, flat], "auto");
                    assert_good(&result, &format!("{points}, {size}, {height}, {noise}"));
                }
            }
        }
    }
}

/// A weak line on a level is lost while the constant is held a little beside the level: the misfit is mostly that offset, and
/// the line is still found missing.
#[test]
fn a_line_lost_on_a_level_that_the_constant_misses_is_found() {
    for offset in [0.0, 0.003, 0.01, 0.02] {
        for height in [-0.01, 0.01, 0.02, 0.03] {
            let line = measured(200, 0.001, 2, |x| 1.0 + height * peak(x, [1.0, 0.0, 0.5]));
            let mut request = two_peaks([0.1, 60.0, 1.2]);
            let mut held = level("k", Some(1), 1.0 - offset);
            held.parameters.get_mut("c").expect("c").vary = false;
            request.nodes.push(held);
            let data = vec![measured(120, 0.02, 1, |x| peak(x, FIRST)), line];
            let result = run(&request, data, "lm");
            assert_lost(&result, "dataset 1", &format!("{offset}, {height}"));
        }
    }
}

/// Raw counts beside a normalised curve, without `sigma`: a broad peak, or one on a level, that is lost in the small dataset is
/// found however large the residuals of the other dataset are.
#[test]
fn large_residuals_of_another_dataset_do_not_hide_a_lost_peak() {
    for size in [1e4, 1e6, 1e8, 1e10] {
        for (offset, second) in [(0.0, [1.0, 0.0, 1.5]), (1.0, [0.5, 0.4, 0.9])] {
            let large = measured(200, 0.01 * size, 1, |x| size * peak(x, FIRST));
            let small = measured(200, 0.01, 2, |x| offset + peak(x, second));
            for solver in ["lm", "trf", "auto"] {
                let mut request = two_peaks([1.0, 60.0, 1.2]);
                request.nodes[0] = gaussian("a", Some(0), [1.5 * size, 0.2, 1.2]);
                let result = run(&request, vec![large.clone(), small.clone()], solver);
                assert_lost(&result, "dataset 1", &format!("{size}, {offset}, {solver}"));
            }
        }
    }
}

/// A peak of 1 on a level of a million is far below the data as well, and its loss is still found.
#[test]
fn a_peak_lost_on_a_high_level_is_found() {
    for height in [1e6, 1e8] {
        let high = measured(200, 0.02, 2, |x| height + peak(x, FIRST));
        let data = vec![measured(120, 0.02, 1, |x| peak(x, FIRST)), high];
        let mut request = two_peaks(FAR);
        request.nodes.push(level("k", Some(1), height));
        assert_lost(&run(&request, data, "lm"), "dataset 1", &height.to_string());
    }
}

/// Spectra of falling height and a blank one at the end are a success, with noise in the others and without. The blank one
/// does not hide a peak that is lost in another.
#[test]
fn a_blank_spectrum_ends_a_series() {
    for noise in [0.0, 0.05] {
        let heights = [5.0, 3.0, 1.0, 0.0];
        let data: Vec<_> = (0_u64..)
            .zip(heights)
            .map(|(seed, height)| {
                let noise = if height > 0.0 { noise } else { 0.0 };
                measured(150, noise, seed, |x| peak(x, [height, 0.0, 1.0]))
            })
            .collect();
        let request = |second: [f64; 3]| {
            let starts = [[4.0, 0.3, 1.2], second, [4.0, 0.3, 1.2], [4.0, 0.3, 1.2]];
            let peaks = ["a", "b", "c", "d"].into_iter().zip(starts).enumerate();
            graph(
                peaks
                    .map(|(i, (id, start))| gaussian(id, Some(i), start))
                    .collect(),
            )
        };
        let good = run(&request([4.0, 0.3, 1.2]), data.clone(), "lm");
        assert_good(&good, &format!("noise {noise}"));
        let lost = run(&request(FAR), data, "lm");
        assert_lost(&lost, "dataset 1", &format!("noise {noise}"));
    }
}

/// A peak of twice the noise is described: R² of its dataset is small and not 0.
#[test]
fn a_weak_peak_is_not_lost() {
    for seed in 0..40 {
        let weak = measured(200, 0.05, 200 + seed, |x| peak(x, [0.1, 0.4, 0.9]) + 0.3);
        let data = vec![measured(120, 0.02, seed, |x| peak(x, FIRST)), weak];
        let mut request = two_peaks([0.15, 0.3, 1.0]);
        request.nodes.push(level("k", Some(1), 0.2));
        assert_good(&run(&request, data, "lm"), &seed.to_string());
    }
}

/// Where everything that moves the curve of a dataset is linear the end point is its best fit. A drift that a constant does
/// not describe is a poor model and no lost fit, as in a fit of that dataset alone.
#[test]
fn a_dataset_with_a_linear_model_is_not_judged() {
    let data = vec![
        measured(120, 0.02, 1, |x| peak(x, FIRST)),
        measured(80, 0.01, 2, |x| 0.3 * x),
    ];
    let nodes = vec![
        gaussian("a", Some(0), [1.5, 0.2, 1.2]),
        level("k", Some(1), 0.0),
    ];
    assert_good(&run(&graph(nodes), data.clone(), "lm"), "a level");
    // Without a parameter in it, nothing was fitted that could be lost.
    let nodes = vec![gaussian("a", Some(0), [1.5, 0.2, 1.2])];
    assert_good(&run(&graph(nodes), data, "lm"), "no node");
}

/// The rule is one for joint fits that are a success: a fit of one dataset and a fit that failed keep their own message.
#[test]
fn only_a_successful_joint_fit_is_judged() {
    let alone = graph(vec![gaussian("b", None, FAR)]);
    let result = run(&alone, vec![two_datasets().remove(1)], "lm");
    assert!(!result.success);
    assert!(
        !result.message.contains("lost_dataset"),
        "{}",
        result.message
    );

    let mut stopped = options("lm", "dense");
    stopped.budget = Some(spectrafit_types::BudgetSpec {
        max_nfev: Some(3),
        ..Default::default()
    });
    let result = fit(&two_peaks(FAR), two_datasets(), &stopped).expect("the fit runs");
    assert!(!result.success);
    assert!(
        !result.message.contains("lost_dataset"),
        "{}",
        result.message
    );
}

/// A mask on some points of a lost dataset, or on some of another one, does not hide it.
#[test]
fn a_masked_dataset_is_judged_by_the_points_it_keeps() {
    for masked in [0, 1] {
        let mut data = two_datasets();
        data[0] = measured(120, 0.2, 1, |x| 10.0 * peak(x, FIRST));
        let points = data[masked].y.len();
        data[masked].mask = Some((0..points).map(|i| i < 9).collect());
        let result = run(&two_peaks(FAR), data, "lm");
        assert_lost(&result, "dataset 1", &format!("mask on dataset {masked}"));
    }
}

/// Masked points are no part of a dataset: without the points of its peak the second one is noise.
#[test]
fn masked_points_do_not_count() {
    let mut data = two_datasets();
    data[0] = measured(120, 0.2, 1, |x| 10.0 * peak(x, FIRST));
    let near = |x: &f64| (x - SECOND[1]).abs() < 3.6;
    data[1] = measured(300, 0.05, 2, |x| peak(x, [SECOND[0], SECOND[1], 0.6]));
    assert_lost(
        &run(&two_peaks(FAR), data.clone(), "lm"),
        "dataset 1",
        "all points",
    );
    data[1].mask = Some(data[1].x[0].iter().map(near).collect());
    let result = run(&two_peaks(FAR), data, "lm");
    assert!(
        !result.message.starts_with("lost_dataset"),
        "{}",
        result.message
    );
}

/// The order of the points does not matter.
#[test]
fn shuffled_points_give_the_same_verdict() {
    let mut data = two_datasets();
    let n = data[1].y.len();
    let order: Vec<usize> = (0..n).map(|i| (i * 23) % n).collect();
    data[1].x[0] = order.iter().map(|&i| data[1].x[0][i]).collect();
    data[1].y = order.iter().map(|&i| data[1].y[i]).collect();
    assert_lost(&run(&two_peaks(FAR), data, "lm"), "dataset 1", "shuffled");
}

/// Points with large errors do not hide the peak that the precise ones show, whether the errors are given as `sigma`
/// or as the covariance matrix of the noise.
#[test]
fn a_lost_peak_shows_in_the_precise_points() {
    let shape = [SECOND[0], -2.4, 0.5];
    let errors: Vec<f64> = (0..80).map(|i| if i < 40 { 0.05 } else { 20.0 }).collect();
    for seed in 0..10 {
        let mut normal = Normal(700 + seed);
        let x = grid(80, -4.0, 4.0);
        let y = x
            .iter()
            .zip(&errors)
            .map(|(&x, e)| peak(x, shape) + e * normal.draw())
            .collect();
        let mut first = measured(120, 0.2, seed, |x| 10.0 * peak(x, FIRST));
        first.sigma = Some(vec![0.2; 120]);
        let given = dataset(x.clone(), y, Some(errors.clone()));
        let mut banded = given.clone();
        banded.sigma = None;
        let variances = errors.iter().map(|e| e * e).collect();
        let covariances = errors.windows(2).map(|e| 0.05 * e[0] * e[1]).collect();
        banded.noise = Some(NoiseSpec::Banded {
            bandwidth: 1,
            diagonals: vec![variances, covariances],
        });
        for (name, second) in [("sigma", given), ("banded", banded)] {
            let result = run(&two_peaks(FAR), vec![first.clone(), second], "lm");
            assert_lost(&result, "dataset 1", &format!("{name}, {seed}"));
        }
    }
}

/// Noise that is given as correlated is no structure: a running mean of white noise, with its covariance.
#[test]
fn declared_correlation_is_noise() {
    let n = 240;
    let mut lost = 0;
    for seed in 0..20 {
        let mut normal = Normal(300 + seed);
        let white: Vec<f64> = (0..n + 3).map(|_| normal.draw()).collect();
        let weights = [0.3, 0.4, 0.25, 0.05];
        let y = (0..n)
            .map(|i| {
                0.05 * weights
                    .iter()
                    .zip(&white[i..])
                    .map(|(w, e)| w * e)
                    .sum::<f64>()
            })
            .collect();
        let covariance = |lag: usize| -> f64 {
            let pairs = weights.iter().zip(&weights[lag..]);
            0.0025 * pairs.map(|(a, b)| a * b).sum::<f64>()
        };
        let mut flat = dataset(grid(n, -4.0, 4.0), y, None);
        let first = measured(120, 0.02, seed, |x| peak(x, FIRST));
        let mut both = vec![first, flat.clone()];
        both[0].sigma = Some(vec![0.02; 120]);
        let undeclared = run(&two_peaks(FAR), both.clone(), "lm");
        lost += usize::from(undeclared.message.starts_with("lost_dataset"));
        flat.noise = Some(NoiseSpec::Banded {
            bandwidth: 3,
            diagonals: (0..4).map(|lag| vec![covariance(lag); n - lag]).collect(),
        });
        both[1] = flat;
        assert_good(&run(&two_peaks(FAR), both, "lm"), &seed.to_string());
    }
    assert!(lost > 0, "the test needs noise that looks like structure");
}

/// A series that shares the position and the width of its line, with heights of 0 or more and one spectrum without the line. What
/// that spectrum has of its own is linear, so it has lost nothing, whatever its noise looks like: here a running mean
/// that the data do not declare.
#[test]
fn a_spectrum_without_the_line_of_its_series_is_not_lost() {
    let mut request = two_peaks([1.0, 0.0, 1.0]);
    for name in ["center", "sigma"] {
        let tied = request.nodes[1].parameters.get_mut(name).expect("one");
        tied.expr = Some(format!("a.{name}"));
    }
    let height = request.nodes[1].parameters.get_mut("amplitude");
    height.expect("one").min = 0.0;
    let mut structured = 0;
    for seed in 0..40 {
        let mut normal = Normal(400 + seed);
        let white: Vec<f64> = (0..154).map(|_| normal.draw()).collect();
        let y = white
            .windows(5)
            .map(|w| 0.01 * w.iter().sum::<f64>())
            .collect();
        let empty = dataset(grid(150, -4.0, 4.0), y, None);
        let data = vec![measured(120, 0.02, seed, |x| peak(x, FIRST)), empty];
        assert_good(&run(&request, data.clone(), "lm"), &seed.to_string());
        // With a position of its own the same spectrum can lose a line, and looks like it.
        let own = run(&two_peaks(FAR), data, "lm");
        structured += usize::from(own.message.starts_with("lost_dataset"));
    }
    assert!(
        structured > 0,
        "the test needs noise that looks like structure"
    );
}
