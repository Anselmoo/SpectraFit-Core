//! Timing for the benches: no framework, medians written as JSON.

use std::path::Path;
use std::time::Instant;

/// How often each measurement is repeated: 20 times under `cargo bench`, once when
/// `cargo test` runs the bench to see that it works.
pub fn repeats() -> usize {
    if std::env::args().any(|a| a == "--bench") {
        20
    } else {
        1
    }
}

/// Median time of `work` in seconds over [`repeats`] calls, after one that is not counted.
pub fn median_seconds(mut work: impl FnMut()) -> f64 {
    work();
    let mut seconds: Vec<f64> = (0..repeats())
        .map(|_| {
            let start = Instant::now();
            work();
            start.elapsed().as_secs_f64()
        })
        .collect();
    seconds.sort_by(f64::total_cmp);
    let middle = seconds.len() / 2;
    0.5 * (seconds[middle] + seconds[(seconds.len() - 1) / 2])
}

/// Print `report` and write it to `<target>/tmp/<bench>/timing.json`.
pub fn write(bench: &str, report: &serde_json::Value) {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join(bench);
    std::fs::create_dir_all(&folder).expect("the folder of the bench");
    let file = folder.join("timing.json");
    let text = serde_json::to_string_pretty(report).expect("numbers and names");
    std::fs::write(&file, format!("{text}\n")).expect("timing.json");
    println!("{text}\nwritten to {}", file.display());
}
