//! Graphs, options and simulated data for the fits of large data.

#![allow(dead_code)] // each test binary uses a part

use spectrafit_types::{
    FitGraphSpec, FitOptionsSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec,
};

pub fn free(value: f64) -> ParameterSpec {
    ParameterSpec {
        value,
        min: f64::NEG_INFINITY,
        max: f64::INFINITY,
        vary: true,
        expr: None,
        scale: None,
    }
}

pub fn held(value: f64) -> ParameterSpec {
    ParameterSpec {
        vary: false,
        ..free(value)
    }
}

pub fn node(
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

/// A Gaussian of `(height, center, width)`, all free.
pub fn gaussian(id: &str, dataset: Option<usize>, [a, c, s]: [f64; 3]) -> ModelNodeSpec {
    let values = [
        ("amplitude", free(a)),
        ("center", free(c)),
        ("sigma", free(s)),
    ];
    node(id, ModelTypeStr::Gaussian, dataset, &values)
}

pub fn graph(nodes: Vec<ModelNodeSpec>) -> FitGraphSpec {
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.2".into(),
        nodes,
        expr_edges: Vec::new(),
    }
}

pub fn dataset(x: Vec<f64>, y: Vec<f64>, sigma: Option<Vec<f64>>) -> MeasurementSpec {
    MeasurementSpec {
        schema_version: None,
        x: vec![x],
        y,
        sigma,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

pub fn options(solver: &str, jacobian_mode: &str) -> FitOptionsSpec {
    let json = format!(
        r#"{{"schema_version":"0.2","solver":"{solver}","max_iterations":200,"tolerance":1e-12,
            "jacobian_mode":"{jacobian_mode}"}}"#
    );
    serde_json::from_str(&json).expect("options")
}

pub fn grid(n: usize, from: f64, to: f64) -> Vec<f64> {
    let step = (to - from) / (n - 1) as f64;
    (0..n).map(|i| from + step * i as f64).collect()
}

pub fn peak(x: f64, [a, c, s]: [f64; 3]) -> f64 {
    a * (-0.5 * ((x - c) / s).powi(2)).exp()
}

/// Standard normal numbers: SplitMix64 (Steele, Lea and Flood 2014) through the transform of Box and Muller.
pub struct Normal(pub u64);

impl Normal {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn draw(&mut self) -> f64 {
        let (u, v) = (1.0 - self.unit(), self.unit());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// `f` in a pool of `threads` threads.
pub fn in_pool<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
    pool.expect("a thread pool").install(f)
}

/// Three peaks and the height of a step in all datasets, ten parameters, and one peak on a line in each dataset, five
/// of its own.
pub fn global_fit(datasets: usize, points: usize) -> (FitGraphSpec, Vec<MeasurementSpec>) {
    let common = [[3.0, -6.0, 0.6], [2.0, 5.5, 0.8], [2.5, 1.5, 0.5]];
    let start = |[a, c, s]: [f64; 3]| [1.04 * a, c + 0.03, 1.04 * s];
    let own = |d: usize| {
        let phase = d as f64;
        let peak = [
            1.5 + 0.5 * (0.9 * phase).sin(),
            -2.0 + 0.4 * (0.5 * phase).cos(),
            0.7,
        ];
        (
            peak,
            0.02 + 0.01 * phase.sin(),
            1.0 + 0.3 * (1.3 * phase).cos(),
        )
    };
    let shared = common.iter().enumerate();
    let mut nodes: Vec<_> = shared
        .map(|(k, &p)| gaussian(&format!("all{k}"), None, start(p)))
        .collect();
    let step = [
        ("amplitude", free(1.1)),
        ("center", held(3.5)),
        ("sigma", held(0.6)),
    ];
    nodes.push(node("step", ModelTypeStr::ArctanStep, None, &step));
    let x = grid(points, -10.0, 10.0);
    let mut noise = Normal(29);
    let mut data = Vec::with_capacity(datasets);
    for d in 0..datasets {
        let (p, slope, offset) = own(d);
        nodes.push(gaussian(&format!("own{d}"), Some(d), start(p)));
        let line = [
            ("slope", free(0.8 * slope)),
            ("intercept", free(0.9 * offset)),
        ];
        nodes.push(node(
            &format!("line{d}"),
            ModelTypeStr::Linear,
            Some(d),
            &line,
        ));
        let curve = |x: f64| {
            let peaks = common.iter().map(|&p| peak(x, p)).sum::<f64>() + peak(x, p);
            let step = 0.5 + ((x - 3.5) / 0.6).atan() / std::f64::consts::PI;
            peaks + step + slope * x + offset
        };
        let y = x.iter().map(|&x| curve(x) + 0.02 * noise.draw()).collect();
        data.push(dataset(x.clone(), y, None));
    }
    (graph(nodes), data)
}
