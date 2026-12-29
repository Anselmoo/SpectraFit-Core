//! A kernel that does not say where its derivative comes from.
#![allow(dead_code)]
use spectrafit_models::{Model, Partials};

struct Line;

impl Model for Line {
    fn eval(&self, x: &[f64], p: &[f64]) -> f64 {
        p[0] * x[0]
    }
    fn jacobian_into(&self, x: &[f64], _p: &[f64], out: &mut Partials<'_>) {
        out.set(0, || x[0]);
    }
    fn feature_scales(&self, _p: &[f64]) -> Vec<f64> {
        vec![1.0]
    }
    fn linear_reach(&self, _p: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        vec![Some(1.0)]
    }
    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec!["slope".into()]
    }
}

fn main() {}
