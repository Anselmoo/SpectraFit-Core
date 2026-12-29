//! What each operator does to the sum of its inputs.

use spectrafit_models::{kernel, KernelArgs, Model, Tangent};
use spectrafit_types::{BroadenKernel, EnergyAxis, ModelTypeStr, OperatorKind, OperatorSpec};

/// The weights `w` of a sum over a kernel and their derivatives over the parameters.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Weights {
    pub(super) values: Vec<f64>,
    /// One vector per parameter of the operator.
    pub(super) derivatives: Vec<Vec<f64>>,
}

/// How an operator makes its curve.
pub(super) enum Rule {
    /// The convolution with a line shape of the models, of height 1 at 0.
    Line(Box<dyn Model>),
    /// The convolution with given weights.
    Table(Vec<f64>),
    /// `k` times the running integral over the inputs.
    Shirley { binding: bool },
    /// The integral over the inputs with the universal loss function.
    Tougaard { binding: bool },
}

/// The model with the shape of `kernel`, whose parameters are an amplitude, a centre and those of
/// the operator.
pub(super) fn line_shape(kernel: BroadenKernel) -> Option<ModelTypeStr> {
    match kernel {
        BroadenKernel::Gaussian => Some(ModelTypeStr::Gaussian),
        BroadenKernel::Lorentzian => Some(ModelTypeStr::Lorentzian),
        BroadenKernel::Voigt => Some(ModelTypeStr::TrueVoigt),
        BroadenKernel::Tabulated => None,
    }
}

/// The line shape of `spec` as a model, `None` for anything but a `broaden` with parameters.
pub(super) fn line_model(spec: &OperatorSpec) -> Option<Box<dyn Model>> {
    let shape = spec.kernel.and_then(line_shape);
    let shape = shape.filter(|_| spec.kind == OperatorKind::Broaden)?;
    kernel(&shape, &KernelArgs::default()).ok()
}

impl Rule {
    /// The rule of an operator that passed [`operator_problems`](super::operator_problems).
    pub(super) fn of(spec: &OperatorSpec) -> Self {
        let binding = spec.energy_axis == Some(EnergyAxis::Binding);
        match spec.kind {
            OperatorKind::Broaden => match line_model(spec) {
                Some(model) => Self::Line(model),
                None => Self::Table(normalised(spec.table.clone().unwrap_or_default())),
            },
            OperatorKind::Shirley => Self::Shirley { binding },
            OperatorKind::Tougaard => Self::Tougaard { binding },
        }
    }

    /// The weights of the sum over `n_points` values of the kernel, at `params`.
    pub(super) fn weights(&self, params: &[f64], step: f64, n_points: usize) -> Weights {
        match self {
            Self::Line(model) => line_weights(model.as_ref(), params, step, n_points),
            Self::Table(table) => Weights {
                values: table.clone(),
                derivatives: Vec::new(),
            },
            Self::Shirley { .. } => Weights {
                values: Vec::new(),
                derivatives: Vec::new(),
            },
            Self::Tougaard { .. } => loss_weights(params, step, n_points),
        }
    }
}

/// `values` divided by their sum.
fn normalised(mut values: Vec<f64>) -> Vec<f64> {
    let total: f64 = values.iter().sum();
    for value in &mut values {
        *value /= total;
    }
    values
}

/// `w_j = k(j·step) / Σ k` for `j` from `−M` to `M`, with `n_points = 2·M + 1`.
///
/// Dividing by the sum keeps the area of the curve, whatever the kernel loses beyond its ends, and
/// makes the kernel a single 1 when it is narrower than the step. Its derivative is
/// `(∂k_j − w_j·Σ ∂k) / Σ k`. The height of the model cancels in both.
fn line_weights(model: &dyn Model, params: &[f64], step: f64, n_points: usize) -> Weights {
    let half = (n_points / 2) as f64;
    let shifts: Vec<f64> = (0..n_points).map(|k| (k as f64 - half) * step).collect();
    let all: Vec<f64> = [1.0, 0.0].iter().chain(params).copied().collect();
    let mut values = vec![0.0; n_points];
    model.eval_slice_into(&shifts, &all, &mut values);
    let mut tangents = vec![Tangent::Unit; all.len()];
    tangents[..2].fill(Tangent::Zero);
    let mut partials = vec![0.0; n_points * all.len()];
    model.jac_slice_into(&shifts, &all, &tangents, &mut partials);

    let total: f64 = values.iter().sum();
    let values: Vec<f64> = values.iter().map(|k| k / total).collect();
    let derivatives = (2..all.len())
        .map(|p| {
            let column = partials.iter().skip(p).step_by(all.len());
            let change: f64 = column.clone().sum();
            let each = column.zip(&values);
            each.map(|(dk, w)| (dk - w * change) / total).collect()
        })
        .collect();
    Weights {
        values,
        derivatives,
    }
}

/// The weights of the trapezoidal rule for the loss function `b·T / (c + T²)²` at the losses
/// `T = m·step`, the largest loss first so that the sum is a convolution. The value at `T = 0` is 0; the
/// half weight at the other end is put on the inputs, since it does not move with the point.
fn loss_weights(params: &[f64], step: f64, n_points: usize) -> Weights {
    let (b, c) = (params[0], params[1]);
    let losses = (0..n_points).rev().map(|m| m as f64 * step);
    let mut of_b = Vec::with_capacity(n_points);
    let mut of_c = Vec::with_capacity(n_points);
    for t in losses {
        let d = c + t * t;
        let shape = if t == 0.0 { 0.0 } else { step * t / (d * d) };
        of_b.push(shape);
        of_c.push(if t == 0.0 { 0.0 } else { -2.0 * b * shape / d });
    }
    Weights {
        values: of_b.iter().map(|shape| b * shape).collect(),
        derivatives: vec![of_b, of_c],
    }
}
