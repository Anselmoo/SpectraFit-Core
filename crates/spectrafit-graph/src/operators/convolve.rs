//! The sum over a kernel, directly and by Fourier transform.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use spectrafit_types::CoreError;

use super::kernel::Weights;
use super::DIRECT_POINTS;

/// `out[i] = Σ_k w[k] · input[i + K − 1 − k]` over the `K` weights: the part of the convolution in
/// which the whole kernel lies on the input, whose length is that of `out` plus `K − 1`.
pub(super) fn direct(weights: &[f64], input: &[f64], out: &mut [f64]) {
    debug_assert_eq!(input.len() + 1, out.len() + weights.len());
    for (slot, window) in out.iter_mut().zip(input.windows(weights.len())) {
        let terms = weights.iter().zip(window.iter().rev());
        *slot = terms.map(|(w, f)| w * f).sum();
    }
}

/// The smallest length of at least `n` whose only prime factors are 2, 3 and 5.
fn fast_length(n: usize) -> usize {
    let mut best = n.next_power_of_two();
    let mut fives = 1;
    while fives < best {
        let mut threes = fives;
        while threes < best {
            let twos = n.div_ceil(threes).next_power_of_two();
            best = best.min(threes * twos);
            threes *= 3;
        }
        fives *= 5;
    }
    best
}

type Spectrum = Vec<Complex<f64>>;

/// The Fourier transform of one length and its inverse, with their tables.
struct Plan {
    length: usize,
    forward: Arc<dyn RealToComplex<f64>>,
    inverse: Arc<dyn ComplexToReal<f64>>,
}

impl Plan {
    /// Every length has a planner of its own, so a plan does not depend on those made before it.
    fn new(length: usize) -> Self {
        let mut planner = RealFftPlanner::<f64>::new();
        Self {
            length,
            forward: planner.plan_fft_forward(length),
            inverse: planner.plan_fft_inverse(length),
        }
    }
}

/// The plans that the kernels of a graph use now, one per length. The tables of a plan can take more memory than a
/// kernel, and the kernels of all datasets of one size need the same ones. A plan goes with its last kernel.
#[derive(Default)]
pub(super) struct Plans(Mutex<Vec<Weak<Plan>>>);

impl Plans {
    /// The plan for `length`, made when no kernel holds one.
    fn get(&self, length: usize) -> Arc<Plan> {
        let mut held = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(plan) = held
            .iter()
            .filter_map(Weak::upgrade)
            .find(|plan| plan.length == length)
        {
            return plan;
        }
        let made = Arc::new(Plan::new(length));
        held.retain(|plan| plan.strong_count() > 0);
        held.push(Arc::downgrade(&made));
        made
    }
}

/// The transforms of one kernel for inputs of one length.
struct Transformed {
    n_input: usize,
    plan: Arc<Plan>,
    values: Spectrum,
    /// Calculated when the first derivative is asked for.
    derivatives: OnceLock<Result<Vec<Spectrum>, String>>,
}

fn failed(e: impl std::fmt::Display) -> CoreError {
    CoreError::Eval(format!("the Fourier transform of an operator failed: {e}"))
}

impl Transformed {
    /// The transforms for inputs of `n_input` values. That length is enough: what wraps around
    /// lands on the points where the kernel hangs over the ends of the input, which nobody reads.
    fn new(weights: &Weights, n_input: usize, plans: &Plans) -> Result<Self, CoreError> {
        let plan = plans.get(fast_length(n_input));
        let values = transform(&plan, &weights.values)?;
        Ok(Self {
            n_input,
            plan,
            values,
            derivatives: OnceLock::new(),
        })
    }

    fn derivatives(&self, weights: &Weights) -> Result<&[Spectrum], CoreError> {
        let of = || {
            let each = weights.derivatives.iter();
            each.map(|d| transform(&self.plan, d))
                .collect::<Result<_, _>>()
                .map_err(|e| e.to_string())
        };
        let made = self.derivatives.get_or_init(of);
        made.as_deref().map_err(|e| CoreError::Eval(e.clone()))
    }

    /// The product of two transforms, back in `x`, from the first point with the whole kernel on
    /// the input.
    fn product(
        &self,
        kernel: &[Complex<f64>],
        input: &[Complex<f64>],
        first: usize,
        out: &mut [f64],
    ) -> Result<(), CoreError> {
        let mut spectrum: Spectrum = kernel.iter().zip(input).map(|(k, f)| k * f).collect();
        // Real in exact arithmetic, and the inverse transform insists on it.
        spectrum[0].im = 0.0;
        if self.plan.length.is_multiple_of(2) {
            if let Some(last) = spectrum.last_mut() {
                last.im = 0.0;
            }
        }
        let inverse = &self.plan.inverse;
        let mut full = inverse.make_output_vec();
        inverse.process(&mut spectrum, &mut full).map_err(failed)?;
        for (slot, value) in out.iter_mut().zip(&full[first..]) {
            *slot = value / self.plan.length as f64;
        }
        Ok(())
    }
}

/// The transform of `values` with zeros after them.
fn transform(plan: &Plan, values: &[f64]) -> Result<Spectrum, CoreError> {
    let mut padded = values.to_vec();
    padded.resize(plan.length, 0.0);
    let mut spectrum = plan.forward.make_output_vec();
    plan.forward
        .process(&mut padded, &mut spectrum)
        .map_err(failed)?;
    Ok(spectrum)
}

/// A kernel at fixed parameters.
pub(super) struct Kernel {
    pub(super) weights: Weights,
    /// `None` for a kernel that is summed directly.
    transformed: Option<Transformed>,
}

impl Kernel {
    /// Prepare `weights` for inputs of `n_input` values. The path depends on the length of the
    /// kernel alone, but for a single point, which is one sum.
    pub(super) fn new(weights: Weights, n_input: usize, plans: &Plans) -> Result<Self, CoreError> {
        let n = weights.values.len();
        let by_transform = n > DIRECT_POINTS && n_input > n;
        let transformed = by_transform.then(|| Transformed::new(&weights, n_input, plans));
        Ok(Self {
            transformed: transformed.transpose()?,
            weights,
        })
    }

    /// The convolution of `input`, and its derivative over each parameter in `wanted`.
    pub(super) fn apply(&self, input: &[f64], wanted: &[usize]) -> Result<Convolved, CoreError> {
        let n = (input.len() + 1).saturating_sub(self.weights.values.len());
        let mut value = vec![0.0; n];
        let mut derivatives = vec![vec![0.0; n]; wanted.len()];
        match &self.transformed {
            None => {
                direct(&self.weights.values, input, &mut value);
                for (out, &p) in derivatives.iter_mut().zip(wanted) {
                    direct(&self.weights.derivatives[p], input, out);
                }
            }
            Some(t) => {
                let first = self.weights.values.len() - 1;
                let spectrum = transform(&t.plan, input)?;
                t.product(&t.values, &spectrum, first, &mut value)?;
                for (out, &p) in derivatives.iter_mut().zip(wanted) {
                    let kernel = &t.derivatives(&self.weights)?[p];
                    t.product(kernel, &spectrum, first, out)?;
                }
            }
        }
        Ok(Convolved { value, derivatives })
    }
}

/// The result of [`Kernel::apply`].
pub(super) struct Convolved {
    pub(super) value: Vec<f64>,
    pub(super) derivatives: Vec<Vec<f64>>,
}

/// What a kernel was calculated for: its parameters bit by bit, its length and that of the input.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Key {
    params: Vec<u64>,
    n_points: usize,
    n_input: usize,
}

/// Most kernels kept for one set of parameters: an operator inside others is asked for a few runs of
/// points of different length.
const KEPT: usize = 4;

/// The kernels of an operator at its last parameters.
#[derive(Default)]
pub(super) struct KernelCache {
    kept: Mutex<Vec<(Key, Arc<Kernel>)>>,
    spectra: AtomicUsize,
}

impl KernelCache {
    /// The kernel for `params`, made by `weights` when it is not there.
    pub(super) fn get(
        &self,
        params: &[f64],
        n_points: usize,
        n_input: usize,
        plans: &Plans,
        weights: impl FnOnce() -> Weights,
    ) -> Result<Arc<Kernel>, CoreError> {
        let key = Key {
            params: params.iter().map(|p| p.to_bits()).collect(),
            n_points,
            n_input,
        };
        let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((_, kernel)) = kept.iter().find(|(k, _)| *k == key) {
            return Ok(Arc::clone(kernel));
        }
        let made = Arc::new(Kernel::new(weights(), n_input, plans)?);
        if let Some(t) = &made.transformed {
            debug_assert_eq!(t.n_input, n_input);
            self.spectra.fetch_add(1, Ordering::Relaxed);
        }
        kept.retain(|(k, _)| k.params == key.params);
        if kept.len() >= KEPT {
            kept.remove(0);
        }
        kept.push((key, Arc::clone(&made)));
        Ok(made)
    }

    pub(super) fn spectra(&self) -> usize {
        self.spectra.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weights(n: usize) -> Weights {
        Weights {
            values: (0..n).map(|k| 1.0 / (1.0 + k as f64)).collect(),
            derivatives: Vec::new(),
        }
    }

    /// Kernels with other parameters and of other datasets share the plan of a length, and it goes with the last.
    #[test]
    fn a_length_has_one_plan_as_long_as_a_kernel_uses_it() {
        let plans = Plans::default();
        let held = || {
            plans
                .0
                .lock()
                .expect("no panic")
                .iter()
                .filter(|p| p.strong_count() > 0)
                .count()
        };
        let of = |n_input| {
            let kernel = Kernel::new(weights(65), n_input, &plans).expect("a kernel");
            kernel.transformed.expect("a transform").plan
        };
        let (a, b, other) = (of(1000), of(999), of(1001));
        assert!(Arc::ptr_eq(&a, &b));
        assert!(!Arc::ptr_eq(&a, &other));
        assert_eq!((a.length, other.length, held()), (1000, 1024, 2));
        drop((a, b));
        assert_eq!(held(), 1);
        drop(other);
        assert_eq!(of(1000).length, 1000);
        assert_eq!(plans.0.lock().expect("no panic").len(), 1);
    }

    /// Bit for bit, also after plans of other lengths that a planner could have built on.
    #[test]
    fn a_shared_plan_gives_the_bits_of_one_of_its_own() {
        let plans = Plans::default();
        let _held: Vec<_> = [120, 480, 960, 1920].map(|n| plans.get(n)).into();
        for n_input in [100, 240, 480, 961, 1920, 4000] {
            let input: Vec<f64> = (0..n_input).map(|i| (0.37 * i as f64).sin()).collect();
            let bits = |plans: &Plans| {
                let kernel = Kernel::new(weights(65), n_input, plans).expect("a kernel");
                let value = kernel.apply(&input, &[]).expect("a curve").value;
                value.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            assert_eq!(bits(&plans), bits(&Plans::default()), "{n_input}");
        }
    }

    #[test]
    fn a_fast_length_is_the_smallest_one() {
        let smooth = |mut n: usize| {
            for p in [2_usize, 3, 5] {
                while n.is_multiple_of(p) {
                    n /= p;
                }
            }
            n == 1
        };
        for n in 1..3000 {
            let expected = (n..).find(|&m| smooth(m));
            assert_eq!(Some(fast_length(n)), expected, "{n}");
        }
    }
}
