//! The result of one solve.

/// States, and sensitivities if they were asked for, at the output times.
#[derive(Debug, Clone, PartialEq)]
pub struct OdeSolution {
    pub(crate) n_states: usize,
    pub(crate) n_parameters: usize,
    pub(crate) states: Vec<f64>,
    pub(crate) sensitivities: Option<Vec<f64>>,
    pub(crate) steps: usize,
}

impl OdeSolution {
    /// `y` at the output time with index `time`.
    ///
    /// # Panics
    /// If `time` is not the index of an output time.
    pub fn state(&self, time: usize) -> &[f64] {
        &self.states[time * self.n_states..][..self.n_states]
    }

    /// `∂y/∂p_j` for `j = parameter` at the output time with index `time`.
    ///
    /// # Panics
    /// If an index is out of range, or if the solution comes from
    /// [`solve`](crate::solve), which computes no sensitivities.
    pub fn sensitivity(&self, time: usize, parameter: usize) -> &[f64] {
        assert!(parameter < self.n_parameters, "no parameter {parameter}");
        let all = self.sensitivities.as_deref().unwrap_or(&[]);
        &all[(time * self.n_parameters + parameter) * self.n_states..][..self.n_states]
    }

    /// Whether the solution holds sensitivities.
    pub fn has_sensitivities(&self) -> bool {
        self.sensitivities.is_some()
    }

    /// Accepted steps of the integrator.
    pub fn steps(&self) -> usize {
        self.steps
    }
}
