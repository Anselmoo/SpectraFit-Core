//! The two entry points and the link to `diffsol`.

use std::cell::Cell;

use diffsol::error::{DiffsolError, OdeSolverError};
use diffsol::{
    NalgebraContext, NalgebraLU, NalgebraMat, NalgebraVec, OdeBuilder, OdeEquations,
    OdeSolverMethod, OdeSolverStopReason, Vector, VectorHost,
};

use crate::{OdeError, OdeOptions, OdeSolution, OdeSystem};

type Matrix = NalgebraMat<f64>;
type Column = NalgebraVec<f64>;
type Lu = NalgebraLU<f64>;

/// Name of the integrator, for reports that say how a curve was computed.
pub const SOLVER_ID: &str = "diffsol-bdf";

/// Smallest step, as a fraction of the time span. Only a guard against endless
/// shrinking: `diffsol` has an absolute default, which rules out short time units.
const MIN_STEP_OF_SPAN: f64 = 1e-30;

/// Solves for the states at `times`.
///
/// `times` must not decrease and must not lie before `options.t0`; a time may
/// repeat. Values between two steps come from the interpolation polynomial of the
/// method, which has the order of the step.
///
/// # Errors
/// [`OdeError`] says which input is wrong or why the integration stopped. There is
/// no partial result.
pub fn solve(
    system: &dyn OdeSystem,
    parameters: &[f64],
    times: &[f64],
    options: &OdeOptions,
) -> Result<OdeSolution, OdeError> {
    run(system, parameters, times, options, false)
}

/// Solves for the states and for `∂y/∂p` of every parameter at `times`.
///
/// The sensitivities take part in the choice of the step size. The states can
/// therefore differ from those of [`solve`] within the tolerances.
///
/// # Errors
/// As for [`solve`].
pub fn solve_with_sensitivities(
    system: &dyn OdeSystem,
    parameters: &[f64],
    times: &[f64],
    options: &OdeOptions,
) -> Result<OdeSolution, OdeError> {
    run(system, parameters, times, options, true)
}

/// Calls the equations and remembers the first time at which a value was not finite.
///
/// The integrator sees the parameters only as `q_j = p_j / scale_j`, so that every
/// sensitivity it controls has the unit of the state. The scales do not follow a
/// parameter to zero: the control would lose its sensitivity on the way.
struct Equations<'a> {
    system: &'a dyn OdeSystem,
    parameters: &'a [f64],
    scales: Vec<f64>,
    not_finite: Cell<Option<f64>>,
}

impl Equations<'_> {
    fn write(&self, t: f64, out: &mut [f64], f: impl FnOnce(&mut [f64])) {
        out.fill(0.0);
        f(out);
        if self.not_finite.get().is_none() && out.iter().any(|x| !x.is_finite()) {
            self.not_finite.set(Some(t));
        }
    }

    /// The direction `v`, given for `q`, as a direction of `p`.
    fn unscaled(&self, v: &[f64]) -> Vec<f64> {
        v.iter().zip(&self.scales).map(|(v, s)| v * s).collect()
    }
}

fn check_input(
    system: &dyn OdeSystem,
    parameters: &[f64],
    times: &[f64],
    t0: f64,
) -> Result<(), OdeError> {
    let wrong = |what: String| Err(OdeError::InvalidInput(what));
    if system.n_states() == 0 {
        return wrong("the system has no states".to_owned());
    }
    if parameters.len() != system.n_parameters() {
        return wrong(format!(
            "{} parameters given, the system has {}",
            parameters.len(),
            system.n_parameters()
        ));
    }
    if let Some(bad) = parameters.iter().find(|p| !p.is_finite()) {
        return wrong(format!("a parameter is {bad}"));
    }
    if let Some(bad) = times.iter().find(|t| !t.is_finite()) {
        return wrong(format!("an output time is {bad}"));
    }
    if let Some(first) = times.first().filter(|t| **t < t0) {
        return wrong(format!("the output time {first} lies before t0 = {t0}"));
    }
    if let Some(pair) = times.windows(2).find(|pair| pair[1] < pair[0]) {
        return wrong(format!("the output time {} follows {}", pair[1], pair[0]));
    }
    Ok(())
}

fn run(
    system: &dyn OdeSystem,
    parameters: &[f64],
    times: &[f64],
    options: &OdeOptions,
    sensitivities: bool,
) -> Result<OdeSolution, OdeError> {
    let n = system.n_states();
    let m = parameters.len();
    let t0 = options.t0;
    let atol = options.checked_atol(n)?;
    check_input(system, parameters, times, t0)?;

    let equations = Equations {
        system,
        parameters,
        scales: options.checked_scales(parameters)?,
        not_finite: Cell::new(None),
    };

    // Output at t0 is the initial state itself; the integrator only sees later times.
    let at_start = times.iter().take_while(|t| **t == t0).count();
    let later = &times[at_start..];
    let mut out = OdeSolution {
        n_states: n,
        n_parameters: m,
        states: Vec::with_capacity(times.len() * n),
        sensitivities: sensitivities.then(|| Vec::with_capacity(times.len() * n * m)),
        steps: 0,
    };
    equations.push_initial(t0, &mut out, at_start);
    if let Some(time) = equations.not_finite.get() {
        return Err(OdeError::NotFinite { time });
    }
    let Some(&end) = later.last() else {
        return Ok(out);
    };

    let (e, p) = (&equations, parameters);
    let mut problem = OdeBuilder::<Matrix>::new()
        .t0(t0)
        .rtol(options.rtol)
        .atol(atol.iter().copied())
        .sens_rtol(options.rtol)
        .sens_atol(atol)
        .p(parameters.iter().zip(&equations.scales).map(|(p, s)| p / s))
        .rhs_sens_implicit(
            |y: &Column, _q: &Column, t, out: &mut Column| {
                e.write(t, out.as_mut_slice(), |out| {
                    system.rhs(t, y.as_slice(), p, out)
                })
            },
            |y: &Column, _q: &Column, t, v: &Column, out: &mut Column| {
                e.write(t, out.as_mut_slice(), |out| {
                    system.state_jacobian_mul(t, y.as_slice(), p, v.as_slice(), out)
                })
            },
            |y: &Column, _q: &Column, t, v: &Column, out: &mut Column| {
                let v = e.unscaled(v.as_slice());
                e.write(t, out.as_mut_slice(), |out| {
                    system.parameter_jacobian_mul(t, y.as_slice(), p, &v, out)
                })
            },
        )
        .init_sens(
            |_q: &Column, t, out: &mut Column| {
                e.write(t, out.as_mut_slice(), |out| system.initial_state(p, out))
            },
            |_q: &Column, t, v: &Column, out: &mut Column| {
                let v = e.unscaled(v.as_slice());
                e.write(t, out.as_mut_slice(), |out| {
                    system.initial_state_jacobian_mul(p, &v, out)
                })
            },
            n,
        )
        .build()
        .map_err(|error| equations.explain(error))?;
    problem.ode_options.min_timestep = MIN_STEP_OF_SPAN * (end - t0);
    // `diffsol` counts these over the whole solve, so a long one would reach any
    // fixed number. Repeated failures at one time end at the smallest step.
    problem.ode_options.max_nonlinear_solver_failures = usize::MAX;

    if sensitivities && m > 0 {
        let solver = problem
            .bdf_sens::<Lu>()
            .map_err(|error| equations.explain(error))?;
        equations.march(solver, later, options.max_steps, &mut out)?;
    } else {
        let solver = problem
            .bdf::<Lu>()
            .map_err(|error| equations.explain(error))?;
        equations.march(solver, later, options.max_steps, &mut out)?;
    }
    Ok(out)
}

impl Equations<'_> {
    fn explain(&self, error: DiffsolError) -> OdeError {
        match self.not_finite.get() {
            Some(time) => OdeError::NotFinite { time },
            None => OdeError::Integration(error.to_string()),
        }
    }

    fn push_initial(&self, t0: f64, out: &mut OdeSolution, copies: usize) {
        let (system, p) = (self.system, self.parameters);
        let (n, m) = (out.n_states, out.n_parameters);
        let mut y = vec![0.0; n];
        self.write(t0, &mut y, |y| system.initial_state(p, y));
        let mut columns = vec![0.0; n * m];
        for (j, column) in columns.chunks_exact_mut(n).enumerate() {
            let mut unit = vec![0.0; m];
            unit[j] = 1.0;
            self.write(t0, column, |c| {
                system.initial_state_jacobian_mul(p, &unit, c)
            });
        }
        for _ in 0..copies {
            out.states.extend_from_slice(&y);
            if let Some(all) = out.sensitivities.as_mut() {
                all.extend_from_slice(&columns);
            }
        }
    }

    /// Steps to the last of `times` and appends the interpolated values to `out`.
    fn march<'p, E, S>(
        &self,
        mut solver: S,
        times: &[f64],
        max_steps: usize,
        out: &mut OdeSolution,
    ) -> Result<(), OdeError>
    where
        E: OdeEquations<T = f64, V = Column, M = Matrix, C = NalgebraContext> + 'p,
        S: OdeSolverMethod<'p, E>,
    {
        let Some(&end) = times.last() else {
            return Ok(());
        };
        let (n, m) = (out.n_states, out.n_parameters);
        let mut y = Column::zeros(n, NalgebraContext);
        let mut columns = vec![y.clone(); m];
        let mut pending = times;
        solver.set_stop_time(end).map_err(|error| match error {
            DiffsolError::OdeSolverError(OdeSolverError::StopTimeAtCurrentTime) => {
                let t0 = solver.state().t;
                OdeError::InvalidInput(format!(
                    "the last output time {end:e} is too close to t0 = {t0:e} for a step"
                ))
            }
            error => self.explain(error),
        })?;
        while !pending.is_empty() {
            if out.steps == max_steps {
                return Err(OdeError::TooManySteps {
                    time: solver.state().t,
                    steps: out.steps,
                });
            }
            let before = solver.state().t;
            let reason = solver.step().map_err(|error| self.explain(error))?;
            out.steps += 1;
            let reached = solver.state().t;
            // The last step can miss `end` by rounding, so it takes all that is left.
            let done = matches!(reason, OdeSolverStopReason::TstopReached);
            if reached <= before && !done {
                // The step is below the resolution of the time: a pole, or a
                // region the equations do not allow.
                return Err(match self.not_finite.get() {
                    Some(time) => OdeError::NotFinite { time },
                    None => OdeError::Integration(format!("no step possible at t = {reached}")),
                });
            }
            while let Some(&t) = pending.first().filter(|t| done || **t <= reached) {
                let t = t.min(reached);
                solver
                    .interpolate_inplace(t, &mut y)
                    .map_err(|error| self.explain(error))?;
                out.states.extend_from_slice(y.as_slice());
                if let Some(all) = out.sensitivities.as_mut().filter(|_| m > 0) {
                    solver
                        .interpolate_sens_inplace(t, &mut columns)
                        .map_err(|error| self.explain(error))?;
                    for (column, scale) in columns.iter().zip(&self.scales) {
                        all.extend(column.as_slice().iter().map(|s| s / scale));
                    }
                }
                pending = &pending[1..];
            }
        }
        let sensitivities = out.sensitivities.iter().flatten();
        if out
            .states
            .iter()
            .chain(sensitivities)
            .any(|x| !x.is_finite())
        {
            return Err(OdeError::NotFinite { time: end });
        }
        Ok(())
    }
}
