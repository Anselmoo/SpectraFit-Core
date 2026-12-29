//! The tie behind a fit that found no step to a lower misfit.
//!
//! A trial point at which a tie has no value costs `+∞`, and the solver shortens its step. A tie that overflows
//! at every step away from the accepted point is therefore rejected until the step no longer moves a
//! parameter. That last trial is the accepted point itself, every tie evaluates there, and the fit ends as
//! `no_improvement_possible`, which says nothing about the tie.
//!
//! The solver keeps the last failure since its last accepted step
//! ([`LmProblem::rejecting_tie`](crate::lm_problem::LmProblem::rejecting_tie)). [`Fitted`] carries it beside the result of
//! the run it belongs to, so that whichever run a loop or a search picks comes with its own.
//! [`Fitted::named`] adds it to the message as the last step of [`crate::fit`], when nothing decides on
//! `success` or `termination` any more: until then every check sees the message without it.

use std::ops::{Deref, DerefMut};

use spectrafit_graph::TieFailure;
use spectrafit_types::{FitResultSpec, TerminationKind, TerminationReason};

/// The result of a solver run with the tie that rejected its trials. It reads and changes like the result.
#[derive(Debug, Clone)]
pub(crate) struct Fitted {
    result: FitResultSpec,
    /// The last tie that failed at a trial after the last accepted step, `None` when none did.
    tie: Option<TieFailure>,
}

impl Fitted {
    /// `result` of a run that ended with this record.
    pub(crate) fn new(result: FitResultSpec, tie: Option<TieFailure>) -> Self {
        Self { result, tie }
    }

    /// The final result. Where it is no success, its termination is `no_improvement` and the key of its message, the
    /// text before the first `;`, is `no_improvement_possible`, a tie that rejected a trial is named after everything
    /// else in the message: `<message>; tie_not_evaluable (at least one trial step was rejected: the tie of
    /// '<target>' cannot be evaluated: <cause>)`.
    ///
    /// The note states what happened and not why the fit ended, since one failing trial among others is enough for it.
    /// Another key is the reason of a check that took the success back, such as a collapsed peak, and gets no note.
    pub(crate) fn named(self) -> FitResultSpec {
        let Self { mut result, tie } = self;
        let key = TerminationReason::NoImprovementPossible.as_str();
        let stuck = !result.success
            && result.termination == Some(TerminationKind::NoImprovement)
            && result.message.split(';').next() == Some(key);
        if let Some(tie) = tie.filter(|_| stuck) {
            let note = format!("; tie_not_evaluable (at least one trial step was rejected: {tie})");
            result.message.push_str(&note);
        }
        result
    }
}

/// A result of a solver that has no trials at which a tie can fail.
impl From<FitResultSpec> for Fitted {
    fn from(result: FitResultSpec) -> Self {
        Self::new(result, None)
    }
}

impl Deref for Fitted {
    type Target = FitResultSpec;

    fn deref(&self) -> &FitResultSpec {
        &self.result
    }
}

impl DerefMut for Fitted {
    fn deref_mut(&mut self) -> &mut FitResultSpec {
        &mut self.result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spectrafit_types::{ExprEdge, FitGraphSpec, FitOptionsSpec, MeasurementSpec};

    /// Infinite off the integers of `k.c`, 0 on them.
    const OFF_INTEGERS: &str =
        "((k.c - ((k.c + 4503599627370496) - 4503599627370496)) * 1e308 * 1e308)";

    /// Two peaks on a level of 0.3 with `b.sigma = a.sigma + <OFF_INTEGERS>`. Every value but that of the level
    /// starts at the solution, and the level at the integer 1, which no step can leave.
    fn stuck() -> (FitGraphSpec, MeasurementSpec) {
        let peak = |id: &str, center: f64| {
            serde_json::json!({"id": id, "model_type": "gaussian", "parameters": {
                "amplitude": {"value": 2.0, "min": null, "max": null, "vary": true},
                "center": {"value": center, "min": null, "max": null, "vary": true},
                "sigma": {"value": 0.8, "min": 0.05, "max": null, "vary": true},
            }})
        };
        let level = serde_json::json!({"id": "k", "model_type": "constant", "parameters": {
            "c": {"value": 1.0, "min": null, "max": null, "vary": true},
        }});
        let mut graph: FitGraphSpec = serde_json::from_value(serde_json::json!({
            "schema_version": "0.1", "nodes": [peak("a", -1.5), peak("b", 1.5), level], "expr_edges": [],
        }))
        .expect("graph");
        graph.expr_edges.push(ExprEdge {
            target_node: "b".into(),
            target_param: "sigma".into(),
            expression: format!("a.sigma + {OFF_INTEGERS}"),
        });
        let x: Vec<f64> = (0..81).map(|i| -6.0 + 0.15 * f64::from(i)).collect();
        let bell = |x: f64, center: f64| 2.0 * (-0.5 * ((x - center) / 0.8_f64).powi(2)).exp();
        let y: Vec<f64> = x
            .iter()
            .map(|&x| bell(x, -1.5) + bell(x, 1.5) + 0.3)
            .collect();
        let data = serde_json::from_value(serde_json::json!({"x": [x], "y": y})).expect("data");
        (graph, data)
    }

    const NOTE: &str =
        "; tie_not_evaluable (at least one trial step was rejected: the tie of 'b.sigma' cannot be \
                        evaluated: its value is infinite)";

    /// Only a failure that ended as `no_improvement`, with that key, names the tie that rejected a trial.
    ///
    /// | success | termination      | a tie failed | key                 | named |
    /// |---------|------------------|--------------|---------------------|-------|
    /// | no      | no_improvement   | yes          | its own             | yes   |
    /// | no      | no_improvement   | yes          | its own, and a note | yes   |
    /// | no      | no_improvement   | yes          | another             | no    |
    /// | no      | no_improvement   | no           | its own             | no    |
    /// | yes     | no_improvement   | yes          | its own             | no    |
    /// | no      | any other, none  | yes          | its own             | no    |
    /// | yes     | any other        | yes          | its own             | no    |
    #[test]
    fn only_a_fit_without_a_better_step_names_the_tie() {
        use TerminationKind as T;
        let (graph, data) = stuck();
        let result = crate::fit(&graph, vec![data], &FitOptionsSpec::default()).expect("fit");
        let tie = TieFailure {
            target: "b.sigma".into(),
            cause: "its value is infinite".into(),
        };
        let own = "no_improvement_possible";
        let noted =
            "no_improvement_possible; rank_deficient (numerical rank 1 of 2 free parameters)";
        let collapsed = "degenerate_fit (r2=-1.019e-8 < 0, peak amplitude collapsed)";
        let in_front = "lost_dataset (dataset 1: r2=0); no_improvement_possible";
        let longer = "no_improvement_possible_here";
        for (success, termination, failed, message, named) in [
            (false, Some(T::NoImprovement), true, own, true),
            (false, Some(T::NoImprovement), true, noted, true),
            (false, Some(T::NoImprovement), true, collapsed, false),
            (false, Some(T::NoImprovement), true, in_front, false),
            (false, Some(T::NoImprovement), true, longer, false),
            (false, Some(T::NoImprovement), false, own, false),
            (true, Some(T::NoImprovement), true, own, false),
            (false, Some(T::NumericalError), true, own, false),
            (false, Some(T::BudgetExhausted), true, own, false),
            (false, Some(T::NotConverged), true, own, false),
            (false, Some(T::ConvergedXtol), true, own, false),
            (false, None, true, own, false),
            (true, Some(T::ConvergedFtol), true, own, false),
        ] {
            let mut result = result.clone();
            (result.success, result.termination) = (success, termination);
            result.message = message.into();
            let fitted = Fitted::new(result, failed.then(|| tie.clone())).named();
            let note = if named { NOTE } else { "" };
            assert_eq!(
                fitted.message,
                format!("{message}{note}"),
                "{success}, {termination:?}, {failed}"
            );
            assert_eq!((fitted.success, fitted.termination), (success, termination));
        }
    }

    /// The key comes first, then a tied parameter outside its limits, then the rank, and the tie that has no
    /// value last. `z` is a peak of height 0, whose centre the data say nothing about.
    #[test]
    fn the_notes_of_a_message_have_one_order() {
        let (mut graph, data) = stuck();
        let mut flat = graph.nodes[0].clone();
        flat.id = "z".into();
        for (name, parameter) in &mut flat.parameters {
            parameter.vary = name == "center";
        }
        flat.parameters
            .get_mut("amplitude")
            .expect("a height")
            .value = 0.0;
        graph.nodes.push(flat);
        graph.nodes[1]
            .parameters
            .get_mut("sigma")
            .expect("a width")
            .max = 0.5;
        let result = crate::fit(&graph, vec![data], &FitOptionsSpec::default()).expect("fit");
        let want = format!(
            "no_improvement_possible; tied_outside_limits (b.sigma=8e-1 is outside its max of 5e-1); \
             rank_deficient (numerical rank 6 of 7 free parameters){NOTE}"
        );
        assert_eq!(result.message, want);
    }

    /// `lm-legacy` names such a tie as the reason of its end and gets no second note.
    #[test]
    fn lm_legacy_keeps_its_own_message() {
        let (graph, data) = stuck();
        let options = FitOptionsSpec {
            solver: "lm-legacy".into(),
            ..FitOptionsSpec::default()
        };
        let result = crate::fit(&graph, vec![data], &options).expect("fit");
        assert_eq!(result.termination, Some(TerminationKind::NumericalError));
        let want = "tie_evaluation_failed: the tie of 'b.sigma' cannot be evaluated: its value is infinite; no \
                    evaluable step remained";
        assert_eq!(result.message, want);
    }
}
