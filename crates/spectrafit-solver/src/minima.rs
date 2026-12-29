//! The distinct minima among the refinements of a global search
//! ([`FitResultSpec::minima`]).
//!
//! Several candidates are refined, and many of them end in the same minimum. Two ends count as one when no
//! free parameter differs by more than a tenth of its standard error: the data could not tell them apart,
//! and an LM fit stops far closer to its minimum than that. For data without noise, whose standard errors
//! are rounding, the values and the range of the search set the smallest difference.
//!
//! Equal χ² is no such test: two equal peaks have the same curve with their names exchanged, and these are two
//! minima.

use std::collections::BTreeMap;

use spectrafit_types::{FitOptionsSpec, FitResultSpec, SearchMinimumSpec};

/// The part of a standard error below which a difference means nothing.
const OF_STDERR: f64 = 0.1;

/// The same for the size of the value.
const OF_VALUE: f64 = 1e-6;

/// The same for the range the search covers, for a value of 0.
const OF_WIDTH: f64 = 1e-9;

/// Where a refinement ended.
#[derive(Debug, Clone)]
pub(crate) struct End {
    /// Every parameter, tied ones too: a relation makes a tied parameter of one the caller calls free.
    row: SearchMinimumSpec,
    /// Value and standard error of the free parameters.
    free: Vec<(f64, Option<f64>)>,
}

impl End {
    pub(crate) fn of(result: &FitResultSpec, free_keys: &[String]) -> Self {
        let values = result.parameters.iter();
        let entry = |key: &String| result.parameters.get(key).map(|p| (p.value, p.stderr));
        Self {
            row: SearchMinimumSpec {
                parameters: values.map(|(key, p)| (key.clone(), p.value)).collect(),
                chi2: result.chi2,
            },
            free: free_keys
                .iter()
                .map(|key| entry(key).unwrap_or((f64::NAN, None)))
                .collect(),
        }
    }

    /// Whether `self` and `other` are the same minimum of a search over ranges of these `widths`.
    fn is(&self, other: &Self, widths: impl Iterator<Item = f64>) -> bool {
        let pairs = self.free.iter().zip(&other.free).zip(widths);
        let mut same = pairs.map(|((&(a, error), &(b, other_error)), width)| {
            let error = match (error, other_error) {
                (Some(a), Some(b)) => a.min(b),
                (one, other) => one.or(other).unwrap_or(0.0),
            };
            let nothing = (OF_STDERR * error)
                .max(OF_VALUE * a.abs().max(b.abs()))
                .max(OF_WIDTH * width);
            (a - b).abs() <= nothing
        });
        same.all(|same| same)
    }
}

/// `winner` and those of `others`, each with its objective, that are other minima than all before them, the
/// lowest first. Equal objectives keep their order.
pub(crate) fn distinct(
    winner: End,
    mut others: Vec<(f64, End)>,
    widths: &[f64],
) -> Vec<SearchMinimumSpec> {
    others.sort_by(|(a, _), (b, _)| a.total_cmp(b));
    let mut found = vec![winner];
    for (_, end) in others {
        if !found.iter().any(|f| f.is(&end, widths.iter().copied())) {
            found.push(end);
        }
    }
    found.into_iter().map(|end| end.row).collect()
}

/// Make the list of `result` the one the caller gets: `result` itself first, then the other minima, as many as
/// `options` ask for in all, with the parameters that are free in the graph of the caller. A list of a
/// search whose result a further fit replaced can hold that fit's minimum too; it is left out.
pub(crate) fn finish(options: &FitOptionsSpec, result: &mut FitResultSpec) {
    let Some(k) = options.de_refine_top_k else {
        return;
    };
    let keys = &result.covariance_param_order;
    let own = End::of(result, keys);
    let others = result.minima.iter().skip(1).map(|row| End {
        free: keys
            .iter()
            .map(|key| (row.parameters.get(key).copied().unwrap_or(f64::NAN), None))
            .collect(),
        row: row.clone(),
    });
    let others = others.filter(|end| !own.is(end, std::iter::repeat(0.0)));
    let free = |end: End| SearchMinimumSpec {
        parameters: keys
            .iter()
            .filter_map(|key| Some((key.clone(), *end.row.parameters.get(key)?)))
            .collect::<BTreeMap<_, _>>(),
        chi2: end.row.chi2,
    };
    let rows = std::iter::once(own.clone()).chain(others).map(free);
    result.minima = rows
        .take(usize::try_from(k).unwrap_or(usize::MAX))
        .collect();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn end(values: &[(f64, Option<f64>)], chi2: f64) -> End {
        let row = SearchMinimumSpec {
            parameters: [("a.center".to_owned(), values[0].0)].into(),
            chi2,
        };
        End {
            row,
            free: values.to_vec(),
        }
    }

    fn centres(rows: &[SearchMinimumSpec]) -> Vec<f64> {
        rows.iter().map(|row| row.parameters["a.center"]).collect()
    }

    #[test]
    fn an_end_within_a_tenth_of_a_standard_error_is_the_same_minimum() {
        let winner = end(&[(1.0, Some(0.1))], 5.0);
        let others = vec![
            (3.0, end(&[(-1.0, Some(0.1))], 6.0)),
            (2.5, end(&[(1.009, Some(0.1))], 5.0)),
            (2.6, end(&[(1.02, Some(0.1))], 5.2)),
            (3.0, end(&[(-1.005, Some(0.1))], 6.0)),
        ];
        let rows = distinct(winner, others, &[10.0]);
        assert_eq!(centres(&rows), [1.0, 1.02, -1.0]);
    }

    #[test]
    fn one_parameter_that_differs_makes_another_minimum() {
        let winner = end(&[(1.0, Some(0.1)), (2.0, Some(0.1))], 5.0);
        let other = end(&[(1.0, Some(0.1)), (3.0, Some(0.1))], 5.0);
        assert_eq!(distinct(winner, vec![(2.5, other)], &[1.0; 2]).len(), 2);
    }

    /// Standard errors of an exact fit are rounding, and so are the differences between its ends.
    #[test]
    fn rounding_makes_no_minimum_without_noise() {
        let winner = end(&[(1e-17, Some(1e-18)), (5.0, Some(1e-18))], 1e-30);
        let other = end(&[(-3e-17, None), (5.0 + 4e-15, Some(1e-18))], 2e-30);
        assert_eq!(
            distinct(winner, vec![(1e-30, other)], &[8.0, 10.0]).len(),
            1
        );
    }
}
