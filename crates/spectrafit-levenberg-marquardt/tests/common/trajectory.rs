//! Recorded runs of the driver and their comparison, bit for bit and to
//! rounding. Included by the tests of several crates.

/// Largest difference a parameter may show on a platform with another
/// exponential function or other SIMD kernels, relative to the length of the
/// recorded parameter vector.
///
/// To first order an error `e` of the residuals moves a step by `‖J⁺‖·‖e‖`,
/// and `‖e‖ ≤ ε·‖f‖` for model values `f` that are off by one unit in the last
/// place. The geodesic step divides the residuals by `h²/2` with `h = 0.1`, a
/// factor of 200, which gives `200·ε·‖f‖·‖J⁺‖/‖p‖`, at most 1.4e-12 at the end
/// of a recorded run. The steps in front of the end point multiply the error
/// of earlier ones; a factor of 7 is left for that.
pub(crate) const ROUNDING_RTOL: f64 = 1e-11;

/// What a run of the driver did and where it ended.
#[derive(Clone, Debug)]
pub(crate) struct Trajectory {
    /// Every point given to `set_params`; empty where a test does not log them.
    pub(crate) proposed: Vec<Vec<f64>>,
    /// The start and every accepted point.
    pub(crate) accepted: Vec<Vec<f64>>,
    pub(crate) end: Vec<f64>,
    pub(crate) cost: f64,
    pub(crate) termination: String,
    /// Iterations, residual evaluations, Jacobian evaluations.
    pub(crate) counters: [usize; 3],
}

/// 64-bit FNV-1a over f64 bit patterns, length-prefixed per vector so that
/// different splits of the same numbers hash differently.
pub(crate) fn fnv1a_vecs(vs: &[Vec<f64>]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |w: u64| {
        for b in w.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for v in vs {
        eat(v.len() as u64);
        for x in v {
            eat(x.to_bits());
        }
    }
    h
}

impl Trajectory {
    /// The points of the run as fixture lines: `<name> <p|a> <bits> <bits> …`,
    /// `p` for a proposed and `a` for an accepted point.
    pub(crate) fn fixture_lines(&self, name: &str) -> String {
        let line = |kind: &str, v: &Vec<f64>| {
            let bits: Vec<String> = v.iter().map(|x| format!("{:016x}", x.to_bits())).collect();
            format!("{name} {kind} {}\n", bits.join(" "))
        };
        let proposed = self.proposed.iter().map(|v| line("p", v));
        proposed
            .chain(self.accepted.iter().map(|v| line("a", v)))
            .collect()
    }

    /// Every difference to `other` in the bits of a number, in the
    /// termination or in a counter.
    pub(crate) fn bit_differences(&self, other: &Self) -> Vec<String> {
        let bits = |vs: &[Vec<f64>]| -> Vec<Vec<u64>> {
            vs.iter()
                .map(|v| v.iter().map(|x| x.to_bits()).collect())
                .collect()
        };
        let ends = |t: &Self| bits(&[t.end.clone(), vec![t.cost]]);
        let mut out = self.discrete_differences(other);
        for (what, same) in [
            (
                "proposed points",
                bits(&self.proposed) == bits(&other.proposed),
            ),
            (
                "accepted points",
                bits(&self.accepted) == bits(&other.accepted),
            ),
            ("end point or cost", ends(self) == ends(other)),
        ] {
            if !same {
                out.push(format!("{what} differ in their bits"));
            }
        }
        out
    }

    /// Every difference between this recorded run and `actual` that rounding
    /// does not explain. `jac_norm` is a norm of the Jacobian at the end.
    ///
    /// * Points: [`ROUNDING_RTOL`].
    /// * Cost: the same relative limit, plus `½(‖J‖·‖Δp‖)²` for the largest
    ///   `Δp` the points may show. The second term is what remains of the cost
    ///   of an exact fit, which is rounding alone and has no digits to compare.
    /// * Termination and counters: equal, the range is 0. Every recorded run
    ///   ends on a stopping test that its last step meets with at least a tenth
    ///   of the threshold to spare and the step before misses by a factor of more
    ///   than 25, so rounding cannot add or save an iteration.
    pub(crate) fn rounding_differences(&self, actual: &Self, jac_norm: f64) -> Vec<String> {
        let mut out = self.discrete_differences(actual);
        let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let mut compare = |what: &str, want: &[f64], got: &[f64]| {
            let limit = ROUNDING_RTOL * norm(want);
            let close = |(w, g): (&f64, &f64)| (w - g).abs() <= limit;
            if want.len() != got.len() || !want.iter().zip(got).all(close) {
                out.push(format!("{what}: want {want:?}, got {got:?}"));
            }
        };
        for (what, want, got) in [
            ("proposed", &self.proposed, &actual.proposed),
            ("accepted", &self.accepted, &actual.accepted),
        ] {
            for (i, (w, g)) in want.iter().zip(got).enumerate() {
                compare(&format!("{what} point {i}"), w, g);
            }
        }
        compare("end point", &self.end, &actual.end);
        let moved = jac_norm * ROUNDING_RTOL * norm(&self.end);
        let limit = ROUNDING_RTOL * self.cost + 0.5 * moved * moved;
        // A cost that is not a number is not within the limit.
        let cost_agrees = (self.cost - actual.cost).abs() <= limit;
        if !cost_agrees {
            out.push(format!("cost: want {:e}, got {:e}", self.cost, actual.cost));
        }
        out
    }

    /// Differences in the termination, the counters and the numbers of points.
    fn discrete_differences(&self, other: &Self) -> Vec<String> {
        let facts = |t: &Self| {
            (
                t.termination.clone(),
                t.counters,
                t.proposed.len(),
                t.accepted.len(),
            )
        };
        let (want, got) = (facts(self), facts(other));
        if want == got {
            return Vec::new();
        }
        vec![format!(
            "termination, counters, numbers of points: want {want:?}, got {got:?}"
        )]
    }

    /// Asserts that [`rounding_differences`](Self::rounding_differences)
    /// accepts this run itself and refuses it with one wrong value: a relative
    /// error of 1e-9 in a parameter of the end point or of a point on the way,
    /// a cost that is wrong by 1e-9 or not a number, another termination, and
    /// each counter off by one and by far.
    pub(crate) fn assert_wrong_values_are_refused(&self, jac_norm: f64, name: &str) {
        assert!(self.rounding_differences(self, jac_norm).is_empty());
        let mut wrong: Vec<(String, Self)> = Vec::new();
        let mut add = |what: String, change: &dyn Fn(&mut Self)| {
            let mut t = self.clone();
            change(&mut t);
            wrong.push((what, t));
        };
        for i in 0..self.end.len() {
            add(format!("end[{i}]"), &|t| t.end[i] *= 1.0 + 1e-9);
            add(format!("accepted[1][{i}]"), &|t| {
                t.accepted[1][i] += 1e-9 * self.accepted[1][i].abs().max(1.0);
            });
        }
        let exact_fit = self.cost < 1e-20;
        let cost_error = if exact_fit { 1e-15 } else { 1e-9 * self.cost };
        add("cost".into(), &|t| t.cost += cost_error);
        add("cost NaN".into(), &|t| t.cost = f64::NAN);
        add("end NaN".into(), &|t| t.end[0] = f64::NAN);
        add("termination".into(), &|t| t.termination = "MaxEval".into());
        for i in 0..3 {
            add(format!("counter {i} + 1"), &|t| t.counters[i] += 1);
            add(format!("counter {i} + 50"), &|t| t.counters[i] += 50);
        }
        for (what, t) in wrong {
            assert!(
                !self.rounding_differences(&t, jac_norm).is_empty(),
                "{name}: a wrong {what} passed"
            );
        }
    }
}

/// The proposed and the accepted points of the run `name` in a fixture written
/// by [`Trajectory::fixture_lines`].
pub(crate) fn recorded_points(text: &str, name: &str) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let points = |kind: &str| -> Vec<Vec<f64>> {
        text.lines()
            .filter_map(|l| l.strip_prefix(name)?.strip_prefix(' ')?.strip_prefix(kind))
            .map(|rest| {
                rest.split_whitespace()
                    .map(|h| f64::from_bits(u64::from_str_radix(h, 16).expect("f64 bits")))
                    .collect()
            })
            .collect()
    };
    (points("p"), points("a"))
}
