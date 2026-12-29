use super::*;

const REPEAT: Repeat = Repeat {
    max_iter: 50,
    tol: 1e-3,
};

fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!((a - b).abs() <= tol, "{i}: {a} against {b}");
    }
}

/// A straight line has no second difference, so it is its own smooth curve whatever the weights.
#[test]
fn a_line_is_its_own_baseline() {
    let y: Vec<f64> = (0..200).map(|i| 3.0 - 0.02 * i as f64).collect();
    close(&asls(&y, 1e6, 0.01, REPEAT).unwrap().values, &y, 1e-7);
    close(&modpoly(None, &y, 1, REPEAT).unwrap().values, &y, 1e-13);
    close(&snip(&y, 10).unwrap().values, &y, 1e-13);
    // Away from the ends least and greatest value undo each other on a slope.
    let ball = rolling_ball(&y, 10).unwrap().values;
    close(&ball[20..180], &y[20..180], 1e-13);
}

/// A stiffness that leaves double precision no digit.
#[test]
fn a_line_stays_a_line_at_a_large_stiffness() {
    let y: Vec<f64> = (0..20_000).map(|i| 25.0 + 5e-4 * i as f64).collect();
    for lam in [1e14, 1e18] {
        close(&asls(&y, lam, 0.01, REPEAT).unwrap().values, &y, 1e-12);
        close(&airpls(&y, lam, REPEAT).unwrap().values, &y, 1e-12);
        close(&arpls(&y, lam, REPEAT).unwrap().values, &y, 1e-12);
    }
    for lam in [1e40, 1e300, f64::MAX] {
        assert_eq!(asls(&y, lam, 0.01, REPEAT), Err(BaselineError::NotSolved));
    }
}

/// The curve for weights of 1 tends to the fitted line. From some stiffness on it is refused, and
/// none in between is wrong, 1e78 and 1e112 included.
#[test]
fn no_stiffness_gives_a_wrong_curve() {
    let once = Repeat {
        max_iter: 0,
        tol: 1e-3,
    };
    for n in [30, 200, 1000] {
        let y: Vec<f64> = (0..n)
            .map(|i| 25.0 + (0.7 * i as f64).sin() + 8.0 * i as f64 / n as f64)
            .collect();
        let line = modpoly(None, &y, 1, once).unwrap().values;
        let mut refused = false;
        for quarter in 64..1200 {
            let lam = 10.0_f64.powf(f64::from(quarter) / 4.0);
            match arpls(&y, lam, once) {
                Ok(found) => {
                    assert!(!refused, "{lam:e}");
                    close(&found.values, &line, 1e-12 + (n as f64).powi(4) / lam);
                }
                Err(e) => {
                    assert_eq!(e, BaselineError::NotSolved);
                    assert!(lam > 1e20, "{lam:e}");
                    refused = true;
                }
            }
        }
        assert!(refused);
    }
}

/// The normal equations hold: `W (y − z) = λ DᵀD z`, checked with the differences written out.
#[test]
fn the_smooth_curve_solves_its_equations() {
    let y: Vec<f64> = (0..40)
        .map(|i| (0.3 * i as f64).sin() + 0.1 * i as f64)
        .collect();
    let lam = 25.0;
    let once = Repeat {
        max_iter: 0,
        tol: 1e-3,
    };
    let z = asls(&y, lam, 0.3, once).unwrap();
    assert_eq!((z.fits, z.stop), (1, Stop::MaxIterations));
    let z = z.values;
    let d: Vec<f64> = z.windows(3).map(|w| w[0] - 2.0 * w[1] + w[2]).collect();
    let at = |i: isize| {
        if i < 0 {
            0.0
        } else {
            d.get(i as usize).copied().unwrap_or(0.0)
        }
    };
    for i in 0..y.len() {
        let k = i as isize;
        let bent = lam * (at(k) - 2.0 * at(k - 1) + at(k - 2));
        assert!((y[i] - z[i] - bent).abs() < 1e-12, "{i}");
    }
}

/// Seven points worked out by hand.
#[test]
fn windows_worked_out_on_paper() {
    let y = [0.0, 1.0, 5.0, 2.0, 1.0, 1.0, 0.0];
    // Distance 1: with the ends continued by 0 and 0, each value against the mean of its neighbours.
    close(
        &snip(&y, 1).unwrap().values,
        &[0.0, 1.0, 1.5, 2.0, 1.0, 0.5, 0.0],
        0.0,
    );
    // Least of three 0 0 1 1 1 0 0, greatest of those 0 1 1 1 1 1 0, the opening. The greatest of
    // that is 1 everywhere, the least 0 0 1 1 1 0 0.
    close(
        &morphological(&y, 1).unwrap().values,
        &[0.0, 0.5, 1.0, 1.0, 1.0, 0.5, 0.0],
        0.0,
    );
    let third = 1.0 / 3.0;
    let mean = [third, 2.0 * third, 1.0, 1.0, 1.0, 2.0 * third, third];
    close(&rolling_ball(&y, 1).unwrap().values, &mean, 1e-15);
}

/// Every width gives what a search of each window gives.
#[test]
fn runs_equal_a_search_of_every_window() {
    let v: Vec<f64> = (0..23).map(|i| f64::from((i * 7919) % 31)).collect();
    for width in 1..=23 {
        let least: Vec<f64> = v
            .windows(width)
            .map(|w| w.iter().copied().fold(f64::INFINITY, f64::min))
            .collect();
        close(&windows::over_runs(&v, width, f64::min), &least, 0.0);
        let sums: Vec<f64> = v.windows(width).map(|w| w.iter().sum()).collect();
        close(&windows::over_runs(&v, width, |a, b| a + b), &sums, 0.0);
    }
}

#[test]
fn the_axis_of_a_polynomial_may_have_any_order_and_size() {
    let x: Vec<f64> = (0..60)
        .map(|i| 7000.0 + 0.5 * i as f64 + 0.01 * (i * i) as f64)
        .collect();
    let y: Vec<f64> = x
        .iter()
        .map(|x| 1.0 + (x - 7010.0) * 0.2 - (x - 7010.0).powi(2) * 0.003)
        .collect();
    let up = modpoly(Some(&x), &y, 5, REPEAT).unwrap().values;
    close(&up, &y, 1e-12);
    let back = |v: &[f64]| v.iter().rev().copied().collect::<Vec<f64>>();
    let down = modpoly(Some(&back(&x)), &back(&y), 5, REPEAT).unwrap();
    close(&back(&down.values), &up, 1e-12);
}

#[test]
fn data_without_a_point_below_the_curve_stop_with_a_reason() {
    let zero = vec![0.0; 30];
    for found in [
        airpls(&zero, 1e5, REPEAT).unwrap(),
        arpls(&zero, 1e5, REPEAT).unwrap(),
    ] {
        assert_eq!((found.fits, found.stop), (1, Stop::NoPointsBelow));
        close(&found.values, &zero, 0.0);
    }
}

#[test]
fn what_cannot_be_used_is_refused() {
    use BaselineError::*;
    let y = [1.0, 2.0, 1.5, 3.0, 2.0];
    let bad = [1.0, f64::NAN, 1.5, 3.0, 2.0];
    let tol = Repeat { tol: 0.0, ..REPEAT };
    let not_finite = NotFinite {
        what: "value",
        index: 1,
    };
    let few = |needed| TooFewPoints { needed, got: 5 };
    assert!(matches!(asls(&y, 0.0, 0.1, REPEAT), Err(InvalidOption(m)) if m.starts_with("lam")));
    assert!(matches!(asls(&y, 1.0, 1.0, REPEAT), Err(InvalidOption(m)) if m.starts_with("p ")));
    assert!(matches!(arpls(&y, 1.0, tol), Err(InvalidOption(m)) if m.starts_with("tol")));
    assert_eq!(airpls(&bad, 1.0, REPEAT), Err(not_finite.clone()));
    assert_eq!(snip(&bad, 1), Err(not_finite));
    assert_eq!(snip(&y, 3), Err(few(7)));
    assert!(matches!(rolling_ball(&y, 0), Err(InvalidOption(_))));
    assert_eq!(morphological(&y, usize::MAX), Err(few(usize::MAX)));
    assert_eq!(modpoly(None, &y, 5, REPEAT), Err(few(6)));
    assert!(matches!(
        modpoly(None, &[1.0; 200], 101, REPEAT),
        Err(InvalidOption(_))
    ));
    assert_eq!(
        modpoly(Some(&y[..4]), &y, 1, REPEAT),
        Err(ShapeMismatch { axis: 4, values: 5 })
    );
    assert_eq!(
        modpoly(Some(&[1.0, 1.0, 2.0, 2.0, 2.0]), &y, 2, REPEAT),
        Err(TooFewDistinctPoints)
    );
    assert_eq!(
        asls(&y[..2], 1.0, 0.1, REPEAT),
        Err(TooFewPoints { needed: 3, got: 2 })
    );
    let huge = [1e308, -1e308, 1e308, -1e308, 1e308];
    assert!(matches!(
        modpoly(None, &huge, 1, REPEAT).map(|b| b.values.iter().all(|v| v.is_finite())),
        Ok(true) | Err(Overflow)
    ));
    for e in [few(7), TooFewDistinctPoints, NotSolved, Overflow] {
        assert!(!e.to_string().is_empty());
    }
}
