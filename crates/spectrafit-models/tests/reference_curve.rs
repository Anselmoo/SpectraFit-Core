//! The kernel of a measured curve: its interpolant against SciPy and what it does outside its table.

use std::collections::BTreeMap;

use spectrafit_models::reference::{Reference, Table};
use spectrafit_models::{kernel, KernelArgs, Model};
use spectrafit_types::{CoreError, ModelTypeStr, SpecErrorKind, TableSpec};

fn spec(x: &[f64], y: &[f64]) -> TableSpec {
    TableSpec {
        x: x.to_vec(),
        y: y.to_vec(),
        extrapolate: false,
    }
}

fn reference(spec: &TableSpec) -> Box<dyn Model> {
    let args = KernelArgs::with_table(Table::new(spec).expect("a table"));
    kernel(&ModelTypeStr::Reference, &args).expect("a kernel")
}

/// Value and slope equal `scipy.interpolate.PchipInterpolator`, between the positions, at them and
/// outside (`tests/data/gen_reference_curve.py`).
#[test]
fn the_curve_is_the_one_of_scipy() {
    let mut tables: BTreeMap<&str, TableSpec> = BTreeMap::new();
    let mut points: BTreeMap<&str, Vec<[f64; 3]>> = BTreeMap::new();
    for line in include_str!("data/reference_curve.csv").lines().skip(2) {
        let cells: Vec<&str> = line.split(',').collect();
        let number = |i: usize| cells[i].parse::<f64>().expect("a number");
        if cells[1] == "knot" {
            let table = tables.entry(cells[0]).or_insert_with(|| spec(&[], &[]));
            table.x.push(number(2));
            table.y.push(number(3));
        } else {
            let row = [number(2), number(3), number(4)];
            points.entry(cells[0]).or_default().push(row);
        }
    }
    assert_eq!(tables.len(), 9);
    for (name, table) in &mut tables {
        table.extrapolate = true;
        let height = table.y.iter().fold(0.0_f64, |m, y| m.max(y.abs()));
        let steps = table.x.windows(2).map(|w| w[1] - w[0]);
        let steep = height / steps.fold(f64::INFINITY, f64::min);
        let curve = reference(table);
        let xs: Vec<f64> = points[name].iter().map(|row| row[0]).collect();
        let mut values = vec![0.0; xs.len()];
        curve.eval_slice_into(&xs, &[1.0, 0.0], &mut values);
        for ([x, value, slope], in_order) in points[name].iter().zip(values) {
            // A point outside is on a cubic that can leave the size of the table.
            let (value_size, slope_size) = (height.max(value.abs()), steep.max(slope.abs()));
            let got = curve.eval(&[*x], &[1.0, 0.0]);
            assert!(
                (got - value).abs() <= 1e-13 * value_size,
                "{name} at {x}: {got} {value}"
            );
            assert_eq!(got.to_bits(), in_order.to_bits(), "{name} at {x}");
            let got = -curve.jacobian(&[*x], &[1.0, 0.0])[1];
            assert!(
                (got - slope).abs() <= 1e-13 * slope_size,
                "{name} at {x}: {got} {slope}"
            );
        }
    }
}

/// A positive shift moves the curve to high `x`.
#[test]
fn a_shift_moves_the_curve_to_high_x() {
    let curve = reference(&spec(
        &[0.0, 1.0, 2.0, 3.0, 4.0],
        &[0.0, 1.0, 5.0, 1.0, 0.0],
    ));
    assert_eq!(curve.eval(&[2.5], &[2.0, 0.5]), 10.0);
    assert!(curve.eval(&[2.0], &[2.0, 0.5]) < 10.0);
}

#[test]
fn reference_kernel_out_of_table_fails_by_default() {
    let mut table = spec(&[0.0, 1.0, 2.0, 3.0], &[1.0, 2.0, 4.0, 8.0]);
    let xs = [0.5, 2.9, 3.0, 3.25, 9.0];
    let refusal = |table: &TableSpec, shift: f64| reference(table).check(&xs, &[1.0, shift]);
    match refusal(&table, 0.0) {
        Err(CoreError::OutOfTable {
            index,
            x,
            position,
            low,
            high,
            ..
        }) => {
            assert_eq!(index, 3, "the first point outside");
            assert_eq!([x, position, low, high], [3.25, 3.25, 0.0, 3.0]);
        }
        other => panic!("expected OutOfTable, got {other:?}"),
    }
    // The shift decides, on both sides.
    assert!(matches!(
        refusal(&table, 1.0),
        Err(CoreError::OutOfTable { index: 0, .. })
    ));
    assert!(matches!(
        refusal(&table, -0.2),
        Err(CoreError::OutOfTable { index: 1, .. })
    ));
    // With the option the cubic of the last interval goes on.
    table.extrapolate = true;
    refusal(&table, 0.0).expect("extrapolates");
    assert!(reference(&table).eval(&[3.25], &[1.0, 0.0]) > 8.0);
}

/// `x − shift` is rounded; a point on the edge of the table is inside all the same.
#[test]
fn a_point_on_the_edge_is_inside() {
    let x: Vec<f64> = (0..11).map(|i| 0.1 * f64::from(i)).collect();
    let curve = reference(&spec(&x, &x));
    for shift in [0.1, 0.3, 0.7, 1e3, -7112.3, 1e-9] {
        let moved: Vec<f64> = x.iter().map(|x| x + shift).collect();
        curve.check(&moved, &[1.0, shift]).expect("inside");
        let beyond = [moved[10] + 1e-9];
        assert!(curve.check(&beyond, &[1.0, shift]).is_err(), "{shift}");
    }
}

#[test]
fn a_table_that_cannot_be_used_is_refused() {
    let bad = [
        (spec(&[0.0, 1.0], &[1.0]), "2 positions and 1 values"),
        (spec(&[0.0], &[1.0]), "two points or more, it has 1"),
        (spec(&[0.0, f64::NAN], &[1.0, 2.0]), "x[1] = NaN"),
        (spec(&[0.0, 1.0], &[1.0, f64::INFINITY]), "y[1] = inf"),
        (spec(&[0.0, 2.0, 2.0], &[1.0; 3]), "x[2] = 2 follows 2"),
        (spec(&[0.0, 1e-300], &[-1e300, 1e300]), "overflows"),
    ];
    for (table, part) in bad {
        match Table::new(&table) {
            Err(e @ CoreError::Spec { kind, .. }) => {
                assert_eq!(kind, SpecErrorKind::InvalidTable);
                assert!(e.to_string().contains(part), "{e}");
            }
            other => panic!("expected a refusal with '{part}', got {other:?}"),
        }
    }
}

/// The kernel built by its name alone has a curve, for tests that build every kernel so.
#[test]
fn the_bare_name_has_an_example_curve() {
    let curve = Reference::example();
    assert_eq!(curve.eval(&[0.0], &[1.0, 0.0]), 1.0);
    assert_eq!(curve.eval(&[40.0], &[1.0, 0.0]), 0.0);
    curve.check(&[-1e3, 1e3], &[1.0, 0.0]).expect("it goes on");
}
