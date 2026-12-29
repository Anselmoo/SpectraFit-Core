//! The noise of a dataset on the wire: what is read, what is written and what is refused.

use serde_json::{json, Value};
use spectrafit_types::noise::check_noise;
use spectrafit_types::{CoreError, InputError, MeasurementSpec, NoiseSpec};

/// Three points with a covariance of their neighbours; 0.1 and 1/3 have no short binary form.
fn payload() -> Value {
    json!({
        "schema_version": "0.2",
        "x": [[0.0], [1.0], [2.0]],
        "y": [1.0, 2.0, 1.5],
        "sigma": null,
        "label": null,
        "noise": {"kind": "banded", "bandwidth": 1,
                  "diagonals": [[0.1, 0.2, 0.30000000000000004], [0.05, 0.3333333333333333]]},
    })
}

fn read(value: &Value) -> MeasurementSpec {
    serde_json::from_str(&value.to_string()).expect("a measurement")
}

fn refusal(value: &Value) -> InputError {
    check_noise(4, &read(value)).expect_err("this noise is refused")
}

#[test]
fn noise_banded_roundtrip() {
    let ds = read(&payload());
    let want = NoiseSpec::Banded {
        bandwidth: 1,
        diagonals: vec![vec![0.1, 0.2, 0.1 + 0.2], vec![0.05, 1.0 / 3.0]],
    };
    assert_eq!(ds.noise, Some(want));
    assert_eq!(serde_json::to_value(&ds).expect("JSON"), payload());
    check_noise(0, &ds).expect("a valid noise");

    // Without noise the key is neither needed nor written.
    let mut plain = payload();
    plain.as_object_mut().expect("an object").remove("noise");
    let ds = read(&plain);
    assert_eq!(ds.noise, None);
    assert_eq!(serde_json::to_value(&ds).expect("JSON"), plain);
    check_noise(0, &ds).expect("no noise is no problem");

    let mut both = payload();
    both["sigma"] = json!([0.1, 0.1, 0.1]);
    let error = refusal(&both);
    assert_eq!(error, InputError::NoiseAndSigmaExclusive { dataset: 4 });
    assert_eq!(CoreError::from(error).kind(), "noise_and_sigma_exclusive");
}

/// Something that breaks the noise of a payload.
type Breaks = fn(&mut Value);

#[test]
fn noise_is_read_strictly() {
    let broken: [(&str, Breaks); 5] = [
        ("unknown field `extra`", |n| n["extra"] = json!(1)),
        ("unknown variant `white`", |n| n["kind"] = json!("white")),
        ("missing field `kind`", |n| {
            n.as_object_mut().expect("an object").remove("kind");
        }),
        ("invalid value: integer `-1`", |n| {
            n["bandwidth"] = json!(-1)
        }),
        ("invalid type: sequence", |n| {
            *n = json!(["banded", 0, [[1.0, 1.0, 1.0]]])
        }),
    ];
    for (want, breaks) in broken {
        let mut value = payload();
        breaks(&mut value["noise"]);
        let error = serde_json::from_str::<MeasurementSpec>(&value.to_string()).expect_err(want);
        assert!(error.to_string().contains(want), "{error}");
    }
}

#[test]
fn every_diagonal_has_its_length() {
    let mismatch = |diagonal, expected, got| InputError::NoiseLengthMismatch {
        dataset: 4,
        diagonal,
        expected,
        got,
    };
    let mut value = payload();
    value["noise"]["bandwidth"] = json!(2);
    let error = refusal(&value);
    assert_eq!(error, mismatch(None, 3, 2));
    let text = "dataset 4: noise.diagonals has 2 entries, expected 3";
    assert_eq!(error.to_string(), text);

    let mut value = payload();
    value["noise"]["diagonals"][1] = json!([0.05, 0.05, 0.05]);
    let error = refusal(&value);
    assert_eq!(error, mismatch(Some(1), 2, 3));
    let text = "dataset 4: noise.diagonals[1] has 3 entries, expected 2";
    assert_eq!(error.to_string(), text);

    // A band wider than the data is a full matrix.
    let mut value = payload();
    value["noise"] = json!({"kind": "banded", "bandwidth": 4,
                            "diagonals": [[1.0, 1.0, 1.0], [0.1, 0.1], [0.1], [], []]});
    check_noise(0, &read(&value)).expect("a full matrix");

    let mut ds = read(&payload());
    let Some(NoiseSpec::Banded { diagonals, .. }) = &mut ds.noise else {
        panic!("the noise was read");
    };
    diagonals[1][0] = f64::NAN;
    let error = check_noise(0, &ds).expect_err("not finite");
    assert_eq!(
        error.to_string(),
        "dataset 0: noise.diagonals[1] is not finite"
    );
}
