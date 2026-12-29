//! Typed Python exceptions raised at the PyO3 boundary.
//!
//! The exception classes are defined once, in `spectrafit_core.exceptions`, and
//! imported here with `import_exception!`, so the class a caller catches is the
//! class the extension raises. Python allows several bases there, which keeps
//! `SpecError` and `ParseError` subclasses of `ValueError` and makes
//! `InternalError` a `RuntimeError` instead:
//!
//! | Rust                                        | Python          | builtin base   |
//! |---------------------------------------------|-----------------|----------------|
//! | `CoreError::Parse`, a JSON decode error     | `ParseError`    | `ValueError`   |
//! | `CoreError::Spec`, `CoreError::Input`       | `SpecError`     | `ValueError`   |
//! | `CoreError::Eval` (not yet classified)      | `SpecError`     | `ValueError`   |
//! | array shape and argument checks in `lib.rs` | `SpecError`     | `ValueError`   |
//! | `CoreError::OutOfTable`                     | `OutOfTableError` | `ValueError` |
//! | `CoreError::PayloadTooLarge`                | `PayloadTooLargeError` | `ValueError` |
//! | `CoreError::Solver`, a thread-pool failure  | `EngineError`   | none           |
//! | a caught Rust panic                         | `InternalError` | `RuntimeError` |
//!
//! Every error is built lazily from a tuple of constructor arguments
//! (`PyErr::new_err`), so it can be created without the GIL, inside
//! `Python::detach`. The constructors take `(message, kind, node, param)`;
//! `ParseError` adds `(line, column)`, `OutOfTableError` `(index, dataset)`,
//! `PayloadTooLargeError` `(bytes, limit)`. The message is the error's display
//! text, unchanged from when every error was a plain `ValueError`.

use pyo3::PyErr;
use spectrafit_types::{CoreError, SpecErrorKind};

pyo3::import_exception!(spectrafit_core.exceptions, SpecError);
pyo3::import_exception!(spectrafit_core.exceptions, ParseError);
pyo3::import_exception!(spectrafit_core.exceptions, OutOfTableError);
pyo3::import_exception!(spectrafit_core.exceptions, PayloadTooLargeError);
pyo3::import_exception!(spectrafit_core.exceptions, EngineError);
pyo3::import_exception!(spectrafit_core.exceptions, InternalError);

/// Convert an engine error to its Python exception.
pub(crate) fn core_err(e: CoreError) -> PyErr {
    let kind = e.kind();
    let message = e.to_string();
    match e {
        CoreError::Parse(inner) => parse_err(message, &inner),
        CoreError::Solver(_) => {
            EngineError::new_err((message, kind, None::<String>, None::<String>))
        }
        CoreError::OutOfTable {
            index,
            dataset,
            node,
            ..
        } => OutOfTableError::new_err((message, kind, node, None::<String>, index, dataset)),
        CoreError::PayloadTooLarge { bytes, limit } => PayloadTooLargeError::new_err((
            message,
            kind,
            None::<String>,
            None::<String>,
            bytes,
            limit,
        )),
        CoreError::Spec { node, param, .. } => SpecError::new_err((message, kind, node, param)),
        CoreError::Eval(_) | CoreError::Input(_) => {
            SpecError::new_err((message, kind, None::<String>, None::<String>))
        }
    }
}

/// Convert a JSON decode or encode error to `ParseError`.
pub(crate) fn json_err(e: serde_json::Error) -> PyErr {
    parse_err(format!("JSON parse error: {e}"), &e)
}

fn parse_err(message: String, e: &serde_json::Error) -> PyErr {
    // serde_json reports line 0 for errors without a position (an encoding
    // error, for example).
    let (line, column) = if e.line() == 0 {
        (None, None)
    } else {
        (Some(e.line()), Some(e.column()))
    };
    ParseError::new_err((
        message,
        "parse",
        None::<String>,
        None::<String>,
        line,
        column,
    ))
}

/// `SpecError` for an argument or array check done in the binding itself.
pub(crate) fn spec_err(kind: SpecErrorKind, message: impl Into<String>) -> PyErr {
    SpecError::new_err((
        message.into(),
        kind.as_str(),
        None::<String>,
        None::<String>,
    ))
}

/// `EngineError` for a failure of the engine's own infrastructure.
pub(crate) fn engine_err(kind: &'static str, message: impl Into<String>) -> PyErr {
    EngineError::new_err((message.into(), kind, None::<String>, None::<String>))
}

/// Sentence appended to every panic message: the panic is a bug in the
/// engine, and this is where to report it.
pub(crate) const PANIC_REPORT: &str = "This is a bug in spectrafit-core. Please report it at \
     https://github.com/Anselmoo/SpectraFit-Core/issues with the call that raised it and \
     spectrafit_core.__version__.";

/// `InternalError` for a Rust panic caught at the boundary, from the panic's
/// own text: `internal error (Rust panic): <panic text>. <PANIC_REPORT>`.
pub(crate) fn panic_err(panic_text: &str) -> PyErr {
    InternalError::new_err((
        format!("internal error (Rust panic): {panic_text}. {PANIC_REPORT}"),
        "panic",
        None::<String>,
        None::<String>,
    ))
}
