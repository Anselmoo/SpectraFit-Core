# Review rules

What a reviewer needs to know about spectrafit-core. The conventions for code are in
[`CLAUDE.md`](CLAUDE.md), known limits of the fits in [`LIMITATIONS.md`](LIMITATIONS.md).

A fit that reports a wrong number as a success is the worst defect of this library, worse than a crash
or a refused fit.

## Numbers

- A change to a kernel, a Jacobian, a stopping rule, a standard error or the handling of bounds needs a
  test against a value that does not come from the changed code. Report it if there is none.
- `success` may only be true at the end that the solver has checked. Report a path that sets it without
  the check, or that drops a warning.
- `amplitude` and `sigma` do not mean the same for every model. The
  [model reference](docs/reference/models/index.md) decides, for example height or area, and standard
  deviation or half width.
- The Rust kernel and its Python copy have to give the same values.

## The boundary between Rust and Python

- Python and Rust exchange JSON. A field, a default, an `Option` or an enum value that changes on one
  side has to change on the other.
- Stored results stay readable. A changed meaning of a field needs a new `schema_version`.
- A `#[pyfunction]` that calls a solver runs inside `guard`, so that a panic reaches Python as an
  exception.

## Public repository

- This repository is a mirror. A new file or folder at the top level needs an entry in
  `scripts/publish_exclusions.py`.
- Published text names no private repository, tracker number or working note.

## Known and intended

- `spectrafit_core` imports with relative paths and `oracles` with absolute ones.
- `fit_arrays_numpy` and `kernel_jacobian` return an array next to the JSON. All other functions return
  only JSON.
- `voigt` is a pseudo-Voigt profile. The true profile is `true_voigt`.
