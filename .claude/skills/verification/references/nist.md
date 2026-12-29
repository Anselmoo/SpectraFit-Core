# NIST reference — StRD fixtures and certified-data harnesses

Self-contained essentials. Historical specialist content lives in git
history under `.claude/skills/nist-strd-runner/`.

## What StRD is

The NIST Statistical Reference Datasets (StRD) provide certified
solutions for nonlinear regression problems with known answers to
~12 significant digits. They are the canonical "did your fitter get
the right answer?" oracle.

## Fixture protection (CRITICAL)

The `protect-nist-fixtures.sh` hook is **BLOCKING (exit 2)**:

- Path: `python/oracles/nist_strd/`, and the copy for the Rust tests,
  `crates/spectrafit-solver/tests/fixtures/nist_strd_regression.json`
- Reason: verbatim NIST certified data; any hand-edit corrupts the
  oracle.
- Only update path: a person fetches the problem from `itl.nist.gov` again and
  replaces the values. The hook refuses the edit tools of an agent in any case.

## What the harness does

1. Loads the module of a problem (e.g. Misra1a, Lanczos1,
   Eckerle4).
2. Reads the certified parameter estimates and standard deviations.
3. Runs spectrafit (and the oracle backends) from the StRD starting
   values.
4. Asserts the fitted parameters agree to N significant digits with
   the certified values.

## Reading certified files

The `.dat` files of NIST have a fixed structure: header (problem name, model
formula), certified values block, then the data rows. Each problem is a
module in `python/oracles/nist_strd/` with the rows in `_RAW` and the
certified values and start values as constants.

## Stuck-mode entry

A NIST test that reopens after a "fix" is almost always a starting-
value drift or a units mismatch. The certified data is the truth.
Curiosity sub-cycle: `Grep "nist_strd"` for every module that reads the
data, then check whether a recent edit changed the starting-value
convention.
