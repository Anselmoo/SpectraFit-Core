---
title: Dependency policy
description: Which versions of Rust, the crates and Python the project supports, and what checks them.
---

# Dependency policy

## Rust

- The oldest supported compiler is the `rust-version` of the workspace in
  `Cargo.toml`, currently 1.87. It is not chosen: it is the highest
  `rust-version` that a crate of the dependency tree declares or needs. An update
  that needs a newer one raises it in the same change, together with the job
  `lint:rust-msrv`, which checks the workspace with that compiler.
- Every requirement in `Cargo.toml` names a full version, the lowest one that is
  built. `lint:rust-lowest` builds with exactly these versions for the direct
  dependencies. Raise a number when the code starts to need a newer release.
- `Cargo.lock` is committed, and release builds use it (`--locked`).
- `cargo deny check` (`lint:rust-deny`, configuration in `deny.toml`) refuses a
  crate with a security advisory, a licence that is not permissive and a source
  other than crates.io. A yanked version is reported and replaced by the next
  update.
- A crate that is out of date is banned in `deny.toml` and may enter only through
  the crates that the ban names. Today that is `thiserror` 1.
- The linear algebra is Rust only: no BLAS or LAPACK crate is in the tree.

## Python

- `requires-python` in `pyproject.toml` states the oldest supported CPython. The
  classifiers name the versions on which CI tests the wheel.
- The wheel is built for the stable ABI of the oldest supported version
  (`cp313-abi3`), so a new CPython does not need a new wheel. A free-threaded
  CPython has no stable ABI yet and needs a wheel of its own.
- At runtime the package needs NumPy and Pydantic only. `uv.lock` pins what CI
  and development use.

## Updates

Renovate proposes the updates (`.github/renovate.json`). A major version of a
crate or package is a change of its own, with its tests.
