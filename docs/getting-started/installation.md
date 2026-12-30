---
icon: lucide/download
description: Installing spectrafit-core from PyPI, or from source with uv and maturin for the unreleased state of the repository.
tags:
  - Python
  - Rust
---

# Installation

## Install spectrafit-core (as a user)

```bash
pip install spectrafit-core   # or: uv add spectrafit-core
```

The wheels hold the compiled Rust core, so no Rust toolchain is needed. They serve CPython 3.13 and later
on Linux (x86_64 and aarch64), macOS (arm64 and x86_64) and Windows (x86_64).

!!! note "This documentation describes an alpha"
    `pip install spectrafit-core` gives the stable version 0.1.3; its documentation is at tag
    [v0.1.3](https://github.com/Anselmoo/SpectraFit-Core/tree/v0.1.3). This page describes 0.2.0a2, an alpha for
    testing. It is installed by its exact version: `pip install spectrafit-core==0.2.0a2`. With `--pre`, `pip` takes the
    newest version, pre-releases included, and does the same for the dependencies.

## Build from source

Requires **Python $\geq$ 3.13**, plus a Rust toolchain — building from source means
compiling the PyO3 extension yourself. No Fortran compiler, CMake or
LAPACK/BLAS library is needed: every solver, the VarPro solver included,
uses pure-Rust linear algebra (faer, nalgebra). What that means per
platform:

- **macOS**: nothing extra to install. The vectorised `exp` of the model
  kernels links the OS-provided Accelerate framework.
- **Linux**: a C toolchain for the Rust build (`build-essential` on
  Debian/Ubuntu); nothing else.
- **Windows**: tested in part. The CI builds the extension there and runs the
  tests of the Python binding and the README example, but not the full suite,
  and a failure there does not block a change.

```bash
git clone https://github.com/Anselmoo/SpectraFit-Core.git
cd SpectraFit-Core
uv sync
uv run maturin develop --release
```

`--release` matters: a debug extension runs 20–50× slower than a release one.
Then run your first fit from inside that checkout — `uv run python -c "import
spectrafit_core"` should import cleanly.

!!! note
    **Status: alpha (0.2.0a2).** **Stable: 0.1.3.** Interfaces and the benchmark contract may still
    change; see the project's `LIMITATIONS.md` for known gaps.

Either way, continue to [Quickstart](quickstart.md) to run your first fit.

## Installing for development

If you want to modify spectrafit-core itself (Rust kernel, Python bindings,
benchmark engine, or the web dashboard), you'll need the Rust toolchain and
`maturin` to build the extension locally, plus `uv` to manage the Python
environment. Three steps, run once:

```mermaid
flowchart LR
    A["uv sync"] --> B["maturin develop"]
    B --> C["pytest"]
```

### 1. Sync Python dependencies

```bash
uv sync --extra benchmark
```

Dev tooling (`pytest`, `ruff`, `ty`, the benchmark oracles) is a dependency
group installed by default — this one command is enough, no separate
`--dev` flag needed.

### 2. Build the Rust extension

```bash
uv run maturin develop
```

This compiles `crates/spectrafit-core` (the PyO3 `cdylib`) and installs it
into your `uv`-managed virtualenv as an editable package. Expect a cold
build to take a minute or two; a successful run ends with:

```text
📦 Built wheel for CPython 3.13 to /tmp/.../spectrafit_core-<version>-cp313-abi3-macosx_11_0_arm64.whl
✏️ Setting installed package as editable
🛠 Installed spectrafit-core-<version>
```

In a checkout that was built before the wheel moved to the stable ABI, remove
`python/spectrafit_core/_core.cpython-*`: Python imports that file before the new
`_core.abi3.so`.

### 3. Run the test suite

```bash
uv run pytest
```

A healthy run ends with a summary line of this shape, without `failed` or `error`:

```text
==== … passed, … skipped, … xfailed, … xpassed in … ====
```

For the full contributor setup — required tool versions, the fast local
lint/test loop, and the MCP-first tooling workflow — see the
[contributor setup guide](../contributor-guide/setup.md).

## Next steps

- **Run your first fit** — [Quickstart](quickstart.md) fits a single Gaussian
  peak in a few lines against the public API, a quicker check that the build
  actually works than the test suite alone.
