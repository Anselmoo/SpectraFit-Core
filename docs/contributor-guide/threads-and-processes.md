---
title: Threads and processes
description: How many threads a fit uses, and how to combine them with several processes.
---

# Threads and processes

## The rule

Keep **processes x threads <= cores**. A program that starts several processes, or
several Python threads that fit at the same time, has to divide the cores among
them itself; the engine does not know about the other callers. With more busy
threads than cores, the fits get slower, not faster.

## What the engine does

- Importing `spectrafit_core` starts no thread.
- The first call that needs `n` workers builds one pool of `n` threads, named
  `spectrafit-0` to `spectrafit-{n-1}`, and keeps it until the process ends. Later
  calls with the same `n` use it again.
- `threads=1` runs on the calling thread and starts no worker.
- `GlobalFitGraph.fit` and `GlobalFitGraph.fit_all_slices` take `threads` as `fit` does. The slices of `fit_all_slices` are
  fitted one after another.
- Without `threads`, the pool has `RAYON_NUM_THREADS` workers when that variable
  is a positive integer, and otherwise as many as the parallelism the operating
  system reports for the process.
- A pool has at most 1024 workers. More `threads`, or a larger `RAYON_NUM_THREADS`, raise a
  `SpecError` of kind `invalid_option` before a thread is started. On a machine with more cores the
  default is 1024.
- The number of threads changes no result.
- The solver runs without the GIL, so fits started from several Python threads
  run side by side. The work in Python before and after the native call, such as
  the validation of the result, still holds the GIL.

NumPy and SciPy may bring a BLAS with threads of its own. The variables of that
library, for example `OPENBLAS_NUM_THREADS`, set its size; the engine does not
use it.

## Several processes

In each of `p` worker processes on a machine with `c` cores, pass
`threads=c // p`, or set `RAYON_NUM_THREADS` to that number before the first fit.
With one process per core that is `threads=1`.

For many spectra, one process with
[`fit_batch`](../reference/batch-fit.md) is usually the simpler choice: it uses
the pool of the engine and needs no worker processes.

## `fork`

Worker threads do not survive `os.fork()`, so a forked child starts with thread
pools and caches of its own. `os.fork` and the start method `fork` of
`multiprocessing` therefore work, also after earlier fits. Not covered are:

- a fork while another thread is in its very first call of `spectrafit_core`. Make
  one fit before you start threads that fit while the process forks;
- a fork from C code that does not tell Python;
- a function that calls the engine and was registered with
  `os.register_at_fork(after_in_child=...)` before the first call of the engine.
  The import of `spectrafit_core` alone does not load the engine.

Since 3.12, Python itself warns about a fork in a process with several threads.
