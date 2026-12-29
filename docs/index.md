---
template: home.html
icon: lucide/house
description: A Rust-accelerated, Python-first spectral fitting library with analytical Jacobians, a DAG model composition IR, and a self-auditing benchmark verified against lmfit, JAX, scipy, and NIST StRD certified values.
tags:
  - NIST StRD
  - Benchmarking
  - Models
  - Rust
---

# SpectraFit-Core

<!--
  The blockquote intro paragraph, the "Status: beta (<version>)" line, and the
  "Where to go next" list that used to live here are now the hero's
  `.sf-hero__motto`, `.sf-hero__status` badge, and `.sf-button` CTAs
  respectively — see overrides/home.html (rendered above this content
  via the `template: home.html` front-matter key). Kept below rather than
  duplicated: the "What is this?" explanation, and the Limitations link.
-->

!!! note "This documentation describes an alpha"
    `pip install spectrafit-core` gives the stable version 0.1.3; its documentation is at tag
    [v0.1.3](https://github.com/Anselmoo/SpectraFit-Core/tree/v0.1.3). This page describes 0.2.0a1, an alpha for
    testing. It is installed by its exact version: `pip install spectrafit-core==0.2.0a1`. With `--pre`, `pip` takes the
    newest version, pre-releases included, and does the same for the dependencies.

## What is this?

spectrafit-core fits spectroscopic and general nonlinear models with a Rust
Levenberg–Marquardt / trust-region core, exposed to Python through a PyO3 wheel
and a Pydantic schema mirror. Its distinguishing feature is a **trustworthy
benchmark**: rather than asking you to take its speed/accuracy claims on faith,
it ships a dashboard that verifies its own numbers (independent parity oracle,
timing-isolation guards, render-truth provenance, NIST StRD validation) and
visibly discloses what it has *not* verified. See
[Why spectrafit-core](why-spectrafit-core.md) for the full case for a new
implementation over wrapping lmfit/scipy, and [Limitations](limitations.md)
for disclosed gaps.

**The library reads no files.** There is no reader for any instrument or
exchange format, and none is planned: a fit takes in-memory arrays as
`MeasurementData(x, y, sigma=None)`, and getting your measurement into those
arrays is your code's job. That boundary is deliberate rather than an omission
— supplying the I/O, project handling and interactive layer is the role
[SpectraFit](https://github.com/Anselmoo/spectrafit) is intended to play. Note
that SpectraFit today is built on lmfit; adopting spectrafit-core as its engine
is planned for a future version, not something already shipped.

## Citing

If you use spectrafit-core in academic work, please cite the article that
describes it:

> Anselm W. Hahn, SpectraFit-Core: a Rust-cored nonlinear curve-fitting library
> validated against the NIST Statistical Reference Datasets, *SoftwareX* **37**
> (2027) 103310. [doi:10.1016/j.softx.2026.103310](https://doi.org/10.1016/j.softx.2026.103310)

```bibtex
@article{Hahn2027SpectraFitCore,
  author  = {Hahn, Anselm W.},
  title   = {{SpectraFit-Core}: a {Rust}-cored nonlinear curve-fitting library
             validated against the {NIST} {Statistical} {Reference} {Datasets}},
  journal = {SoftwareX},
  volume  = {37},
  pages   = {103310},
  year    = {2027},
  issn    = {2352-7110},
  doi     = {10.1016/j.softx.2026.103310},
}
```

[`CITATION.cff`](https://github.com/Anselmoo/SpectraFit-Core/blob/main/CITATION.cff)
carries the same reference (GitHub's "Cite this repository" button reads it).

### Software

To cite the exact version of the software you used, cite its Zenodo archive:

- **Title:** SpectraFit-Core: a Rust-cored nonlinear curve-fitting library with
  a self-auditing cross-backend benchmark
- **Author:** Anselm W. Hahn
  ([ORCID: 0000-0003-4543-4833](https://orcid.org/0000-0003-4543-4833))
- **Type:** software
- **Version:** stable 0.1.3, released 2026-11-16 (first release 0.1.0, 2026-09-29); 0.2.0a1 is an alpha for testing
- **DOI:** [10.5281/zenodo.23043544](https://doi.org/10.5281/zenodo.23043544)
  (concept DOI: always resolves to the latest archived version)
- **License:** MIT
- **Repository:** <https://github.com/Anselmoo/SpectraFit-Core>

## Acknowledgements

The measured spectrum used by the
[misspecified-model gallery page](tutorials/gallery/misspecified_model.md) comes
from the [EELS Database](https://eelsdb.eu/), contributed by Qiang Xu and
redistributed here under the
[Open Data Commons Open Database License](https://opendatacommons.org/licenses/odbl/).
Credit is due to the EELS Data Base and its contributors; the database itself is
described in Ewels et al. (2016),
[doi:10.1017/S1431927616000179](https://doi.org/10.1017/S1431927616000179).
Provenance, licence notice and checksum: `reproducibility/spectra/eelsdb-fe2o3-l23/`.

## Pictures

The glass picture on the home page and the pictures for empty views were rendered
with OpenAI Codex. The shape on the home page was computed first; the pictures in
the README and on the social card show it too. The project's own icons, the cards and the
line drawings of the documentation are drawn by scripts. None of these pictures
shows measured data; the cards of the worked examples show the invented spectra
of their page.

## License

MIT © Anselm Hahn — for the **code**. Third-party measured data vendored under
`reproducibility/spectra/` carries its own licence, recorded per asset in
`reproducibility/assets.toml` and in each directory's `README.md`; the MIT
notice does not extend to it.

The wheels also contain third-party code under other permissive licences and the
MPL 2.0; its notices are in `THIRD_PARTY_NOTICES`. This product includes software
developed by the University of Chicago, as Operator of Argonne National Laboratory
(MINPACK, on which `lm-legacy` and `varpro` rest).

See also the [Contributor Guide](contributor-guide/setup.md),
[Code of Conduct](contributor-guide/code-of-conduct.md), and [Security](security.md).
