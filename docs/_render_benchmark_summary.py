"""Render ``docs/performance/index.md`` and the homepage proof strip from the latest benchmark ``manifest.json``.

Run before ``zensical build`` (wired into ``poe docs_build``, `.gitlab/65-docs.yml`'s
``build:docs`` job, and `.github/workflows/docs-pages.yml`), mirroring the
``docs/tutorials/gallery/_render.py`` precedent: small, deterministic, data-derived
fragments regenerated at build time rather than hand-maintained prose that drifts from
the actual numbers.

    uv run --group docs python docs/_render_benchmark_summary.py

Locates the manifest via the ``BENCHMARK_MANIFEST_PATH`` env var — CI sets this to
whichever artifact/downloaded manifest.json is available for the current run (see the
CI job comments for the fallback chain); local dev can point it at any
``.spectrafit_reports/benchmark/<run>/manifest.json``. When unset or missing, writes
"no data yet" placeholders instead of failing the build — a docs build must not depend
on a benchmark run having happened first.

Writes two artifacts from the same manifest read: ``docs/performance/index.md`` (the
full page) and ``overrides/_generated/hero-proof.html`` (a compact fragment
``{% include %}``'d into the homepage hero by ``overrides/home.html`` — the same
headline numbers the motto's "self-auditing benchmark" claim describes in prose, made
visible where a first-time visitor actually lands, not three clicks away in the
sidebar). The proof fragment lives under ``overrides/``, not ``docs/``, because
Zensical's Jinja loader only searches ``overrides/`` and the bundled theme's own
template directory (confirmed by reading ``zensical.config.get_custom_theme_dir`` /
``_load_theme_config`` in the installed package) — an ``{% include %}`` pointed at
``docs/`` resolves nothing and silently no-ops under ``ignore missing`` rather than
failing the build.

The docs publish benchmark *values*, but the seven Observable Plot modules in
``web/src/plots/`` render only inside ``report.html``, never in the docs. This
module's manifest read also drives 0-6 static SVG figures under
``docs/performance/_figures/`` (see the "Figures"
section below), written by the same call and gitignored the same way as the two
artifacts above. ``matplotlib>=3.8`` is already a ``docs`` dependency-group package
(``pyproject.toml``), so this adds no new dependency — only a third write from the one
manifest read this module already does.

The gate shown on both artifacts applies the shrink-only known-failure list of
:mod:`oracles.known_failures`, the list the ``benchmark_gate`` command reads: a listed
case that regresses is shown as a known failure (case id and failure class only) and is
not counted as a regression. The speed figures are labelled as CI-runner measurements
when the page is rendered inside a CI job (``CI=true``), which is where the published
manifest comes from.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from oracles.known_failures import KNOWN_FAILURES, KnownFailure, classify_known_failures
from pydantic import BaseModel, ConfigDict

DOCS_DIR = Path(__file__).parent
REPO_ROOT = DOCS_DIR.parent
PAGE_PATH = DOCS_DIR / "performance" / "index.md"
HERO_PROOF_PATH = REPO_ROOT / "overrides" / "_generated" / "hero-proof.html"
# Figures live in their own subdirectory (not directly in docs/performance/)
# so the single `docs/performance/_figures/` gitignore entry covers every file
# this module writes there without needing per-filename entries.
FIGURES_DIR = DOCS_DIR / "performance" / "_figures"

_NO_DATA_PAGE = """\
---
icon: lucide/gauge
---

# Current performance

<div class="sf-empty-picture" markdown>

![](../images/empty-not-run-light.webp#only-light){ width=1200 height=800 loading=lazy }
![](../images/empty-not-run-dark.webp#only-dark){ width=1200 height=800 loading=lazy }

</div>

<!-- --8<-- [start:figures] -->
No benchmark run is available for this build yet — these figures are normally generated
from the latest run's `manifest.json` (geomean speedup, win rate, gate status).
<!-- --8<-- [end:figures] -->

See [Benchmark engine](../contributor-guide/benchmark-engine.md) for how to
produce one (`uv run poe benchmark`) and the CI jobs that publish it on every push
(GitLab: `build:report_html`; GitHub: `benchmark.yml`).
"""

_NO_DATA_HERO_PROOF = """\
<div class="sf-hero__proof">
  <span class="sf-hero__proof-badge sf-hero__proof-badge--pending">Benchmark: not yet run for this build</span>
  <a class="sf-hero__proof-link" href="{{ 'performance/' | url }}">What this claim means &rarr;</a>
</div>
"""

CI_RUNNER_LABEL = "measured on a CI runner"
"""Label attached to speed figures when the page is rendered inside a CI job."""


def running_in_ci(environ: Mapping[str, str] | None = None) -> bool:
    """Return whether the page is rendered inside a CI job.

    GitHub Actions and GitLab CI both set ``CI=true``; the published manifest is
    fetched from a benchmark job of the same pipeline system, so its timings come from
    a CI runner. A local build renders without the label because its manifest may
    come from any machine.

    Args:
        environ (Mapping[str, str] | None): Environment to read; ``None`` reads
            :data:`os.environ`.

    Returns:
        bool: ``True`` when ``CI`` is ``true`` (case-insensitive).
    """
    env = os.environ if environ is None else environ
    return env.get("CI", "").lower() == "true"


class KnownFailureRow(BaseModel):
    """The public part of one known-failure entry: what the docs may show.

    The entry's ``issue`` and ``removal_condition`` fields are deliberately absent, so
    no rendering path can reach them.

    Attributes:
        case_id (str): Suite case id, e.g. ``CX-009``.
        failure_class (str): Failure class from :data:`oracles.known_failures.KnownFailureClass`.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    failure_class: str


class GateView(BaseModel):
    """Gate verdict of one run with the known-failure list applied.

    Attributes:
        state (str): Overall gate state (``pass``, ``warn`` or ``fail``).
        regressions (int): Regressions that count against the gate.
        known_failures (list[KnownFailureRow]): Listed cases that regress in this run,
            in list order.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    state: str
    regressions: int
    known_failures: list[KnownFailureRow]


def gate_view(
    manifest: dict[str, Any],
    known_failures: Sequence[KnownFailure] = KNOWN_FAILURES,
    *,
    failed_check: bool = False,
) -> GateView:
    """Recompute the run's default gate with the known-failure list applied.

    The listed cases are split off the manifest's ``regression_case_ids`` by
    :func:`oracles.known_failures.classify_known_failures`, the function the
    ``benchmark_gate`` command uses, and the remaining ids go through
    :func:`oracles.reports._compute_default_gate_state`, the function that wrote the
    manifest's ``gate_state``. The speed and accuracy axes use the same thresholds as
    the stored state; only the regression count changes. The checks of the error bars and
    of the speed-up over the cases need ``results.json``: :func:`statistics_failed` reads
    them, and *failed_check* makes the verdict fail as ``benchmark_gate`` does. Stale list
    entries are not part of this verdict. The import of
    :mod:`oracles.reports` is deferred because it loads the compiled extension, which a
    build without a manifest never needs.

    Args:
        manifest (dict[str, Any]): Parsed ``manifest.json`` of one run.
        known_failures (Sequence[KnownFailure]): The known-failure list; defaults to
            :data:`oracles.known_failures.KNOWN_FAILURES`.
        failed_check (bool): Whether a statistical check of the run failed.

    Returns:
        GateView: Overall state, counted regressions and the listed cases that
        regress in this run. A manifest without ``regression_case_ids`` cannot be
        matched against the list, so its stored ``gate_state`` and ``regressions`` are
        returned unchanged with no known failures.
    """
    from oracles.reports import _compute_default_gate_state

    regression_ids = manifest.get("regression_case_ids")
    if regression_ids is None:
        return GateView(
            state="fail" if failed_check else manifest["gate_state"],
            regressions=int(manifest["regressions"]),
            known_failures=[],
        )
    counted, results = classify_known_failures(list(regression_ids), None, known_failures)
    state = _compute_default_gate_state(
        float(manifest["geomean_speedup_vs_baseline"]),
        float(manifest["max_abs_delta_r2"]),
        counted,
        list(manifest.get("nonfinite_dr2_case_ids") or []),
    )
    rows = [
        KnownFailureRow(case_id=r.entry.case_id, failure_class=r.entry.failure_class)
        for r in results
        if r.status == "failing"
    ]
    return GateView(
        state="fail" if failed_check else state,
        regressions=len(counted),
        known_failures=rows,
    )


class ErrorBarView(BaseModel):
    """Result of the check of the reported error bars in one run.

    Attributes:
        passed (bool): Whether the check passed.
        coverage (float): Share of the fitted values within one reported error bar
            of the true value.
        nominal (float): Share expected when the error bars are right.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    passed: bool
    coverage: float
    nominal: float


def error_bar_view(manifest_path: Path) -> ErrorBarView | None:
    """Read the check of the error bars from the ``results.json`` beside the manifest.

    Args:
        manifest_path (Path): Path of the run's ``manifest.json``.

    Returns:
        ErrorBarView | None: The result, or ``None`` when the run has no
        ``results.json`` there, no such check, or too few values for it.
    """
    results = manifest_path.with_name("results.json")
    if not results.is_file():
        return None
    inference = json.loads(results.read_text(encoding="utf-8")).get("inference") or {}
    calibration = inference.get("calibration")
    if not calibration or calibration.get("skipped"):
        return None
    return ErrorBarView.model_validate(calibration)


def statistics_failed(manifest_path: Path) -> bool:
    """Whether the check of the error bars or of the speed-up over the cases failed.

    Args:
        manifest_path (Path): Path of the run's ``manifest.json``.

    Returns:
        bool: ``True`` when ``results.json`` holds a failed check. A check that is absent
        or was skipped does not count, as in ``benchmark_gate``.
    """
    results = manifest_path.with_name("results.json")
    if not results.is_file():
        return False
    inference = json.loads(results.read_text(encoding="utf-8")).get("inference") or {}
    checks = (inference.get("calibration"), inference.get("speedInference"))
    return any(c and not c.get("skipped") and not c["passed"] for c in checks)


def results_missing(manifest_path: Path) -> bool:
    """Whether the ``results.json`` beside the manifest is missing.

    Args:
        manifest_path (Path): Path of the run's ``manifest.json``.

    Returns:
        bool: ``True`` when there is no such file, so the page can name the reason.
    """
    return not manifest_path.with_name("results.json").is_file()


def other_version(manifest: dict[str, Any]) -> str | None:
    """Name the version of a run that does not belong to this documentation.

    The known-failure list and the thresholds of this commit say nothing about another
    version: a case that was repaired since would look like a new failure.

    Args:
        manifest (dict[str, Any]): Parsed ``manifest.json`` of the run.

    Returns:
        str | None: ``None`` when the run was made with the version that is documented here,
        otherwise the version of the run in words.
    """
    made_with = manifest.get("engine_version")
    try:
        documented = version("spectrafit-core")
    except PackageNotFoundError:
        documented = None
    if made_with and made_with == documented:
        return None
    return f"version {made_with}" if made_with else "an earlier version"


class NistView(BaseModel):
    """Comparison of one run with the certified values of NIST StRD.

    Attributes:
        passed (int): Datasets that agree to the required number of digits.
        total (int): Datasets that were fitted.
        digits (float): Smallest number of digits in agreement over all of them.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    passed: int
    total: int
    digits: float


class AccuracyView(BaseModel):
    """Whether the numbers of one run are right; no speed figure enters.

    Attributes:
        state (str): ``passed``, ``failed``, or ``unknown`` when a check has no result.
        nist (NistView | None): Comparison with certified values.
        max_delta_r2 (float): Largest difference to the $r^2$ of the baseline.
        same_fit (bool): Whether that difference is within the threshold of the gate.
        error_bars (ErrorBarView | None): Check of the reported error bars.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    state: str
    nist: NistView | None
    max_delta_r2: float
    same_fit: bool
    error_bars: ErrorBarView | None


def nist_view(manifest_path: Path) -> NistView | None:
    """Read the comparison with NIST StRD from the ``results.json`` beside the manifest.

    Args:
        manifest_path (Path): Path of the run's ``manifest.json``.

    Returns:
        NistView | None: The result, or ``None`` when the run has none.
    """
    results = manifest_path.with_name("results.json")
    if not results.is_file():
        return None
    block = json.loads(results.read_text(encoding="utf-8")).get("trustBlock") or {}
    datasets = (block.get("nistValidation") or {}).get("datasets")
    if not datasets:
        return None
    return NistView(
        passed=sum(bool(d["passed"]) for d in datasets),
        total=len(datasets),
        digits=min(d["minSigFigs"] for d in datasets),
    )


def accuracy_view(
    manifest: dict[str, Any],
    gate: GateView,
    *,
    nist: NistView | None = None,
    error_bars: ErrorBarView | None = None,
) -> AccuracyView:
    """Judge the accuracy of one run from its own results.

    Four checks count: the certified values of NIST, the $r^2$ of the baseline, the
    error bars, and that no case fails that is not on the known-failure list. The gate
    checks the speed as well, so its verdict can differ from this one.

    Args:
        manifest (dict[str, Any]): Parsed ``manifest.json`` of the run.
        gate (GateView): Verdict of :func:`gate_view`, read for its regressions.
        nist (NistView | None): Result of :func:`nist_view`.
        error_bars (ErrorBarView | None): Result of :func:`error_bar_view`.

    Returns:
        AccuracyView: A failed check makes the state ``failed``; without one, a missing
        result makes it ``unknown``.
    """
    from oracles.reports import _GATE_DEFAULT_MAX_DR2

    max_delta_r2 = float(manifest["max_abs_delta_r2"])
    same_fit = max_delta_r2 <= _GATE_DEFAULT_MAX_DR2 and not manifest.get("nonfinite_dr2_case_ids")
    failed = (
        not same_fit
        or gate.regressions > 0
        or (nist is not None and nist.passed < nist.total)
        or (error_bars is not None and not error_bars.passed)
    )
    missing = nist is None or error_bars is None
    return AccuracyView(
        state="failed" if failed else "unknown" if missing else "passed",
        nist=nist,
        max_delta_r2=max_delta_r2,
        same_fit=same_fit,
        error_bars=error_bars,
    )


_ACCURACY_BADGES = {
    "passed": "✅ **PASSED**",
    "failed": "❌ **FAILED**",
    "unknown": "not known, a result is missing",
}


def _format_accuracy_rows(accuracy: AccuracyView | None) -> str:
    """Table rows with the verdict on the accuracy and the comparison with NIST StRD."""
    if accuracy is None:
        return ""
    nist = accuracy.nist
    values = (
        f"{nist.passed} of {nist.total} datasets, at least {math.floor(nist.digits)} digits agree"
        if nist
        else "no result available"
    )
    return (
        "| Accuracy (certified values, same fit as the baseline, error bars, no new failure) "
        f"| {_ACCURACY_BADGES[accuracy.state]} |\n"
        f"| Certified values of NIST StRD | {values} |\n"
    )


def _power_of_ten(value: float) -> str:
    r"""Write a small number as the pages do, ``$1.34 \times 10^{-4}$``."""
    if not value:
        return "0"
    mantissa, exponent = f"{value:.2e}".split("e")
    return f"${mantissa} \\times 10^{{{int(exponent)}}}$"


def _format_error_bar_row(error_bars: ErrorBarView | None, *, no_results: bool = False) -> str:
    """Table row with the check of the error bars, which is part of the gate.

    Args:
        error_bars (ErrorBarView | None): Result of the check, ``None`` when unknown.
        no_results (bool): Whether the run's ``results.json`` was missing.

    Returns:
        str: One Markdown table row with its line end.
    """
    label = "| Check of the error bars |"
    if no_results:
        return f"{label} not known, because the `results.json` of the run was missing |\n"
    if error_bars is None:
        return f"{label} no result available |\n"
    badge = "✅ **PASS**" if error_bars.passed else "❌ **FAIL**"
    return (
        f"{label} {badge}: {error_bars.coverage:.1%} of the values within one error bar, "
        f"{error_bars.nominal:.1%} expected |\n"
    )


def _format_known_failures_section(gate: GateView) -> str:
    """Markdown section listing the run's known failures, or ``""`` when there are none.

    Args:
        gate (GateView): Gate verdict of the run.

    Returns:
        str: A heading, a short explanation and a case-id / failure-class table.
    """
    if not gate.known_failures:
        return ""
    rows = "\n".join(f"| `{row.case_id}` | `{row.failure_class}` |" for row in gate.known_failures)
    return f"""
## Known failures

These cases regress in this run and are on the known-failure list of the benchmark
gate, which does not count them as regressions. An entry is removed from the list when
its removal condition holds. The interactive report (report.html) counts in the same way.

| Case | Failure class |
| --- | --- |
{rows}
"""


def _format_summary(
    manifest: dict[str, Any],
    figures: dict[str, str],
    gate: GateView,
    *,
    ci_runner: bool = False,
    error_bars: ErrorBarView | None = None,
    no_results: bool = False,
    accuracy: AccuracyView | None = None,
    other: str | None = None,
) -> str:
    """Render the manifest's headline fields as a markdown page.

    *figures* is whatever :func:`_render_figures` managed to write for this
    manifest (``{}`` when matplotlib wasn't importable) — passed in rather
    than recomputed here so this stays a pure string builder like every
    other ``_format_*`` function; the actual file I/O lives in :func:`render`.
    *gate* is the verdict from :func:`gate_view`; the gate and regression rows read
    it instead of the manifest's stored ``gate_state`` and ``regressions``. With
    *ci_runner* the speedup row and the run line state that timings come from a CI
    runner. *error_bars* is the result from :func:`error_bar_view`, *no_results* that of
    :func:`results_missing`, *accuracy* the verdict of :func:`accuracy_view`. *other* is
    the result of :func:`other_version`; with it the page gives the measured numbers of the
    run and no verdict.
    """
    gate_badge = "✅ **PASS**" if gate.state == "pass" else f"❌ **{gate.state.upper()}**"
    baseline = manifest["baseline_solver_id"]
    speedup = manifest["geomean_speedup_vs_baseline"]
    win_rate = manifest["spectrafit_win_rate"]
    max_dr2 = manifest["max_abs_delta_r2"]
    speedup_label = f" ({CI_RUNNER_LABEL})" if ci_runner else ""
    checks = "speed, accuracy, regressions" + (", error bars" if error_bars else "")
    timing_note = (
        " Timings were measured on a CI runner; speed figures on other hardware can differ."
        if ci_runner
        else ""
    )
    verdicts = (
        f"| Regressions | {gate.regressions} |\n"
        f"| Known failures | {len(gate.known_failures)} |\n"
        f"| Gate ({checks}) | {gate_badge} |\n"
    )
    after_table = (
        "The home page shows the verdict on the accuracy. The gate also checks the speed, "
        f"so the two can differ.\n{_format_known_failures_section(gate)}"
    )
    if other:
        accuracy = None
        verdicts = f"| Accuracy and gate | not judged, the run was made with {other} |\n"
        after_table = (
            "The checks belong to the version of this documentation. They follow with its first "
            "benchmark run.\n"
        )
    return f"""\
---
icon: lucide/gauge
---

# Current performance

Generated from run `{manifest["run_id"]}` ({manifest["date"]}), {manifest["n_cases"]} cases,
baseline solver `{baseline}`. Regenerated on every docs build from the latest benchmark
run — see [Benchmark engine](../contributor-guide/benchmark-engine.md) for how
this number is produced and what it gates.{timing_note}

!!! note "This page is a summary"
    The interactive report has every one of the {manifest["n_cases"]} cases, every backend and every
    plot of the same run.

    [Open interactive report :lucide-external-link:](../report.html){{ .md-button .md-button--primary target="_blank" rel="noopener" }}

<!-- --8<-- [start:figures] -->
| Metric | Value |
| --- | --- |
{_format_accuracy_rows(accuracy)}{_format_error_bar_row(error_bars, no_results=no_results)}| Max $\\lvert\\Delta r^2\\rvert$ vs. `{baseline}`, without `optfn` and `robust` | {_power_of_ten(max_dr2)} |
{verdicts}| Geomean speedup vs. `{baseline}`{speedup_label} | {speedup:.2f}× |
{_format_median_rows(manifest)}| spectrafit win rate (largest $r^2$ × speedup) | {win_rate:.1%} |
<!-- --8<-- [end:figures] -->

{after_table}
The geometric mean averages the ratio of the two times over all cases; the median is the ratio of the case in the middle. A few cases with
a very large gain raise the mean, so the median is closer to what a single fit gains.

!!! note "Reading the win rate: it measures mostly speed"
    In each case the backend with the largest r²·speedup wins. Most backends reach an
    r² near 1, so the winner is nearly always the fastest one; for the accuracy see the row
    with $\\lvert\\Delta r^2\\rvert$. The rate covers **every** case category, including `optfn` — deliberately multimodal
    global-optimization landscapes. There spectrafit and lmfit both search the
    whole range, and spectrafit is the faster of the two, but it can end in a
    different, sometimes worse, minimum. The SciPy backends make a single
    local fit instead and are much faster than both. `optfn` and the robust fits are excluded from the accuracy
    ($\\lvert\\Delta r^2\\rvert$) gate above for the same reason (see
    [Benchmark engine](../contributor-guide/benchmark-engine.md)).
    A single blended win-rate number can't show this split — see
    [`report.html`](../report.html) to filter by category and check yourself.
{_format_speedup_figure(figures, baseline)}
{_format_backend_table(manifest, figures)}"""


def _format_median_rows(manifest: dict[str, Any]) -> str:
    """Rows with the median speedup of spectrafit and of the fastest SciPy setting.

    Empty for a manifest without ``backend_facts``, as the table of the backends is.
    """
    facts = manifest.get("backend_facts") or {}
    medians = {name: f["med_speedup"] for name, f in facts.items() if f.get("med_speedup")}
    baseline = manifest["baseline_solver_id"]
    rows = []
    if "spectrafit" in medians:
        rows.append(f"| Median speedup vs. `{baseline}` | {medians['spectrafit']:.2f}× |\n")
    scipy = {name: value for name, value in medians.items() if name.startswith("scipy")}
    if scipy:
        best = max(scipy, key=lambda name: scipy[name])
        rows.append(
            f"| For comparison: `{best}`, the fastest SciPy setting, vs. `{baseline}` (median) "
            f"| {scipy[best]:.2f}× |\n",
        )
    return "".join(rows)


def _fmt_ms(value: float | None) -> str:
    """Milliseconds, switching to µs below 1 ms so sub-ms solves stay readable."""
    if value is None:
        return "—"
    return f"{value * 1000:.0f} µs" if value < 1.0 else f"{value:.2f} ms"


def _format_backend_table(manifest: dict, figures: dict[str, str]) -> str:
    """Render the per-backend comparison, or nothing when the manifest predates it.

    ``.get`` rather than ``manifest["backend_facts"]`` is load-bearing, not defensive
    habit: both CI pipelines point ``BENCHMARK_MANIFEST_PATH`` at a *downloaded*
    artifact (`.github/workflows/docs-pages.yml`, `.gitlab/65-docs.yml`), which can be
    an older run written before this field existed. A bare subscript there is a
    ``KeyError`` that fails the docs build.

    Each row carries a swatch coloured with the solver-identity tokens ported in the
    docs palette, so a backend is the same colour here as on the dashboard. The swatch
    sets both a fill and an edge: several identity colours (systemYellow worst, at
    1.51:1 on white) fail even WCAG 1.4.11's 3:1 non-text bar, so the fill alone is not
    a reliable boundary — the edge uses the AA-safe ``-text`` variant.
    """
    facts = manifest.get("backend_facts")
    if not facts:
        return ""
    baseline = manifest.get("baseline_solver_id", "lmfit")
    rows = []
    for solver_id in sorted(facts):
        f = facts[solver_id]
        swatch = (
            f'<span class="sf-solver-dot" style="'
            f"--sf-solver: var(--c-{solver_id}); "
            f'--sf-solver-edge: var(--c-{solver_id}-text)"></span>'
        )
        r2 = f["med_r2"]
        speedup = f["med_speedup"]
        cells = [
            f"{swatch} `{solver_id}`",
            _fmt_ms(f["med_ms"]),
            f"{r2:.4f}" if r2 is not None else "—",
            f"{speedup:.2f}×" if speedup is not None else "—",
            str(f["cases_run"]),
        ]
        rows.append("| " + " | ".join(cells) + " |")
    table = "\n".join(rows)
    # Wrapped in a classed div (md_in_html is enabled) rather than styling
    # `.md-typeset table` globally: the numerals here want mono so digits align
    # in columns the way they do on the dashboard, but the crate table, the
    # model-formula table and every other prose table read better in sans.
    # `markdown="1"` is what lets the markdown table inside still be parsed.
    return f"""
## All backends, side by side

One row per backend, sorted alphabetically — order implies nothing. Speedup is relative
to the baseline (`{baseline}` = 1.00×): a measured ratio, not a ranking. These are the
same medians the dashboard shows, computed by the same reduction.

<div class="sf-numeric" markdown="1">

| Backend | Median solve | Median r² | Speedup vs `{baseline}` | Cases run |
| --- | ---: | ---: | ---: | ---: |
{table}

</div>
{_format_backend_medians_figure(figures)}{_format_speed_figure(figures)}{_format_convergence_figure(figures)}{_format_pareto_figure(figures)}{_format_speedup_distribution_figure(figures)}"""


# --------------------------------------------------------------------------- #
# Figures — the manifest read above already drives two text
# artifacts; these render 0-6 static SVGs from the SAME manifest, using only
# fields the manifest actually carries (nothing here is a stand-in for data
# the manifest doesn't have — see each figure function's docstring for which
# fields back it and why the missing-field case degrades rather than raises).
# The six: geomean/harmonic-mean speedup headline, per-backend median
# speedup, per-backend median solve time (log scale), per-backend
# convergence rate, a per-case speed-vs-accuracy (Pareto) scatter, and a
# per-case speedup-distribution box plot (the last two need `per_case_points`,
# a manifest field additive on top of `backend_facts` — see
# `oracles.reports._per_case_points`).
#
# Colour choice: the docs site has a light/dark toggle
# (``zensical.toml``'s ``theme.palette`` pair), and ``docs/stylesheets/tokens/
# palette.css`` already carries a per-solver identity colour for EACH scheme,
# switched live by the page's ``[data-md-color-scheme]`` attribute. A static
# build-time SVG can't react to that attribute — matplotlib's SVG writer has
# no notion of it — so shipping the palette.css hexes verbatim would mean
# picking one scheme's colours and being wrong (illegible, not just
# "off-brand") every time a reader is on the other one. Reproducing the CSS
# toggle for images (two files + a display:none pair, the trick
# ``pages/hero.css`` already uses for the homepage art) would need a
# docs-side CSS/markup change, out of scope for this manifest-reading module.
#
# Instead every hex below was solved for the best contrast ratio achievable
# against BOTH real backgrounds AT ONCE — white #FFFFFF (the light scheme)
# and #0B0C0F (the slate scheme's background; both measured exactly as
# palette.css's own header comment measures them): fix a hue, sweep HLS
# lightness/saturation, keep whichever point maximises
# min(contrast-vs-white, contrast-vs-0B0C0F). Every colour here lands at
# ~4.4:1 on both — just under AA text (4.5:1) on either alone, which is the
# mathematical ceiling for a single flat colour spanning two backgrounds this
# far apart (~20:1 luminance ratio to each other); nothing scores higher on
# the worse background without giving up more than it gains on the better
# one. Hues were kept close to their palette.css counterpart (blue for
# spectrafit, green for lmfit, etc.) so a reader who has learned "spectrafit
# is blue" from the table two paragraphs up isn't handed a fourth, unrelated
# colour on the chart below it — same vocabulary, different lightness/
# saturation because the constraint is different (one static file, two
# audiences, not one CSS rule per audience).
# --------------------------------------------------------------------------- #

# Neutral ink for spines/ticks/labels/the baseline reference line — the
# 4.42:1-both-ways grey from the sweep described above.
_FIG_INK = "#787878"
# Two-bar headline figure (see _render_speedup_figure): blue/green hues at
# the same solved lightness/saturation, echoing spectrafit/lmfit's identity
# colours in docs/stylesheets/tokens/palette.css without being either
# scheme's exact hex.
_FIG_ACCENT_PRIMARY = "#3376db"
_FIG_ACCENT_SECONDARY = "#228a33"
# Per-backend palette for the medians figure (see
# _render_backend_medians_figure) — one dual-theme-solved hue per backend id,
# in the same hue family as that backend's palette.css token pair. Unknown/
# future backend ids fall back to _FIG_INK via `.get` (still legible, just
# not colour-differentiated) rather than raising: the same "don't invent,
# don't crash on a schema this function doesn't fully know" rule
# `_format_backend_table` already follows for the table version of this data.
# scipy-ls-dogbox uses amber, not yellow: palette.css's own header comment
# notes yellow structurally cannot clear AA against white even as a single
# scheme's colour (1.51:1), so no dual-theme solve exists for it either.
_SOLVER_COLORS: dict[str, str] = {
    "spectrafit": "#3376db",
    "lmfit": "#228a33",
    "jax": "#e6225d",
    "scipy-ls-lm": "#1a8493",
    "scipy-ls-trf": "#7c62e3",
    "scipy-ls-dogbox": "#927424",
}


def _rgba(hex_color: str, alpha: float) -> tuple[float, float, float, float]:
    """Parse a ``#rrggbb`` string into an ``(r, g, b, alpha)`` tuple in ``[0, 1]``.

    A local hex parser rather than ``matplotlib.colors.to_rgba``: every other
    matplotlib access in this module goes through the lazily-guarded
    :func:`_pyplot`, and pulling in ``matplotlib.colors`` at module level
    would be the one import here that isn't deferred.
    """
    stripped = hex_color.lstrip("#")
    r, g, b = (int(stripped[i : i + 2], 16) / 255 for i in (0, 2, 4))
    return (r, g, b, alpha)


def _bar_color(solver_id: str) -> tuple[float, float, float, float]:
    """Bar/point colour: spectrafit-core highlighted, every other backend muted.

    On a quick-glance teaser, the reader's eye should go to spectrafit-core first without the other
    backends' data disappearing entirely — full-opacity identity colour for
    ``spectrafit``, the same hue at reduced opacity for everything else.
    Applied uniformly across every backend-comparison figure on this page.
    """
    hex_color = _SOLVER_COLORS.get(solver_id, _FIG_INK)
    return _rgba(hex_color, 1.0 if solver_id == "spectrafit" else 0.4)


def _pyplot():
    """Import ``matplotlib.pyplot`` lazily, forced onto the non-interactive Agg backend.

    Lazy AND guarded for the same reason ``resolve_manifest``'s ``oracles.reports``
    import is: ``matplotlib`` is a ``docs`` dependency-group package, not a base
    one (``pyproject.toml``), and this module's one hard rule is that a docs
    build must not fail because a piece of optional tooling isn't importable
    in whatever environment invoked it — a performance page with numbers but
    no plots beats no page at all. Returns ``None`` (never raises) on
    ``ImportError``; every caller here already treats "no figure" as a valid,
    silent outcome.

    ``matplotlib.use("Agg")`` must run before ``pyplot`` is imported anywhere
    in the process — matplotlib locks in its backend on first `pyplot` import,
    and the default backend probes for a display that CI doesn't have. Doing
    it here, immediately before the only `import matplotlib.pyplot` in this
    module, is what makes running this script headless in CI safe without a
    separate rcParams file or ``MPLBACKEND`` env var.
    """
    try:
        import matplotlib as mpl

        mpl.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    return plt


def _new_figure(height: float):
    """Create a transparent-background figure/axes pair with shared chart chrome.

    Returns ``(None, None)`` when matplotlib isn't importable, so callers can
    propagate the same "no figure" outcome as :func:`_pyplot` with one check.

    Transparent, not white: the docs dark scheme's real background is
    ``#0B0C0F`` (see the module-level colour comment above), and a solid
    white canvas here is exactly the anti-pattern this module's brief warns
    against. Three spines are dropped (a horizontal bar chart doesn't need a
    full box) and everything that's left — the bottom spine, ticks, tick
    labels, axis labels — uses ``_FIG_INK``.
    """
    plt = _pyplot()
    if plt is None:
        return None, None
    fig, ax = plt.subplots(figsize=(5.4, height))
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    for spine_name, spine in ax.spines.items():
        if spine_name == "bottom":
            spine.set_color(_FIG_INK)
        else:
            spine.set_visible(False)
    ax.tick_params(colors=_FIG_INK, labelcolor=_FIG_INK, labelsize=9)
    ax.xaxis.label.set_color(_FIG_INK)
    ax.yaxis.label.set_color(_FIG_INK)
    return fig, ax


def _save_figure(fig, filename: str) -> str:
    """Write *fig* as SVG under ``FIGURES_DIR``; return the page-relative path.

    SVG, not PNG: vector output stays crisp at any zoom level with a tiny
    file size, and needs no DPI decision. ``transparent=True`` on top of the
    already-alpha-0 figure/axes patches (:func:`_new_figure`) is deliberate
    belt-and-suspenders — matplotlib's SVG writer has, on some past versions,
    still emitted an opaque background ``<rect>`` even with the patches made
    transparent in code; passing it explicitly here is cheap insurance
    against that regressing across matplotlib versions.

    Closes *fig* before returning: this module can render up to two figures
    per invocation, and an unclosed ``Figure`` is exactly the kind of leak
    that's invisible in a one-shot CLI script but would matter if this ever
    ran in a long-lived process (matplotlib also warns past ~20 open figures).
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / filename
    fig.savefig(path, format="svg", transparent=True)
    plt = _pyplot()
    if plt is not None:
        plt.close(fig)
    return f"_figures/{filename}"


def _render_speedup_figure(manifest: dict) -> str | None:
    """Render the geomean-/harmonic-mean-speedup-vs-baseline bar chart.

    ``geomean_speedup_vs_baseline`` is a required manifest field — present on
    every run this repo has ever written. ``harmonic_mean_speedup_vs_baseline``
    is additive-optional (``bench_contract.ManifestSignals``); when a
    pre-Eeckhout-metric payload lacks it, this renders a single-bar figure
    rather than fabricating a 0.0 bar, which would misreport "not measured"
    as "measured zero speedup".

    Returns ``None`` (writes nothing) when matplotlib isn't importable.
    """
    fig, ax = _new_figure(height=1.7)
    if fig is None or ax is None:
        return None
    baseline = manifest.get("baseline_solver_id", "lmfit")
    rows = [
        (
            "Geometric mean",
            manifest["geomean_speedup_vs_baseline"],
            _FIG_ACCENT_PRIMARY,
        ),
    ]
    harmonic = manifest.get("harmonic_mean_speedup_vs_baseline")
    if harmonic is not None:
        rows.append(("Harmonic mean", harmonic, _FIG_ACCENT_SECONDARY))
    labels = [row[0] for row in rows]
    values = [row[1] for row in rows]
    colors = [row[2] for row in rows]
    positions = list(range(len(rows)))
    ax.barh(positions, values, color=colors, height=0.5, zorder=3)
    ax.axvline(1.0, color=_FIG_INK, linestyle="--", linewidth=1, zorder=2)
    xmax = max([*values, 1.0]) * 1.22
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.set_xlabel(f"Speedup vs. {baseline} (×)")
    ax.text(
        1.0,
        len(rows) - 0.45,
        f" {baseline} baseline = 1.0×",
        color=_FIG_INK,
        fontsize=8,
        ha="left",
        va="top",
    )
    for pos, value in zip(positions, values, strict=True):
        ax.text(
            value + xmax * 0.015,
            pos,
            f"{value:.2f}×",
            va="center",
            fontsize=9,
            color=_FIG_INK,
        )
    fig.tight_layout(pad=0.6)
    return _save_figure(fig, "speedup-headline.svg")


def _render_backend_medians_figure(manifest: dict) -> str | None:
    """Render the per-backend median-speedup bar chart, when the manifest has it.

    Mirrors ``_format_backend_table``'s own optional handling field-for-field:
    ``backend_facts`` is a manifest-only, additive key (deliberately NOT on
    ``ManifestSignals``/the OpenAPI contract — see ``reports._headline``'s
    comment), so both CI pipelines can hand this script an older downloaded
    manifest that predates it. Same rule as the table: ``.get``, not a
    subscript, and a silent "no figure" rather than a ``KeyError`` that fails
    the docs build.
    """
    facts = manifest.get("backend_facts")
    if not facts:
        return None
    solver_ids = sorted(facts)
    labels: list[str] = []
    values: list[float] = []
    colors: list[tuple[float, float, float, float]] = []
    for solver_id in solver_ids:
        speedup = facts[solver_id].get("med_speedup")
        if speedup is None:
            continue  # backend ran zero cases, or every case was non-finite
        labels.append(solver_id)
        values.append(speedup)
        colors.append(_bar_color(solver_id))
    if not values:
        return None
    fig, ax = _new_figure(height=0.5 * len(values) + 1.1)
    if fig is None or ax is None:
        return None
    baseline = manifest.get("baseline_solver_id", "lmfit")
    positions = list(range(len(values)))
    ax.barh(positions, values, color=colors, height=0.6, zorder=3)
    ax.axvline(1.0, color=_FIG_INK, linestyle="--", linewidth=1, zorder=2)
    xmax = max([*values, 1.0]) * 1.22
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.6, len(values) - 0.4)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontfamily="monospace")
    ax.set_xlabel(f"Median speedup vs. {baseline} (×)")
    for pos, value in zip(positions, values, strict=True):
        ax.text(
            value + xmax * 0.015,
            pos,
            f"{value:.2f}×",
            va="center",
            fontsize=9,
            color=_FIG_INK,
        )
    fig.tight_layout(pad=0.6)
    return _save_figure(fig, "backend-medians.svg")


def _render_speed_figure(manifest: dict) -> str | None:
    """Render the per-backend median solve time (``med_ms``) on a log-x axis.

    Log scale, not linear: ``_render_backend_medians_figure`` already shows
    *relative* speed (``med_speedup``, all backends on one comparable linear
    scale by construction — they're ratios to the same baseline). This figure
    shows *absolute* solve time instead, and absolute per-case solve times
    genuinely span orders of magnitude here (spectrafit's own manifest-wide
    speedup is 10x+, i.e. its ``med_ms`` sits roughly a full decade below the
    slower backends') — a linear axis would crush the fast end of the chart
    into a sliver against the slow end, which is precisely the failure mode a
    log axis exists to fix. Kept as a horizontal bar chart (not a different
    chart type) so it reads as a sibling of the medians figure directly above
    it on the page: same orientation, same per-backend colour vocabulary,
    same layout, only the x-axis transform and the underlying field differ.

    Same optional-field handling as ``_render_backend_medians_figure``:
    ``backend_facts`` is manifest-only and additive, so ``.get`` plus a silent
    ``None`` return (no figure) is what keeps an older downloaded manifest
    from failing the docs build.
    """
    facts = manifest.get("backend_facts")
    if not facts:
        return None
    solver_ids = sorted(facts)
    labels: list[str] = []
    values: list[float] = []
    colors: list[tuple[float, float, float, float]] = []
    for solver_id in solver_ids:
        med_ms = facts[solver_id].get("med_ms")
        if med_ms is None or med_ms <= 0:
            continue  # log scale can't place a zero/negative/missing value
        labels.append(solver_id)
        values.append(med_ms)  # already milliseconds, per _fmt_ms's own convention
        colors.append(_bar_color(solver_id))
    if not values:
        return None
    fig, ax = _new_figure(height=0.5 * len(values) + 1.1)
    if fig is None or ax is None:
        return None
    positions = list(range(len(values)))
    ax.barh(positions, values, color=colors, height=0.6, zorder=3)
    ax.set_xscale("log")
    ax.set_ylim(-0.6, len(values) - 0.4)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontfamily="monospace")
    ax.set_xlabel("Median solve time (ms, log scale)")
    # Grid on the major log decades only — a horizontal bar chart's own bars
    # already carry the per-category comparison, the grid is purely a
    # log-scale reading aid so "one gridline = one order of magnitude" is
    # visible at a glance.
    ax.grid(
        axis="x",
        which="major",
        color=_FIG_INK,
        alpha=0.25,
        linewidth=0.6,
        zorder=1,
    )
    for pos, value in zip(positions, values, strict=True):
        label = _fmt_ms(value)
        ax.text(
            value * 1.12,
            pos,
            label,
            va="center",
            fontsize=9,
            color=_FIG_INK,
        )
    # Extra headroom on the right for the value labels beyond the last bar,
    # consistent in spirit with the *1.22 xmax pad used on the linear-scale
    # figures above (here expressed as a log-scale multiplicative factor).
    ax.set_xlim(min(values) / 1.8, max(values) * 2.2)
    fig.tight_layout(pad=0.6)
    return _save_figure(fig, "backend-speed.svg")


def _render_convergence_figure(manifest: dict) -> str | None:
    """Render each backend's ``success_rate`` (fraction of cases that converged) as a %.

    Speed and accuracy (the two figures above) say nothing about whether a
    backend actually finishes — a solver that fails half its cases could
    still look fast/accurate on the half it completes. ``success_rate`` is
    the field ``python/oracles/reports._backend_facts`` already computes for
    exactly this (``success_hits / success_total``); this figure is the only
    place on the page that surfaces it visually.

    Handles two distinct "can't plot this backend" cases, per instructions:
    ``success_rate is None`` (``_backend_facts`` returns ``None`` when
    ``success_total`` is 0 — see ``reports.py`` line ~402) and
    ``cases_run == 0`` (the backend is present in the manifest but never ran
    a case this run) both `continue` past that backend rather than plotting
    a fabricated 0%, mirroring ``_render_backend_medians_figure``'s existing
    "backend ran zero cases" skip.
    """
    facts = manifest.get("backend_facts")
    if not facts:
        return None
    solver_ids = sorted(facts)
    labels: list[str] = []
    values: list[float] = []
    colors: list[tuple[float, float, float, float]] = []
    for solver_id in solver_ids:
        f = facts[solver_id]
        if f.get("cases_run", 0) == 0:
            continue
        success_rate = f.get("success_rate")
        if success_rate is None:
            continue
        labels.append(solver_id)
        values.append(success_rate * 100.0)
        colors.append(_bar_color(solver_id))
    if not values:
        return None
    fig, ax = _new_figure(height=0.5 * len(values) + 1.1)
    if fig is None or ax is None:
        return None
    positions = list(range(len(values)))
    ax.barh(positions, values, color=colors, height=0.6, zorder=3)
    ax.set_xlim(0, 108)
    ax.set_ylim(-0.6, len(values) - 0.4)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontfamily="monospace")
    ax.set_xlabel("Cases converged (%)")
    for pos, value in zip(positions, values, strict=True):
        ax.text(
            value + 2.0,
            pos,
            f"{value:.1f}%",
            va="center",
            fontsize=9,
            color=_FIG_INK,
        )
    fig.tight_layout(pad=0.6)
    return _save_figure(fig, "backend-convergence.svg")


def _render_pareto_figure(manifest: dict) -> str | None:
    """Scatter of median solve time (log-x) vs. r², one point per case per backend.

    The three bar charts above each collapse a whole backend down to one
    aggregate number (its median). This shows the real per-case spread behind
    those medians — whether a backend's speed/accuracy trade-off is tight and
    consistent or scattered — using ``per_case_points`` (built by
    ``oracles.reports._per_case_points``): a manifest-only, additive field
    like ``backend_facts``, so an older manifest that predates it simply has
    no Pareto figure rather than a build failure.

    spectrafit-core is drawn LAST (so it sits on top of, not under, the other
    backends' points) at full opacity and a larger marker; every other
    backend is muted underneath — the same highlight/mute rule
    :func:`_bar_color` applies to the bar charts, extended to a scatter where
    z-order also matters, not just colour.
    """
    points = manifest.get("per_case_points")
    if not points:
        return None
    # spectrafit-core sorts last so it draws on top of the muted backends.
    solver_ids = sorted(points, key=lambda s: (s == "spectrafit", s))
    series: list[tuple[str, list[float], list[float]]] = []
    for solver_id in solver_ids:
        ms = [p["ms"] for p in points[solver_id] if p.get("ms", 0) > 0]
        r2 = [p["r2"] for p in points[solver_id] if p.get("ms", 0) > 0]
        if ms:
            series.append((solver_id, ms, r2))
    if not series:
        return None
    fig, ax = _new_figure(height=3.4)
    if fig is None or ax is None:
        return None
    for solver_id, ms, r2 in series:
        highlight = solver_id == "spectrafit"
        ax.scatter(
            ms,
            r2,
            s=22 if highlight else 11,
            color=_SOLVER_COLORS.get(solver_id, _FIG_INK),
            alpha=1.0 if highlight else 0.35,
            edgecolors="none",
            zorder=3 if highlight else 2,
            label=solver_id,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Median solve time (ms, log scale)")
    ax.set_ylabel("r²")
    legend = ax.legend(loc="lower left", frameon=False, fontsize=8, labelcolor=_FIG_INK)
    for handle in legend.legend_handles:
        handle.set_alpha(1.0)  # legend swatches stay legible even for muted series
    fig.tight_layout(pad=0.6)
    return _save_figure(fig, "pareto.svg")


def _render_speedup_distribution_figure(manifest: dict) -> str | None:
    """Horizontal box plot of per-case speedup spread (vs. the baseline), per backend.

    ``_render_backend_medians_figure`` already shows median speedup as one bar
    per backend; this shows the full per-case distribution behind that single
    number — a backend fast on median but wildly inconsistent case-to-case
    looks very different here from one that is consistently fast. Same
    manifest-only ``per_case_points`` field as the Pareto figure above (a
    manifest predating it simply has no distribution figure).
    """
    points = manifest.get("per_case_points")
    if not points:
        return None
    solver_ids = [s for s in sorted(points) if any("speedup" in p for p in points[s])]
    if not solver_ids:
        return None
    data = [[p["speedup"] for p in points[solver_id] if "speedup" in p] for solver_id in solver_ids]
    fig, ax = _new_figure(height=0.6 * len(solver_ids) + 1.3)
    if fig is None or ax is None:
        return None
    positions = list(range(len(solver_ids)))
    box_plot = ax.boxplot(
        data,
        positions=positions,
        vert=False,
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": _FIG_INK, "linewidth": 1.4},
    )
    for i, solver_id in enumerate(solver_ids):
        highlight = solver_id == "spectrafit"
        hex_color = _SOLVER_COLORS.get(solver_id, _FIG_INK)
        box = box_plot["boxes"][i]
        box.set_facecolor(_rgba(hex_color, 0.85 if highlight else 0.35))
        box.set_edgecolor(hex_color)
        box.set_linewidth(1.6 if highlight else 1.0)
    for whisker in box_plot["whiskers"]:
        whisker.set_color(_FIG_INK)
        whisker.set_alpha(0.6)
    for cap in box_plot["caps"]:
        cap.set_color(_FIG_INK)
        cap.set_alpha(0.6)
    baseline = manifest.get("baseline_solver_id", "lmfit")
    ax.axvline(1.0, color=_FIG_INK, linestyle="--", linewidth=1, zorder=1)
    ax.set_xscale("log")
    ax.set_ylim(-0.6, len(solver_ids) - 0.4)
    ax.set_yticks(positions)
    ax.set_yticklabels(solver_ids, fontfamily="monospace")
    ax.set_xlabel(f"Per-case speedup vs. {baseline} (×, log scale)")
    fig.tight_layout(pad=0.6)
    return _save_figure(fig, "speedup-distribution.svg")


def _render_figures(manifest: dict) -> dict[str, str]:
    """Render every figure this manifest supports; return ``{key: page-relative path}``.

    The single I/O entry point for this section — called once from
    :func:`render`, never from inside a ``_format_*`` function, so those stay
    pure string builders (existing convention in this module). A key is
    simply absent from the returned dict for any figure that didn't render
    (missing matplotlib, or — for ``backend_medians``, ``backend_speed``, and
    ``backend_convergence`` — a manifest that predates ``backend_facts``, or
    one where every backend is missing the specific field that figure needs);
    callers check with ``.get`` and degrade to no image rather than a broken
    link, same failure mode as the rest of this module's "missing data means
    less page, not a crashed build" rule.
    """
    figures: dict[str, str] = {}
    speedup_path = _render_speedup_figure(manifest)
    if speedup_path is not None:
        figures["speedup"] = speedup_path
    medians_path = _render_backend_medians_figure(manifest)
    if medians_path is not None:
        figures["backend_medians"] = medians_path
    speed_path = _render_speed_figure(manifest)
    if speed_path is not None:
        figures["backend_speed"] = speed_path
    convergence_path = _render_convergence_figure(manifest)
    if convergence_path is not None:
        figures["backend_convergence"] = convergence_path
    pareto_path = _render_pareto_figure(manifest)
    if pareto_path is not None:
        figures["pareto"] = pareto_path
    distribution_path = _render_speedup_distribution_figure(manifest)
    if distribution_path is not None:
        figures["speedup_distribution"] = distribution_path
    return figures


def _format_speedup_figure(figures: dict[str, str], baseline: str) -> str:
    """Markdown fragment embedding the speedup-headline figure, or ``""`` without one."""
    path = figures.get("speedup")
    if not path:
        return ""
    return f"""
![Horizontal bar chart of geometric-mean and harmonic-mean speedup versus the {baseline} baseline, with a dashed reference line at 1.0×.]({path})
"""


def _format_backend_medians_figure(figures: dict[str, str]) -> str:
    """Markdown fragment embedding the backend-medians figure, or ``""`` without one."""
    path = figures.get("backend_medians")
    if not path:
        return ""
    return f"""
![Horizontal bar chart of each backend's median speedup versus the baseline, one bar per backend, coloured to match the table above.]({path})
"""


def _format_speed_figure(figures: dict[str, str]) -> str:
    """Markdown fragment embedding the backend-speed figure, or ``""`` without one."""
    path = figures.get("backend_speed")
    if not path:
        return ""
    return f"""
![Horizontal bar chart of each backend's median solve time in milliseconds, log-scaled on the x-axis because solve times span orders of magnitude, one bar per backend, coloured to match the table above.]({path})
"""


def _format_convergence_figure(figures: dict[str, str]) -> str:
    """Markdown fragment embedding the convergence figure, or ``""`` without one."""
    path = figures.get("backend_convergence")
    if not path:
        return ""
    return f"""
![Horizontal bar chart of the percentage of cases each backend converged on, one bar per backend, coloured to match the table above.]({path})
"""


def _format_pareto_figure(figures: dict[str, str]) -> str:
    """Markdown fragment embedding the Pareto scatter, or ``""`` without one."""
    path = figures.get("pareto")
    if not path:
        return ""
    return f"""
### Speed vs. accuracy, case by case

Every dot is one benchmark case for one backend — spectrafit-core drawn on
top and at full colour, the other backends muted underneath, so the real
per-case spread is visible without erasing the comparison.

![Scatter plot of median solve time (log scale) versus r² for every benchmark case, spectrafit-core highlighted in full colour on top of the muted other backends.]({path})
"""


def _format_speedup_distribution_figure(figures: dict[str, str]) -> str:
    """Markdown fragment embedding the speedup-distribution figure, or ``""`` without one."""
    path = figures.get("speedup_distribution")
    if not path:
        return ""
    return f"""
### Speedup spread across cases

The median-speedup bar above is one number; this is the distribution behind
it — how consistent each backend actually is from case to case.

![Horizontal box plot of per-case speedup versus the baseline, one box per backend, spectrafit-core highlighted.]({path})
"""


def _format_hero_proof(manifest: dict[str, Any], gate: GateView, accuracy: AccuracyView) -> str:
    """Render the verdict on the accuracy as a compact strip for the home page.

    The strip says in plain words what was checked and how it came out. It has no speed
    figure and neither the run id nor case ids; those stand on the performance page. The
    number of known failures stays, with a link to their list.

    Args:
        manifest (dict[str, Any]): Parsed ``manifest.json`` of the run.
        gate (GateView): Verdict of :func:`gate_view`, read for failures only.
        accuracy (AccuracyView): Verdict of :func:`accuracy_view`.

    Returns:
        str: An HTML fragment.
    """
    badge, word = {
        "passed": ("pass", "passed"),
        "failed": ("fail", "failed"),
        "unknown": ("pending", "not known"),
    }[accuracy.state]
    nist, bars, n_cases = accuracy.nist, accuracy.error_bars, manifest["n_cases"]
    mantissa, exponent = f"{accuracy.max_delta_r2:.1e}".split("e")
    power = f"{mantissa}&nbsp;&times;&nbsp;10<sup>&minus;{abs(int(exponent))}</sup>"
    largest = power if accuracy.max_delta_r2 else "0"
    difference = f"<i>r</i>&sup2; differs by {largest} at most where the two can be compared"
    if not accuracy.same_fit:
        difference = f"<i>r</i>&sup2; differs too much, by up to {largest}"
    lines = [
        f"<strong>NIST:</strong> {nist.passed} of {nist.total} certified datasets, "
        f"to {math.floor(nist.digits)} digits or more"
        if nist
        else "<strong>NIST:</strong> result missing",
        f"<strong>{manifest['baseline_solver_id']}:</strong> {difference}",
        f"<strong>Error bars:</strong> {bars.coverage:.1%} of the values within one, "
        f"{bars.nominal:.1%} expected"
        if bars
        else "<strong>Error bars:</strong> result missing",
    ]
    if gate.regressions:
        lines.append(f"<strong>New failures:</strong> {gate.regressions} of {n_cases} cases")
    if count := len(gate.known_failures):
        verb = "is" if count == 1 else "are"
        lines.append(
            f"{count} of {n_cases} cases {verb} <a href=\"{{{{ 'performance/' | url }}}}#known-failures\">"
            "known to fail</a>",
        )
    items = "\n".join(f"    <li>{line}</li>" for line in lines)
    return f"""\
<div class="sf-hero__proof">
  <span class="sf-hero__proof-badge sf-hero__proof-badge--{badge}">Accuracy check {word}</span>
  <a class="sf-hero__proof-link" href="{{{{ 'performance/' | url }}}}">Full benchmark &rarr;</a>
  <ul class="sf-hero__proof-list">
{items}
  </ul>
</div>
"""


def _format_hero_other_version(other: str) -> str:
    """Render the strip of the home page while no run of this version exists."""
    return f"""\
<div class="sf-hero__proof">
  <span class="sf-hero__proof-badge sf-hero__proof-badge--pending">Accuracy check not run yet</span>
  <a class="sf-hero__proof-link" href="{{{{ 'performance/' | url }}}}">Full benchmark &rarr;</a>
  <ul class="sf-hero__proof-list">
    <li>The last benchmark was made with {other}.</li>
  </ul>
</div>
"""


def render(manifest_path: str | None, *, ci_runner: bool = False) -> tuple[Path, Path]:
    """Write ``docs/performance/index.md`` and the hero proof strip, returning both paths.

    Falls back to the "no data yet" placeholders when *manifest_path* is unset or the
    file doesn't exist — never raises for a missing manifest. The no-data branch
    returns BEFORE ``_render_figures`` is ever called: no manifest means no figures,
    not empty/placeholder ones, and it means matplotlib is never even imported for a
    no-data build — the same "don't pay for what you don't need" reasoning as
    ``resolve_manifest``'s lazy ``oracles.reports`` import below. *ci_runner* labels
    the speed figures of the page as CI-runner measurements.
    """
    PAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    HERO_PROOF_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not manifest_path or not Path(manifest_path).is_file():
        PAGE_PATH.write_text(_NO_DATA_PAGE, encoding="utf-8")
        HERO_PROOF_PATH.write_text(_NO_DATA_HERO_PROOF, encoding="utf-8")
        return PAGE_PATH, HERO_PROOF_PATH
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    figures = _render_figures(manifest)
    gate = gate_view(manifest, failed_check=statistics_failed(Path(manifest_path)))
    error_bars = error_bar_view(Path(manifest_path))
    no_results = results_missing(Path(manifest_path))
    other = other_version(manifest)
    accuracy = accuracy_view(
        manifest,
        gate,
        nist=nist_view(Path(manifest_path)),
        error_bars=error_bars,
    )
    PAGE_PATH.write_text(
        _format_summary(
            manifest,
            figures,
            gate,
            ci_runner=ci_runner,
            error_bars=error_bars,
            no_results=no_results,
            accuracy=accuracy,
            other=other,
        ),
        encoding="utf-8",
    )
    hero = (
        _format_hero_other_version(other) if other else _format_hero_proof(manifest, gate, accuracy)
    )
    HERO_PROOF_PATH.write_text(hero, encoding="utf-8")
    return PAGE_PATH, HERO_PROOF_PATH


def resolve_manifest(explicit: str | None) -> str | None:
    """Return the manifest path to render from, or ``None`` for the placeholders.

    *explicit* (``BENCHMARK_MANIFEST_PATH``) always wins — both CI pipelines set
    it (`.gitlab/65-docs.yml`, `.github/workflows/docs-pages.yml`), so CI
    behaviour is unchanged by this function.

    When it is unset, fall back to the newest local run instead of rendering the
    "no data yet" placeholder. Without this, ``poe docs_build`` produced a
    different page than CI did for the same commit — a local-vs-remote parity gap
    with no documented rule covering it, and the reason the performance page read
    "no benchmark run is available" on every local build while completed runs sat
    in ``.spectrafit_reports/``.

    ``latest_results`` returns a *path* and never reads the (large) results.json,
    so this stays cheap. The import is lazy and guarded: a docs build must not
    fail because the benchmark engine isn't importable in the docs dep group —
    the same principle as the missing-manifest fallback in ``render``.
    """
    if explicit:
        return explicit
    try:
        from oracles.reports import latest_results
    except ImportError:
        return None
    latest = latest_results("benchmark")
    if latest is None:
        return None
    manifest = latest.parent / "manifest.json"
    return str(manifest) if manifest.is_file() else None


if __name__ == "__main__":
    resolved = resolve_manifest(os.environ.get("BENCHMARK_MANIFEST_PATH"))
    # Name the run actually used — a silent fallback to an unexpected local run
    # is otherwise indistinguishable from a correct one in the build log.
    print(f"manifest: {resolved or '<none — rendering placeholders>'}")
    page, proof = render(resolved, ci_runner=running_in_ci())
    print(f"wrote {page}")
    print(f"wrote {proof}")
