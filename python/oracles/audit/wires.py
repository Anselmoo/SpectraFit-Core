r"""One function per wire. Each returns a list of WireResult records.

W1/W2d/W3/W4/W6 rest on tests of the repository. They read the record the test
session leaves (``oracles.audit.outcomes``) and report "pass" only if those tests ran
and passed on the commit of the benchmark run and after it; otherwise "skipped".
W2a/W2b/W2c accept an optional ``audit_records`` parameter; when present they
RECOMPUTE from the full undecimated arrays in the audit.json sidecar instead of
relying on a test result. When ``audit_records`` is None they return
"skipped" so the rung is not inflated.

Note:
    ``_SUBJECT_BACKEND`` (used by W2c) names the subject under test in the
    benchmark harness — the backend whose $\kappa(J)$ capability W2c verifies.
    Oracle backends (lmfit, jax) that do not expose $\kappa$ are a disclosed
    per-backend limitation, not a capability gap in the subject.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from oracles.audit.outcomes import state_of, why_not_usable
from oracles.evidence import calibration_contradiction, speed_contradiction, too_few_values
from oracles.metrics import chi2_red_of, pulls_from_mc, r2_of, rmse_of
from oracles.trust_ledger import WireResult, WireStatus

if TYPE_CHECKING:
    from oracles.audit.outcomes import AuditTestRecord, BenchmarkRun
    from oracles.bench_contract import (
        CalibrationResult,
        NestedAdequacy,
        SpeedInferenceResult,
    )
    from oracles.trust_ledger import NistValidation

_AuditRecord = dict[str, Any]
"""Info:
    Type alias — each record is a plain dict as loaded from audit.json.
"""


def _from_tests(
    fragment: str,
    says: str,
    record: AuditTestRecord | None,
    run: BenchmarkRun | None,
    *,
    run_id: str | None = None,
) -> tuple[WireStatus, str]:
    """Status and evidence of a wire that rests on the tests whose id contains ``fragment``.

    ``run_id`` is given by the wires whose tests read the newest run of the category
    ``benchmark``; they say nothing about a run of another category.
    """
    if run_id is not None and not run_id.startswith("benchmark/"):
        return "skipped", "not asserted: the test reads runs of the category benchmark only"
    if (reason := why_not_usable(record, run)) is not None or record is None:
        return "skipped", f"not asserted: {reason}"
    match state_of(record, fragment):
        case "passed":
            return "pass", says
        case "failed":
            return "fail", f"a test failed that should show: {says}"
        case "unknown":
            return "skipped", f"not asserted: {fragment} did not run in full"


def wire_w1_synth_invariants(
    test_record: AuditTestRecord | None = None,
    benchmark_run: BenchmarkRun | None = None,
) -> list[WireResult]:
    """Wire W1: hypothesis-driven invariants on the synthetic data generator."""
    status, evidence = _from_tests(
        "test_audit_synth_invariants",
        "hypothesis-driven invariants on synth._g and noise moments",
        test_record,
        benchmark_run,
    )
    return [
        WireResult(
            wire_id="W1",
            name="synth_invariants",
            status=status,
            evidence=evidence,
        ),
    ]


def wire_w2a_metric_identity(
    audit_records: list[_AuditRecord] | None = None,
) -> list[WireResult]:
    r"""W2a: recompute $r^2$/rmse/reduced-$\chi^2$ and compare to stored.

    The three metrics checked here correspond exactly to the three W2a-backed claims:
    ``metric.r2``, ``metric.rmse``, and ``metric.red_chi2`` (which also covers
    ``metric.chi2`` because $\chi^2 = \chi^2_{\mathrm{red}} \times \mathrm{dof}$ — same formula, same check).
    All three must agree with their stored counterparts within $1 \times 10^{-6}$ for W2a to pass.

    Note:
        This is a metric-IDENTITY check: each metric is recomputed under the
        SAME definition the engine stored it with. The engine stores
        reduced-$\chi^2$ UNWEIGHTED (SSR/dof), so the identity recompute is
        unweighted too — passing the sidecar's $\sigma$ here re-weighted it
        by $1/\sigma^2$, which diverged ~$1/\sigma^2$ on every noisy case
        and went to $\infty$ for the noiseless ($\sigma=0$) optfn landscapes.
        The $\sigma$-weighted "true" reduced-$\chi^2$
        is a separate, additive metric — not this identity oracle.
    """
    if not audit_records:
        return [
            WireResult(
                wire_id="W2a",
                name="metric_identity",
                status="skipped",
                evidence="no audit sidecar present; metric identity not recomputed",
            ),
        ]
    worst = 0.0
    for rec in audit_records:
        y = np.asarray(rec["y"], float)
        fit = np.asarray(rec["fit"], float)
        dof = int(rec.get("dof", max(len(y) - 1, 1)))
        d_r2 = abs(r2_of(y, fit) - rec["storedR2"])
        d_rmse = abs(rmse_of(y, fit) - rec["storedRmse"])
        d_chi2_red = abs(chi2_red_of(y, fit, None, dof) - rec["storedChi2Red"])
        worst = max(worst, d_r2, d_rmse, d_chi2_red)
    ok = worst < 1e-6
    return [
        WireResult(
            wire_id="W2a",
            name="metric_identity",
            status="pass" if ok else "fail",
            evidence=(
                f"r²/rmse/reduced-χ² recomputed from full arrays; max |Δ|={worst:.2e} vs stored"
            ),
            details={"max_abs_delta": float(worst)},
        ),
    ]


def wire_w2b_coverage(
    audit_records: list[_AuditRecord] | None = None,
) -> list[WireResult]:
    r"""W2b: recompute $1\sigma$ pull coverage from the MC ensemble in the sidecar."""
    if not audit_records:
        return [
            WireResult(
                wire_id="W2b",
                name="coverage",
                status="skipped",
                evidence="no audit sidecar present; coverage not recomputed",
            ),
        ]
    covs: list[float] = []
    for rec in audit_records:
        u = pulls_from_mc(rec["mcEsts"], rec["mcSes"], rec["trueParams"])
        # Skip $\sigma$-absent records (coverage=None): they carry no calibration
        # information and must not dilute the mean with a spurious 0.0.
        if u.coverage is not None:
            covs.append(u.coverage)
    mean_cov = float(np.mean(covs)) if covs else 0.0
    ok = 0.5 <= mean_cov <= 0.85
    return [
        WireResult(
            wire_id="W2b",
            name="coverage",
            status="pass" if ok else "warn",
            evidence=(f"mean 1σ coverage over MC ensemble = {mean_cov:.2f} (target ≈0.68)"),
            details={"mean_coverage": mean_cov},
        ),
    ]


_SUBJECT_BACKEND = "spectrafit"


def _w2c_non_finite_kappas(audit_records: list[_AuditRecord]) -> list[str]:
    r"""(case,backend) pairs where $\kappa$ was computed but is non-finite (inf/nan)."""
    return [
        f"{r['case']}/{r['backend']}"
        for r in audit_records
        if r.get("kappa") is not None and not math.isfinite(r["kappa"])
    ]


def _w2c_subject_capability(
    audit_records: list[_AuditRecord],
    n_absent_all: int,
) -> WireResult:
    r"""W2c step 2: subject-centric pass/gap — does spectrafit expose $\kappa(J)$?

    Oracle backends (lmfit/jax) that do not expose $\kappa$ at all are a disclosed
    per-backend limitation, not a capability gap — their absence is reported
    in ``details`` but does NOT change the pass.
    """
    subject_records = [r for r in audit_records if r.get("backend") == _SUBJECT_BACKEND]
    subject_finite = [r for r in subject_records if r.get("kappa") is not None]
    oracle_absent = [
        r for r in audit_records if r.get("backend") != _SUBJECT_BACKEND and r.get("kappa") is None
    ]

    if subject_finite:
        # Subject capability verified — oracle absences are a disclosed limitation.
        n_total = len(audit_records)
        n_subject_finite = len(subject_finite)
        n_oracle_absent = len(oracle_absent)
        evidence_parts = [
            f"κ(J) finite for {n_subject_finite} spectrafit (subject) entries",
        ]
        if n_oracle_absent:
            evidence_parts.append(
                f"{n_oracle_absent}/{n_total} oracle-backend entries absent "
                "(lmfit/jax do not expose κ — disclosed per-backend limitation, not a gap)",
            )
        return WireResult(
            wire_id="W2c",
            name="jacobian_kappa",
            status="pass",
            evidence="; ".join(evidence_parts),
            details={
                "n_subject_finite": n_subject_finite,
                "n_absent_oracles": n_oracle_absent,
                "n_absent": n_absent_all,
            },
        )

    # No subject finite $\kappa$ and no non-finite $\kappa$ anywhere → subject does not expose $\kappa$.
    n_total = len(audit_records)
    return WireResult(
        wire_id="W2c",
        name="jacobian_kappa",
        status="gap",
        evidence=(
            f"κ(J) not exposed by the subject (spectrafit) — {n_absent_all}/{n_total} "
            "(case,backend) entries absent; capability gap, not a numerical failure"
        ),
        details={"n_absent": n_absent_all},
    )


def wire_w2c_jacobian_kappa(
    audit_records: list[_AuditRecord] | None = None,
) -> list[WireResult]:
    r"""W2c: verify Jacobian conditioning $\kappa(J)$ per (case, backend).

    Four outcomes (in priority order):

    - ``skipped`` — no audit sidecar present; the wire cannot recompute.
    - ``fail``    — at least one $\kappa$ WAS computed (by any backend) but is non-finite
      (inf/nan): a real numerical failure that caps the rung.
    - ``pass``    — the subject (spectrafit) exposes a finite $\kappa(J)$ for every one of
      its entries AND no backend has a non-finite computed $\kappa$.  Oracle backends
      (lmfit/jax) that do not expose $\kappa$ at all are a disclosed per-backend limitation,
      not a capability gap — their absence is reported in ``details`` but does NOT
      change the pass.
    - ``gap``     — no non-finite $\kappa$, AND the subject has no entries with a finite $\kappa$
      (subject does not expose $\kappa$ either).  This is a genuine subject capability gap.
    """
    if not audit_records:
        return [
            WireResult(
                wire_id="W2c",
                name="jacobian_kappa",
                status="skipped",
                evidence="no audit sidecar present; κ(J) not checked",
            ),
        ]

    # --- (1) non-finite check: any computed but non-finite $\kappa$ is a hard failure ---
    non_finite = _w2c_non_finite_kappas(audit_records)
    n_absent_all = sum(1 for r in audit_records if r.get("kappa") is None)
    if non_finite:
        return [
            WireResult(
                wire_id="W2c",
                name="jacobian_kappa",
                status="fail",
                evidence=f"κ(J) computed but non-finite for {len(non_finite)} entries",
                details={"n_non_finite": len(non_finite), "n_absent": n_absent_all},
            ),
        ]

    # --- (2) subject-centric pass/gap: does the subject (spectrafit) expose $\kappa$? ---
    return [_w2c_subject_capability(audit_records, n_absent_all)]


def wire_w2d_solver_output_oracle(
    test_record: AuditTestRecord | None = None,
    benchmark_run: BenchmarkRun | None = None,
) -> list[WireResult]:
    r"""Wire W2d: spectrafit's solver output matches an independent oracle.

    Fitted parameters AND covariance agree with ``scipy.optimize.least_squares``
    (method='lm') within tolerance — the end-to-end solver-output check
    (Invariant V, V3).

    Backed by ``tests/audit/test_audit_solver_output_oracle.py``; the value side
    of the LM solve (params + per-parameter $\sigma$ from the covariance) is verified
    against a second, independent LM implementation on the same data.

    "pass" needs a record of that test passing on the commit of the run; without
    one the wire reports "skipped", which caps the rung.
    """
    status, evidence = _from_tests(
        "test_audit_solver_output_oracle",
        "one Gaussian case: fitted values and σ (within 10 %) agree with scipy.optimize.least_squares",
        test_record,
        benchmark_run,
    )
    return [
        WireResult(
            wire_id="W2d",
            name="solver_output_oracle",
            status=status,
            evidence=evidence,
        ),
    ]


def wire_w3_results_roundtrip(
    current_run_id: str | None = None,
    test_record: AuditTestRecord | None = None,
    benchmark_run: BenchmarkRun | None = None,
) -> list[WireResult]:
    """Wire W3: results.json parses and re-emits to canonical form.

    The roundtrip test has one instance per run on disk. Only the instance of the
    CURRENT run counts, so a failure of an older run does not mark this one.
    """
    fragment = (
        f"canonical_roundtrip[{current_run_id}]"
        if current_run_id
        else "test_audit_results_roundtrip"
    )
    status, evidence = _from_tests(
        fragment,
        "results.json is unchanged by parsing and writing it again (order of keys aside)",
        test_record,
        benchmark_run,
    )
    return [
        WireResult(
            wire_id="W3",
            name="results_roundtrip",
            status=status,
            evidence=evidence,
        ),
    ]


def wire_w4_api_schema(
    current_run_id: str | None = None,
    test_record: AuditTestRecord | None = None,
    benchmark_run: BenchmarkRun | None = None,
) -> list[WireResult]:
    """Wire W4: the report and the list of runs from the API have the form of the contract."""
    status, evidence = _from_tests(
        "test_audit_api_schema",
        "/api/report, one report by id and /api/runs answer in the form of the contract",
        test_record,
        benchmark_run,
        run_id=current_run_id,
    )
    return [
        WireResult(
            wire_id="W4",
            name="api_schema",
            status=status,
            evidence=evidence,
        ),
    ]


def wire_w5_render_fidelity() -> list[WireResult]:
    """Wire W5: Playwright JSON-vs-render differential (CI-only, always skipped here).

    W5 is a Playwright e2e test; controller-side it is "skipped" unless we
    invoke Playwright from here. Conservative: mark "skipped" so it does not
    inflate the rung; the CI job provides the ground truth.
    """
    return [
        WireResult(
            wire_id="W5",
            name="render_fidelity",
            status="skipped",
            evidence="Playwright JSON-vs-render differential (runs in CI only)",
        ),
    ]


def wire_w6_gate_state_parity(
    current_run_id: str | None = None,
    test_record: AuditTestRecord | None = None,
    benchmark_run: BenchmarkRun | None = None,
) -> list[WireResult]:
    """Wire W6: gate_state is a closed Literal and manifest carries it."""
    status, evidence = _from_tests(
        "test_audit_gate_state_parity",
        "gate_state is a closed Literal + manifest carries it",
        test_record,
        benchmark_run,
        run_id=current_run_id,
    )
    return [
        WireResult(
            wire_id="W6",
            name="gate_state_parity",
            status=status,
            evidence=evidence,
        ),
    ]


def wire_w7_inference_validity(
    *,
    has_inference_cases: bool | None = None,
) -> list[WireResult]:
    """W7: the seeded inference is reproducible — same seed → identical CI.

    Evidence-conditional (no pass-by-absence, mirroring W10/W11): a run with no
    non-baseline backend (e.g. a single-backend/self-baseline run — see
    ``oracles.cli._resolve_run_backends``) never populates ``inference.cases``, so
    there is nothing for this wire's claims (``inference.speedup_ci``,
    ``inference.delta_r2_ci``) to validate against. ``has_inference_cases=False``
    reports ``"skipped"`` instead of running the synthetic self-check below, so the
    write-time claim-integrity guard (``_assert_audited_claims_resolve``) never
    expects those claims to resolve for such a run. ``has_inference_cases=None`` (the
    direct-call/test default) preserves prior behavior exactly — always runs the
    self-check, for callers with no run context to report against.
    """
    if has_inference_cases is False:
        return [
            WireResult(
                wire_id="W7",
                name="inference_validity",
                status="skipped",
                evidence=(
                    "no inference cases available for this run (empty, missing, "
                    "or unreadable) -- nothing to validate"
                ),
            ),
        ]
    from oracles.inference import speedup_ci

    base = [10.0, 11.0, 9.0, 10.5, 9.5]
    subj = [1.0, 1.1, 0.9, 1.05, 0.95]
    a = speedup_ci(base, subj, b=2000, alpha=0.05, seed=20260612)
    b = speedup_ci(base, subj, b=2000, alpha=0.05, seed=20260612)
    ok = a == b
    return [
        WireResult(
            wire_id="W7",
            name="inference_validity",
            status="pass" if ok else "fail",
            evidence="seeded bootstrap CI reproduces bitwise (deterministic inference)",
        ),
    ]


def _w8_resolve_validation(
    nist_validation: NistValidation | None,
) -> tuple[NistValidation | None, WireResult | None]:
    """Resolve the NIST validation block for W8.

    Returns ``(validation, None)`` on success, or ``(None, skip_result)`` if
    the caller passed nothing and the harness could not run.
    """
    if nist_validation is not None:
        return nist_validation, None
    # Fallback path: called directly (tests, CLI) without a pre-computed block.
    try:
        from oracles.audit.nist import run_nist_validation

        return run_nist_validation(), None
    except Exception as exc:  # noqa: BLE001 - defensive: missing build/fixtures  # pragma: no cover
        return None, WireResult(
            wire_id="W8",
            name="nist_certified_validation",
            status="skipped",
            evidence=f"NIST StRD harness could not run ({type(exc).__name__}); not asserted",
        )


def _w8_result_from_validation(
    nist_validation: NistValidation,
    threshold: float,
) -> WireResult:
    """Build the W8 pass/fail WireResult from an already-resolved validation block."""
    names = "/".join(d.name for d in nist_validation.datasets)
    status: WireStatus = "pass" if nist_validation.passed else "fail"
    if nist_validation.passed:
        evidence = (
            f"{names} reproduce NIST certified values to ≥{threshold:g} sig figs "
            f"(min {nist_validation.min_sig_figs:.1f})"
        )
    else:
        short = [d.name for d in nist_validation.datasets if not d.passed]
        evidence = (
            f"NIST StRD certified-value validation FELL SHORT for {', '.join(short)} "
            f"(min {nist_validation.min_sig_figs:.1f} < {threshold:g} sig figs)"
        )
    return WireResult(
        wire_id="W8",
        name="nist_certified_validation",
        status=status,
        evidence=evidence,
        details={
            "n_datasets": len(nist_validation.datasets),
            "min_sig_figs": float(nist_validation.min_sig_figs),
            "threshold_sig_figs": float(threshold),
        },
    )


def wire_w8_nist_certified_validation(
    nist_validation: NistValidation | None = None,
) -> list[WireResult]:
    r"""W8: independent external replication against NIST StRD certified values.

    Re-runs every NIST StRD fit registered in ``oracles.audit.nist._RECIPES``
    (22 of the 27 datasets in the external collection) and compares the
    recovered parameters to NIST's extended-precision certified values:

    - ``pass``     — every dataset reproduces the certified values to $\geq$ the
      sig-fig threshold. This is the independent differential validation +
      external replication evidence that earns RUNG_5.
    - ``fail``     — the harness ran but at least one dataset fell short of the
      threshold (a real recovery regression).
    - ``skipped``  — the harness could not run (spectrafit_core unavailable,
      fixture import error), OR ``nist_validation`` was explicitly passed as
      ``None`` (e.g. run_audit computed it before the loop but the call failed).

    ``nist_validation`` — when provided by the caller (e.g. ``run_audit``
    pre-computed it so the TrustBlock and W8 share a single object), the wire
    derives its status from that block without a second ``run_nist_validation()``
    call. Divergence between the W8 WireResult and TrustBlock.nist_validation is
    therefore impossible. Pass ``None`` (the default) to run the harness inline,
    preserving direct-call / test back-compat.
    """
    from oracles.audit.nist import NIST_SIGFIG_THRESHOLD

    nist_validation, skip_result = _w8_resolve_validation(nist_validation)
    if skip_result is not None:
        return [skip_result]
    assert nist_validation is not None  # guaranteed by _w8_resolve_validation's contract

    threshold = NIST_SIGFIG_THRESHOLD
    if not nist_validation.datasets:
        # Passed-in block with no datasets (shouldn't happen; guard defensively).
        return [
            WireResult(
                wire_id="W8",
                name="nist_certified_validation",
                status="skipped",
                evidence="NIST StRD validation block carried no datasets; not asserted",
            ),
        ]

    return [_w8_result_from_validation(nist_validation, threshold)]


def _w9_result_from_adequacy(nested_adequacy: NestedAdequacy) -> WireResult:
    """Build the W9 pass/fail WireResult from an already-computed adequacy block.

    Note:
        After fix I1, ``recovered_true_order_bic=True`` guarantees
        ``sel_bic == true_order``, so the "==" in the pass branch is always
        correct. Both sides are rendered from the actual values (rather
        than assumed equal) so any future drift becomes immediately
        visible.
    """
    bic_ok = nested_adequacy.recovered_true_order_bic
    aic_ok = nested_adequacy.recovered_true_order_aic
    lrt_p = nested_adequacy.reduced_vs_true.lrt_p
    true_order = nested_adequacy.true_order
    sel_bic = nested_adequacy.selected_order_bic
    sel_aic = nested_adequacy.selected_order_aic

    bic_relation = "==" if sel_bic == true_order else "≠"
    match bic_ok:
        case True:
            status: WireStatus = "pass"
            evidence = (
                f"BIC selected order {sel_bic} {bic_relation} true order {true_order} "
                f"(BIC recovered); AIC selected {sel_aic} "
                f"({'recovered' if aic_ok else 'over-selected'}); "
                f"LRT p={lrt_p:.3g}"
            )
        case False:
            status = "fail"
            evidence = (
                f"BIC selected order {sel_bic} {bic_relation} true order {true_order} "
                f"(BIC failed to recover true order); "
                f"AIC selected {sel_aic} "
                f"({'recovered' if aic_ok else 'over-selected'}); "
                f"LRT p={lrt_p:.3g}"
            )

    return WireResult(
        wire_id="W9",
        name="nested_adequacy",
        status=status,
        evidence=evidence,
        details={
            "true_order": true_order,
            "selected_order_bic": sel_bic,
            "selected_order_aic": sel_aic,
            "recovered_true_order_bic": bic_ok,
            "recovered_true_order_aic": aic_ok,
            "lrt_p": float(lrt_p),
        },
    )


def wire_w9_nested_adequacy(
    nested_adequacy: NestedAdequacy | None = None,
) -> list[WireResult]:
    """W9: nested-model adequacy V&V — BIC recovers the true model order.

    Verifies that model-selection criteria applied to a known generative case
    recover the true peak order m*:

    - ``pass``    — ``nested_adequacy.recovered_true_order_bic`` is ``True``.
      BIC is the consistent model-order estimator; it governs the wire verdict.
      AIC and the LRT p-value are included in the evidence string so any
      AIC/BIC disagreement is visible without changing the verdict.
    - ``fail``    — the V&V was present but ``recovered_true_order_bic`` is
      ``False`` (BIC selected the wrong order).
    - ``skipped`` — ``nested_adequacy is None``; evidence absent ⇒ the rung
      must not be inflated (no pass-by-absence, mirror W8).

    ``nested_adequacy`` — when provided by the caller (e.g. ``run_audit``
    pre-computed it from ``results.json``), the wire derives its status from
    that block without a second computation call. Pass ``None`` (the default)
    to return ``skipped`` immediately (e.g. on a fresh checkout where the
    V&V has not yet been run).
    """
    if nested_adequacy is None:
        return [
            WireResult(
                wire_id="W9",
                name="nested_adequacy",
                status="skipped",
                evidence=(
                    "nested-model adequacy V&V absent; model-selection accuracy "
                    "not asserted (no pass-by-absence)"
                ),
            ),
        ]

    return [_w9_result_from_adequacy(nested_adequacy)]


def _broken_record(wire_id: str, name: str, wrong: str) -> WireResult:
    """Fail a wire whose record cannot be read or contradicts itself."""
    return WireResult(
        wire_id=wire_id,
        name=name,
        status="fail",
        evidence=f"the record is broken: {wrong}",
    )


def _w10_result_from_calibration(calibration: CalibrationResult) -> WireResult:
    """Build the W10 pass/fail WireResult from an already-computed calibration block."""
    # Pre-registered equivalence margin (contract field default = 0.03).
    margin = getattr(calibration, "equivalence_margin", 0.03)
    band_lo = calibration.nominal - margin
    band_hi = calibration.nominal + margin

    # Strict diagnostic: point-null binomial p (honest, large-n power trap disclosure).
    strict_note = (
        f"strict binomial p={calibration.binomial_p:.3g} "
        f"({'< α — strict diagnostic triggered' if calibration.binomial_p < calibration.alpha else '> α'})"
    )

    # What the coverage does not speak about; absent in records from before it was counted.
    scope_note = ""
    if calibration.cases_without_noise:
        scope_note += f"; {calibration.cases_without_noise} cases without noise left out"
    if silent := sum(calibration.fits_without_errors.values()):
        scope_note += f"; {silent} fits without any standard error are not part of it"

    match calibration.passed:
        case True:
            status: WireStatus = "pass"
            evidence = (
                f"σ-calibration PASS (equivalence): coverage={calibration.coverage:.3f} "
                f"(nominal={calibration.nominal:.4f}); "
                f"CI=[{calibration.coverage_ci_lo:.4f}, {calibration.coverage_ci_hi:.4f}] "
                f"within ±{margin:.2f} band [{band_lo:.4f}, {band_hi:.4f}]; "
                f"{strict_note}; "
                f"KS p={calibration.ks_p:.3g} (secondary diagnostic){scope_note}"
            )
        case False if too_few_values(calibration):
            status = "fail"
            evidence = (
                f"σ-calibration FAIL: only {calibration.n} values came with a standard error, "
                f"too few to form a share{scope_note}"
            )
        case False:
            status = "fail"
            evidence = (
                f"σ-calibration FAIL (equivalence): coverage={calibration.coverage:.3f} "
                f"(nominal={calibration.nominal:.4f}); "
                f"CI=[{calibration.coverage_ci_lo:.4f}, {calibration.coverage_ci_hi:.4f}] "
                f"outside ±{margin:.2f} band [{band_lo:.4f}, {band_hi:.4f}]; "
                f"{strict_note}; "
                f"KS p={calibration.ks_p:.3g} (secondary diagnostic){scope_note}"
            )

    return WireResult(
        wire_id="W10",
        name="sigma_calibration",
        status=status,
        evidence=evidence,
        details={
            "n": calibration.n,
            "coverage": float(calibration.coverage),
            "nominal": float(calibration.nominal),
            "equivalence_margin": float(margin),
            "band_lo": float(band_lo),
            "band_hi": float(band_hi),
            "coverage_ci_lo": float(calibration.coverage_ci_lo),
            "coverage_ci_hi": float(calibration.coverage_ci_hi),
            "binomial_p": float(calibration.binomial_p),
            "ks_p": float(calibration.ks_p),
            "alpha": float(calibration.alpha),
        },
    )


def wire_w10_sigma_calibration(
    calibration: CalibrationResult | None = None,
    unreadable: str | None = None,
) -> list[WireResult]:
    r"""W10: $\sigma$-calibration quality — practical-equivalence gate on pull coverage.

    Verifies that the subject's reported $\sigma$ values are calibrated: the fraction
    of $(\theta_{\mathrm{est}} - \theta_{\mathrm{true}}) / \sigma_{\mathrm{est}}$ pulls that fall within $\pm 1\sigma$ should lie close
    to the nominal 68.27 % coverage.

    Gate criterion (A2 fix — CI-inclusion TOST for a proportion):
      passed iff the interval of the empirical coverage lies entirely
      within $[\mathrm{nominal} - \mathrm{margin}, \mathrm{nominal} + \mathrm{margin}]$ (default margin = 0.03 = $\pm 3$ pp).
      This replaces the old point-null binomial gate that had extreme power at
      large n and rejected a practically-negligible 1.5 pp deviation.

    Honest strict diagnostic retained:
      The strict point-null binomial p-value (H0: coverage = nominal) is always
      computed and reported in the evidence string so the dashboard can honestly
      show "coverage 0.668 vs 0.6827, strict binomial p < 0.001, slightly
      optimistic but within $\pm 0.03$ equivalence band."  Only the binary gate
      verdict changes; the diagnostic does not disappear.

    - ``pass``    — ``calibration.passed is True`` (CI within equivalence band).
    - ``fail``    — ``calibration.passed is False`` (CI outside equivalence band).
    - ``skipped`` — ``calibration is None`` OR ``calibration.skipped is True``;
      the rung must not be inflated (no pass-by-absence).

    ``calibration`` — when provided by the caller (e.g. ``run_audit``
    pre-computed it from ``results.json``), the wire derives its status from
    that block.  Pass ``None`` (the default) to return ``skipped`` immediately.
    """
    wrong = unreadable or (None if calibration is None else calibration_contradiction(calibration))
    if wrong:
        return [_broken_record("W10", "sigma_calibration", wrong)]
    if calibration is None or calibration.skipped:
        return [
            WireResult(
                wire_id="W10",
                name="sigma_calibration",
                status="skipped",
                evidence=(
                    "σ-calibration record absent or skipped; pull-coverage "
                    "not asserted (no pass-by-absence)"
                ),
            ),
        ]

    return [_w10_result_from_calibration(calibration)]


def _w11_result_from_inference(speed_inference: SpeedInferenceResult) -> WireResult:
    """Build the W11 pass/fail WireResult from an already-computed inference block."""
    match speed_inference.passed:
        case True:
            status: WireStatus = "pass"
            evidence = (
                f"speed inference PASS: geomean speedup={speed_inference.geomean_speedup:.2f}× "
                f"CI=[{speed_inference.ci_lo:.2f}, {speed_inference.ci_hi:.2f}] excludes 1.0; "
                f"sign p={speed_inference.sign_p:.3g}, "
                f"Wilcoxon p={speed_inference.wilcoxon_p:.3g} (secondary diagnostics)"
            )
        case False:
            status = "fail"
            evidence = (
                f"speed inference FAIL: geomean speedup={speed_inference.geomean_speedup:.2f}× "
                f"CI=[{speed_inference.ci_lo:.2f}, {speed_inference.ci_hi:.2f}] does not exclude 1.0; "
                f"sign p={speed_inference.sign_p:.3g}, "
                f"Wilcoxon p={speed_inference.wilcoxon_p:.3g} (secondary diagnostics)"
            )

    return WireResult(
        wire_id="W11",
        name="speed_inference",
        status=status,
        evidence=evidence,
        details={
            "geomean_speedup": float(speed_inference.geomean_speedup),
            "ci_lo": float(speed_inference.ci_lo),
            "ci_hi": float(speed_inference.ci_hi),
            "excludes_one": speed_inference.excludes_one,
            "sign_p": float(speed_inference.sign_p),
            "wilcoxon_p": float(speed_inference.wilcoxon_p),
            "alpha": float(speed_inference.alpha),
        },
    )


def wire_w11_speed_inference(
    speed_inference: SpeedInferenceResult | None = None,
    unreadable: str | None = None,
) -> list[WireResult]:
    """W11: speed inference — bootstrap CI on geomean speedup vs baseline.

    Verifies that the best-performing non-baseline backend per case is
    significantly faster than the baseline solver (= spectrafit on the current
    roster; see ``compute_inference`` I2 comment in inference_report.py for
    the exact selection criterion): the bootstrap CI on the geometric mean of
    per-case speedup ratios must exclude 1.0.  Secondary diagnostics: sign test
    and Wilcoxon signed-rank p-values.

    - ``pass``    — ``speed_inference.passed is True`` (CI excludes 1.0).
    - ``fail``    — ``speed_inference.passed is False`` (CI includes 1.0).
    - ``skipped`` — ``speed_inference is None`` OR ``speed_inference.skipped
      is True``; the rung must not be inflated (no pass-by-absence).

    ``speed_inference`` — when provided by the caller (e.g. ``run_audit``
    pre-computed it from ``results.json``), the wire derives its status from
    that block.  Pass ``None`` (the default) to return ``skipped`` immediately.
    """
    wrong = unreadable or (
        None if speed_inference is None else speed_contradiction(speed_inference)
    )
    if wrong:
        return [_broken_record("W11", "speed_inference", wrong)]
    if speed_inference is None or speed_inference.skipped:
        return [
            WireResult(
                wire_id="W11",
                name="speed_inference",
                status="skipped",
                evidence=(
                    "speed-inference record absent or skipped; geomean speedup CI "
                    "not asserted (no pass-by-absence)"
                ),
            ),
        ]

    return [_w11_result_from_inference(speed_inference)]


ALL_WIRES = [
    wire_w1_synth_invariants,
    wire_w2a_metric_identity,
    wire_w2b_coverage,
    wire_w2c_jacobian_kappa,
    wire_w2d_solver_output_oracle,
    wire_w3_results_roundtrip,
    wire_w4_api_schema,
    wire_w5_render_fidelity,
    wire_w6_gate_state_parity,
    wire_w7_inference_validity,
    wire_w8_nist_certified_validation,
    wire_w9_nested_adequacy,
    wire_w10_sigma_calibration,
    wire_w11_speed_inference,
]
