/**
 * What the headline may say about the gate.
 *
 * `manifest.gateState` covers speed, accuracy and regressions only. The run also carries
 * the verdicts on the standard errors and on the speed-up over the cases, and the gate
 * command stops on them. The headline shows the worst of all, and names each one that failed.
 */
import type { BenchReport } from "../contract";

export type GateVerdict = {
  /** The worst state over every check of the run; null without a manifest. */
  state: string | null;
  /** The checks that failed beside the manifest gate, in words. */
  failed: string[];
};

/** Fits were made, but too few standard errors came back to form a share. */
export function tooFew(report: Pick<BenchReport, "inference">): boolean {
  const n = report.inference?.calibration?.n;
  return n != null && n < (report.inference?.config?.minPulls ?? 20);
}

export function gateVerdict(report: Pick<BenchReport, "manifest" | "inference">): GateVerdict {
  const base = report.manifest?.gateState ?? null;
  const calibration = report.inference?.calibration;
  const speed = report.inference?.speedInference;
  const failed: string[] = [];
  if (calibration != null && !calibration.skipped && !calibration.passed) {
    failed.push(
      tooFew(report)
        ? `standard errors not calibrated (only ${calibration.n} values, too few to judge)`
        : `standard errors not calibrated (${(calibration.coverage * 100).toFixed(1)} % of the values ` +
        `within one standard error, ${(calibration.nominal * 100).toFixed(1)} % expected)`,
    );
  }
  if (speed != null && !speed.skipped && !speed.passed) {
    failed.push("speed-up over the cases not established");
  }
  return { state: base != null && failed.length > 0 ? "fail" : base, failed };
}

/**
 * What the coverage of the standard errors speaks about, in one line; null without the check.
 * The coverage counts only fits that gave standard errors, so the others stand beside it.
 */
export function calibrationScope(report: Pick<BenchReport, "inference">): string | null {
  const c = report.inference?.calibration;
  if (c == null || c.skipped) return null;
  const parts = [
    tooFew(report)
      ? `only ${c.n} values, too few to judge`
      : `${(c.coverage * 100).toFixed(1)} % within one standard error`,
  ];
  const lost = Object.entries(c.fitsWithoutErrors ?? {});
  if (c.nFits != null) {
    const n = lost.reduce((sum, [, count]) => sum + count, 0);
    const why = lost.map(([reason, count]) => `${reason.replaceAll("_", " ")} ${count}`).join(", ");
    parts.push(`${n} of ${n + c.nFits} fits gave none${why ? ` (${why})` : ""}`);
  }
  if (c.valuesWithoutError) parts.push(`${c.valuesWithoutError} single values without one`);
  if (c.casesWithoutNoise) parts.push(`${c.casesWithoutNoise} cases without noise left out`);
  return parts.join("; ");
}

/** Badge tone of a gate state, whatever its case. */
export function gateTone(state: string): "success" | "warning" | "danger" {
  switch (state.toLowerCase()) {
    case "pass":
      return "success";
    case "warn":
      return "warning";
    default:
      return "danger";
  }
}
