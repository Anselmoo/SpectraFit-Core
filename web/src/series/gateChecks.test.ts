import { describe, expect, it } from "vitest";
import type { BenchReport } from "../contract";
import { calibrationScope, gateTone, gateVerdict } from "./gateChecks";

const report = (calibration: object | null, speedInference: object | null, gateState = "pass") =>
  ({
    manifest: { gateState },
    inference: { calibration, speedInference },
  }) as unknown as BenchReport;
const GOOD = { passed: true, skipped: false, coverage: 0.684, nominal: 0.6827 };

describe("gateVerdict", () => {
  it("keeps the manifest state when every check passed", () => {
    expect(gateVerdict(report(GOOD, GOOD))).toEqual({ state: "pass", failed: [] });
  });
  it("never says pass beside a failed check, and names it with its number", () => {
    const v = gateVerdict(report({ ...GOOD, passed: false, coverage: 0.636 }, GOOD));
    expect(v.state).toBe("fail");
    expect(v.failed).toHaveLength(1);
    expect(v.failed[0]).toContain("63.6 %");
  });
  it("names a speed-up that is not established", () => {
    expect(gateVerdict(report(GOOD, { ...GOOD, passed: false })).failed).toEqual([
      "speed-up over the cases not established",
    ]);
  });
  it("does not count a skipped or missing check as failed", () => {
    expect(gateVerdict(report({ passed: false, skipped: true }, null)).state).toBe("pass");
    expect(gateVerdict({ manifest: null, inference: null } as unknown as BenchReport).state).toBeNull();
  });
  it("colours states whatever their case", () => {
    expect([gateTone("PASS"), gateTone("warn"), gateTone("fail")]).toEqual(["success", "warning", "danger"]);
  });
});

describe("calibrationScope", () => {
  it("puts the fits without a standard error and the reason beside the coverage", () => {
    const full = { ...GOOD, nFits: 2270, fitsWithoutErrors: { not_successful: 82 }, casesWithoutNoise: 20 };
    expect(calibrationScope(report(full, null))).toBe(
      "68.4 % within one standard error; 82 of 2352 fits gave none (not successful 82); 20 cases without noise left out",
    );
  });
  it("forms no share from too few values, here and in the headline", () => {
    const few = { ...GOOD, passed: false, coverage: 0, n: 9 };
    expect(calibrationScope(report(few, null))).toBe("only 9 values, too few to judge");
    expect(gateVerdict(report(few, null)).failed[0]).toContain("only 9 values");
  });
  it("names single missing values", () => {
    expect(calibrationScope(report({ ...GOOD, valuesWithoutError: 70 }, null))).toContain("70 single values");
  });
  it("claims no count for a report from before it was counted, and nothing without the check", () => {
    expect(calibrationScope(report(GOOD, null))).toBe("68.4 % within one standard error");
    expect(calibrationScope(report({ ...GOOD, skipped: true }, null))).toBeNull();
    expect(calibrationScope(report(null, null))).toBeNull();
  });
});
