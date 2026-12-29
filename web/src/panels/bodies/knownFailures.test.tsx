/** The header of the report names the known failures, which the gate does not count as regressions. */
import { afterEach, describe, it, expect } from "vitest";
import { render, screen, cleanup } from "@testing-library/react";
import type { BenchReport } from "../../contract";
import { factsLandingCard } from "./standing";

afterEach(cleanup);

function report(regressions: number, flagged: string[]): BenchReport {
  return {
    baselineSolverId: "lmfit",
    solvers: [],
    manifest: {
      geomeanSpeedupVsBaseline: 7,
      harmonicMeanSpeedupVsBaseline: 6,
      maxAbsDeltaR2: 0.0001,
      spectrafitWinRate: 0.9,
      regressions,
      gateState: regressions ? "fail" : "pass",
    },
    suite: ["EZ-001", ...flagged].map((id) => ({ id, regression: flagged.includes(id), m: {} })),
  } as unknown as BenchReport;
}

describe("known failures in the header", () => {
  it("names them when no regression is counted", () => {
    render(factsLandingCard(report(0, ["CX-014", "OF-008"])));
    expect(screen.getByText("CX-014, OF-008")).toBeTruthy();
  });

  it("has no such line when nothing failed or when a regression is counted", () => {
    render(factsLandingCard(report(0, [])));
    render(factsLandingCard(report(2, ["CX-014", "EZ-009"])));
    expect(screen.queryByText(/known failures/)).toBeNull();
  });
});
