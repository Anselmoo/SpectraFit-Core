/** The plotted reduced χ² is not divided by the noise, so the plot must not present 1 as a target. */
import { describe, expect, it } from "vitest";
import { PANELS } from "../panels/registry";
import type { AccuracyBox } from "../series/accuracy";
import { accuracyBoxPlot } from "./accuracyBox";

const ROW: AccuracyBox = { backend: "a", p5: 0.001, p25: 0.002, median: 0.003, p75: 0.004 };

describe("accuracyBoxPlot", () => {
  it("keeps its axis on the data and draws no line at 1", () => {
    const svg = accuracyBoxPlot([ROW], { colors: { a: "red" }, width: 400 });
    expect(svg.querySelector('[aria-label="rule"]')).toBeNull();
    const ticks = [...svg.querySelectorAll('[aria-label="x-axis tick label"] text')];
    expect(ticks.length).toBeGreaterThan(0);
    for (const tick of ticks) expect(Number(tick.textContent)).toBeLessThan(0.1);
  });

  it("is not described by a line at 1", () => {
    const caption = PANELS.find((panel) => panel.id === "accuracy-dist")?.caption;
    expect(caption).toContain("not divided by the noise");
    expect(caption).not.toContain("dashed line");
  });
});
