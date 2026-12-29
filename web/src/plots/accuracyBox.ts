/**
 * Per-case reduced-χ² distribution box plot (one horizontal box per backend).
 *
 * Mirrors the timing box plot pattern (horizontal boxes, whiskers p5→p75,
 * median tick) but drops p95 (AccuracyDist only has p5/p25/median/p75).
 * The value is not divided by the noise: it is in the unit of the data squared, so
 * nearness to 1 says nothing and no line marks it. Compare the backends with each other.
 */
import * as Plot from "@observablehq/plot";
import type { AccuracyBox } from "../series/accuracy";
import { axes } from "./grammar";
import { PLOT_SPECS } from "./spec";
import { toSvg } from "./toSvg";

export function accuracyBoxPlot(
  rows: AccuracyBox[],
  o: { colors: Record<string, string>; width?: number }
): SVGSVGElement {
  const ids = rows.map((r) => r.backend);
  return toSvg(
    Plot.plot({
      width: o.width,
      height: Math.max(100, ids.length * 32 + 40),
      marginLeft: 96,
      style: {
        background: "transparent",
        color: "var(--text-secondary)",
        fontSize: "11px",
      },
      color: {
        domain: ids,
        range: ids.map((i) => o.colors[i] ?? "var(--system-blue)"),
      },
      ...axes(PLOT_SPECS["accuracy-dist"]),
      marks: [
        // Whisker: p5 → p75 (no p95 available in AccuracyDist)
        Plot.link(rows, {
          y: "backend",
          y2: "backend",
          x1: "p5",
          x2: "p75",
          stroke: "backend",
          strokeOpacity: 0.5,
        }),
        // IQR box: p25 → p75
        Plot.barX(rows, {
          y: "backend",
          x1: "p25",
          x2: "p75",
          fill: "backend",
          fillOpacity: 0.4,
        }),
        // Median tick
        Plot.tickX(rows, {
          y: "backend",
          x: "median",
          stroke: "backend",
          strokeWidth: 2,
        }),
      ],
    })
  );
}
