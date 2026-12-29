/**
 * Evidence-case destination body functions (dest: "evidence", scope: "case").
 */
import type { ReactNode } from "react";
import type { BenchReport } from "../../contract";
import type { PanelCtx } from "../types";
import { spectrumSeries, metricRows, residualRows } from "../../series/spectrum";
import { spectrumPlot, residualPlot } from "../../plots/spectrum";
import { peakRows } from "../../series/peaks";
import { peaksPlot } from "../../plots/peaks";
import { recoveryRows } from "../../series/recovery";
import { recoveryPlot } from "../../plots/recovery";
import { pullSeries } from "../../series/pulls";
import { pullsPlot } from "../../plots/pulls";
import { convSeries, thetaDistanceSeries } from "../../series/convergence";
import { convergencePlot, thetaDistancePlot } from "../../plots/convergence";
import { timingBoxes } from "../../series/timing";
import { timingBoxPlot } from "../../plots/timing";
import { warmupLines } from "../../series/warmup";
import { warmupPlot } from "../../plots/warmup";
import { scalingLines } from "../../series/scaling";
import { scalingPlot } from "../../plots/scaling";
import { stabilityBand } from "../../series/stability";
import { stabilityPlot } from "../../plots/stability";
import { kappaRows, topCouplings } from "../../series/conditioning";
import { conditioningPlot } from "../../plots/conditioning";
import { accuracyBoxes } from "../../series/accuracy";
import { accuracyBoxPlot } from "../../plots/accuracyBox";
import { infoCriteriaRows } from "../../series/infoCriteria";
import { residualQQSeries } from "../../series/residualQQ";
import { residualQQPlot } from "../../plots/residualQQ";
import { iterationsSeries } from "../../series/iterations";
import { iterationsPlot } from "../../plots/iterations";
import { PlotMount } from "../../plots/PlotMount";
import { PLOT_SPECS } from "../../plots/spec";
import { BackendTag } from "../../ui/BackendTag";
import { selectedCase, solverLabelMap } from "./shared";

// ===========================================================================
// Evidence — single-case panels (composite ReactNode bodies)
// ===========================================================================

export function fitBody(report: BenchReport, ctx: PanelCtx): ReactNode {
  const f = selectedCase(report, ctx);
  const solverIds = ctx.solverIds;
  const colors = ctx.colors;
  const solverLabel = solverLabelMap(report);
  if (f == null) {
    return (
      <p style={{ margin: 0, fontSize: "0.85rem", color: "var(--text-secondary)", fontFamily: "var(--font-mono)" }}>
        No analyzed cases in this report.
      </p>
    );
  }
  const metrics = metricRows(f, solverIds);
  return (
    <>
      {/* HTML legend — swatch + label per backend */}
      <div style={{ display: "flex", flexWrap: "wrap", gap: "var(--space-3)", marginBottom: "var(--space-3)" }}>
        <span
          style={{
            display: "inline-flex",
            alignItems: "center",
            gap: 5,
            fontSize: "0.76rem",
            color: "var(--text-secondary)",
            fontFamily: "var(--font-mono)",
          }}
        >
          <span
            style={{
              display: "inline-block",
              width: 8,
              height: 8,
              borderRadius: "50%",
              background: "var(--text-secondary)",
              opacity: 0.55,
            }}
          />
          reference
        </span>
        <span
          style={{
            display: "inline-flex",
            alignItems: "center",
            gap: 5,
            fontSize: "0.76rem",
            color: "var(--text-secondary)",
            fontFamily: "var(--font-mono)",
          }}
        >
          <span
            style={{
              display: "inline-block",
              width: 14,
              height: 2,
              background: "var(--prov-derived)",
              borderBottom: "2px dashed var(--prov-derived)",
            }}
          />
          initial guess
        </span>
        {solverIds.map((id) =>
          f.profiles?.[id] ? (
            <span
              key={id}
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: 5,
                fontSize: "0.76rem",
                color: "var(--text-secondary)",
                fontFamily: "var(--font-mono)",
              }}
            >
              <span
                style={{
                  display: "inline-block",
                  width: 14,
                  height: 2,
                  background: colors[id] ?? "var(--system-blue)",
                }}
              />
              {solverLabel[id] ?? id}
            </span>
          ) : null,
        )}
      </div>

      {/* Spectrum overlay */}
      <PlotMount
        make={(w) => spectrumPlot(spectrumSeries(f, solverIds), { colors, width: w })}
        deps={[report, ctx.selectedId, ctx.view]}
        title={PLOT_SPECS["spectrum"].question}
      />
      {/* Residuals strip */}
      <PlotMount
        make={(w) => residualPlot(residualRows(f, solverIds), { colors, width: w })}
        deps={[report, ctx.selectedId, ctx.view]}
        title={PLOT_SPECS["residual"].question}
      />

      {/* Per-backend metrics table */}
      {metrics.length > 0 && (
        <div style={{ marginTop: "var(--space-4)", overflowX: "auto" }}>
          <table
            style={{
              width: "100%",
              borderCollapse: "collapse",
              fontFamily: "var(--font-mono)",
              fontSize: "0.8rem",
              color: "var(--text-secondary)",
            }}
          >
            <thead>
              <tr>
                {["backend", "r²", "χ²_red", "RMSE", "speedup", "iters"].map((h) => (
                  <th
                    key={h}
                    style={{
                      textAlign: h === "backend" ? "left" : "right",
                      padding: "4px 8px",
                      borderBottom: "1px solid var(--border-subtle)",
                      color: "var(--text-secondary)",
                      fontWeight: 400,
                      whiteSpace: "nowrap",
                    }}
                  >
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {metrics.map((row) => (
                <tr key={row.backend}>
                  <td style={{ padding: "4px 8px", borderBottom: "1px solid var(--border-subtle)" }}>
                    <BackendTag
                      backend={row.backend}
                      label={solverLabel[row.backend] ?? row.backend}
                      color={colors[row.backend] ?? "var(--system-blue)"}
                    />
                  </td>
                  <td style={{ textAlign: "right", padding: "4px 8px", borderBottom: "1px solid var(--border-subtle)" }}>
                    {row.r2.toFixed(4)}
                  </td>
                  <td style={{ textAlign: "right", padding: "4px 8px", borderBottom: "1px solid var(--border-subtle)" }}>
                    {row.redChi2.toFixed(4)}
                  </td>
                  <td style={{ textAlign: "right", padding: "4px 8px", borderBottom: "1px solid var(--border-subtle)" }}>
                    {row.rmse.toExponential(2)}
                  </td>
                  <td style={{ textAlign: "right", padding: "4px 8px", borderBottom: "1px solid var(--border-subtle)" }}>
                    {row.speedup.toFixed(2)}×
                  </td>
                  <td style={{ textAlign: "right", padding: "4px 8px", borderBottom: "1px solid var(--border-subtle)" }}>
                    {row.nIter}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}

export function peaksBody(report: BenchReport, ctx: PanelCtx): ReactNode {
  const f = selectedCase(report, ctx);
  if (f == null) return null;
  return (
    <PlotMount
      make={(w) => peaksPlot(peakRows(f), w)}
      deps={[report, ctx.selectedId, ctx.view]}
      title={PLOT_SPECS["peaks"].question}
    />
  );
}

export function recoveryBody(report: BenchReport, ctx: PanelCtx): ReactNode {
  const f = selectedCase(report, ctx);
  if (f == null) return null;
  return (
    <>
      <PlotMount
        make={(w) => recoveryPlot(recoveryRows(f, ctx.solverIds), { colors: ctx.colors, width: w })}
        deps={[report, ctx.selectedId, ctx.view]}
        title={PLOT_SPECS["recovery"].question}
      />
      <p
        style={{
          margin: "var(--space-3) 0 0",
          fontSize: "0.76rem",
          color: "var(--text-secondary)",
          fontFamily: "var(--font-mono)",
        }}
      >
        amplitude / center / σ recoverable; other shape params unverifiable
      </p>
    </>
  );
}

export function pullsBody(report: BenchReport, ctx: PanelCtx): ReactNode {
  const f = selectedCase(report, ctx);
  if (f == null) return null;
  const solverLabel = solverLabelMap(report);
  const pullEntries = pullSeries(f, ctx.solverIds);
  return (
    <>
      <PlotMount
        make={(w) => pullsPlot(pullSeries(f, ctx.solverIds), { colors: ctx.colors, width: w })}
        deps={[report, ctx.selectedId, ctx.view]}
        title={PLOT_SPECS["pulls"].question}
      />
      <div
        style={{
          marginTop: "var(--space-3)",
          fontSize: "0.76rem",
          color: "var(--text-secondary)",
          fontFamily: "var(--font-mono)",
          display: "flex",
          flexWrap: "wrap",
          gap: "var(--space-2)",
        }}
      >
        {pullEntries
          .filter((p) => !p.absent)
          .map((p) => (
            <span key={p.backend}>
              {solverLabel[p.backend] ?? p.backend} {(p.coverage ?? 0).toFixed(2)}
            </span>
          ))}
        {pullEntries.filter((p) => p.absent).length > 0 && (
          <span>
            — absent (no σ):{" "}
            {pullEntries
              .filter((p) => p.absent)
              .map((p) => solverLabel[p.backend] ?? p.backend)
              .join(", ")}
          </span>
        )}
      </div>
    </>
  );
}

export function convergenceBody(report: BenchReport, ctx: PanelCtx): ReactNode {
  const f = selectedCase(report, ctx);
  if (f == null) return null;
  // Derive which backends have reconstructed histories for this case (
  // never hardcode backend ids — derive from the data so captions stay accurate
  // as the solver roster evolves).
  const series = convSeries(f, ctx.solverIds);
  const reconstructedBackends = series
    .filter((s) => s.mode === "endpoints")
    .map((s) => {
      const labelMap = solverLabelMap(report);
      return labelMap[s.backend] ?? s.backend;
    });
  return (
    <>
      <PlotMount
        make={(w) => convergencePlot(series, { colors: ctx.colors, width: w })}
        deps={[report, ctx.selectedId, ctx.view]}
        title={PLOT_SPECS["convergence"].question}
      />
      {reconstructedBackends.length > 0 && (
        <div className="absent-note" style={{ marginTop: "var(--space-3)" }}>
          <span aria-hidden style={{ fontFamily: "var(--font-mono)", flexShrink: 0 }}>~</span>
          <span>
            {reconstructedBackends.join("/")} {reconstructedBackends.length === 1 ? "history is a" : "histories are"} reconstructed{" "}
            {reconstructedBackends.length === 1 ? "proxy" : "proxies"} — endpoints are measured, the interior is
            interpolated. Shown as endpoints, not lines.
          </span>
        </div>
      )}
    </>
  );
}

export function convergenceTruthBody(report: BenchReport, ctx: PanelCtx): ReactNode {
  const f = selectedCase(report, ctx);
  if (f == null) return null;
  const td = thetaDistanceSeries(f);
  if (td == null) return null; // non-synthetic case / no θ trajectory
  return (
    <PlotMount
      make={(w) => thetaDistancePlot(td, { colors: ctx.colors, width: w })}
      deps={[report, ctx.selectedId, ctx.view]}
      title={PLOT_SPECS["convergence-truth"].question}
    />
  );
}

export function timingBody(report: BenchReport, ctx: PanelCtx): ReactNode {
  const f = selectedCase(report, ctx);
  if (f == null) return null;
  return (
    <PlotMount
      make={(w) => timingBoxPlot(timingBoxes(f, ctx.solverIds), { colors: ctx.colors, width: w })}
      deps={[report, ctx.selectedId, ctx.view]}
      title={PLOT_SPECS["timing"].question}
    />
  );
}

export function warmupBody(report: BenchReport, ctx: PanelCtx): ReactNode {
  const f = selectedCase(report, ctx);
  if (f == null) return null;
  return (
    <PlotMount
      make={(w) => warmupPlot(warmupLines(f, ctx.solverIds), { colors: ctx.colors, width: w })}
      deps={[report, ctx.selectedId, ctx.view]}
      title={PLOT_SPECS["warmup"].question}
    />
  );
}

export function scalingBody(report: BenchReport, ctx: PanelCtx): ReactNode {
  const f = selectedCase(report, ctx);
  if (f == null) return null;
  return (
    <PlotMount
      make={(w) =>
        scalingPlot(scalingLines(f, ctx.solverIds), {
          colors: ctx.colors,
          crossN: f.crossN,
          width: w,
        })
      }
      deps={[report, ctx.selectedId, ctx.view]}
      title={PLOT_SPECS["scaling"].question}
    />
  );
}

export function reproducibilityBody(report: BenchReport, ctx: PanelCtx): ReactNode {
  const f = selectedCase(report, ctx);
  if (f == null) return null;
  return (
    <PlotMount
      make={(w) => stabilityPlot(stabilityBand(f, ctx.solverIds, "iters"), { colors: ctx.colors, width: w, metric: "iters" })}
      deps={[report, ctx.selectedId, ctx.view]}
      title={PLOT_SPECS["reproducibility"].question}
    />
  );
}

export function residualQQBody(report: BenchReport, ctx: PanelCtx): ReactNode {
  const f = selectedCase(report, ctx);
  if (f == null) return null;
  return (
    <PlotMount
      make={(w) =>
        residualQQPlot(residualQQSeries(report, f.id, ctx.solverIds), { colors: ctx.colors, width: w })
      }
      deps={[report, ctx.selectedId, ctx.view]}
      title={PLOT_SPECS["residual-qq"].question}
    />
  );
}

export function iterationsBody(report: BenchReport, ctx: PanelCtx): ReactNode {
  const f = selectedCase(report, ctx);
  if (f == null) return null;
  return (
    <PlotMount
      make={(w) =>
        iterationsPlot(iterationsSeries(report, f.id, ctx.solverIds), { colors: ctx.colors, width: w })
      }
      deps={[report, ctx.selectedId, ctx.view]}
      title={PLOT_SPECS["iterations"].question}
    />
  );
}

export function infoCriteriaBody(report: BenchReport, ctx: PanelCtx): ReactNode {
  const f = selectedCase(report, ctx);
  if (f == null) return null;
  const rows = infoCriteriaRows(f, ctx.solverIds);
  if (rows.length === 0) {
    return (
      <p style={{ margin: 0, fontSize: "0.85rem", color: "var(--text-secondary)", fontFamily: "var(--font-mono)" }}>
        No information criteria reported for this case.
      </p>
    );
  }
  const colors = ctx.colors;
  const solverLabel = solverLabelMap(report);
  const cell = {
    textAlign: "right" as const,
    padding: "4px 8px",
    borderBottom: "1px solid var(--border-subtle)",
  };
  return (
    <div style={{ overflowX: "auto" }}>
      <table
        style={{
          width: "100%",
          borderCollapse: "collapse",
          fontFamily: "var(--font-mono)",
          fontSize: "0.8rem",
          color: "var(--text-secondary)",
        }}
      >
        <thead>
          <tr>
            {["backend", "ΔAIC", "ΔBIC", "MAE"].map((h) => (
              <th
                key={h}
                style={{
                  textAlign: h === "backend" ? "left" : "right",
                  padding: "4px 8px",
                  borderBottom: "1px solid var(--border-subtle)",
                  color: "var(--text-secondary)",
                  fontWeight: 400,
                  whiteSpace: "nowrap",
                }}
              >
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.backend}>
              <td style={{ padding: "4px 8px", borderBottom: "1px solid var(--border-subtle)" }}>
                <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                  <BackendTag
                    backend={row.backend}
                    label={solverLabel[row.backend] ?? row.backend}
                    color={colors[row.backend] ?? "var(--system-blue)"}
                  />
                  {row.best && (
                    <span style={{ color: "var(--success)", fontSize: "0.72rem" }} title="preferred model (lowest ΔAIC)">
                      ★ preferred
                    </span>
                  )}
                </span>
              </td>
              <td style={{ ...cell, color: row.best ? "var(--success)" : "var(--text-secondary)" }}>
                {Number.isFinite(row.dAIC) ? row.dAIC.toFixed(2) : "—"}
              </td>
              <td style={cell}>{Number.isFinite(row.dBIC) ? row.dBIC.toFixed(2) : "—"}</td>
              <td style={cell}>{Number.isFinite(row.mae) ? row.mae.toExponential(2) : "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function accuracyBody(report: BenchReport, ctx: PanelCtx): ReactNode {
  const f = selectedCase(report, ctx);
  if (f == null) return null;
  const boxes = accuracyBoxes(f, ctx.solverIds);
  if (boxes.length === 0) {
    return (
      <p style={{ margin: 0, fontSize: "0.85rem", color: "var(--text-secondary)", fontFamily: "var(--font-mono)" }}>
        No accuracy data for this case.
      </p>
    );
  }
  return (
    <>
      <PlotMount
        make={(w) => accuracyBoxPlot(boxes, { colors: ctx.colors, width: w })}
        deps={[report, ctx.selectedId, ctx.view]}
        title={PLOT_SPECS["accuracy-dist"].question}
      />
      <p
        style={{
          margin: "var(--space-3) 0 0",
          fontSize: "0.76rem",
          color: "var(--text-secondary)",
          fontFamily: "var(--font-mono)",
        }}
      >
        Distribution over repetitions (p5–p75, IQR box, median tick). The value is not divided by the noise, so compare the backends with each other, not with 1.
      </p>
    </>
  );
}

export function conditioningBody(report: BenchReport, ctx: PanelCtx): ReactNode {
  const f = selectedCase(report, ctx);
  if (f == null) return null;
  const kappaRowsData = kappaRows(f, ctx.solverIds);
  const topCouplingsData = topCouplings(f, 3);
  const absentKappaBackends = kappaRowsData.filter((r) => r.absent).map((r) => r.backend);
  return (
    <>
      <PlotMount
        make={(w) => {
          const rows = kappaRows(f, ctx.solverIds);
          // Every backend gets a lane: those that expose κ(J) as a dot on the log
          // axis, those that don't as an explicit greyed "not exposed" lane. Only
          // a truly empty roster renders nothing.
          return rows.length ? conditioningPlot(rows, { colors: ctx.colors, width: w }) : null;
        }}
        deps={[report, ctx.selectedId, ctx.view]}
        title={PLOT_SPECS["conditioning"].question}
      />
      {absentKappaBackends.length > 0 && (
        <div className="absent-note" style={{ marginTop: "var(--space-3)" }}>
          <span aria-hidden style={{ fontFamily: "var(--font-mono)", flexShrink: 0 }}>κ(J)</span>
          <span>
            {absentKappaBackends.join(" & ")} do not expose a Jacobian condition number.
            spectrafit (the subject) and scipy-ls report κ(J); lmfit and jax do not — a disclosed
            per-backend oracle limitation, not a subject capability gap. Their lanes above are
            greyed &ldquo;not exposed&rdquo;.
          </span>
        </div>
      )}
      {topCouplingsData.length > 0 && (
        <p
          style={{
            margin: "var(--space-2) 0 0",
            fontSize: "0.76rem",
            color: "var(--text-secondary)",
            fontFamily: "var(--font-mono)",
          }}
        >
          top couplings: {topCouplingsData.map((c) => `${c.pair} ${c.r.toFixed(2)}`).join(" · ")}
        </p>
      )}
    </>
  );
}
